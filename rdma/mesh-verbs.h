#pragma once
#include "mesh.h"
#include <infiniband/verbs.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <signal.h>
#include <fcntl.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>

#define QD 4095
/* design/RDMA-KERNEL-RECOVERY.md#tbt_post_recv */
/* tbt_post_recv loads only the low 32 address bits of an SGE, so no registration may cross a 4 GiB
   virtual-address boundary.  The region is mapped at a bank-aligned base and registered in extents of
   MESH_EXTENT bytes, which divides the bank: every extent lies inside one bank, however many banks the
   region spans.  1 GiB is the registration the provider takes. */
#define MESH_BANK ((size_t)1<<32)
#define MESH_EXTENT ((size_t)1<<30)
struct wire_mapping { char *data; size_t length; };
/* design/transport.md: a port's device: its context, protection domain and the whole region's `extents`
   registered on it (design/transport.md), the queue pairs it has against those it can use (`max_pairs`:
   its max_qp less one, design/transport.md's "max_qp: 11 (10 usable)" on macOS 26; the M5 Ultra's macOS 27 devices
   report 3, and their driver takes a queue pair of each device itself: design/HETEROGENEOUS-LINKS.md) */
struct mesh_device {
  char name[32];
  struct ibv_context *context; struct ibv_pd *domain; struct ibv_mr **extent_mrs;
  uint32_t extents,frame_capacity,pairs,max_pairs;
  char *wire;
  struct ibv_port_attr port;
  union ibv_gid gid;
  uint8_t gid_index,gid_matched;
};
/* the port's own address (its GID), its index in the port's GID table, and whether it is an address the port's
   interface has (`gid_matched`), chosen from the whole table (up to 256 entries) against the interface's addresses:
   the entry equal to an IPv6 link-local address `interface` has (getifaddrs, compared as bytes; BSD embeds the scope
   in bytes 2-3 of a link-local address it reports, which the comparison clears), the address mesh-fabric-init assigns
   and the peer at the cable's other end reaches (README "Addressing").  Where no entry is one of those (an interface not
   yet addressed), the table's link-local entry (fe80::/10), else its
   first nonzero entry, `gid_matched` 0 so its opening says so.  A Thunderbolt port's table does not always begin at
   index 0 (the Mini's en4 after its 2026-10-16 restart had its only entry at 1, and index 0's empty address failed
   every queue pair's connection with EIO), and its first entry is not always its address: the M5 Ultra Studio's macOS
   27 rdma_en3 (2026-10-21) had [0] 23ff:9f:174a:401d:8d37:9dff:16ac:4594, [1] its interface's fe80:: link-local, [2]
   its fd6d ULA, and the Mini (macOS 26) failed every lane's connection toward [0] with EIO */
static __attribute__((unused)) int device_gid(struct mesh_device *device,const char *interface){
  enum { LOCALS=16, ENTRIES=256 };
  struct in6_addr local[LOCALS];
  union ibv_gid table[ENTRIES];
  int locals=0,chosen=-1,matched=0,linklocal=-1,first=-1;
  struct ifaddrs *all=NULL;
  if(!getifaddrs(&all)){
    for(const struct ifaddrs *a=all;a && locals<LOCALS;a=a->ifa_next){
      if(!a->ifa_addr || a->ifa_addr->sa_family!=AF_INET6 || strcmp(a->ifa_name,interface))continue;
      struct in6_addr x=((const struct sockaddr_in6 *)(const void *)a->ifa_addr)->sin6_addr;
      if(!IN6_IS_ADDR_LINKLOCAL(&x))continue;
      x.s6_addr[2]=x.s6_addr[3]=0;
      local[locals++]=x;
    }
    freeifaddrs(all);
  }
  const int entries=device->port.gid_tbl_len<ENTRIES?device->port.gid_tbl_len:ENTRIES;
  for(int i=0;i<entries;i++){
    int nonzero=0;
    if(ibv_query_gid(device->context,1,i,table+i))continue;
    for(int b=0;b<16;b++)nonzero|=table[i].raw[b];
    if(!nonzero)continue;
    if(first<0)first=i;
    if(linklocal<0 && table[i].raw[0]==0xfe && (table[i].raw[1]&0xc0)==0x80)linklocal=i;
    for(int h=0;h<locals && chosen<0;h++)if(!memcmp(table[i].raw,local[h].s6_addr,16)){chosen=i;matched=1;}
  }
  if(chosen<0)chosen=linklocal>=0?linklocal:first;
  if(chosen<0)return ENXIO;
  device->gid=table[chosen];device->gid_index=(uint8_t)chosen;device->gid_matched=(uint8_t)matched;
  return 0;
}
/* design/algorithm-sources.md#programcopy */
/* A queue pair: its receives complete on `completion`, its SENDs on `sent`.  The device completes
   every SEND, IBV_SEND_SIGNALED or not (the bridge's census: send completions equal requests), so a
   SEND's completion is the one its queue makes and lands where the send thread polls it. */
struct mesh_queue {
  _Alignas(64) struct ibv_qp *pair;
  struct ibv_cq *completion,*sent;
  int (*poll)(struct ibv_cq *,int,struct ibv_wc *);
  int (*send)(struct ibv_qp *,struct ibv_send_wr *,struct ibv_send_wr **);
  int (*receive)(struct ibv_qp *,struct ibv_recv_wr *,struct ibv_recv_wr **);
  uint32_t receive_capacity,send_capacity;
};
_Static_assert(sizeof(struct mesh_queue)==64 && _Alignof(struct mesh_queue)==64,"mesh_queue native dispatch");
/* a link's queue pairs on one port (`count` entries of `queues`, queue q lane q) and their two completion queues,
   polled through `poll` */
struct mesh_verbs { struct mesh_device *device; struct mesh_queue *queues; int qp_count,count; struct ibv_cq *completion,*sent; uint32_t psn;
  int (*poll)(struct ibv_cq *,int,struct ibv_wc *); };
/* design/transport.md */
/* design/algorithm-sources.md#programtensor */
/* design/transport.md */
/* design/RDMA-KERNEL-RECOVERY.md#tbt_post_recv */
static __attribute__((unused)) int wire_map(struct wire_mapping *wire,struct hdr *m,int file){
  wire->length=(size_t)mesh_arena_pages(m)*m->pgsz;
  wire->data=NULL;
  char *reserved=mmap(NULL,wire->length+MESH_BANK,PROT_NONE,MAP_PRIVATE|MAP_ANON|MAP_NORESERVE,-1,0);
  if(reserved==MAP_FAILED)return -1;
  char *base=(char *)(((uintptr_t)reserved+MESH_BANK-1)&~(uintptr_t)(MESH_BANK-1));
  if(base>reserved)munmap(reserved,(size_t)(base-reserved));
  size_t tail=(size_t)((reserved+wire->length+MESH_BANK)-(base+wire->length));
  if(tail)munmap(base+wire->length,tail);
  wire->data=mmap(base,wire->length,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_FIXED,file,(off_t)m->data_off);
  if(wire->data==MAP_FAILED){wire->data=NULL;return -1;}
  return 0;
}
/* design/transport.md: every line the bridge writes, stamped with the wall clock (UTC, to the millisecond) and
   the node's uptime in seconds, in one write so that no thread splits another's line */
static __attribute__((unused)) void say(const char *format,...){
  struct timespec t;clock_gettime(CLOCK_REALTIME,&t);
  struct tm utc;gmtime_r(&t.tv_sec,&utc);
  char line[2048];
  size_t n=strftime(line,sizeof line,"%Y-%m-%dT%H:%M:%S",&utc);
  n+=(size_t)snprintf(line+n,sizeof line-n,".%03ldZ %.3f ",t.tv_nsec/1000000,(double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW)/1e9);
  va_list arguments;va_start(arguments,format);vsnprintf(line+n,sizeof line-n,format,arguments);va_end(arguments);
  fputs(line,stderr);
}
static __attribute__((unused)) void die(const char*m){ say("%s\n",m); exit(1); }

/* design/algorithm-sources.md#programcopy */
/* design/transport.md */
/* design/transport.md: the port's device opened (by its name, the device list read again) and its port
   active, its protection domain, the whole region registered on it and its capacities read once a context, before any
   queue pair exists (design/transport.md), on the port's own queue (design/transport.md).  0, or the
   errno (ENETDOWN: the port is not active; ENODEV: no such device now).  A registration the device refuses sets
   *refused to its code (EFBIG: the region's extents past the device's max_mr; else ibv_reg_mr's errno), logged with
   the extent, and keeps the device and the extents it registered, so its next turn registers the rest
   (design/transport.md). */
static __attribute__((unused)) int device_probe(struct mesh_device *device){
  if(!device->context){
    struct ibv_device **list=ibv_get_device_list(NULL);
    for(int i=0;list && list[i];i++)if(!strcmp(device->name,ibv_get_device_name(list[i]))){device->context=ibv_open_device(list[i]);break;}
    if(list)ibv_free_device_list(list);
    if(!device->context)return ENODEV;
  }
  if(ibv_query_port(device->context,1,&device->port))return errno?errno:EIO;
  if(device->port.state!=IBV_PORT_ACTIVE)return ENETDOWN;
  if(device->frame_capacity)return 0;
  struct ibv_device_attr capabilities;
  if(ibv_query_device(device->context,&capabilities))return errno?errno:EIO;
  device->max_pairs=capabilities.max_qp>1?(uint32_t)capabilities.max_qp-1:0;
  uint32_t capacity=capabilities.max_qp_wr<QD?capabilities.max_qp_wr:QD;
  if(capabilities.max_cqe<=1 || !capacity)return EOPNOTSUPP;
  device->frame_capacity=capacity>=(uint32_t)capabilities.max_cqe?(uint32_t)capabilities.max_cqe-1:capacity;
  return 0;
}
static __attribute__((unused)) int device_register(struct mesh_device *device,struct wire_mapping *wire,int *refused){
  *refused=0;
  if(!device->context)return ENODEV;
  if(device->wire && device->extent_mrs)return 0;
  struct ibv_device_attr capabilities;
  if(ibv_query_device(device->context,&capabilities))return errno?errno:EIO;
  if(!device->domain && !(device->domain=ibv_alloc_pd(device->context)))return errno?errno:EIO;
  const uint32_t extents=(uint32_t)((wire->length+MESH_EXTENT-1)/MESH_EXTENT);
  if((uint64_t)extents>(uint64_t)(capabilities.max_mr>0?capabilities.max_mr:0)){
    say("%s: the region of %zu bytes is %u extents of %zu bytes, past the device's max_mr %d: refused\n",device->name,
      wire->length,extents,MESH_EXTENT,capabilities.max_mr);
    *refused=EFBIG;return EFBIG;
  }
  if(!device->extent_mrs && !(device->extent_mrs=calloc(extents,sizeof *device->extent_mrs)))return ENOMEM;
  device->extents=extents;
  const uint64_t began=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  for(size_t e=0,first=0;e<extents;e++,first+=MESH_EXTENT){
    const size_t bytes=wire->length-first<MESH_EXTENT?wire->length-first:MESH_EXTENT;
    if(!device->extent_mrs[e] && !(device->extent_mrs[e]=ibv_reg_mr(device->domain,wire->data+first,bytes,IBV_ACCESS_LOCAL_WRITE))){
      const int error=errno?errno:EIO;
      uint32_t registered=0;
      for(uint32_t k=0;k<extents;k++)registered+=device->extent_mrs[k]!=NULL;
      say("%s: extent %zu of %u (%zu bytes at %zu) refused: %s; %u of the region's extents registered, max_mr %d\n",
        device->name,e,extents,bytes,first,strerror(error),registered,capabilities.max_mr);
      *refused=error;return error;
    }
  }
  say("%s: region of %zu bytes (%u extents) registered in %.3f s\n",device->name,wire->length,device->extents,
    (double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-began)/1e9);
  device->wire=wire->data;
  return 0;
}
static __attribute__((unused)) int device_up(struct mesh_device *device,struct wire_mapping *wire,int *refused){
  *refused=0;
  const int error=device_probe(device);
  if(error)return error;
  return device_register(device,wire,refused);
}
/* design/transport.md */
/* queue pair q made on the provider's completion queues, UC, its capacities read, and moved to INIT (d6dceac verbs_up's
   attributes and mask, as every pairing since); the device's count of its queue pairs one more.  0, or the error */
static __attribute__((unused)) int pair_make(struct mesh_verbs *provider,int q){
  struct mesh_device *device=provider->device;
  const uint32_t frames=device->frame_capacity;
  struct mesh_queue *queue=&provider->queues[q];
  queue->completion=provider->completion;queue->sent=provider->sent;
  queue->poll=provider->completion->context->ops.poll_cq;
  struct ibv_qp_init_attr qi={.send_cq=queue->sent,.recv_cq=queue->completion,.qp_type=IBV_QPT_UC,
    .cap={.max_send_wr=frames,.max_recv_wr=frames,.max_send_sge=1,.max_recv_sge=1}};
  if(!(queue->pair=ibv_create_qp(device->domain,&qi)))return errno?errno:EIO;
  device->pairs++;
  queue->send=queue->pair->context->ops.post_send;queue->receive=queue->pair->context->ops.post_recv;
  struct ibv_qp_attr queried;struct ibv_qp_init_attr actual;
  if(ibv_query_qp(queue->pair,&queried,IBV_QP_CAP,&actual))return errno?errno:EIO;
  queue->receive_capacity=actual.cap.max_recv_wr;queue->send_capacity=actual.cap.max_send_wr;
  struct ibv_qp_attr a={.qp_state=IBV_QPS_INIT,.port_num=1};
  if(ibv_modify_qp(queue->pair,&a,IBV_QP_STATE|IBV_QP_PKEY_INDEX|IBV_QP_PORT|IBV_QP_ACCESS_FLAGS))return errno?errno:EIO;
  return 0;
}
/* a UC queue pair in INIT for each of a link's `lanes` lanes (its plan's lanes 0 to lanes - 1,
   design/HETEROGENEOUS-LINKS.md), queue q lane q, against the device's usable queue pairs, on the provider's two
   completion queues: a link's, made once in its port child's life (design/transport.md section 14: no queue pair is
   moved to another state, destroyed or forgotten; the kernel releases them at the child's exit).  0, or the error
   (ENOSPC: the device has no more queue pairs). */
static __attribute__((unused)) int pair_up(struct mesh_verbs *provider,uint32_t lanes){
  struct mesh_device *device=provider->device;
  if(device->pairs+lanes>device->max_pairs)return ENOSPC;
  uint32_t frames=device->frame_capacity;
  provider->queues=calloc(lanes?lanes:1,sizeof *provider->queues);
  if(!provider->queues)return ENOMEM;
  provider->count=(int)lanes;provider->psn=arc4random()&0xffffff;
  if(!provider->completion && !(provider->completion=ibv_create_cq(device->context,(int)(frames+1),NULL,NULL,0)))return errno?errno:EIO;
  if(!provider->sent && !(provider->sent=ibv_create_cq(device->context,(int)(frames+1),NULL,NULL,0)))return errno?errno:EIO;
  provider->poll=provider->completion->context->ops.poll_cq;
  for(uint32_t q=0;q<lanes;q++){
    const int error=pair_make(provider,(int)q);
    if(provider->queues[q].pair)provider->qp_count++;
    if(error)return error;
  }
  return 0;
}
/* design/algorithm-sources.md#programcopy */
/* queue pair q ready to receive from the peer's (`remote`: its queue pair number and first sequence number), the peer's
   port at `lid` and `gid`; ready to send */
static __attribute__((unused)) int queue_receive(struct mesh_verbs *provider,int q,const uint32_t *remote,uint16_t lid,const uint8_t *gid){
  struct ibv_qp_attr r={.qp_state=IBV_QPS_RTR,.path_mtu=IBV_MTU_4096,.rq_psn=remote[1],.dest_qp_num=remote[0],
    .ah_attr={.dlid=lid,.port_num=1,.is_global=1,.grh={.hop_limit=1,.sgid_index=provider->device->gid_index}}};
  memcpy(&r.ah_attr.grh.dgid,gid,16);
  if(ibv_modify_qp(provider->queues[q].pair,&r,IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|IBV_QP_RQ_PSN))return errno?errno:EIO;
  return 0;
}
static __attribute__((unused)) int queue_send(struct mesh_verbs *provider,int q){
  struct ibv_qp_attr t={.qp_state=IBV_QPS_RTS,.sq_psn=(provider->psn+(uint32_t)q)&0xffffff};
  if(ibv_modify_qp(provider->queues[q].pair,&t,IBV_QP_STATE|IBV_QP_SQ_PSN))return errno?errno:EIO;
  return 0;
}
/* design/algorithm-sources.md#link */
static __attribute__((unused)) uint64_t port_bandwidth(const struct ibv_port_attr *port){
  static const uint64_t speeds[256]={[1]=2500000000,[2]=5000000000,[4]=10000000000,[8]=10000000000,[16]=14000000000,[32]=25000000000,[64]=50000000000,[128]=100000000000};
  static const uint8_t widths[256]={[1]=1,[2]=4,[4]=8,[8]=12};
  return speeds[port->active_speed]*widths[port->active_width];
}
