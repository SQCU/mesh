#include "mesh-observe.h"
#include "mesh-switched.h"
#include "mesh-caps.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
/* the bridge's ports as it publishes them for its observation tools (mesh-observe.h), mesh-stat being one: each port's
   peer node, phase and bandwidth, a port one the bridge found (its phase not MESH_UNKNOWN), the bridge finding them in
   index order; the port count (at most `capacity` written), or -errno (ESRCH: no bridge runs) */
struct port_view {
  uint32_t peer,phase,transport_flags,lane_wr_depth;
  uint64_t bandwidth;
  float rate_gbs,hop_alpha_us,post_alpha_us;
};
static int ports_read(struct port_view *out,uint32_t capacity,uint32_t *node,struct mesh_dma_caps *caps_out){
  const int file=shm_open(MESH_NAME,O_RDONLY,0);
  if(file<0)return -errno;
  struct stat info;
  if(fstat(file,&info) || info.st_size<(off_t)sizeof(struct hdr)){const int error=errno?errno:EINVAL;close(file);return -error;}
  struct hdr *m=mmap(NULL,(size_t)info.st_size,PROT_READ,MAP_SHARED,file,0);
  close(file);
  if(m==MAP_FAILED)return -errno;
  int count=m->magic!=MESH_MAGIC || m->version!=MESH_LAYOUT?-EINVAL:mesh_exited((pid_t)atomic_load(&m->bridge_pid))?-ESRCH:0;
  if(!count)*node=m->node;
  const struct mesh_switch *sw=(count>=0)?mesh_switch_of(m):NULL;
  for(uint32_t i=0;count>=0 && i<MESH_PORTS;i++){
    const struct mesh_link_info *link=mesh_links(m)+i;
    const uint32_t phase=atomic_load_explicit(&link->phase,memory_order_acquire);
    if(phase==MESH_UNKNOWN)break;
    const struct mesh_switch_cable *cb=sw?(sw->cable+i):NULL;
    if((uint32_t)count<capacity)out[count]=(struct port_view){
      .peer=atomic_load_explicit(&link->peer,memory_order_relaxed),
      .phase=phase,
      .transport_flags=cb?atomic_load_explicit(&cb->transport_flags,memory_order_acquire):0u,
      .lane_wr_depth=cb?atomic_load_explicit(&cb->lane_wr_depth,memory_order_acquire):0u,
      .bandwidth=atomic_load_explicit(&link->bandwidth,memory_order_relaxed),
      .rate_gbs=cb?atomic_load_explicit(&cb->rate,memory_order_relaxed):0.0f,
      .hop_alpha_us=cb?atomic_load_explicit(&cb->hop_alpha_us,memory_order_relaxed):0.0f,
      .post_alpha_us=cb?atomic_load_explicit(&cb->post_alpha_us,memory_order_relaxed):0.0f,
    };
    count++;
  }
  if(count>=0 && caps_out){
    struct mesh_ctx tmp={.M=m,.len=(size_t)info.st_size,.fd=-1};
    mesh_switch_query_dma_caps(&tmp,0u,0u,0u,0u,caps_out);
  }
  munmap(m,(size_t)info.st_size);
  return count;
}
/* design/transport.md: the node's bridge as it publishes itself, one JSON line: whether it answers
   (`up`, else the errno), its node, its ports by index (ports_read: each port's peer node, phase and bandwidth) and the
   mesh's map (mesh_map: each node's bridge number, and each link by the two nodes'
   numbers with its bandwidth in bits a second, null where none is reported), its region in bytes with the bytes no lease has (mesh_region), and every node's
   record as the bridge has it: its node, its bridge's region, its memory and hardware model, its boot and its
   available memory (mesh_nodes_health, design/transport.md) */
int main(void){
  struct port_view port[MESH_PORTS];
  struct mesh_dma_caps caps={0};
  uint32_t node=0,*nodes=NULL,(*link)[2]=NULL,*transport_flags=NULL,room=64,links=64;
  uint64_t *bandwidth=NULL;
  const int ports=ports_read(port,MESH_PORTS,&node,&caps);
  if(ports<0){printf("{\"up\":false,\"errno\":%d}\n",-ports);return 0;}
  struct mesh_link_map map={0};
  int count=-ENOSPC;
  while(count==-ENOSPC){
    nodes=realloc(nodes,(room+1)*sizeof *nodes);
    link=realloc(link,(links+1)*sizeof *link);
    bandwidth=realloc(bandwidth,(links+1)*sizeof *bandwidth);
    transport_flags=realloc(transport_flags,(links+1)*sizeof *transport_flags);
    if(!nodes || !link || !bandwidth || !transport_flags)return 1;
    map=(struct mesh_link_map){.kind=MESH_LINKS_MESH,.nodes=room,.links=links,.link=link,.bandwidth=bandwidth,.transport_flags=transport_flags};
    count=mesh_map(nodes,&map);
    room=map.nodes;links=map.links;
  }
  uint64_t region=0,unleased=0,busy=0,idle_since=0;
  if(mesh_region(&region,&unleased))region=unleased=0;
  const int carrying=mesh_busy(&busy,&idle_since);
  printf("{\"up\":true,\"node\":%u,\"region\":%llu,\"unleased\":%llu,",node,(unsigned long long)region,(unsigned long long)unleased);
  if(!carrying)printf("\"idle\":%s,\"idle_since\":%llu,",busy?"false":"true",(unsigned long long)(idle_since/1000000000u));
  printf("\"peers\":[");
  static const char *const phase_name[]={[MESH_UNKNOWN]="UNKNOWN",[MESH_PAIRING]="PAIRING",[MESH_PAIRED]="PAIRED",[MESH_STOPPED]="STOPPED"};
  for(int i=0;i<ports && i<(int)MESH_PORTS;i++)
    printf("%s{\"port\":%d,\"node\":%u,\"phase\":\"%s\",\"bandwidth\":%llu,\"transport\":\"%s\",\"rate_gbs\":%.4f,\"hop_alpha_us\":%.4f,\"post_alpha_us\":%.4f,\"lane_wr_depth\":%u}",
      i?",":"",i,port[i].peer,
      port[i].phase<=MESH_STOPPED?phase_name[port[i].phase]:"?",(unsigned long long)port[i].bandwidth,
      (port[i].transport_flags&MESH_CABLE_DIRECT_NHI)?"direct-nhi":"ibv",
      (double)port[i].rate_gbs,(double)port[i].hop_alpha_us,(double)port[i].post_alpha_us,port[i].lane_wr_depth);
  printf("],\"dma_caps\":{\"page_bytes\":%u,\"bulk_stride_pages\":%u,\"direct_ring_slots\":%u,\"gpu_ring_slots\":%u,"
         "\"gen_slots\":%u,\"desc_flush_entries\":%u,\"max_wrs_per_desc\":%u,\"lane_wr_depth\":%u,"
         "\"max_row_strips\":%u,\"hop_alpha_us\":%.4f,\"doorbell_alpha_us\":%.4f,\"db_gather_alpha_us\":%.4f}",
         caps.page_bytes,caps.bulk_stride_pages,caps.direct_ring_slots,caps.gpu_ring_slots,
         caps.gen_slots,caps.desc_flush_entries,caps.max_wrs_per_desc,caps.lane_wr_depth,
         caps.max_row_strips,(double)caps.hop_alpha_us,(double)caps.doorbell_alpha_us,(double)caps.db_gather_alpha_us);
  if(count<0)printf(",\"map\":{\"errno\":%d}",-count);
  else{
    printf(",\"map\":{\"nodes\":[");
    for(int i=0;i<count;i++)printf("%s%u",i?",":"",nodes[i]);
    printf("],\"links\":[");
    for(uint32_t l=0;l<map.links;l++){
      const char *tr=(map.transport_flags[l]&MESH_REACH_FLAG_DIRECT_NHI)?"direct-nhi":"ibv";
      printf("%s[%u,%u",l?",":"",nodes[map.link[l][0]],nodes[map.link[l][1]]);
      if(map.bandwidth[l])printf(",%llu,\"%s\"]",(unsigned long long)map.bandwidth[l],tr);
      else printf(",null,\"%s\"]",tr);
    }
    printf("]}");
  }
  struct mesh_node_health health[64];
  const int known=mesh_nodes_health(health,64);
  printf(",\"nodes\":[");
  for(int i=0;i<known && i<64;i++){
    const struct mesh_health *h=&health[i].health;
    printf("%s{\"node\":%u,\"region\":%llu,\"memory\":%llu,\"model\":\"",i?",":"",health[i].node,(unsigned long long)health[i].region,(unsigned long long)health[i].memory);
    for(const char *c=health[i].model;*c;c++)printf(*c=='"' || *c=='\\'?"\\%c":"%c",*c);
    printf("\",\"booted\":%llu,\"available\":%llu}",(unsigned long long)h->booted,(unsigned long long)h->available);
  }
  printf("]}\n");
  free(nodes);free(link);free(bandwidth);free(transport_flags);
  return 0;
}
