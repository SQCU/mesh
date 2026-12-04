#include "mesh-switched.h"
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static inline uint32_t gpu_ring_seed(void){
  static _Thread_local uint32_t base,cursor;
  if(!base){
    uint64_t tid=0;
    pthread_threadid_np(NULL,&tid);
    const uint32_t h=(uint32_t)((tid^(tid>>32)^(uint64_t)getpid())*2654435761u);
    base=1u+((h>>16)&1023u)*32u;
    cursor=base;
  }
  const uint32_t w=cursor;
  cursor=base+((cursor-base+1u)&31u);
  return w;
}

int mesh_gpu_ring_acquire(struct mesh_ctx *ctx,int *out_ring_id,void **out_slots,uint32_t *out_num_slots){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !out_ring_id || !out_slots || !out_num_slots)return EINVAL;
  struct mesh_switch *sw=mesh_switch_of(m);
  const uint64_t self=(uint64_t)getpid();
  for(int pass=0;pass<2;pass++){
    for(uint32_t r=0;r<MESH_GPU_RINGS;r++){
      struct mesh_gpu_ring *gr=sw->gpu_rings+r;
      uint64_t cur=atomic_load_explicit(&gr->owner,memory_order_acquire);
      if(pass==0){
        if(cur!=0)continue;
      }else{
        if(cur==0 || cur==UINT64_MAX || cur==self)continue;
        if(kill((pid_t)cur,0)==0 || errno!=ESRCH)continue;
      }
      if(atomic_compare_exchange_strong_explicit(&gr->owner,&cur,UINT64_MAX,memory_order_acq_rel,memory_order_relaxed)){
        for(uint32_t s=0;s<MESH_GPU_RING_SLOTS;s++)
          atomic_store_explicit(&gr->slots[s],0u,memory_order_relaxed);
        atomic_store_explicit(&gr->cons,0u,memory_order_relaxed);
        atomic_store_explicit(&gr->owner,self,memory_order_release);
        *out_ring_id=(int)r;
        *out_slots=(void *)gr->slots;
        *out_num_slots=MESH_GPU_RING_SLOTS;
        return 0;
      }
    }
  }
  return EBUSY;
}

void mesh_gpu_ring_release(struct mesh_ctx *ctx,int ring_id,uint64_t prod){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || ring_id<0 || (uint32_t)ring_id>=MESH_GPU_RINGS)return;
  struct mesh_switch *sw=mesh_switch_of(m);
  struct mesh_gpu_ring *gr=sw->gpu_rings+ring_id;
  for(uint32_t tries=0;tries<400 && atomic_load_explicit(&gr->cons,memory_order_acquire)<prod;tries++)usleep(50);
  atomic_store_explicit(&gr->owner,0u,memory_order_release);
  if(prod>0)usleep(500);
}

int mesh_direct_ring_acquire(struct mesh_ctx *ctx,struct mesh_direct_ring_info *out){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !out)return EINVAL;
  int r_id=-1;
  void *gr_slots=NULL;
  uint32_t gr_num=0;
  const int rc=mesh_gpu_ring_acquire(ctx,&r_id,&gr_slots,&gr_num);
  if(rc!=0)return rc;
  struct mesh_switch *sw=mesh_switch_of(m);
  const uint64_t self=(uint64_t)getpid();
  for(uint32_t p=0;p<MESH_PORTS;p++){
    struct mesh_direct_ring *dr=&sw->direct_rings[p][r_id];
    atomic_store_explicit(&dr->owner,UINT64_MAX,memory_order_release);
    for(uint32_t s=0;s<MESH_DIRECT_SLOTS;s++)
      atomic_store_explicit(&dr->slots[s],0u,memory_order_relaxed);
    atomic_store_explicit(&dr->cons,0u,memory_order_relaxed);
    atomic_store_explicit(&dr->owner,self,memory_order_release);
  }
  const uintptr_t base=(uintptr_t)&sw->gpu_rings[0];
  const uintptr_t end=(uintptr_t)(&sw->direct_rings[MESH_PORTS-1][MESH_GPU_RINGS-1]+1);
  out->ring_id=r_id;
  out->num_slots=MESH_DIRECT_SLOTS;
  out->num_ports=MESH_PORTS;
  out->base_ptr=(void *)base;
  out->map_bytes=(size_t)(end-base);
  out->gpu_ring_u64_off=(uint32_t)(((uintptr_t)sw->gpu_rings[r_id].slots-base)/sizeof(uint64_t));
  for(uint32_t p=0;p<8u;p++){
    out->port_u64_off[p]=(p<MESH_PORTS)
      ?(uint32_t)(((uintptr_t)sw->direct_rings[p][r_id].slots-base)/sizeof(uint64_t)):0u;
  }
  return 0;
}

void mesh_direct_ring_release(struct mesh_ctx *ctx,int ring_id,uint64_t gpu_prod,
                              const uint64_t *port_prod,uint32_t num_ports){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || ring_id<0 || (uint32_t)ring_id>=MESH_GPU_RINGS)return;
  struct mesh_switch *sw=mesh_switch_of(m);
  uint64_t any_prod=gpu_prod;
  const uint32_t np=num_ports<MESH_PORTS?num_ports:MESH_PORTS;
  for(uint32_t p=0;p<np;p++){
    const uint64_t pr=port_prod?port_prod[p]:0u;
    any_prod+=pr;
    struct mesh_direct_ring *dr=&sw->direct_rings[p][ring_id];
    for(uint32_t tries=0;tries<400 && atomic_load_explicit(&dr->cons,memory_order_acquire)<pr;tries++)usleep(50);
    atomic_store_explicit(&dr->owner,0u,memory_order_release);
  }
  mesh_gpu_ring_release(ctx,ring_id,gpu_prod);
  if(any_prod>0 && gpu_prod==0)usleep(500);
}

uint32_t mesh_static_desc_build(struct mesh_ctx *ctx,const struct mesh_xfer *xfers,uint32_t count,
                                uint32_t *out_desc_pages,uint32_t max_desc_pages,uint32_t *out_desc_count){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !xfers || !count || !out_desc_pages || !out_desc_count)return MESH_PAGE_NONE;
  const uint32_t pages=mesh_flat_pages(m),self=m->node;
  uint32_t n_desc=0,first_q=MESH_PAGE_NONE,prev_q=MESH_PAGE_NONE;
  uint32_t i=0;
  while(i<count){
    if(n_desc>=max_desc_pages)goto fail;
    const uint32_t q=mesh_page_alloc(m,gpu_ring_seed());
    if(q==MESH_PAGE_NONE)goto fail;
    struct mesh_wire_desc *d=mesh_desc_at(m,q);
    d->origin_node=self;d->from_node=self;
    atomic_store_explicit(&d->next,0u,memory_order_relaxed);
    uint32_t n=0;
    while(i<count && n<MESH_DESC_FLUSH){
      const struct mesh_xfer *x=xfers+i++;
      if(x->src_page>=pages || x->bytes>MESH_PAGE_BYTES)continue;
      mesh_page_pin_static(m,x->src_page);
      d->e[n++]=(struct mesh_wire_entry){
        .dst_node=x->dst_node,.dst_index=x->dst_index,
        .bytes=(uint16_t)x->bytes,.flags=0,.hops=0,.src_page=x->src_page
      };
    }
    if(!n){mesh_page_release(m,q);continue;}
    d->count=n;
    mesh_page_pin_static(m,q);
    out_desc_pages[n_desc++]=q;
    if(first_q==MESH_PAGE_NONE)first_q=q;
    if(prev_q!=MESH_PAGE_NONE)
      atomic_store_explicit(&mesh_desc_at(m,prev_q)->next,q+1u,memory_order_release);
    prev_q=q;
  }
  *out_desc_count=n_desc;
  return first_q;
fail:
  for(uint32_t k=0;k<n_desc;k++){
    mesh_page_unpin_static(m,out_desc_pages[k]);
    mesh_page_release(m,out_desc_pages[k]);
  }
  *out_desc_count=0;
  return MESH_PAGE_NONE;
}

static inline int xfer_is_bulk8(const struct mesh_xfer *x,uint32_t pages){
  const uint32_t s=x[0].src_page,dn=x[0].dst_node;
  if(s+8u>pages)return 0;
  if((s/(MESH_DMA_EXTENT/MESH_PAGE_BYTES))!=((s+7u)/(MESH_DMA_EXTENT/MESH_PAGE_BYTES)))return 0;
  for(uint32_t k=1u;k<8u;k++)if(x[k].dst_node!=dn || x[k].src_page!=s+k)return 0;
  return 1;
}

static uint32_t resolve_multipath_ports(const struct mesh_switch_view *v,const uint64_t *line,uint32_t dst_node,
                                        int allow_multipath,uint32_t *out_ports,uint32_t *out_nbs,uint32_t max_out){
  uint32_t n=0,n_dir=0;
  for(uint32_t p=0;p<MESH_PORTS && n<max_out;p++){
    if(mesh_port_state(line[p])==CHILD_SERVING && mesh_port_peer(line[p])==dst_node){
      out_ports[n]=p;out_nbs[n]=dst_node;n++;n_dir++;
    }
  }
  if(n_dir>0u && (!allow_multipath || n_dir>=2u))return n;
  /* Collect 1-hop relay neighbors with direct links to dst_node, weighted by min(c_us, c_them). */
  uint32_t seen_nb[MESH_PORTS]={0},n_seen=0;
  uint32_t best_nb=0,best_score=0;
  for(uint32_t p=0;p<MESH_PORTS;p++){
    if(mesh_port_state(line[p])!=CHILD_SERVING)continue;
    const uint32_t nb=mesh_port_peer(line[p]);
    if(!nb || nb==v->self || nb==dst_node)continue;
    int dup=0;
    for(uint32_t u=0;u<n_seen;u++)if(seen_nb[u]==nb){dup=1;break;}
    if(dup)continue;
    seen_nb[n_seen++]=nb;
    uint32_t plist[MESH_PORTS],c_us=0,c_them=0;
    for(uint32_t q=0;q<MESH_PORTS;q++)
      if(mesh_port_state(line[q])==CHILD_SERVING && mesh_port_peer(line[q])==nb)plist[c_us++]=q;
    for(uint32_t l=0;l<v->links;l++){
      const struct mesh_switch_link *lk=v->link+l;
      if((lk->from==nb && lk->to==dst_node) || (lk->to==nb && lk->from==dst_node))c_them+=lk->cables;
    }
    if(!c_them)continue;
    const uint32_t bn=c_us<c_them?c_us:c_them;
    if(allow_multipath){
      for(uint32_t k=0;k<bn && n<max_out;k++){
        out_ports[n]=plist[k%c_us];
        out_nbs[n]=nb;
        n++;
      }
    }else{
      const uint32_t score=(bn<<8)+(c_us+c_them);
      if(score>best_score){best_score=score;best_nb=nb;}
    }
  }
  if(!allow_multipath && n_dir==0u && best_nb){
    for(uint32_t p=0;p<MESH_PORTS && n<max_out;p++){
      if(mesh_port_state(line[p])==CHILD_SERVING && mesh_port_peer(line[p])==best_nb){
        out_ports[n]=p;out_nbs[n]=best_nb;n++;
      }
    }
  }
  return n;
}

int mesh_static_direct_build(struct mesh_ctx *ctx,const struct mesh_xfer *xfers,uint32_t count,
                             uint32_t *out_port_heads,uint32_t num_ports,uint32_t *out_tail_head,
                             uint32_t *out_desc_pages,uint32_t max_desc_pages,uint32_t *out_desc_count){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !xfers || !count || !out_port_heads || !out_tail_head || !out_desc_pages || !out_desc_count)return EINVAL;
  const uint32_t np_out=num_ports<MESH_PORTS?num_ports:MESH_PORTS;
  for(uint32_t p=0;p<np_out;p++)out_port_heads[p]=MESH_PAGE_NONE;
  *out_tail_head=MESH_PAGE_NONE;
  *out_desc_count=0;

  struct mesh_switch *sw=mesh_switch_of(m);
  uint64_t line[MESH_PORTS];
  mesh_switch_ports_read(sw,line);
  const struct mesh_switch_view *v=sw->view+mesh_switch_published(&sw->view_version);
  const uint32_t pages=mesh_flat_pages(m),self=m->node;

  uint32_t head_dp[MESH_PORTS],cur_dp[MESH_PORTS],cur_n[MESH_PORTS],cur_wrs[MESH_PORTS];
  for(uint32_t p=0;p<MESH_PORTS;p++){head_dp[p]=cur_dp[p]=MESH_PAGE_NONE;cur_n[p]=cur_wrs[p]=0;}
  /* Count unique bulk8 chunks to decide latency-mode (<8 chunks = min-hop) vs bandwidth-mode (>=8 chunks = max-flow multipath). */
  uint32_t unique_bulk8=0;
  for(uint32_t i=0;i<count;){
    if(i+8u<=count && xfer_is_bulk8(xfers+i,pages)){
      const uint32_t s=xfers[i].src_page;
      uint32_t g=1u;
      while(i+(g+1u)*8u<=count && g<MESH_DESTS && xfers[i+g*8u].src_page==s && xfer_is_bulk8(xfers+i+g*8u,pages))g++;
      unique_bulk8++;
      i+=g*8u;
    }else i++;
  }
  const int allow_mp=(unique_bulk8>=8u);

  /* Per-destination round-robin cursor so parallel cables & disjoint relays stripe evenly! */
  uint32_t dst_ids[MESH_DESTS]={0},dst_rr[MESH_DESTS]={0},n_dsts=0;
  uint32_t n_desc=0;

  struct mesh_xfer *tail_x=(struct mesh_xfer *)malloc((size_t)count*sizeof *tail_x);
  if(!tail_x)return ENOMEM;
  uint32_t n_tail=0;

  for(uint32_t i=0;i<count;){
    if(i+8u<=count && xfer_is_bulk8(xfers+i,pages)){
      const uint32_t s=xfers[i].src_page;
      uint32_t g=1u;
      while(i+(g+1u)*8u<=count && g<MESH_DESTS && xfers[i+g*8u].src_page==s && xfer_is_bulk8(xfers+i+g*8u,pages))g++;
      /* Two-pass per chunk: first place direct peers so 2-hop relay peers can piggyback SAME_DATA on their chosen port! */
      uint32_t grp_port[MESH_DESTS];
      uint32_t chosen_nb[MESH_DESTS],chosen_port[MESH_DESTS],n_chosen=0;
      for(uint32_t b=0;b<g;b++)grp_port[b]=UINT32_MAX;
      for(int pass=0;pass<2;pass++){
        for(uint32_t b=0;b<g;b++){
          if(grp_port[b]!=UINT32_MAX)continue;
          const uint32_t dn=xfers[i+b*8u].dst_node;
          uint32_t plist[16],nblist[16];
          const uint32_t pc=resolve_multipath_ports(v,line,dn,allow_mp,plist,nblist,16u);
          if(!pc)continue;
          const int has_direct=(nblist[0]==dn);
          if(pass==0 && !has_direct)continue;
          uint32_t di=n_dsts;
          for(uint32_t u=0;u<n_dsts;u++)if(dst_ids[u]==dn){di=u;break;}
          if(di==n_dsts && n_dsts<MESH_DESTS){dst_ids[n_dsts]=dn;dst_rr[n_dsts]=0;n_dsts++;}
          const uint32_t rr=(di<MESH_DESTS)?(dst_rr[di]++):0u;
          const uint32_t sel=rr%pc;
          const uint32_t nb=nblist[sel];
          uint32_t tp=plist[sel];
          /* If another peer in this chunk already chose a port to next-hop nb, share that exact port for SAME_DATA! */
          for(uint32_t c=0;c<n_chosen;c++)if(chosen_nb[c]==nb){tp=chosen_port[c];break;}
          int seen_c=0;
          for(uint32_t c=0;c<n_chosen;c++)if(chosen_nb[c]==nb){seen_c=1;break;}
          if(!seen_c && n_chosen<MESH_DESTS){chosen_nb[n_chosen]=nb;chosen_port[n_chosen]=tp;n_chosen++;}
          grp_port[b]=tp;
        }
      }
      for(uint32_t b=0;b<g;b++){
        const struct mesh_xfer *ge=xfers+i+b*8u;
        const uint32_t tp=grp_port[b];
        if(tp>=np_out){
          for(uint32_t k=0;k<8u;k++)tail_x[n_tail++]=ge[k];
          continue;
        }
        /* Flush dp if full (keep SAME_DATA groups in the same dp; never exceed 240 entries or 24 WRs!) */
        int will_same=0;
        if(cur_dp[tp]!=MESH_PAGE_NONE && cur_n[tp]>=8u && mesh_desc_at(m,cur_dp[tp])->e[cur_n[tp]-8u].src_page==s)
          will_same=1;
        if(cur_dp[tp]!=MESH_PAGE_NONE && (cur_n[tp]+8u>MESH_DESC_FLUSH || (!will_same && cur_wrs[tp]>=24u))){
          mesh_desc_at(m,cur_dp[tp])->count=cur_n[tp];
          cur_dp[tp]=MESH_PAGE_NONE;cur_n[tp]=0;cur_wrs[tp]=0;
          will_same=0;
        }
        if(cur_dp[tp]==MESH_PAGE_NONE){
          if(n_desc+2u>max_desc_pages)goto fail;
          const uint32_t dp=mesh_page_alloc_run(m,2u,gpu_ring_seed());
          if(dp==MESH_PAGE_NONE)goto fail;
          struct mesh_wire_desc *bd=mesh_desc_at(m,dp);
          bd->origin_node=self;bd->from_node=self;
          bd->count=0;
          bd->e[254].bytes=0;
          atomic_store_explicit(&bd->next,0u,memory_order_relaxed);
          mesh_tail_at(m,dp)->count=MESH_TAIL_BULK_DESC;
          mesh_bp_at(m,dp)->magic=0u;
          mesh_page_pin_static(m,dp);
          mesh_page_pin_static(m,dp+1u);
          out_desc_pages[n_desc++]=dp;
          out_desc_pages[n_desc++]=dp+1u;
          if(head_dp[tp]==MESH_PAGE_NONE){
            head_dp[tp]=dp;
          }else{
            /* Link tail of existing chain to new dp */
            uint32_t walk=head_dp[tp];
            for(;;){
              const uint32_t nx=atomic_load_explicit(&mesh_desc_at(m,walk)->next,memory_order_relaxed);
              if(!nx){atomic_store_explicit(&mesh_desc_at(m,walk)->next,dp+1u,memory_order_release);break;}
              walk=nx-1u;
            }
          }
          cur_dp[tp]=dp;cur_n[tp]=0;cur_wrs[tp]=0;
        }
        struct mesh_wire_desc *bd=mesh_desc_at(m,cur_dp[tp]);
        uint8_t fl=(uint8_t)(MESH_WIRE_BULK8|MESH_WIRE_EPOCH|(will_same?MESH_WIRE_SAME_DATA:0u));
        if(!will_same)cur_wrs[tp]++;
        for(uint32_t k=0;k<8u;k++){
          mesh_page_pin_static(m,s+k);
          bd->e[cur_n[tp]+k]=(struct mesh_wire_entry){
            .dst_node=ge[k].dst_node,.dst_index=ge[k].dst_index,
            .bytes=(uint16_t)(ge[k].bytes<=MESH_PAGE_BYTES?ge[k].bytes:MESH_PAGE_BYTES),
            .flags=(k==0u)?fl:0u,.hops=0,.src_page=s+k
          };
        }
        cur_n[tp]+=8u;
      }
      i+=g*8u;
      continue;
    }
    tail_x[n_tail++]=xfers[i++];
  }

  for(uint32_t p=0;p<np_out;p++){
    if(cur_dp[p]!=MESH_PAGE_NONE)mesh_desc_at(m,cur_dp[p])->count=cur_n[p];
    out_port_heads[p]=head_dp[p];
  }

  if(n_tail>0u){
    uint32_t tail_nd=0;
    const uint32_t tq=mesh_static_desc_build(ctx,tail_x,n_tail,out_desc_pages+n_desc,max_desc_pages-n_desc,&tail_nd);
    if(tq==MESH_PAGE_NONE)goto fail;
    n_desc+=tail_nd;
    *out_tail_head=tq;
  }
  free(tail_x);
  *out_desc_count=n_desc;
  return 0;

fail:
  free(tail_x);
  for(uint32_t k=0;k<n_desc;k++){
    mesh_page_unpin_static(m,out_desc_pages[k]);
    mesh_page_release(m,out_desc_pages[k]);
  }
  for(uint32_t p=0;p<np_out;p++)out_port_heads[p]=MESH_PAGE_NONE;
  *out_tail_head=MESH_PAGE_NONE;
  *out_desc_count=0;
  return ENOMEM;
}

void mesh_static_desc_free(struct mesh_ctx *ctx,const uint32_t *desc_pages,uint32_t desc_count,
                           const uint32_t *pinned_src_pages,uint32_t pinned_count){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m)return;
  for(uint32_t k=0;k<pinned_count;k++)mesh_page_unpin_static(m,pinned_src_pages[k]);
  for(uint32_t k=0;k<desc_count;k++){
    mesh_page_unpin_static(m,desc_pages[k]);
    mesh_page_release(m,desc_pages[k]);
  }
}
