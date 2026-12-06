#include "mesh-switched.h"
#include "mesh-caps.h"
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

int mesh_static_direct_build_ex(struct mesh_ctx *ctx,const struct mesh_xfer *xfers,uint32_t count,
                                int allow_multipath,uint32_t *out_port_heads,uint32_t num_ports,
                                uint32_t *out_tail_head,uint32_t *out_desc_pages,
                                uint32_t max_desc_pages,uint32_t *out_desc_count){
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

  uint32_t head_dp[MESH_PORTS],tail_dp[MESH_PORTS],cur_dp[MESH_PORTS],cur_n[MESH_PORTS],cur_wrs[MESH_PORTS];
  for(uint32_t p=0;p<MESH_PORTS;p++){head_dp[p]=tail_dp[p]=cur_dp[p]=MESH_PAGE_NONE;cur_n[p]=cur_wrs[p]=0;}
  const int allow_mp=(allow_multipath!=0);

  uint32_t n_desc=0;

  struct mesh_xfer *tail_x=(struct mesh_xfer *)malloc((size_t)count*sizeof *tail_x);
  if(!tail_x)return ENOMEM;
  uint32_t n_tail=0;

  for(uint32_t i=0;i<count;){
    if(i+8u<=count && xfer_is_bulk8(xfers+i,pages)){
      const uint32_t s=xfers[i].src_page;
      uint32_t g=1u;
      while(i+(g+1u)*8u<=count && g<MESH_SWITCH_N && xfers[i+g*8u].src_page==s && xfer_is_bulk8(xfers+i+g*8u,pages))g++;
      /* Two-pass per chunk: first place direct peers so 2-hop relay peers can piggyback SAME_DATA on their chosen port! */
      uint32_t grp_port[MESH_SWITCH_N];
      uint32_t chosen_nb[MESH_SWITCH_N],chosen_port[MESH_SWITCH_N],n_chosen=0;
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
          const uint32_t rr=(s>>3);
          const uint32_t sel=rr%pc;
          const uint32_t nb=nblist[sel];
          uint32_t tp=plist[sel];
          /* If another peer in this chunk already chose a port to next-hop nb, share that exact port for SAME_DATA! */
          for(uint32_t c=0;c<n_chosen;c++)if(chosen_nb[c]==nb){tp=chosen_port[c];break;}
          int seen_c=0;
          for(uint32_t c=0;c<n_chosen;c++)if(chosen_nb[c]==nb){seen_c=1;break;}
          if(!seen_c && n_chosen<MESH_SWITCH_N){chosen_nb[n_chosen]=nb;chosen_port[n_chosen]=tp;n_chosen++;}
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
        /* Flush dp if full (keep SAME_DATA groups in the same dp; never exceed 240 entries or 30 WRs!) */
        int will_same=0;
        if(cur_dp[tp]!=MESH_PAGE_NONE && cur_n[tp]>=8u && mesh_desc_at(m,cur_dp[tp])->e[cur_n[tp]-8u].src_page==s)
          will_same=1;
        if(cur_dp[tp]!=MESH_PAGE_NONE && (cur_n[tp]+8u>MESH_DESC_FLUSH || (!will_same && cur_wrs[tp]>=30u))){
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
            atomic_store_explicit(&mesh_desc_at(m,tail_dp[tp])->next,dp+1u,memory_order_release);
          }
          tail_dp[tp]=dp;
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
  }

  /* Zero-copy direct-to-port 1..7 page fast path on direct_rings[p][r] for 1-hop direct peers. */
  if(n_tail>0u){
    uint32_t n_fb=0;
    uint32_t inl_dp[MESH_PORTS],inl_nt[MESH_PORTS];
    for(uint32_t p=0;p<MESH_PORTS;p++){inl_dp[p]=MESH_PAGE_NONE;inl_nt[p]=0;}
    for(uint32_t i=0;i<n_tail;i++){
      const struct mesh_xfer x=tail_x[i];
      if(x.src_page>=pages || x.bytes>MESH_PAGE_BYTES)continue;
      uint32_t plist[MESH_PORTS],n_dir=0;
      for(uint32_t p=0;p<np_out;p++){
        if(mesh_port_state(line[p])==CHILD_SERVING && mesh_port_peer(line[p])==x.dst_node)
          plist[n_dir++]=p;
      }
      if(!n_dir){tail_x[n_fb++]=x;continue;}
      uint32_t tp=UINT32_MAX,reuse_k=UINT32_MAX;
      for(uint32_t u=0;u<n_dir;u++){
        const uint32_t p=plist[u];
        if(inl_dp[p]==MESH_PAGE_NONE)continue;
        struct mesh_wire_desc *bd=mesh_desc_at(m,inl_dp[p]);
        struct mesh_wire_tail *t_arr=(struct mesh_wire_tail *)mesh_page_at(m,inl_dp[p]+1u);
        for(uint32_t k=0;k<inl_nt[p];k++){
          if(bd->e[k].src_page==x.src_page && t_arr[k].count<MESH_TAIL_MAX){
            tp=p;reuse_k=k;break;
          }
        }
        if(tp!=UINT32_MAX)break;
      }
      if(tp==UINT32_MAX){
        tp=plist[x.src_page%n_dir];
      }
      if(reuse_k!=UINT32_MAX){
        struct mesh_wire_desc *bd=mesh_desc_at(m,inl_dp[tp]);
        struct mesh_wire_tail *tk=(struct mesh_wire_tail *)mesh_page_at(m,inl_dp[tp]+1u)+reuse_k;
        const uint16_t b=(uint16_t)(x.bytes<=MESH_PAGE_BYTES?x.bytes:MESH_PAGE_BYTES);
        if(b>bd->e[reuse_k].bytes)bd->e[reuse_k].bytes=b;
        const uint32_t idx=tk->count++;
        tk->e[idx]=(struct mesh_wire_entry){
          .dst_node=x.dst_node,.dst_index=x.dst_index,.bytes=b,
          .flags=MESH_WIRE_INLINE|MESH_WIRE_EPOCH,.hops=0,.src_page=0u
        };
        tk->red_op[idx]=0u;
        tk->red_tag[idx]=0u;
        continue;
      }
      if(inl_dp[tp]!=MESH_PAGE_NONE && inl_nt[tp]>=MESH_DIRECT_INLINE_MAX){
        mesh_desc_at(m,inl_dp[tp])->count=inl_nt[tp];
        inl_dp[tp]=MESH_PAGE_NONE;inl_nt[tp]=0;
      }
      if(inl_dp[tp]==MESH_PAGE_NONE){
        const uint32_t fb_reserve=(n_fb+(n_tail-i)+MESH_DESC_FLUSH-1u)/MESH_DESC_FLUSH;
        if(n_desc+2u+fb_reserve>max_desc_pages){tail_x[n_fb++]=x;continue;}
        const uint32_t dp=mesh_page_alloc_run(m,2u,gpu_ring_seed());
        if(dp==MESH_PAGE_NONE)goto fail;
        struct mesh_wire_desc *bd=mesh_desc_at(m,dp);
        bd->origin_node=self;bd->from_node=self;
        bd->count=0;
        bd->e[254].bytes=0;
        atomic_store_explicit(&bd->next,0u,memory_order_relaxed);
        mesh_tail_at(m,dp)->count=MESH_TAIL_DIRECT_INLINE;
        mesh_page_pin_static(m,dp);
        mesh_page_pin_static(m,dp+1u);
        out_desc_pages[n_desc++]=dp;
        out_desc_pages[n_desc++]=dp+1u;
        if(head_dp[tp]==MESH_PAGE_NONE)head_dp[tp]=dp;
        else atomic_store_explicit(&mesh_desc_at(m,tail_dp[tp])->next,dp+1u,memory_order_release);
        tail_dp[tp]=dp;
        inl_dp[tp]=dp;inl_nt[tp]=0;
      }
      mesh_page_pin_static(m,x.src_page);
      const uint32_t k=inl_nt[tp]++;
      const uint16_t b=(uint16_t)(x.bytes<=MESH_PAGE_BYTES?x.bytes:MESH_PAGE_BYTES);
      struct mesh_wire_desc *bd=mesh_desc_at(m,inl_dp[tp]);
      bd->e[k]=(struct mesh_wire_entry){
        .dst_node=x.dst_node,.dst_index=x.dst_index,.bytes=b,
        .flags=MESH_WIRE_INLINE|MESH_WIRE_EPOCH,.hops=0,.src_page=x.src_page
      };
      struct mesh_wire_tail *tk=(struct mesh_wire_tail *)mesh_page_at(m,inl_dp[tp]+1u)+k;
      memset(tk,0,sizeof *tk);
      tk->count=1u;
      tk->origin_node=self;
      tk->from_node=self;
      tk->e[0]=(struct mesh_wire_entry){
        .dst_node=x.dst_node,.dst_index=x.dst_index,.bytes=b,
        .flags=MESH_WIRE_INLINE|MESH_WIRE_EPOCH,.hops=0,.src_page=0u
      };
    }
    for(uint32_t p=0;p<np_out;p++){
      if(inl_dp[p]!=MESH_PAGE_NONE)mesh_desc_at(m,inl_dp[p])->count=inl_nt[p];
    }
    n_tail=n_fb;
  }

  for(uint32_t p=0;p<np_out;p++)out_port_heads[p]=head_dp[p];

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

int mesh_static_direct_build(struct mesh_ctx *ctx,const struct mesh_xfer *xfers,uint32_t count,
                             uint32_t *out_port_heads,uint32_t num_ports,uint32_t *out_tail_head,
                             uint32_t *out_desc_pages,uint32_t max_desc_pages,uint32_t *out_desc_count){
  return mesh_static_direct_build_ex(ctx,xfers,count,1,out_port_heads,num_ports,out_tail_head,
                                     out_desc_pages,max_desc_pages,out_desc_count);
}

/* Deterministic transport capability query (SPEC-interconnect-capability-solver.md Sec 3.2).
   Zero local EWMA reads: derives calibrated {TB4, TB5} x {ibv, direct-nhi} constants directly
   from /mesh0 port transport_flags and negotiated link bandwidth, scoped to active peer_nodes
   when provided (falling back to all serving ports for multi-hop relays). */
void mesh_switch_query_dma_caps_for_peers(struct mesh_ctx *ctx,const uint32_t *peer_nodes,uint32_t n_peers,
                                          uint32_t gen_slots,uint32_t max_row_strips,
                                          uint32_t gpu_cores,uint32_t gpu_sram_bytes,
                                          struct mesh_dma_caps *out){
  if(!out)return;
  out->page_bytes=MESH_PAGE_BYTES;
  out->bulk_stride_pages=8u;
  out->direct_ring_slots=MESH_DIRECT_SLOTS;
  out->gpu_ring_slots=MESH_GPU_RING_SLOTS;
  out->gen_slots=gen_slots?gen_slots:4u;
  out->desc_flush_entries=MESH_DESC_FLUSH;
  out->max_wrs_per_desc=30u;
  out->lane_wr_depth=MESH_SWITCH_FLIGHT/(2u*MESH_LINK_STREAMS*8u);
  out->max_row_strips=max_row_strips?max_row_strips:16u;
  out->hop_alpha_us=2.35f;
  out->doorbell_alpha_us=0.015f;
  out->db_gather_alpha_us=2.0f;
  out->gpu_cores=gpu_cores?gpu_cores:12u;
  out->gpu_sram_bytes=gpu_sram_bytes?gpu_sram_bytes:32768u;

  struct hdr *m=ctx?ctx->M:NULL;
  if(!m)return;
  struct mesh_switch *sw=mesh_switch_of(m);
  uint64_t line[MESH_PORTS];
  mesh_switch_ports_read(sw,line);

  for(int pass=0;pass<2;pass++){
    const int filter=(pass==0 && peer_nodes && n_peers>0u);
    uint32_t n_serving=0u,min_depth=UINT32_MAX;
    float max_hop_us=0.0f,max_post_us=0.0f,max_db_gather_us=0.0f;
    for(uint32_t p=0u;p<MESH_PORTS;p++){
      if(mesh_port_state(line[p])!=CHILD_SERVING)continue;
      if(filter){
        const uint32_t pp=mesh_port_peer(line[p]);
        int matched=0;
        for(uint32_t k=0u;k<n_peers;k++)if(peer_nodes[k]==pp){matched=1;break;}
        if(!matched)continue;
      }
      n_serving++;
      const struct mesh_switch_cable *cb=sw->cable+p;
      const uint32_t tf=atomic_load_explicit(&cb->transport_flags,memory_order_acquire);
      const int is_nhi=(tf&MESH_CABLE_DIRECT_NHI)!=0u;
      const uint64_t l_bps=atomic_load_explicit(&mesh_lanes_at(m,p*MESH_LINK_STREAMS)->bandwidth,memory_order_relaxed);
      const int is_tb5=(l_bps>=60000000000ULL);
      const uint32_t d=atomic_load_explicit(&cb->lane_wr_depth,memory_order_acquire);
      const uint32_t depth=(d>0u)?d:(is_nhi?510u:256u);
      const float hop_us=is_nhi?(is_tb5?2.35f:2.60f):(is_tb5?4.40f:4.92f);
      const float post_us=is_nhi?0.015f:0.190f;
      const float db_gather_us=is_nhi?2.0f:8.0f;
      if(depth<min_depth)min_depth=depth;
      if(hop_us>max_hop_us)max_hop_us=hop_us;
      if(post_us>max_post_us)max_post_us=post_us;
      if(db_gather_us>max_db_gather_us)max_db_gather_us=db_gather_us;
    }
    if(n_serving>0u){
      out->lane_wr_depth=min_depth;
      out->hop_alpha_us=max_hop_us;
      out->doorbell_alpha_us=max_post_us;
      out->db_gather_alpha_us=max_db_gather_us;
      return;
    }
    if(!filter)return;
  }
}

void mesh_switch_query_dma_caps(struct mesh_ctx *ctx,uint32_t gen_slots,uint32_t max_row_strips,
                                uint32_t gpu_cores,uint32_t gpu_sram_bytes,
                                struct mesh_dma_caps *out){
  mesh_switch_query_dma_caps_for_peers(ctx,NULL,0u,gen_slots,max_row_strips,gpu_cores,gpu_sram_bytes,out);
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

/* ---- design/SPEC-09-aot-static-nhi.md: AOT Static-Schedule Direct-NHI API ---- */
int mesh_aot_query_peer_ports(struct mesh_ctx *ctx,uint32_t peer_node,
                              uint32_t *out_ports,uint64_t *out_wires,uint32_t max_ports){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !out_ports || !max_ports)return 0;
  struct mesh_switch *sw=mesh_switch_of(m);
  uint64_t line[MESH_PORTS];
  mesh_switch_ports_read(sw,line);
  uint32_t ports[MESH_PORTS];
  uint64_t wires[MESH_PORTS];
  uint32_t n=0u;
  for(uint32_t p=0u;p<MESH_PORTS;p++){
    if(mesh_port_state(line[p])!=CHILD_SERVING || mesh_port_peer(line[p])!=peer_node)continue;
    const uint32_t tf=atomic_load_explicit(&sw->cable[p].transport_flags,memory_order_acquire);
    if(!(tf&MESH_CABLE_AOT_NHI))continue;
    const uint64_t wid=atomic_load_explicit(&mesh_lanes_at(m,p*MESH_LINK_STREAMS)->wire,memory_order_acquire);
    if(!wid)continue;
    ports[n]=p;wires[n]=wid;n++;
  }
  /* Canonical sort by ascending 64-bit wire_id so both ends map identical cable indices 0..n-1. */
  for(uint32_t i=1u;i<n;i++){
    const uint32_t kp=ports[i];
    const uint64_t kw=wires[i];
    uint32_t j=i;
    while(j>0u && wires[j-1u]>kw){ports[j]=ports[j-1u];wires[j]=wires[j-1u];j--;}
    ports[j]=kp;wires[j]=kw;
  }
  const uint32_t ret=n<max_ports?n:max_ports;
  for(uint32_t i=0u;i<ret;i++){
    out_ports[i]=ports[i];
    if(out_wires)out_wires[i]=wires[i];
  }
  return (int)ret;
}

int mesh_aot_acquire_ports(struct mesh_ctx *ctx,const uint32_t *ports,uint32_t n_ports,
                           struct mesh_aot_ring_info *out){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !ports || !n_ports || n_ports>MESH_PORTS || !out)return EINVAL;
  struct mesh_switch *sw=mesh_switch_of(m);
  const uint64_t self=(uint64_t)getpid();
  uint32_t acquired=0u;
  for(uint32_t i=0u;i<n_ports;i++){
    const uint32_t p=ports[i];
    if(p>=MESH_PORTS)goto fail;
    struct mesh_aot_port *ap=&sw->aot[p];
    int ok=0;
    for(int pass=0;pass<2 && !ok;pass++){
      uint64_t cur=atomic_load_explicit(&ap->owner,memory_order_acquire);
      if(cur==self){ok=1;break;}
      if(pass==0 && cur!=0u)continue;
      if(pass==1 && cur!=0u && (kill((pid_t)cur,0)==0 || errno!=ESRCH))continue;
      if(atomic_compare_exchange_strong_explicit(&ap->owner,&cur,self,memory_order_acq_rel,memory_order_relaxed))ok=1;
    }
    if(!ok)goto fail;
    acquired++;
  }
  const uintptr_t base=(uintptr_t)&sw->aot[0];
  const uintptr_t end=(uintptr_t)(&sw->aot[MESH_PORTS-1]+1);
  out->num_slots=MESH_AOT_KICK_SLOTS;
  out->num_ports=MESH_PORTS;
  out->base_ptr=(void *)base;
  out->map_bytes=(size_t)(end-base);
  for(uint32_t p=0u;p<8u;p++){
    out->port_kick_u64_off[p]=(p<MESH_PORTS)
      ?(uint32_t)(((uintptr_t)sw->aot[p].kick_slots-base)/sizeof(uint64_t)):0u;
  }
  return 0;
fail:
  for(uint32_t i=0u;i<acquired;i++){
    const uint32_t p=ports[i];
    uint64_t exp=self;
    atomic_compare_exchange_strong_explicit(&sw->aot[p].owner,&exp,0u,memory_order_acq_rel,memory_order_relaxed);
  }
  return EBUSY;
}

static int aot_wait_acks(struct mesh_switch *sw,const uint32_t *ports,const uint64_t *seqs,uint32_t n_ports,uint32_t timeout_ms){
  for(uint32_t t=0u;t<timeout_ms*20u;t++){
    uint32_t done=0u;
    for(uint32_t i=0u;i<n_ports;i++){
      const uint64_t ack=atomic_load_explicit(&sw->aot[ports[i]].ack_seq,memory_order_acquire);
      if(ack>=seqs[i])done++;
    }
    if(done==n_ports){
      for(uint32_t i=0u;i<n_ports;i++){
        const int32_t st=atomic_load_explicit(&sw->aot[ports[i]].cmd_status,memory_order_acquire);
        if(st!=0)return st;
      }
      return 0;
    }
    usleep(50);
  }
  return -ETIMEDOUT;
}

int mesh_aot_unbind_ports(struct mesh_ctx *ctx,const uint32_t *ports,uint32_t n_ports,uint32_t *out_rx_armed){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !ports || !n_ports || n_ports>MESH_PORTS)return -EINVAL;
  struct mesh_switch *sw=mesh_switch_of(m);
  uint64_t seqs[MESH_PORTS];
  for(uint32_t i=0u;i<n_ports;i++){
    const uint32_t p=ports[i];
    if(p>=MESH_PORTS)return -EINVAL;
    struct mesh_aot_port *ap=&sw->aot[p];
    atomic_store_explicit(&ap->cmd_op,MESH_AOT_CMD_UNBIND,memory_order_relaxed);
    atomic_store_explicit(&ap->cmd_arg,0u,memory_order_relaxed);
    const uint64_t s=atomic_load_explicit(&ap->cmd_seq,memory_order_relaxed)+1u;
    seqs[i]=s;
    atomic_store_explicit(&ap->cmd_seq,s,memory_order_release);
  }
  const int rc=aot_wait_acks(sw,ports,seqs,n_ports,2000u);
  if(out_rx_armed){
    for(uint32_t i=0u;i<n_ports;i++)
      out_rx_armed[i]=atomic_load_explicit(&sw->aot[ports[i]].rx_armed,memory_order_acquire);
  }
  return rc;
}

int mesh_aot_flush_ports(struct mesh_ctx *ctx,const uint32_t *ports,const uint32_t *peer_rx_armed,uint32_t n_ports){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !ports || !peer_rx_armed || !n_ports || n_ports>MESH_PORTS)return -EINVAL;
  struct mesh_switch *sw=mesh_switch_of(m);
  uint64_t seqs[MESH_PORTS];
  for(uint32_t i=0u;i<n_ports;i++){
    const uint32_t p=ports[i];
    if(p>=MESH_PORTS)return -EINVAL;
    struct mesh_aot_port *ap=&sw->aot[p];
    atomic_store_explicit(&ap->cmd_op,MESH_AOT_CMD_FLUSH,memory_order_relaxed);
    atomic_store_explicit(&ap->cmd_arg,peer_rx_armed[i],memory_order_relaxed);
    const uint64_t s=atomic_load_explicit(&ap->cmd_seq,memory_order_relaxed)+1u;
    seqs[i]=s;
    atomic_store_explicit(&ap->cmd_seq,s,memory_order_release);
  }
  return aot_wait_acks(sw,ports,seqs,n_ports,6000u);
}

int mesh_aot_arm_port(struct mesh_ctx *ctx,uint32_t port,
                      const struct mesh_aot_tx_op *tx_ops,uint32_t tx_count,
                      const struct mesh_aot_rx_op *rx_ops,uint32_t rx_count){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || port>=MESH_PORTS || tx_count>MESH_AOT_MAX_TX_OPS || rx_count>MESH_AOT_MAX_RX_OPS)return -EINVAL;
  struct mesh_switch *sw=mesh_switch_of(m);
  struct mesh_aot_port *ap=&sw->aot[port];
  if(tx_count && tx_ops)memcpy(ap->tx_ops,tx_ops,(size_t)tx_count*sizeof *tx_ops);
  if(rx_count && rx_ops)memcpy(ap->rx_ops,rx_ops,(size_t)rx_count*sizeof *rx_ops);
  ap->tx_count=tx_count;
  ap->rx_count=rx_count;
  for(uint32_t s=0u;s<MESH_AOT_KICK_SLOTS;s++)
    atomic_store_explicit(&ap->kick_slots[s],0u,memory_order_relaxed);
  atomic_store_explicit(&ap->kick_cons,0u,memory_order_relaxed);
  atomic_store_explicit(&ap->cmd_op,MESH_AOT_CMD_ARM,memory_order_relaxed);
  atomic_store_explicit(&ap->cmd_arg,0u,memory_order_relaxed);
  const uint64_t s=atomic_load_explicit(&ap->cmd_seq,memory_order_relaxed)+1u;
  atomic_store_explicit(&ap->cmd_seq,s,memory_order_release);
  return aot_wait_acks(sw,&port,&s,1u,2000u);
}

void mesh_aot_release_ports(struct mesh_ctx *ctx,const uint32_t *ports,uint32_t n_ports){
  struct hdr *m=ctx?ctx->M:NULL;
  if(!m || !ports || !n_ports || n_ports>MESH_PORTS)return;
  struct mesh_switch *sw=mesh_switch_of(m);
  const uint64_t self=(uint64_t)getpid();
  for(uint32_t i=0u;i<n_ports;i++){
    const uint32_t p=ports[i];
    if(p>=MESH_PORTS)continue;
    uint64_t exp=self;
    atomic_compare_exchange_strong_explicit(&sw->aot[p].owner,&exp,0u,memory_order_acq_rel,memory_order_relaxed);
  }
}
