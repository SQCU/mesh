#include "mesh-switched.h"
#include <pthread.h>
#include <signal.h>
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
