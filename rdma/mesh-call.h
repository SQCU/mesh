#ifndef MESH_CALL_H
#define MESH_CALL_H
#include <stddef.h>
#include <stdint.h>
#include "mesh-view.h"
#ifdef __cplusplus
extern "C" {
#endif

#define MESH_PAGE_BYTES 4096u
#define MESH_FRAME 4096u
#define MESH_PAGE_NONE UINT32_MAX
#define MESH_TABLE (1u<<20)
#define MESH_DESTS 8u
#define MESH_WIRE_SAME_DATA 1u

/* Algebraic classes for switch-side page morphisms (Pages^k -> Pages^m).
   Declared as an enum so mesh_c_build.py exports every op constant to CFFI (_mesh_c.lib). */
enum mesh_alg_class {
  MESH_ALG_NONE        = 0,
  MESH_ALG_C0_COMM     = 1,
  MESH_ALG_C1_LIFTED   = 2,
  MESH_ALG_C2_INTERVAL = 3
};

enum mesh_red_op {
  MESH_RED_NONE               = 0x00,
  MESH_RED_SUM_F32            = 0x41,
  MESH_RED_MAX_F32            = 0x42,
  MESH_RED_MIN_F32            = 0x43,
  MESH_RED_SUM_I32            = 0x44,
  MESH_RED_SUM_I64            = 0x45,
  MESH_RED_SUM_F16            = 0x46,
  MESH_RED_MAX_F16            = 0x47,
  MESH_RED_MIN_F16            = 0x48,
  MESH_RED_SUM_BF16           = 0x49,
  MESH_RED_MAX_BF16           = 0x4a,
  MESH_RED_MIN_BF16           = 0x4b,
  MESH_RED_SUM_HAD_I8         = 0x4c,
  MESH_RED_SUM_HAD_I6         = 0x4d,
  MESH_RED_ONLINE_SOFTMAX_F32 = 0x81,
  MESH_RED_AFFINE_SCAN_F32    = 0xc1
};

#define MESH_RED_OP(alg, id)        ((uint8_t)(((alg)<<6)|((id)&0x3fu)))
#define MESH_RED_ALG(op)            ((uint8_t)((op)>>6))

#define MESH_TAG_WEIGHT(w)          ((uint16_t)(w))
#define MESH_TAG_INTERVAL(lo, hi)   ((uint16_t)(((uint16_t)(lo)&0xffu)|(((uint16_t)(hi)&0xffu)<<8)))

struct hdr;
struct mesh_ctx { struct hdr *M; size_t len; int fd; };

struct mesh_entry_info {
  uint32_t page;
  uint32_t bytes;
  void *data;
};

struct mesh_xfer {
  uint32_t src_page;
  uint32_t bytes;
  uint32_t dst_node;
  uint32_t dst_index;
};

struct mesh_red_xfer {
  uint32_t src_page;
  uint32_t bytes;
  uint32_t dst_node;
  uint32_t dst_index;
  uint8_t  op;
  uint8_t  pad;
  uint16_t tag;
};

int mesh_attach(struct mesh_ctx *ctx);
int mesh_detach(struct mesh_ctx *ctx);

int mesh_alloc(struct mesh_ctx *ctx, uint32_t count, int allocate_pages,
               uint32_t *out_indices, uint32_t *out_pages);
int mesh_alloc_contiguous(struct mesh_ctx *ctx, uint32_t count,
                          uint32_t *out_indices, void **out_base);
int mesh_alloc_contiguous_defrag(struct mesh_ctx *ctx, uint32_t count,
                                 uint32_t align_pages, uint32_t *out_page, void **out_base);
void mesh_release_run(struct mesh_ctx *ctx, uint32_t base_page, uint32_t count);

int mesh_hold(struct mesh_ctx *ctx, uint32_t page);
uint32_t mesh_hold_index(struct mesh_ctx *ctx, uint32_t index);
void mesh_release(struct mesh_ctx *ctx, uint32_t page);
void mesh_clear_indices(struct mesh_ctx *ctx, const uint32_t *indices, uint32_t count);
void mesh_free_indices(struct mesh_ctx *ctx, const uint32_t *indices, uint32_t count);

int mesh_defragment(struct mesh_ctx *ctx, const uint32_t *indices, uint32_t count, void **out_base);
int mesh_defrag_gather(struct mesh_ctx *ctx, const uint32_t *src_pages, uint32_t count,
                       uint32_t *out_page, void **out_base);
int mesh_write(struct mesh_ctx *ctx, const struct mesh_xfer *xfers, uint32_t count);
int mesh_reduce_write(struct mesh_ctx *ctx, const struct mesh_red_xfer *xfers, uint32_t count);

int mesh_entry(struct mesh_ctx *ctx, uint32_t index, struct mesh_entry_info *out);
int mesh_entry_red(struct mesh_ctx *ctx, uint32_t index, struct mesh_entry_info *out, uint16_t *out_tag);
void *mesh_page_ptr(struct mesh_ctx *ctx, uint32_t page);
uint32_t mesh_nodes_reached(struct hdr *M, struct mesh_reach *out, uint32_t room);

struct mesh_direct_ring_info {
  int ring_id;
  uint32_t num_slots;
  uint32_t num_ports;
  void *base_ptr;
  size_t map_bytes;
  uint32_t gpu_ring_u64_off;
  uint32_t port_u64_off[8];
};

int mesh_gpu_ring_acquire(struct mesh_ctx *ctx, int *out_ring_id, void **out_slots, uint32_t *out_num_slots);
void mesh_gpu_ring_release(struct mesh_ctx *ctx, int ring_id, uint64_t prod);
int mesh_direct_ring_acquire(struct mesh_ctx *ctx, struct mesh_direct_ring_info *out);
void mesh_direct_ring_release(struct mesh_ctx *ctx, int ring_id, uint64_t gpu_prod,
                              const uint64_t *port_prod, uint32_t num_ports);
uint32_t mesh_static_desc_build(struct mesh_ctx *ctx, const struct mesh_xfer *xfers, uint32_t count,
                                uint32_t *out_desc_pages, uint32_t max_desc_pages, uint32_t *out_desc_count);
int mesh_static_direct_build_ex(struct mesh_ctx *ctx, const struct mesh_xfer *xfers, uint32_t count,
                                int allow_multipath, uint32_t *out_port_heads, uint32_t num_ports,
                                uint32_t *out_tail_head, uint32_t *out_desc_pages,
                                uint32_t max_desc_pages, uint32_t *out_desc_count);
int mesh_static_direct_build(struct mesh_ctx *ctx, const struct mesh_xfer *xfers, uint32_t count,
                             uint32_t *out_port_heads, uint32_t num_ports, uint32_t *out_tail_head,
                             uint32_t *out_desc_pages, uint32_t max_desc_pages, uint32_t *out_desc_count);
void mesh_static_desc_free(struct mesh_ctx *ctx, const uint32_t *desc_pages, uint32_t desc_count,
                           const uint32_t *pinned_src_pages, uint32_t pinned_count);

#ifdef __cplusplus
}
#endif
#endif
