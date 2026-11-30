#ifndef MESH_WEIGHT_STREAM_H
#define MESH_WEIGHT_STREAM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mesh_wstream mesh_wstream_t;

mesh_wstream_t *mesh_wstream_open(
    int world_size,
    int rank,
    int source_rank,
    const char *session_id,
    uint32_t slot_pages,
    uint32_t n_slots,
    uint32_t n_threads,
    uint32_t timeout_ms);

void mesh_wstream_close(mesh_wstream_t *ws);
int mesh_wstream_flush(mesh_wstream_t *ws);

/* Pin a contiguous chunk of /mesh0 RDMA-registered pages on the source node for zero-copy streaming. */
int mesh_wstream_pin_alloc(mesh_wstream_t *ws, size_t nbytes, uint32_t *out_base_page, void **out_ptr);
void mesh_wstream_pin_free(mesh_wstream_t *ws, uint32_t base_page, size_t nbytes);

/* Pipelined multi-threaded 1-to-N RDMA weight broadcast (source_rank -> all peers). */
int mesh_wstream_bcast(mesh_wstream_t *ws, const void *src_buf, void *dst_buf, size_t nbytes);

/* Zero-sender-memcpy broadcast straight from pinned /mesh0 pages allocated via mesh_wstream_pin_alloc. */
int mesh_wstream_bcast_pinned(mesh_wstream_t *ws, uint32_t base_page, size_t nbytes, void *dst_buf);

/* Pipelined multi-threaded parallel 1-to-N RDMA shard scatter (supports equal or heterogeneous splits). */
int mesh_wstream_scatter(
    mesh_wstream_t *ws,
    const void *const *src_ptrs,
    const size_t *rank_bytes,
    void *dst_buf,
    size_t my_bytes);

void mesh_wstream_stats(
    const mesh_wstream_t *ws,
    uint64_t *out_bytes_sent,
    uint64_t *out_bytes_recv,
    uint64_t *out_elapsed_ns);

uint32_t mesh_wstream_node_id(const mesh_wstream_t *ws);

#ifdef __cplusplus
}
#endif

#endif
