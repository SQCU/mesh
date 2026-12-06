#ifndef MESH_COORD_H
#define MESH_COORD_H

#include <stddef.h>
#include <stdint.h>
#include "mesh-call.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MESH_COORD_MAX_RANKS 32

struct mesh_coord;

struct mesh_coord *mesh_coord_open(struct mesh_ctx *ctx, int rank, int world_size,
                                   const char *comm_id, uint32_t timeout_ms);
uint32_t mesh_coord_node(const struct mesh_coord *c, int rank);
int mesh_coord_barrier(struct mesh_coord *c, uint32_t timeout_ms);
int mesh_coord_allgather(struct mesh_coord *c, const void *sendbuf, void *recvbuf,
                         size_t nbytes, uint32_t timeout_ms);
int mesh_coord_bcast_i32(struct mesh_coord *c, int32_t *vals, int count,
                         uint32_t timeout_ms);
void mesh_coord_close(struct mesh_coord *c);

#ifdef __cplusplus
}
#endif

#endif
