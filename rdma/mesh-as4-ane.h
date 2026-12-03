#ifndef MESH_AS4_ANE_H
#define MESH_AS4_ANE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mesh_as4_ane_plan mesh_as4_ane_plan_t;

int mesh_as4_ane_available(void);

// Compile & load an SRAM-tiled W8A8 INT8 linear slice [n_start .. n_start+n_cols) of W[N, K] for batch M.
mesh_as4_ane_plan_t *mesh_as4_ane_create_w8a8(
    const int8_t *W_i8,
    const float *SW,
    int M, int K, int n_start, int n_cols);

// Compile & load an SRAM-tiled FP16 linear slice [n_start .. n_start+n_cols) of W_bf16[N, K] for batch M.
mesh_as4_ane_plan_t *mesh_as4_ane_create_fp16(
    const uint16_t *W_bf16,
    int M, int K, int n_start, int n_cols);

// Compile & load a fused SRAM-tiled FP16 Gate-Up-Act slice: act(X @ Wg^T) * (X @ Wu^T) (act_kind: 1=silu, 0=gelu).
mesh_as4_ane_plan_t *mesh_as4_ane_create_gate_up_fp16(
    const uint16_t *Wg_bf16,
    const uint16_t *Wu_bf16,
    int M, int K, int n_start, int n_cols, int act_kind);

// Execute W8A8 plan: reads X_i8[M, K] + SX[M], writes Y_bf16[M, N_total][:, n_start..n_start+n_cols).
int mesh_as4_ane_exec_w8a8(
    mesh_as4_ane_plan_t *plan,
    const int8_t *X_i8,
    const float *SX,
    uint16_t *Y_bf16,
    int N_total,
    int accum_out,
    float softcap);

// Execute FP16 plan: reads X_bf16[M, K], writes Y_bf16[M, N_total][:, n_start..n_start+n_cols).
int mesh_as4_ane_exec_fp16(
    mesh_as4_ane_plan_t *plan,
    const uint16_t *X_bf16,
    uint16_t *Y_bf16,
    int N_total,
    int accum_out,
    float softcap);

void mesh_as4_ane_destroy(mesh_as4_ane_plan_t *plan);

#ifdef __cplusplus
}
#endif

#endif
