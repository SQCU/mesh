#ifndef MESH_AS4_ANE_H
#define MESH_AS4_ANE_H

#include <stddef.h>
#include <stdint.h>

#define MESH_ANE_CONV_TILE_K 2048
#define MESH_ANE_SCALE_FLOOR_DENOM 1000000
#define MESH_ANE_SCALE_TARGET_DENOM 250

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mesh_as4_ane_plan mesh_as4_ane_plan_t;
typedef struct mesh_as4_ane_multi mesh_as4_ane_multi_t;

int mesh_as4_ane_available(void);
int mesh_as4_ane_num_cores(void);

// Single-output SRAM-tiled plans
mesh_as4_ane_plan_t *mesh_as4_ane_create_w8a8(
    const int8_t *W_i8, const float *SW, int M, int K, int n_start, int n_cols);

mesh_as4_ane_plan_t *mesh_as4_ane_create_w4a8(
    const uint8_t *W_u4, const float *SW, int M, int K, int n_start, int n_cols);

mesh_as4_ane_plan_t *mesh_as4_ane_create_fp16(
    const uint16_t *W_bf16, int M, int K, int n_start, int n_cols);

mesh_as4_ane_plan_t *mesh_as4_ane_create_db64_fp16(
    const uint8_t *W_raw, const uint16_t *SW_f16, int is_i4,
    int M, int K, int n_start, int n_cols);

mesh_as4_ane_plan_t *mesh_as4_ane_create_gate_up_fp16(
    const uint16_t *Wg_bf16, const uint16_t *Wu_bf16,
    int M, int K, int n_start, int n_cols, int act_kind);

// Whole-block fused W8A8 Streaming Reducer: act(X @ Wg^T) * (X @ Wu^T) @ Wred^T in ONE ANE program!
// walsh_row_red >= 0 un-rotates Wred from FWHT64 basis to identity at compile time (zero runtime FWHT!).
mesh_as4_ane_plan_t *mesh_as4_ane_create_reducer_w8a8(
    const int8_t *Wg_i8, const float *SWg,
    const int8_t *Wu_i8, const float *SWu,
    const int8_t *Wr_i8, const float *SWr,
    int M, int K_in, int D_mid, int D_out,
    int act_kind, int walsh_row_red);

int mesh_as4_ane_exec_w8a8(
    mesh_as4_ane_plan_t *plan, const int8_t *X_i8, const float *SX,
    uint16_t *Y_bf16, int N_total, int accum_out, float softcap);

int mesh_as4_ane_exec_fp16(
    mesh_as4_ane_plan_t *plan, const uint16_t *X_bf16,
    uint16_t *Y_bf16, int N_total, int accum_out, float softcap);

int mesh_as4_ane_exec_reducer_w8a8(
    mesh_as4_ane_plan_t *plan, const int8_t *X_i8, const float *SX,
    uint16_t *Y_bf16, int N_total, int accum_out, float softcap);

void mesh_as4_ane_destroy(mesh_as4_ane_plan_t *plan);

// Shared-input horizontal multi-output fusion (e.g. Q,K,V or Gate,Up sharing ONE X transpose & ONE ANE call!)
mesh_as4_ane_multi_t *mesh_as4_ane_create_multi_w8a8(
    int n_ops, const void *const *W_list, const float *const *SW_list, const int *is_i4_list,
    int M, int K, const int *n_start_list, const int *n_cols_list);

mesh_as4_ane_multi_t *mesh_as4_ane_create_multi_fp16(
    int n_ops, const uint16_t *const *W_list,
    int M, int K, const int *n_start_list, const int *n_cols_list);

int mesh_as4_ane_exec_multi_w8a8(
    mesh_as4_ane_multi_t *mp, const int8_t *X_i8, const float *SX,
    uint16_t *const *Y_list, const int *N_tot_list,
    const int *accum_list, const float *sc_list);

int mesh_as4_ane_exec_multi_fp16(
    mesh_as4_ane_multi_t *mp, const uint16_t *X_bf16,
    uint16_t *const *Y_list, const int *N_tot_list,
    const int *accum_list, const float *sc_list);

void mesh_as4_ane_multi_destroy(mesh_as4_ane_multi_t *mp);

#ifdef __cplusplus
}
#endif

#endif
