#ifndef MESH_SME2_H
#define MESH_SME2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int mesh_sme2_available(void);

size_t mesh_sme2_packed_i8_bytes(int n_cols, int K);
size_t mesh_sme2_packed_bf16_bytes(int n_cols, int K);

void mesh_sme2_pack_w_i8(const int8_t *W, int8_t *Wp, int n_start, int n_cols, int K);
void mesh_sme2_pack_w_bf16(const uint16_t *W, uint16_t *Wp, int n_start, int n_cols, int K);

void mesh_sme2_gemm_i8_bf16(
    const int8_t *X,
    const int8_t *Wp,
    const float *SX,
    const float *SW,
    uint16_t *Y,
    int M, int N_total, int n_start, int n_cols, int K,
    int accum_out, float softcap, int n_threads);

void mesh_sme2_gemm_bf16(
    const uint16_t *X,
    const uint16_t *Wp,
    uint16_t *Y,
    int M, int N_total, int n_start, int n_cols, int K,
    int accum_out, float softcap, int n_threads);

void mesh_sme2_gate_up_bf16(
    const uint16_t *X,
    const uint16_t *Wgp,
    const uint16_t *Wup,
    uint16_t *Y,
    int M, int N_total, int n_start, int n_cols, int K,
    int act_kind, int n_threads);

#ifdef __cplusplus
}
#endif

#endif
