#ifndef MESH_SME2_H
#define MESH_SME2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int mesh_sme2_available(void);
int mesh_sme2_num_units(void);

size_t mesh_sme2_packed_i8_bytes(int n_cols, int K);
size_t mesh_sme2_packed_bf16_bytes(int n_cols, int K);

void mesh_sme2_pack_w_i8(const int8_t *W, int8_t *Wp, int n_start, int n_cols, int K);
void mesh_sme2_pack_w_i4(const uint8_t *W_u4, int8_t *Wp, int n_start, int n_cols, int K);
void mesh_sme2_pack_w_bf16(const uint16_t *W, uint16_t *Wp, int n_start, int n_cols, int K);
void mesh_sme2_pack_w_db64_bf16(const uint8_t *W_raw, const uint16_t *SW_f16, int is_i4,
                                uint16_t *Wp, int n_start, int n_cols, int K);

// Shared-X wave packing helpers (pack X once per wave, reuse across Q,K,V or Gate,Up!)
void mesh_sme2_pack_x_i8_mt(const int8_t *X, int8_t *Ap, int M, int K, int n_threads);
void mesh_sme2_pack_x_bf16_mt(const uint16_t *X, uint16_t *Ap, int M, int K, int n_threads);

void mesh_sme2_gemm_i8_bf16_prepacked(
    const int8_t *Ap, const int8_t *Wp, const float *SX, const float *SW,
    uint16_t *Y, int M, int N_total, int n_start, int n_cols, int K,
    int accum_out, float softcap, int n_threads);

void mesh_sme2_gemm_bf16_prepacked(
    const uint16_t *Ap, const uint16_t *Wp,
    uint16_t *Y, int M, int N_total, int n_start, int n_cols, int K,
    int accum_out, float softcap, int n_threads);

void mesh_sme2_gemm_i8_bf16(
    const int8_t *X, const int8_t *Wp, const float *SX, const float *SW,
    uint16_t *Y, int M, int N_total, int n_start, int n_cols, int K,
    int accum_out, float softcap, int n_threads);

void mesh_sme2_gemm_bf16(
    const uint16_t *X, const uint16_t *Wp,
    uint16_t *Y, int M, int N_total, int n_start, int n_cols, int K,
    int accum_out, float softcap, int n_threads);

void mesh_sme2_gate_up_bf16(
    const uint16_t *X, const uint16_t *Wgp, const uint16_t *Wup,
    uint16_t *Y, int M, int N_total, int n_start, int n_cols, int K,
    int act_kind, int n_threads);

#ifdef __cplusplus
}
#endif

#endif
