#ifndef MESH_GRAPH_H
#define MESH_GRAPH_H
#include <stddef.h>
#include <stdint.h>
#include "mesh-caps.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Zero-copy single-command-buffer Metal + flat-DMA FX graph execution engine (libmesh-graph.dylib).
   Compiled once from an explicit functional IR (BufferSpec[] + MeshGraphOp[]), then replayed with
   zero Python per op, zero ATen/MPSGraph dispatch, zero command-buffer splits, and zero Python per
   token during multi-step autoregressive decode. */

enum mesh_graph_buf_kind {
  MG_BUF_WEIGHT    = 0, /* static parameter/constant (borrowed zero-copy if 16 KiB aligned, else 1x upload) */
  MG_BUF_ARENA     = 1, /* static shared Metal activation arena (sub-allocated via MG_BUF_VIEW) */
  MG_BUF_STATE     = 2, /* persistent input/output/KV-cache buffer (host-accessible zero-copy view) */
  MG_BUF_VIEW      = 3, /* zero-copy view into parent buffer at parent_offset (access by view) */
  MG_BUF_TRANSIENT = 4, /* compiler-aliased transient intermediate (lifetime-colored into shared MTLHeap) */
  MG_BUF_PAGETABLE = 5  /* unified single page-table physical pool (shared by transients, scratch, crossings, & ring weights) */
};

enum mesh_graph_dtype {
  MG_DTYPE_BF16 = 0,
  MG_DTYPE_F16  = 1,
  MG_DTYPE_F32  = 2,
  MG_DTYPE_I32  = 3,
  MG_DTYPE_U32  = 4
};

enum mesh_graph_wire_mode {
  MG_WIRE_BF16       = 0, /* MESH_RED_SUM_BF16 in-switch NEON */
  MG_WIRE_F32        = 1, /* MESH_RED_SUM_F32 in-switch NEON */
  MG_WIRE_GATHER     = 2, /* chunk-major Steiner-multicast mesh_write, rank-ordered fp32 GPU sum */
  MG_WIRE_HAD8       = 3, /* MESH_RED_SUM_HAD_I8 in-switch NEON */
  MG_WIRE_HAD8_GATHER = 4, /* Steiner-multicast had_int8 + linear Hadamard-domain GPU sum (0 CPU touch) */
  MG_WIRE_AUTO       = 5, /* Pareto auto: gather for <= 2 pages, had8g for > 2 pages */
  MG_WIRE_HAD6_PK    = 6, /* gather 52-byte packed FWHT-64 packets (128/52 compression) */
  MG_WIRE_NVFP4_PK   = 7  /* gather 9-byte/16-elem NVFP4 packets (0.5B E2M1 + 0.0625B E4M3 = 0.5625 B/elem, 3.56x) */
};

enum mesh_graph_op_kind {
  MG_OP_EMBEDDING         = 1,  /* out[B,D] = W[tok[B],D] * fparam0 (fparam0==0 -> 1.0) */
  MG_OP_LINEAR            = 2,  /* out[M,N] = x[M,K] @ W[N,K]^T */
  MG_OP_LINEAR_PUBLISH    = 3,  /* out[M,N] = x[M,K] @ W[N,K]^T + fused /mesh0 publish + doorbell */
  MG_OP_CROSSING_SUM_NORM = 4,  /* await /mesh0 W[] + sum + optional RMSNorm(w1) + res [+ RMSNorm(w2)] + retire */
  MG_OP_RMS_NORM          = 5,  /* RMSNorm(x, w1, eps) or fused AddNorm(p, res, w1, scalar, w2, eps) */
  MG_OP_HEAD_NORM_ROPE    = 6,  /* Q/(K,V) per-head RMSNorm + RoPE (base or freqs) + optional KV cache write */
  MG_OP_KV_SDPA_DECODE    = 7,  /* GQA decode attention over KV cache [B,n_kv,max_seq,D] using pos_buf[0] */
  MG_OP_GATE_UP_ACT       = 8,  /* fused act(x @ Wg^T) * (x @ Wu^T) (u0=0: GeGLU gelu_approx, u0=1: SwiGLU silu) */
  MG_OP_PLE_GATE          = 9,  /* fused gelu_approx(x @ Wg^T) * pli[:, layer, :] */
  MG_OP_ELEMENTWISE       = 10, /* unary/binary elementwise (u0 = subop) */
  MG_OP_VOCAB_ARGMAX      = 11, /* row_argmax(lg) + flat-DMA crossing + in-GPU tok_buf/out_tok/pos_buf update */
  MG_OP_ALLREDUCE         = 12, /* standalone flat-DMA all-reduce (publish + await + sum + retire) */
  MG_OP_CONCAT            = 13, /* concat along last dim: out[M, K0+K1] = cat(a[M,K0], b[M,K1]) */
  MG_OP_SPEC_VERIFY_COMMIT = 14, /* in-GPU lossless greedy spec verify + pos/anchor update + hidden select + stats */
  MG_OP_WRITE_TOK_SLOT    = 15, /* write 1 int32 token from src[0] into dst[slot_idx] */
  MG_OP_PLAN_PRENORM      = 16, /* fused CGT features + prenormalize obs/carts/teams + asinh + mp_norm + NAX pad */
  MG_OP_PLAN_EMBED_CAT    = 17, /* fused mp_norm + type_embed mp_lerp + concat [N,J,K] + mp_norm into x[E,M,D] */
  MG_OP_MP_NORM           = 18, /* pure BF16 rms_norm(x, eps) without weight tensor */
  MG_OP_MP_LERP           = 19, /* fused mp_norm(mp_lerp(a, norm_b?mp_norm(b):b, sigmoid_buf[idx])) */
  MG_OP_MP_SWIGLU         = 20, /* fused mp_silu(gate, scale) * up from packed [M, 2*H] -> [M, H] */
  MG_OP_CGT_GRAM_STAGE1   = 21, /* fused global Gram (16KB TG SRAM) + pool_score + team_pool + blend_pool */
  MG_OP_CGT_TEAM_RIVAL    = 22, /* fused norm(q_t,k_t,v_t) + team rival Gram (q@k^T/sqrt(K))@v -> t_mixed */
  MG_OP_CGT_BCAST_MERGE   = 23, /* fused norm(t_bcast) + t_global + broadcast + mp_norm(mp_norm(global_raw) + team_vals) */
  MG_OP_PLAN_SLICE_NORM   = 24, /* fused mp_norm(x) + split [E,M,D] -> p_h[E*N,D], c_h[E*J,D], t_h[E*K,D] */
  MG_OP_BILINEAR_LOGITS   = 25, /* fused temp * dot(unit(Q), unit(K)) with optional own-team mask */
  MG_OP_PLAN_POST_PACK    = 26, /* fused cont_mean, values, dyn + optional det/stoch sample & pack_plan[E,N,16] */
  MG_OP_SIMDT_STEP        = 27, /* fused TG-SRAM DeltaTimePayloadEngine step (score, carts, goals, kinematics, combat) */
  MG_OP_SIMDT_OBS         = 28, /* emit BF16 obs[E,N,84], carts[E,J,18], teams[E,K,7] from simdt SoA state */
  MG_OP_LINEAR_DX         = 29, /* backward dX[M,K] = dY[M,N] @ W[N,K] (+= if u[3]==1) via Metal 4 NAX */
  MG_OP_LINEAR_DW         = 30, /* backward grad_W_f32[N,K] += dY[M,N]^T @ X[M,K] via Metal 4 NAX (FP32 accum!) */
  MG_OP_PLAN_LOSS_BWD     = 31, /* fused PPO/GRPO + entropy + Winnie/Lou + Dynamics loss & head backward */
  MG_OP_BILINEAR_BWD      = 32, /* exact backward of bilinear logits -> dQ, dK, d_log_temp */
  MG_OP_PLAN_SLICE_BWD    = 33, /* merge d_p_h/d_c_h/d_t_h + mp_norm_bwd(x_final) -> d_x */
  MG_OP_MP_NORM_BWD       = 34, /* exact backward of mp_norm (accum_dx optional) */
  MG_OP_MP_LERP_BWD       = 35, /* exact backward of mp_norm(mp_lerp(a, norm_b?mp_norm(b):b, sigmoid(logit))) */
  MG_OP_MP_SWIGLU_BWD     = 36, /* exact backward of mp_silu(gate)*up -> d_gate_up[M, 2*H] */
  MG_OP_CGT_BCAST_BWD     = 37, /* exact backward of cgt_bcast_merge -> d_global_raw, d_tb_raw */
  MG_OP_CGT_RIVAL_BWD     = 38, /* exact backward of cgt_team_rival -> d_qt_raw, d_kt_raw, d_vt_raw */
  MG_OP_CGT_STAGE1_BWD    = 39, /* exact backward of team_pool + global_gram + norm(v,r) -> d_v_raw, d_r_raw, d_xn, d_w_pool */
  MG_OP_PLAN_EMBED_BWD    = 40, /* exact backward of plan_embed_cat -> d_obs/cart/team_enc, d_type_embed, d_type_blend */
  MG_OP_UNIT_W_BWD        = 41, /* tangent projection of FP32 grad_Wu through F.normalize(W) -> grad_W */
  MG_OP_ZERO_F32          = 42, /* fast GPU zero of FP32 buffer */
  MG_OP_FWHT_PACK_I8      = 43, /* Rademacher-FWHT-64 + per-row dynamic int8_t + f32 scale (u[2]=transpose) */
  MG_OP_LINEAR_I8         = 44, /* native Metal 4 MPP int8@int8->int32 NAX GEMM (optional accum=1) */
  MG_OP_SIMDT_REWARD      = 45, /* fused in-GPU CGT step reward + Winnie/Lou role masks */
  MG_OP_OPT_TANGENT_NORM  = 46, /* unit-norm/mp-norm/scalar tangent proj + atomic L2 norm^2 */
  MG_OP_OPT_MOM_PREP      = 47, /* clip + Nesterov mom + optional Aurora D init + BF16 X0 pack */
  MG_OP_OPT_NS_AXPBY      = 48, /* BF16 y = f0*a + f1*b for Newton-Schulz polynomial */
  MG_OP_OPT_AURORA_DREF   = 49, /* Aurora tall-matrix row-leverage D refinement + X0 repack */
  MG_OP_OPT_APPLY_2D      = 50, /* polar step + EDM2 unit-norm + EMA + live BF16 pack + zero gw */
  MG_OP_OPT_APPLY_1D      = 51, /* Adam step for 1D UnitLinear (u[7]=0) or scalar bank (u[7]=1) */
  MG_OP_GRAPH_PRENORM     = 52, /* graph-native prenorm (obs+acc, nav+mass, carts, teams) */
  MG_OP_GRAPH_EMBED_CAT   = 53, /* 4-type embed + equivariant afferent (nav_ctx + r_nav/r_team) fold */
  MG_OP_GRAPH_EMBED_BWD   = 54, /* exact backward of MG_OP_GRAPH_EMBED_CAT */
  MG_OP_NAV_GRAPH_MIX     = 55, /* directed nav-graph geodesic diffusion + bot local readout */
  MG_OP_NAV_GRAPH_MIX_BWD = 56, /* exact backward of MG_OP_NAV_GRAPH_MIX */
  MG_OP_DPP_GRAM          = 57, /* exact FP32 per-team DPP diversity kernel B(I+B^T B)^{-1} B^T V */
  MG_OP_DPP_GRAM_BWD      = 58, /* exact analytical backward of MG_OP_DPP_GRAM */
  MG_OP_GRAPH_SLICE_NORM  = 59, /* mp_norm(x_final) -> H_bot, H_nav, H_team */
  MG_OP_GRAPH_SLICE_BWD   = 60, /* exact backward of MG_OP_GRAPH_SLICE_NORM */
  MG_OP_FLOW_JET_SAMPLE   = 61, /* 1-NFE Mealy-Jet SRAM integration -> u_vel, u_lat, V_W, V_L */
  MG_OP_FLOW_JET_PREP     = 62, /* B_H unit-norm + 32x32 Cholesky ridge u_lat_targ + pack inp_fj */
  MG_OP_FLOW_JET_LOSS_BWD = 63, /* Advantage-Weighted Boltzmann Flow + Jet + Winnie/Lou + Dyn loss & bwd */
  MG_OP_FLOW_COND_BWD     = 64, /* reduce d_inp_fj[:,40:104] -> d_c_bot, d_c_team */
  MG_OP_MHC_MIX           = 65, /* S-stream Manifold Hyper-Connection (mHC) init/pre/post/collapse */
  MG_OP_MHC_MIX_BWD       = 66, /* exact analytical backward of MG_OP_MHC_MIX + 5-step Sinkhorn-Knopp */
  MG_OP_WCODEC_LINEAR            = 67, /* SRAM-amortized compressed-weight GEMM/GEMV (MPP i8/f16 NAX + SIMD GEMV) */
  MG_OP_WCODEC_LINEAR_PUBLISH    = 68, /* SRAM-amortized compressed-weight GEMM/GEMV + fused /mesh0 publish */
  MG_OP_BLOCK_SPLIT_PACK         = 69, /* 1-pass row-independent permute + Rademacher-FWHT-64 + multi-tier pack */
  MG_OP_MOE_GROUPED_WCODEC       = 70, /* indirect-dispatch ragged MoE route_compact + grouped wcodec + scatter */
  MG_OP_ACT_WIRE_CODEC           = 71, /* FP32-native streaming wire pack/unpack-sum (had_int4/6/8, sel2_had_int4/6) */
  MG_OP_WIRE_TO_WCODEC_ACT       = 72, /* direct Hadamard wire packet -> wcodec GEMM operand (cancels inv+fwd FWHT) */
  MG_OP_KV_COMPRESSED_STORE      = 73, /* heterogeneous per-page compressed KV store + exact BOS bypass */
  MG_OP_PAGED_MIXED_ATTENTION    = 74, /* amortized paged Split-K FlashDecode across mixed-codec KV pages + modifiers */
  MG_OP_SCONV_UPDATE             = 75, /* stateful causal depthwise short-conv (k=4, static/dynamic) */
  MG_OP_ATTN_RES_MIX             = 76, /* Block Attention Residuals normalized-value weighted reduction */
  MG_OP_ROUTER_SUBSPACE_ALLREDUCE = 77, /* FP32RouterSubspaceCodec INT12 QR-subspace + FWHT-64 orthogonal allreduce */
  MG_OP_STOCHASTIC_SAMPLE_VERIFY = 78,  /* in-GPU Philox stochastic sampling + block/tree speculative verify */
  MG_OP_INKLING2_QKVR_PREP       = 82,  /* Inkling-2 Q/R scaled L2-clip (+ tau), K L2-clip, V weightless RMSNorm */
  MG_OP_LOOP_GATE_NORM           = 83,  /* Inkling-2 looped controller ((1-tanh(f))*dest + tanh(g)*msg) + RMSNorm */
  MG_OP_MP_NORM_PAIR_CAT         = 84,  /* fused [mp_norm(a), mp_norm(b)] -> [T, 2*D] single-pass kernel */
  MG_OP_MOE_GROUPED_WCODEC_PUBLISH = 85, /* MoE grouped wcodec with fused /mesh0 publish epilogue */
  MG_OP_CROSSING_SUM_SCONV       = 86,  /* fused /mesh0 wait/sum -> static causal k=4 sconv_update */
  /* Reserved cross-backend MeshIR opcodes (87..92, fail-closed until lowered on Metal): */
  MG_OP_PARALLEL_FORK            = 87,  /* structured parallel branch fork delimiter */
  MG_OP_PARALLEL_JOIN            = 88,  /* structured parallel branch join delimiter */
  MG_OP_DUAL_CROSSING_NORM       = 89,  /* N-payload product-monoid collective + per-branch RMSNorm + tail */
  MG_OP_ATTN_SPLIT_MERGE         = 90,  /* ALG_C1_LIFTED online-softmax merge over split-K transients */
  MG_OP_MOE_ROUTE_BUCKET         = 91,  /* static-bounded (token, slot, expert, weight) bucket compaction */
  MG_OP_QUANT_MATERIALIZE        = 92,  /* explicit codec/domain materialization (e.g. tied lm_head) */
  MG_OP_CTRL_PAIR_DOWN           = 93,  /* fused [mp_norm(dest), mp_norm(msg)] @ W_down^T -> h */
  MG_OP_CTRL_UP_GATE_NORM        = 94,  /* fused h @ [W_g; W_f]^T -> ((1-tanh(f))*dest + tanh(g)*msg) + RMSNorm */
  /* EP: u = crossing, total token rows, hidden, top-k, wire mode, concurrent, EP size.
     in[0]/out[0] are BF16 activations. Dispatch also gathers f32 weights and i64 IDs
     at in/out[1:3]. in[3] is the two-slot packet ring, in[4] the shared doorbell.
     Optional in[5] is an immutable u32 count per EP rank (sum <= total token rows). */
  MG_OP_EP_RDMA_DISPATCH         = 95,
  MG_OP_EP_RDMA_COMBINE          = 96,
  MG_OP_MARKOV_CHAIN             = 97, /* fused DSpark recurrent Markov RNN + folded vocab bias + top-8/argmax */
  /* Hierarchical CP online-softmax merge (ALG_C1_LIFTED / RED_ONLINE_SOFTMAX_F32):
     in[0]=local_o [rows, head_dim] bf16, in[1]=local_lse [rows] f32,
     in[2]=peer_o (bf16 or packed wire bytes), in[3]=peer_lse [rows] f32,
     optional in[4]=ring_buf, in[5]=doorbell_buf for /mesh0 CP ring transport.
     out[0]=out_o [rows, head_dim] bf16, out[1]=out_lse [rows] f32.
     u = {rows, head_dim, wire_mode, is_lse_base_on_e, concurrent, crossing_id, cp_size, 0}. */
  MG_OP_HIER_SOFTMAX_REDUCE      = 98,
  MG_OP_SCONV_COMMIT             = 99, /* GPU sconv state snapshot (u3=0) & linear/tree rollback commit (u3=1/2) */
  MG_OP_TRANSPOSE                = 100, /* coalesced 3D [A,B,C] -> [B,A,C] layout transpose */
  MG_OP_GATHER_ROWS              = 101, /* dim-0 indexed row gather out[i,:] = src[idx[i],:] */
  MG_OP_WEIGHT_RING_FETCH        = 102, /* unified page-table ring weight fetch (donor -> dst packed page slot) */
  MG_OP_RECURRENT_CARRY_STEP     = 103, /* decay-aware ΣΔ carry step: s=a*(h_base+h_carry)+u -> (bf16, i8_carry, f16_scale) */
  MG_OP_RMS_NORM_BWD             = 104, /* exact backward of weighted/weightless RMSNorm -> dX (+= optional) */
  MG_OP_ATTN_RES_MIX_BWD         = 105, /* exact backward of Block Attention Residuals -> d_stack, d_last, d_add */
  MG_OP_LOOP_GATE_NORM_BWD       = 106, /* exact backward of Inkling-2 loop_gate_norm -> d_dest, d_msg, d_gain, d_forget */
  MG_OP_SCONV_BWD                = 107, /* exact backward of causal k=4 static/dynamic short-conv -> dX [, d_dyn_w] */
  MG_OP_INKLING2_QKVR_PREP_BWD   = 108, /* exact backward of Inkling-2 Q/R scaled L2-clip, K L2-clip, V RMSNorm */
  MG_OP_INKLING2_DENSE_ATTN_FWD  = 109, /* dense causal rel-bias GQA + gate + sink + optional AG-cache eff_w */
  MG_OP_INKLING2_DENSE_ATTN_BWD_Q  = 110, /* atomic-free Q-parallel bwd -> dQ, d_rel_table, d_gate, d_sinks */
  MG_OP_INKLING2_DENSE_ATTN_BWD_KV = 111, /* atomic-free KV-parallel bwd -> dK, dV */
  MG_OP_MOE_GROUPED_WCODEC_BWD   = 112, /* register-streaming NVFP4/MXFP8 MoE backward -> dX (zero BF16 weight mat!) */
  MG_OP_LM_HEAD_CE_BWD           = 113, /* chunked-vocab softcapped LM-head CE + exact d_final_h + lse_out in SRAM */
  MG_OP_VOCAB_GRAD_TOP1          = 114, /* pure Metal 4 GCG vocab gradient top-1 scorer with allowed & fluency masks */
  MG_OP_DRAFT_GATHER_GQA_FWD     = 115, /* factorized draft gathered-context + intra-block GQA forward (out, lse) */
  MG_OP_DRAFT_GATHER_GQA_BWD     = 116, /* exact reverse-mode adjoint -> d_q, d_k_draft, d_v_draft[, d_far_bias] */
  MG_OP_LM_HEAD_TOPK_CE_BWD      = 117, /* chunked-vocab top-k distillation CE + exact d_hidden in SRAM (0 [N,V] HBM) */
  MG_OP_DRAFT_GATHER_GQA_BWD_CTX = 118, /* SSA reverse-mode context KV adjoint -> d_ctx_k, d_ctx_v for own_draft/hybrid */
  MG_OP_OPT_ADAMW                = 119, /* fused decoupled FP32-moment AdamW step on BF16 param (f32 or bf16 grad) */
  MG_OP_INKLING2_SPLIT_ATTN_FWD    = 120, /* split prefix-KV / suffix-QKV causal rel-bias GQA + optional AG & o_prem */
  MG_OP_INKLING2_SPLIT_ATTN_BWD_Q  = 121, /* atomic-free split-KV Q-parallel bwd (+ d_ag_eff & d_o_prem) */
  MG_OP_INKLING2_SPLIT_ATTN_BWD_KV = 122, /* atomic-free split-KV bwd -> dK_p(accum), dV_p(accum), dK_s, dV_s */
  MG_OP_VOCAB_BOLTZMANN_SAMPLE     = 123, /* single-pass SRAM Gumbel-max on-policy / GWG Boltzmann vocab sampler */
  MG_OP_LOGITS_STATS_SAMPLE        = 124, /* compiled Metal 4 lse/entropy/surprisal/Philox-sample/top-k over live logits */
  MG_OP_PAGED_TOPP_AGCACHE         = 126, /* compiled Metal 4 exact paged KV decode + literal top-p CSR + cut readouts */
  MG_OP_GRAPH_SINKHORN_COMPARE     = 127, /* compiled Metal 4 exact L2 + log-domain Sinkhorn divergence + CSR WL prop */
  MG_OP_UNIFORM_PORT_STATS         = 129  /* compiled Metal 4 streamed all-port CKA induction, cross-pool, softmax & MoE top-k */
};

#define MG_OP_AIR_KERNEL 128u /* op-agnostic compiler-synthesized AIR kernel (in[0..7], out[0..3], f[0..3]) */

enum mesh_draft_mask_mode {
  MG_DRAFT_MASK_PARALLEL        = 0, /* attend to all valid ctx keys + all intra-block draft keys */
  MG_DRAFT_MASK_CAUSAL          = 1, /* attend to all valid ctx keys + intra-block draft keys dk <= q_slot */
  MG_DRAFT_MASK_BLOCK_RECURRENT = 2  /* attend to all valid ctx keys + (dk / sub_block_size) <= (q_slot / sub_block_size) */
};

enum mesh_graph_ew_subop {
  MG_EW_ADD       = 0, /* out = a + b */
  MG_EW_MUL       = 1, /* out = a * b */
  MG_EW_SCALE     = 2, /* out = a * f0 */
  MG_EW_ADD_SCALE = 3, /* out = (a + b) * f0 */
  MG_EW_GELU      = 4, /* out = gelu_approx(a) */
  MG_EW_SILU      = 5, /* out = silu(a) */
  MG_EW_RELU      = 6, /* out = max(a, 0) */
  MG_EW_COPY      = 7, /* out = a */
  MG_EW_MUL_SLICE = 8, /* out[b,d] = gelu_approx(a[b,d]) * b_full[b, layer_off + d] */
  MG_EW_RES_SCALE = 9, /* out = (a + b) * scalar_buf[0] */
  MG_EW_TANH      = 10, /* out = tanh(a) */
  MG_EW_SOFTCAP   = 11, /* out = tanh(a / f0) * f0 */
  MG_EW_SIGMOID   = 12, /* out = 1 / (1 + exp(-a)) */
  MG_EW_SUB       = 13, /* out = a - b */
  MG_EW_ADD_CONST = 14, /* out = a + f0 */
  MG_EW_RSUB_CONST = 15 /* out = f0 - a */
};

/* Explicit flat instruction descriptor (zero heap allocations inside execution loop). */
struct mesh_graph_op {
  uint32_t kind;        /* enum mesh_graph_op_kind */
  uint32_t dtype;       /* enum mesh_graph_dtype */
  int32_t  in[12];      /* input buffer IDs (-1 = unused) */
  int32_t  out[4];      /* output buffer IDs (-1 = unused) */
  uint32_t u[8];        /* integer shape / config params */
  float    f[4];        /* float params (eps, scale, rope_base_log2, etc.) */
};

typedef struct mesh_graph mesh_graph_t;
typedef struct mesh_graph mg_graph_t;

mesh_graph_t *mesh_graph_create(int world_size, int rank, const char *comm_id, int default_wire_mode);
void          mesh_graph_destroy(mesh_graph_t *g);

int           mesh_graph_add_buffer(mesh_graph_t *g, uint64_t nbytes, int kind,
                                    const void *init_data, int parent_buf, uint64_t parent_off);
int           mesh_graph_import_buffer(mesh_graph_t *g, mesh_graph_t *src_graph, int src_buf_id);
void          mesh_graph_release_buffer(mesh_graph_t *g, int buf_id);
int           mesh_graph_set_page_table_pool(mesh_graph_t *g, uint64_t total_pages,
                                             uint32_t page_bytes);
int           mesh_graph_import_page_table_pool(mesh_graph_t *g, mesh_graph_t *src_graph);
uint64_t      mesh_graph_page_table_bytes(mesh_graph_t *g);
int           mesh_graph_page_table_is_mesh0(mesh_graph_t *g);
void         *mesh_graph_buffer_ptr(mesh_graph_t *g, int buf_id);

int           mesh_graph_add_crossing(mesh_graph_t *g, uint32_t n_elems, uint32_t esize,
                                      int wire_mode, int is_argmax);
int           mesh_graph_set_crossing_route(mesh_graph_t *g, int cid, uint32_t peer_mask,
                                            const uint32_t *dst_ranks, const uint32_t *relay_nodes,
                                            const uint32_t *page_starts, const uint32_t *page_counts,
                                            uint32_t n_edges);
int           mesh_graph_set_crossing_qos(mesh_graph_t *g, int cid, uint32_t coflow_id,
                                          uint32_t prio, uint32_t pacing_bulk8);
int           mesh_graph_set_crossing_transport(mesh_graph_t *g, int cid, uint32_t transport_mode,
                                                uint32_t strip_count, uint32_t multipath);
int           mesh_graph_query_dma_caps(mesh_graph_t *g, struct mesh_dma_caps *out_caps);
int           mesh_graph_add_ring_weight_slot(mesh_graph_t *g, uint32_t donor_rank,
                                              uint32_t dst_rank, uint32_t nbytes);
int           mesh_graph_set_ring_weight_qos(mesh_graph_t *g, int rw_id, uint32_t coflow_id,
                                             uint32_t prio, uint32_t pacing_bulk8);
uint32_t      mesh_graph_crossing_pages(mesh_graph_t *g, uint32_t *out_raw_pages);
int           mesh_graph_is_supported_op(uint32_t kind);
int           mesh_graph_validate_op(const struct mesh_graph_op *op);
int           mesh_graph_add_op(mesh_graph_t *g, const struct mesh_graph_op *op);
int           mesh_graph_add_ep_rdma_dispatch(
                  mesh_graph_t *g, uint32_t crossing_id, uint32_t max_tokens, uint32_t hidden_dim,
                  uint32_t topk, uint32_t wire_mode, uint32_t concurrent, uint32_t ep_size,
                  int32_t in_a1q, int32_t in_topk_weights, int32_t in_topk_ids,
                  int32_t ring_buf, int32_t doorbell_buf, int32_t rank_tokens_buf,
                  int32_t out_a1q, int32_t out_topk_weights, int32_t out_topk_ids);
int           mesh_graph_add_ep_rdma_combine(
                  mesh_graph_t *g, uint32_t crossing_id, uint32_t max_tokens, uint32_t hidden_dim,
                  uint32_t topk, uint32_t wire_mode, uint32_t concurrent, uint32_t ep_size,
                  int32_t in_partial, int32_t ring_buf, int32_t doorbell_buf, int32_t rank_tokens_buf,
                  int32_t out_combined);
int           mesh_graph_add_hier_softmax_reduce(
                  mesh_graph_t *g, uint32_t rows, uint32_t head_dim, uint32_t wire_mode,
                  uint32_t is_lse_base_on_e, uint32_t concurrent, uint32_t crossing_id, uint32_t cp_size,
                  int32_t in_local_o, int32_t in_local_lse, int32_t in_peer_o, int32_t in_peer_lse,
                  int32_t ring_buf, int32_t doorbell_buf,
                  int32_t out_o, int32_t out_lse);
int           mg_graph_add_ep_rdma_dispatch(
                  mg_graph_t *g, uint32_t crossing_id, uint32_t max_tokens, uint32_t hidden_dim,
                  uint32_t topk, uint32_t wire_mode, uint32_t concurrent, uint32_t ep_size,
                  int32_t in_a1q, int32_t in_topk_weights, int32_t in_topk_ids,
                  int32_t ring_buf, int32_t doorbell_buf, int32_t rank_tokens_buf,
                  int32_t out_a1q, int32_t out_topk_weights, int32_t out_topk_ids);
int           mg_graph_add_ep_rdma_combine(
                  mg_graph_t *g, uint32_t crossing_id, uint32_t max_tokens, uint32_t hidden_dim,
                  uint32_t topk, uint32_t wire_mode, uint32_t concurrent, uint32_t ep_size,
                  int32_t in_partial, int32_t ring_buf, int32_t doorbell_buf, int32_t rank_tokens_buf,
                  int32_t out_combined);
int           mg_graph_add_hier_softmax_reduce(
                  mg_graph_t *g, uint32_t rows, uint32_t head_dim, uint32_t wire_mode,
                  uint32_t is_lse_base_on_e, uint32_t concurrent, uint32_t crossing_id, uint32_t cp_size,
                  int32_t in_local_o, int32_t in_local_lse, int32_t in_peer_o, int32_t in_peer_lse,
                  int32_t ring_buf, int32_t doorbell_buf,
                  int32_t out_o, int32_t out_lse);
int           mg_cp_softmax_merge_local(
                  mesh_graph_t *g, uint32_t rows, uint32_t head_dim, uint32_t wire_mode,
                  uint32_t is_lse_base_on_e,
                  const void *local_o_bf16, const float *local_lse_f32,
                  const void *peer_o_wire, const float *peer_lse_f32,
                  void *out_o_bf16, float *out_lse_f32, double *out_gpu_ms);
int           mg_wire_codec_roundtrip_local(
                  mesh_graph_t *g, uint32_t rows, uint32_t hidden_dim, uint32_t wire_mode,
                  const void *src_bf16, void *wire_out, uint64_t wire_cap_bytes,
                  void *dst_bf16, uint64_t *out_wire_bytes, double *out_gpu_ms);
int           mesh_graph_compile(mesh_graph_t *g);

/* Execute the compiled FX graph `n_steps` times in pure C++/Metal (1 single MTLCommandBuffer per step,
   pipelined 1 step ahead, zero Python dispatch per op or per token).
   If out_tok_buf_id >= 0 and out_tokens != NULL, copies out_tokens[0..n_steps*B-1].
   Returns steady-state ms/step (median of interior steps when n_steps >= 4, else wall_ms / n_steps). */
double        mesh_graph_run(mesh_graph_t *g, uint32_t n_steps, uint32_t warm_steps,
                             int32_t *out_tokens, uint32_t out_tok_stride, double *out_wall_ms);

/* Execute n_steps inside ONE single MTLCommandBuffer + ONE MTLComputeCommandEncoder (zero per-step CB latency). */
double        mesh_graph_run_fused(mesh_graph_t *g, uint32_t n_steps, uint32_t warm_steps, double *out_wall_ms);

/* Non-blocking single-step submit + wait for Saguaro / SSD async overlap (verifier CB in flight while speculator runs). */
void         *mesh_graph_submit_step(mesh_graph_t *g, uint32_t step_idx);
void          mesh_graph_wait_step(void *cb_token);

int           mesh_graph_barrier(mesh_graph_t *g);
uint32_t      mesh_graph_node_id(mesh_graph_t *g);
uint64_t      mesh_graph_transient_bytes(mesh_graph_t *g, uint64_t *out_raw_bytes);
uint64_t      mesh_graph_secondary_scratch_bytes(mesh_graph_t *g);
uint32_t      mesh_graph_stats(mesh_graph_t *g, uint32_t *out_ops, uint32_t *out_waves, uint32_t *out_fused_i8);

/* GPU offline/load-time weight compression using Metal 4 mg_wcodec_pack_bf16 (zero-copy shared buffers). */
int           mesh_graph_wcodec_pack(mesh_graph_t *g, uint32_t codec, uint32_t N, uint32_t K,
                                     const void *w_src, void *w_data_out, void *w_scale_out,
                                     void *w_meta_inout, uint32_t flags);

/* Zero-TCP /mesh0 point-to-point RDMA endpoint (one-sided BULK8 mesh_write + bounded liveness). */
typedef struct mesh_ep mesh_ep_t;

struct mesh_ep_cfg {
  uint32_t max_msg_bytes; /* max payload bytes per message (e.g. 16 MiB) */
  uint32_t timeout_ms;    /* default bounded wait timeout in ms (e.g. 5000) */
  uint32_t is_server;     /* 1 = service hub inbox, 0 = client inbox (enables same-node loopback!) */
  uint32_t slot_hint;     /* sender slot 0..7 (e.g. rank); 0xFFFFFFFF = auto from node_id */
};

struct mesh_ep_msg {
  uint64_t seq;
  uint32_t src_node;
  uint32_t tag;
  uint32_t bytes;
  uint32_t flags;
};

mesh_ep_t    *mesh_ep_open(const char *service_name, const struct mesh_ep_cfg *cfg);
void          mesh_ep_close(mesh_ep_t *ep);
int           mesh_ep_local_node(mesh_ep_t *ep, uint32_t *out_node);
int           mesh_ep_discover(mesh_ep_t *ep, uint32_t *out_nodes, uint32_t cap, uint32_t *out_count);
int           mesh_ep_find_server(mesh_ep_t *ep, uint32_t *out_server_node, uint32_t timeout_ms);
int           mesh_ep_peer_alive(mesh_ep_t *ep, uint32_t node_id);
int           mesh_ep_send(mesh_ep_t *ep, uint32_t dst_node, uint32_t tag,
                           const void *data, uint32_t bytes, uint32_t timeout_ms);
int           mesh_ep_recv(mesh_ep_t *ep, struct mesh_ep_msg *out_msg,
                           void *out_buf, uint32_t out_cap, uint32_t timeout_ms);
int           mesh_ep_rpc(mesh_ep_t *ep, uint32_t dst_node, uint32_t tag,
                          const void *req_data, uint32_t req_bytes,
                          void *resp_buf, uint32_t resp_cap,
                          struct mesh_ep_msg *out_resp, uint32_t timeout_ms);

/* Multi-threaded Philox4x32 + Modified Gram-Schmidt orthogonalized team+bot noise [B*G, N, d_e]. */
void          mesh_sample_ortho_noise_f32(uint64_t seed, int32_t B, int32_t G, int32_t N, int32_t d_e,
                                          int32_t K, const int64_t *p_team, float team_corr, float sigma,
                                          float *out_eps);

/* ============================================================================
 * Generic Low-Overhead Execution, External CB Composition, & /mesh0 Ctrl Bcast
 *   Application-agnostic primitives for any GIL-free native runtime (LLMs,
 *   speculative decoding, Gram-matrix game/bot engines, iterative solvers).
 * ============================================================================ */
int  mesh_graph_run_fast(mesh_graph_t *g, uint32_t step_idx, double *out_ms);
int  mesh_graph_encode_step(mesh_graph_t *g, void *mtl_cb, void *mtl_enc,
                            uint32_t step_idx);
void mesh_graph_finish_step(mesh_graph_t *g);
int  mesh_graph_metal_handles(mesh_graph_t *g, void **out_dev, void **out_queue,
                              uint32_t *out_use_concurrent);
int  mesh_graph_load_air_metallib(mesh_graph_t *g, const void *data, size_t nbytes);
int  mesh_graph_set_op_air_plan(mesh_graph_t *g, uint32_t op_idx,
                                const char *kernel_name,
                                uint32_t gx, uint32_t gy, uint32_t gz,
                                uint32_t tx, uint32_t ty, uint32_t tz,
                                uint32_t abi_tag, uint32_t weight_transform,
                                const char *post_kernel,
                                uint32_t pgx, uint32_t pgy, uint32_t pgz,
                                uint32_t ptx, uint32_t pty, uint32_t ptz,
                                uint32_t post_abi_tag);
int  mesh_graph_set_op_as4_hetero(mesh_graph_t *g, uint32_t op_idx,
                                  uint32_t mode,
                                  uint32_t n_ane, uint32_t n_sme, uint32_t n_gpu);
int  mesh_graph_set_as4_fused_reducer(mesh_graph_t *g,
                                      uint32_t op_g, uint32_t op_u,
                                      uint32_t op_s, uint32_t op_r,
                                      uint32_t act_kind, int32_t walsh_row_red);
int  mesh_graph_rank_info(mesh_graph_t *g, int *out_rank, int *out_world_size);
int  mesh_graph_buf_info(mesh_graph_t *g, int32_t buf_id,
                         void **out_mtl_buf, uint64_t *out_off,
                         uint64_t *out_nbytes, void **out_host_ptr);

typedef struct mesh_ctrl_bcast mesh_ctrl_bcast_t;
mesh_ctrl_bcast_t *mesh_ctrl_bcast_create(mesh_graph_t *anchor, uint32_t max_bytes);
int                mesh_ctrl_bcast_step(mesh_ctrl_bcast_t *b, void *buf, uint32_t nbytes);
void               mesh_ctrl_bcast_destroy(mesh_ctrl_bcast_t *b);

#ifdef __cplusplus
}
#endif
#endif
