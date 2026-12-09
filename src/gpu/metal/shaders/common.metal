// Trit shared Metal 3.1+ compute kernels for Apple Silicon (M1-M5, macOS 13+).
//
// Kernel design inspired by cohere-metal (MIT, Bradley Farquharson), generalized
// for arbitrary model dimensions, native GGML Q4_0/Q8_0 weights, t_valid frame
// masking, exact GELU epilogues, and race-free single-writer GQA KV updates.
//
// Function constants (shared with gemm_m4.metal):
//   0: EPI        - epilogue selector (see EPI_* constants below)
//   1: HAS_BIAS   - add per-column fp32 bias vector
//   2: GATED      - early-return when DecState::done != 0 (decoder lookahead)
//   4: NORM       - fuse RMSNorm of fp32 residual input into gemv_*
//   5: MASK_VALID - zero output rows with m >= p.valid_rows in gemm

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant int EPI [[function_constant(0)]];
constant int EPI_ = is_function_constant_defined(EPI) ? EPI : 0;
constant bool HAS_BIAS [[function_constant(1)]];
constant bool HAS_BIAS_ = is_function_constant_defined(HAS_BIAS) ? HAS_BIAS : false;
constant bool GATED [[function_constant(2)]];
constant bool GATED_ = is_function_constant_defined(GATED) ? GATED : false;
constant bool NORM [[function_constant(4)]];
constant bool NORM_ = is_function_constant_defined(NORM) ? NORM : false;
constant bool MASK_VALID [[function_constant(5)]];
constant bool MASK_VALID_ = is_function_constant_defined(MASK_VALID) ? MASK_VALID : false;

// EPI_STORE = 0 is the default branch in epilogue writers.
constant int EPI_SWIGLU = 1;
constant int EPI_GLU = 2;
constant int EPI_SILU = 3;
constant int EPI_RESIDUAL = 4;
constant int EPI_FLOAT = 5;
constant int EPI_RELU_FLOAT = 6;
constant int EPI_GELU_EXACT_FLOAT = 7;
constant int EPI_GELU_EXACT_HALF = 8;

struct GemmParams {
    int M;
    int N;
    int K;
    int valid_rows;
    float scale;
    int pad[3];
};

struct DecState {
    int pos;        // position of the last token fed in this step
    int done;       // non-zero once EOS or maxLen is reached
    int promptLen;
    int maxLen;
    int eos;
    int pad[3];
};

inline bool skip_step(device const DecState *st) { return GATED_ && st->done != 0; }

inline float act_silu(float x) { return x / (1.0f + exp(-x)); }
inline float act_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// Exact-form GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`) using the same
// Abramowitz-Stegun polynomial as Trit's CPU `activation::gelu` and
// `src/gpu/gelu_exact.wgsl` (MSL has no built-in `erf`).
inline float act_gelu_exact(float x) {
    const float ax = fabs(x);
    const float z = ax * 0.7071067811865475244f;
    const float t = 1.0f / fma(z, 0.5f, 1.0f);
    float poly = 0.17087277f;
    poly = fma(poly, t, -0.82215223f);
    poly = fma(poly, t,  1.4885159f);
    poly = fma(poly, t, -1.135204f);
    poly = fma(poly, t,  0.27886807f);
    poly = fma(poly, t, -0.18628806f);
    poly = fma(poly, t,  0.09678418f);
    poly = fma(poly, t,  0.37409196f);
    poly = fma(poly, t,  1.0000237f);
    poly = fma(poly, t, -1.2655122f);
    const float arg = clamp(fma(-z, z, poly), -87.3f, 88.0f);
    const float tail = t * exp(arg);
    const float erfc_val = (x < 0.0f) ? tail : (2.0f - tail);
    return 0.5f * x * erfc_val;
}

inline void write_gemm_scalar(device void *out, size_t idx, float y, float scale, bool masked) {
    if (EPI_ == EPI_RESIDUAL) {
        if (!masked) {
            ((device float *)out)[idx] += scale * y;
        }
    } else if (EPI_ == EPI_FLOAT) {
        ((device float *)out)[idx] = masked ? 0.0f : y;
    } else if (EPI_ == EPI_RELU_FLOAT) {
        ((device float *)out)[idx] = masked ? 0.0f : max(y, 0.0f);
    } else if (EPI_ == EPI_GELU_EXACT_FLOAT) {
        ((device float *)out)[idx] = masked ? 0.0f : act_gelu_exact(y);
    } else if (EPI_ == EPI_GELU_EXACT_HALF) {
        ((device half *)out)[idx] = masked ? half(0.0f) : half(act_gelu_exact(y));
    } else if (EPI_ == EPI_SILU) {
        ((device half *)out)[idx] = masked ? half(0.0f) : half(act_silu(y));
    } else {
        ((device half *)out)[idx] = masked ? half(0.0f) : half(y);
    }
}

// -------------------------------------------------------------------------------------------------
// Utility: convert f32 buffer to f16 on GPU for standalone Dense::forward calls.
// -------------------------------------------------------------------------------------------------

kernel void f32_to_f16(device const float *src [[buffer(0)]],
                       device half *dst [[buffer(1)]],
                       constant uint &n [[buffer(2)]],
                       uint gid [[thread_position_in_grid]])
{
    if (gid < n) dst[gid] = half(src[gid]);
}

// -------------------------------------------------------------------------------------------------
// Metal 3.1+ matrix-unit GEMM: Y[M, N] = X[M, K] * W[N, K]^T + epilogue.
// Uses simdgroup_half8x8 -> simdgroup_float8x8 hardware MMA with zero-padded
// cooperative tile loads so arbitrary M, N, K >= 1 work without alignment traps.
// -------------------------------------------------------------------------------------------------

template <int TM, int TN, int SG_M, int SG_N>
kernel void gemm_m3(device const half *X [[buffer(0)]],
                    device const half *W [[buffer(1)]],
                    device const float *bias [[buffer(2)]],
                    device void *out [[buffer(3)]],
                    constant GemmParams &p [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int BK = 32;
    constexpr int BK_PAD = BK + 8;
    constexpr int NSG = SG_M * SG_N;
    constexpr int TPG = NSG * 32;
    constexpr int WM = TM / SG_M;
    constexpr int WN = TN / SG_N;
    constexpr int RM = WM / 8;
    constexpr int RN = WN / 8;

    const bool paired = (EPI_ == EPI_SWIGLU || EPI_ == EPI_GLU);
    const int m0 = int(tg.y) * TM;
    const int n0 = int(tg.x) * TN;
    const int sg_m = int(sg) / SG_N;
    const int sg_n = int(sg) % SG_N;
    const int sm0 = sg_m * WM;
    const int sn0 = sg_n * WN;

    alignas(16) threadgroup half As[TM * BK_PAD];
    alignas(16) threadgroup half Bs[TN * BK_PAD];

    simdgroup_float8x8 acc[RM][RN];
    simdgroup_float8x8 acc2[RM][RN];
    _Pragma("unroll")
    for (int im = 0; im < RM; ++im) {
        _Pragma("unroll")
        for (int in_ = 0; in_ < RN; ++in_) {
            acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (paired) acc2[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    constexpr int BKV = BK / 8;
    const int M = p.M, N = p.N, K = p.K;
    const bool aligned_k = (K & 7) == 0 && ((ulong(X) | ulong(W)) & 15) == 0;
    const bool full_m = m0 + TM <= M;
    const bool full_n = n0 + TN <= N;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool vec_k = aligned_k && (k0 + BK <= K);
        // Load X tile [TM, BK] (16-byte uint4 fast path whenever K is 8-aligned)
        if (vec_k && full_m) {
            _Pragma("unroll")
            for (int idx = int(tid); idx < TM * BKV; idx += TPG) {
                const int r = idx / BKV;
                const int c = (idx % BKV) * 8;
                *(threadgroup uint4 *)(As + r * BK_PAD + c) =
                    *(device const uint4 *)(X + size_t(m0 + r) * K + k0 + c);
            }
        } else if (vec_k) {
            _Pragma("unroll")
            for (int idx = int(tid); idx < TM * BKV; idx += TPG) {
                const int r = idx / BKV;
                const int c = (idx % BKV) * 8;
                const int gr = m0 + r;
                *(threadgroup uint4 *)(As + r * BK_PAD + c) =
                    (gr < M) ? *(device const uint4 *)(X + size_t(gr) * K + k0 + c) : uint4(0);
            }
        } else {
            for (int idx = int(tid); idx < TM * BK; idx += TPG) {
                const int r = idx / BK;
                const int c = idx % BK;
                const int gr = m0 + r;
                const int gc = k0 + c;
                As[r * BK_PAD + c] = (gr < M && gc < K) ? X[size_t(gr) * K + gc] : half(0.0f);
            }
        }
        // Load W first half [TN, BK]
        if (vec_k && full_n) {
            _Pragma("unroll")
            for (int idx = int(tid); idx < TN * BKV; idx += TPG) {
                const int r = idx / BKV;
                const int c = (idx % BKV) * 8;
                *(threadgroup uint4 *)(Bs + r * BK_PAD + c) =
                    *(device const uint4 *)(W + size_t(n0 + r) * K + k0 + c);
            }
        } else if (vec_k) {
            _Pragma("unroll")
            for (int idx = int(tid); idx < TN * BKV; idx += TPG) {
                const int r = idx / BKV;
                const int c = (idx % BKV) * 8;
                const int gr = n0 + r;
                *(threadgroup uint4 *)(Bs + r * BK_PAD + c) =
                    (gr < N) ? *(device const uint4 *)(W + size_t(gr) * K + k0 + c) : uint4(0);
            }
        } else {
            for (int idx = int(tid); idx < TN * BK; idx += TPG) {
                const int r = idx / BK;
                const int c = idx % BK;
                const int gr = n0 + r;
                const int gc = k0 + c;
                Bs[r * BK_PAD + c] = (gr < N && gc < K) ? W[size_t(gr) * K + gc] : half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a[RM], b[RN];
            _Pragma("unroll")
            for (int im = 0; im < RM; ++im) {
                simdgroup_load(a[im], As + (sm0 + im * 8) * BK_PAD + kk, BK_PAD);
            }
            _Pragma("unroll")
            for (int in_ = 0; in_ < RN; ++in_) {
                simdgroup_load(b[in_], Bs + (sn0 + in_ * 8) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            }
            _Pragma("unroll")
            for (int im = 0; im < RM; ++im) {
                _Pragma("unroll")
                for (int in_ = 0; in_ < RN; ++in_) {
                    simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
            }
        }

        if (paired) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Reuse As while streaming the second half W[N..2N] into Bs.
            if (vec_k && full_n) {
                _Pragma("unroll")
                for (int idx = int(tid); idx < TN * BKV; idx += TPG) {
                    const int r = idx / BKV;
                    const int c = (idx % BKV) * 8;
                    *(threadgroup uint4 *)(Bs + r * BK_PAD + c) =
                        *(device const uint4 *)(W + size_t(n0 + r + N) * K + k0 + c);
                }
            } else if (vec_k) {
                _Pragma("unroll")
                for (int idx = int(tid); idx < TN * BKV; idx += TPG) {
                    const int r = idx / BKV;
                    const int c = (idx % BKV) * 8;
                    const int gr = n0 + r;
                    *(threadgroup uint4 *)(Bs + r * BK_PAD + c) =
                        (gr < N) ? *(device const uint4 *)(W + size_t(gr + N) * K + k0 + c) : uint4(0);
                }
            } else {
                for (int idx = int(tid); idx < TN * BK; idx += TPG) {
                    const int r = idx / BK;
                    const int c = idx % BK;
                    const int gr = n0 + r;
                    const int gc = k0 + c;
                    Bs[r * BK_PAD + c] = (gr < N && gc < K) ? W[size_t(gr + N) * K + gc] : half(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("unroll")
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_half8x8 a[RM], b[RN];
                _Pragma("unroll")
                for (int im = 0; im < RM; ++im) {
                    simdgroup_load(a[im], As + (sm0 + im * 8) * BK_PAD + kk, BK_PAD);
                }
                _Pragma("unroll")
                for (int in_ = 0; in_ < RN; ++in_) {
                    simdgroup_load(b[in_], Bs + (sn0 + in_ * 8) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                }
                _Pragma("unroll")
                for (int im = 0; im < RM; ++im) {
                    _Pragma("unroll")
                    for (int in_ = 0; in_ < RN; ++in_) {
                        simdgroup_multiply_accumulate(acc2[im][in_], a[im], b[in_], acc2[im][in_]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse aligned As/Bs tiles as per-simdgroup 8x8 float writeback scratch.
    threadgroup float *s0 = (threadgroup float *)As + sg * 64;
    threadgroup float *s1 = (threadgroup float *)Bs + sg * 64;
    for (int im = 0; im < RM; ++im) {
        for (int in_ = 0; in_ < RN; ++in_) {
            simdgroup_store(acc[im][in_], s0, 8);
            if (paired) simdgroup_store(acc2[im][in_], s1, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("unroll")
            for (int e = 0; e < 2; ++e) {
                const int idx = int(lane) + e * 32;
                const int r = idx >> 3;
                const int c = idx & 7;
                const int gm = m0 + sm0 + im * 8 + r;
                const int gn = n0 + sn0 + in_ * 8 + c;
                if (gm >= M || gn >= N) continue;
                const bool masked = MASK_VALID_ && (gm >= p.valid_rows);
                const size_t o = size_t(gm) * N + gn;
                if (paired) {
                    if (masked) {
                        ((device half *)out)[o] = half(0.0f);
                    } else {
                        float a = s0[idx];
                        float b = s1[idx];
                        if (HAS_BIAS_) { a += bias[gn]; b += bias[gn + N]; }
                        const float y = (EPI_ == EPI_SWIGLU) ? (act_silu(a) * b) : (a * act_sigmoid(b));
                        ((device half *)out)[o] = half(y);
                    }
                } else {
                    float y = s0[idx];
                    if (HAS_BIAS_) y += bias[gn];
                    write_gemm_scalar(out, o, y, p.scale, masked);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("gemm_m3_32x32_4")]] kernel void gemm_m3<32, 32, 2, 2>(
    device const half *, device const half *, device const float *, device void *,
    constant GemmParams &, uint2, uint, uint, uint);
template [[host_name("gemm_m3_32x64_4")]] kernel void gemm_m3<32, 64, 2, 2>(
    device const half *, device const half *, device const float *, device void *,
    constant GemmParams &, uint2, uint, uint, uint);
template [[host_name("gemm_m3_64x32_4")]] kernel void gemm_m3<64, 32, 2, 2>(
    device const half *, device const half *, device const float *, device void *,
    constant GemmParams &, uint2, uint, uint, uint);
template [[host_name("gemm_m3_64x64_4")]] kernel void gemm_m3<64, 64, 2, 2>(
    device const half *, device const half *, device const float *, device void *,
    constant GemmParams &, uint2, uint, uint, uint);

// -------------------------------------------------------------------------------------------------
// Normalization: RMSNorm and LayerNorm over fp32 rows -> fp16 rows.
// -------------------------------------------------------------------------------------------------

struct NormParams {
    int D;
    float eps;
};

kernel void rmsnorm_rows(device const float *x [[buffer(0)]],
                         device const float *w [[buffer(1)]],
                         device half *y [[buffer(2)]],
                         constant NormParams &p [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tpg [[threads_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[32];
    device const float *xr = x + size_t(row) * p.D;
    float ss = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) ss += xr[i] * xr[i];
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint nsg = (tpg + 31) / 32;
        float t = lane < nsg ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = rsqrt(part[0] / float(p.D) + p.eps);
    device half *yr = y + size_t(row) * p.D;
    for (int i = int(tid); i < p.D; i += int(tpg)) yr[i] = half(xr[i] * r * w[i]);
}

kernel void layernorm_rows(device const float *x [[buffer(0)]],
                           device const float *w [[buffer(1)]],
                           device const float *b [[buffer(2)]],
                           device half *y [[buffer(3)]],
                           constant NormParams &p [[buffer(4)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tpg [[threads_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[32];
    device const float *xr = x + size_t(row) * p.D;
    const uint nsg = (tpg + 31) / 32;
    float s = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) s += xr[i];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = lane < nsg ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = part[0] / float(p.D);
    float vv = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        const float d = xr[i] - mean;
        vv += d * d;
    }
    vv = simd_sum(vv);
    if (lane == 0) part[sg] = vv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = lane < nsg ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(part[0] / float(p.D) + p.eps);
    device half *yr = y + size_t(row) * p.D;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float val = (xr[i] - mean) * inv * w[i];
        if (HAS_BIAS_) val += b[i];
        yr[i] = half(val);
    }
}

// -------------------------------------------------------------------------------------------------
// Decoder matrix-vector kernels (M <= NV rows per step) with optional fused
// RMSNorm (NORM), paired SwiGLU (EPI_SWIGLU), residual add (EPI_RESIDUAL),
// fp32 logits output (EPI_FLOAT), bias (HAS_BIAS), and GPU done-flag gating (GATED).
// -------------------------------------------------------------------------------------------------

struct GemvParams {
    int N;
    int K;
    int M;       // active rows this step (<= NV)
    float scale; // EPI_RESIDUAL multiplier
    float eps;   // NORM epsilon
    int pad[3];
};

template <int GV_ROWS, int NV>
inline void gemv_store(thread float (&acc)[GV_ROWS][NV],
                       thread float (&acc2)[GV_ROWS][NV],
                       thread float (&ss)[NV],
                       device const float *bias,
                       device void *out,
                       constant GemvParams &p,
                       int M,
                       int row0,
                       uint lane)
{
    const bool paired = (EPI_ == EPI_SWIGLU);
    for (int v = 0; v < NV; ++v) {
        if (v >= M) break;
        const float inv = NORM_ ? rsqrt(simd_sum(ss[v]) / float(p.K) + p.eps) : 1.0f;
        for (int r = 0; r < GV_ROWS; ++r) {
            const int n = row0 + r;
            float a = simd_sum(acc[r][v]) * inv;
            float b = paired ? simd_sum(acc2[r][v]) * inv : 0.0f;
            if (lane != 0 || n >= p.N) continue;
            if (HAS_BIAS_) {
                a += bias[n];
                if (paired) b += bias[n + p.N];
            }
            const size_t o = size_t(v) * p.N + n;
            if (EPI_ == EPI_SWIGLU) ((device half *)out)[o] = half(act_silu(a) * b);
            else if (EPI_ == EPI_RESIDUAL) ((device float *)out)[o] += p.scale * a;
            else if (EPI_ == EPI_FLOAT) ((device float *)out)[o] = a;
            else ((device half *)out)[o] = half(a);
        }
    }
}

inline void load_x32(device const void *xin,
                     device const float *normW,
                     int K,
                     int v,
                     int g,
                     thread float4 (&xv)[8],
                     thread float &ss)
{
    const size_t off = size_t(v) * K + size_t(g) * 32;
    if (NORM_) {
        device const float4 *xf = (device const float4 *)((device const float *)xin + off);
        device const float4 *nw = (device const float4 *)(normW + size_t(g) * 32);
        _Pragma("unroll")
        for (int i = 0; i < 8; ++i) {
            xv[i] = xf[i];
            ss += dot(xv[i], xv[i]);
            xv[i] *= nw[i];
        }
    } else {
        device const half4 *xh = (device const half4 *)((device const half *)xin + off);
        _Pragma("unroll")
        for (int i = 0; i < 8; ++i) xv[i] = float4(xh[i]);
    }
}

// 4-bit affine group-32 weights: w = q * scale + offset (q in 0..15, half2(scale, offset)).
template <int GV_ROWS, int NV>
kernel void gemv_q4_affine(device const uint4 *W [[buffer(0)]],
                           device const void *xin [[buffer(1)]],
                           device const half2 *sm [[buffer(2)]],
                           device void *out [[buffer(3)]],
                           constant GemvParams &p [[buffer(4)]],
                           device const DecState *st [[buffer(5)]],
                           device const float *normW [[buffer(6)]],
                           device const float *bias [[buffer(7)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint nsg [[simdgroups_per_threadgroup]])
{
    if (skip_step(st)) return;
    const bool paired = (EPI_ == EPI_SWIGLU);
    const int row0 = int(tg * nsg + sg) * GV_ROWS;
    if (row0 >= p.N) return;
    const int G = p.K / 32;
    const int M = (NV == 1) ? 1 : p.M;
    float acc[GV_ROWS][NV], acc2[GV_ROWS][NV], ss[NV];
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        for (int r = 0; r < GV_ROWS; ++r) { acc[r][v] = 0.0f; acc2[r][v] = 0.0f; }
    }
    for (int g = int(lane); g < G; g += 32) {
        for (int v = 0; v < NV; ++v) {
            if (v >= M) break;
            float4 xv[8];
            load_x32(xin, normW, p.K, v, g, xv, ss[v]);
            float4 xs4 = 0.0f;
            _Pragma("unroll")
            for (int i = 0; i < 8; ++i) xs4 += xv[i];
            const float xsum = xs4.x + xs4.y + xs4.z + xs4.w;
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r >= p.N) continue;
                for (int half_ = 0; half_ < (paired ? 2 : 1); ++half_) {
                    const size_t idx = size_t(row0 + r + half_ * p.N) * G + g;
                    const uint4 w = W[idx];
                    const float2 m = float2(sm[idx]);
                    const uchar4 b0 = as_type<uchar4>(w.x);
                    const uchar4 b1 = as_type<uchar4>(w.y);
                    const uchar4 b2 = as_type<uchar4>(w.z);
                    const uchar4 b3 = as_type<uchar4>(w.w);
                    const float d = dot(float4(b0 & 15), xv[0]) + dot(float4(b1 & 15), xv[1])
                                  + dot(float4(b2 & 15), xv[2]) + dot(float4(b3 & 15), xv[3])
                                  + dot(float4(b0 >> 4), xv[4]) + dot(float4(b1 >> 4), xv[5])
                                  + dot(float4(b2 >> 4), xv[6]) + dot(float4(b3 >> 4), xv[7]);
                    const float val = fma(m.x, d, m.y * xsum);
                    if (half_ == 0) acc[r][v] += val; else acc2[r][v] += val;
                }
            }
        }
    }
    gemv_store<GV_ROWS, NV>(acc, acc2, ss, bias, out, p, M, row0, lane);
}

// Native GGML Q4_0 group-32 weights: w = (q - 8) * scale (q in 0..15, half scale).
template <int GV_ROWS, int NV>
kernel void gemv_q4_0(device const uint4 *W [[buffer(0)]],
                      device const void *xin [[buffer(1)]],
                      device const half *scales [[buffer(2)]],
                      device void *out [[buffer(3)]],
                      constant GemvParams &p [[buffer(4)]],
                      device const DecState *st [[buffer(5)]],
                      device const float *normW [[buffer(6)]],
                      device const float *bias [[buffer(7)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]])
{
    if (skip_step(st)) return;
    const bool paired = (EPI_ == EPI_SWIGLU);
    const int row0 = int(tg * nsg + sg) * GV_ROWS;
    if (row0 >= p.N) return;
    const int G = p.K / 32;
    const int M = (NV == 1) ? 1 : p.M;
    float acc[GV_ROWS][NV], acc2[GV_ROWS][NV], ss[NV];
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        for (int r = 0; r < GV_ROWS; ++r) { acc[r][v] = 0.0f; acc2[r][v] = 0.0f; }
    }
    for (int g = int(lane); g < G; g += 32) {
        for (int v = 0; v < NV; ++v) {
            if (v >= M) break;
            float4 xv[8];
            load_x32(xin, normW, p.K, v, g, xv, ss[v]);
            float4 xs4 = 0.0f;
            _Pragma("unroll")
            for (int i = 0; i < 8; ++i) xs4 += xv[i];
            const float xsum8 = -8.0f * (xs4.x + xs4.y + xs4.z + xs4.w);
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r >= p.N) continue;
                for (int half_ = 0; half_ < (paired ? 2 : 1); ++half_) {
                    const size_t idx = size_t(row0 + r + half_ * p.N) * G + g;
                    const uint4 w = W[idx];
                    const float sc = float(scales[idx]);
                    const uchar4 b0 = as_type<uchar4>(w.x);
                    const uchar4 b1 = as_type<uchar4>(w.y);
                    const uchar4 b2 = as_type<uchar4>(w.z);
                    const uchar4 b3 = as_type<uchar4>(w.w);
                    const float d = dot(float4(b0 & 15), xv[0]) + dot(float4(b1 & 15), xv[1])
                                  + dot(float4(b2 & 15), xv[2]) + dot(float4(b3 & 15), xv[3])
                                  + dot(float4(b0 >> 4), xv[4]) + dot(float4(b1 >> 4), xv[5])
                                  + dot(float4(b2 >> 4), xv[6]) + dot(float4(b3 >> 4), xv[7]);
                    const float val = sc * (d + xsum8);
                    if (half_ == 0) acc[r][v] += val; else acc2[r][v] += val;
                }
            }
        }
    }
    gemv_store<GV_ROWS, NV>(acc, acc2, ss, bias, out, p, M, row0, lane);
}

// Native GGML Q8_0 group-32 weights: w = q * scale (signed int8, half scale).
template <int GV_ROWS, int NV>
kernel void gemv_q8_0(device const uint4 *W [[buffer(0)]],
                      device const void *xin [[buffer(1)]],
                      device const half *scales [[buffer(2)]],
                      device void *out [[buffer(3)]],
                      constant GemvParams &p [[buffer(4)]],
                      device const DecState *st [[buffer(5)]],
                      device const float *normW [[buffer(6)]],
                      device const float *bias [[buffer(7)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]])
{
    if (skip_step(st)) return;
    const bool paired = (EPI_ == EPI_SWIGLU);
    const int row0 = int(tg * nsg + sg) * GV_ROWS;
    if (row0 >= p.N) return;
    const int G = p.K / 32;
    const int M = (NV == 1) ? 1 : p.M;
    float acc[GV_ROWS][NV], acc2[GV_ROWS][NV], ss[NV];
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        for (int r = 0; r < GV_ROWS; ++r) { acc[r][v] = 0.0f; acc2[r][v] = 0.0f; }
    }
    for (int g = int(lane); g < G; g += 32) {
        for (int v = 0; v < NV; ++v) {
            if (v >= M) break;
            float4 xv[8];
            load_x32(xin, normW, p.K, v, g, xv, ss[v]);
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r >= p.N) continue;
                for (int half_ = 0; half_ < (paired ? 2 : 1); ++half_) {
                    const size_t gidx = size_t(row0 + r + half_ * p.N) * G + g;
                    const uint4 w0 = W[gidx * 2];
                    const uint4 w1 = W[gidx * 2 + 1];
                    const float sc = float(scales[gidx]);
                    const float d = dot(float4(as_type<char4>(w0.x)), xv[0])
                                  + dot(float4(as_type<char4>(w0.y)), xv[1])
                                  + dot(float4(as_type<char4>(w0.z)), xv[2])
                                  + dot(float4(as_type<char4>(w0.w)), xv[3])
                                  + dot(float4(as_type<char4>(w1.x)), xv[4])
                                  + dot(float4(as_type<char4>(w1.y)), xv[5])
                                  + dot(float4(as_type<char4>(w1.z)), xv[6])
                                  + dot(float4(as_type<char4>(w1.w)), xv[7]);
                    const float val = sc * d;
                    if (half_ == 0) acc[r][v] += val; else acc2[r][v] += val;
                }
            }
        }
    }
    gemv_store<GV_ROWS, NV>(acc, acc2, ss, bias, out, p, M, row0, lane);
}

// Per-row symmetric int8 weights (K multiple of 16, float scale per row).
template <int GV_ROWS, int NV>
kernel void gemv_q8_row(device const char *W [[buffer(0)]],
                        device const void *xin [[buffer(1)]],
                        device const float *rowScale [[buffer(2)]],
                        device void *out [[buffer(3)]],
                        constant GemvParams &p [[buffer(4)]],
                        device const DecState *st [[buffer(5)]],
                        device const float *normW [[buffer(6)]],
                        device const float *bias [[buffer(7)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint nsg [[simdgroups_per_threadgroup]])
{
    if (skip_step(st)) return;
    const bool paired = (EPI_ == EPI_SWIGLU);
    const int row0 = int(tg * nsg + sg) * GV_ROWS;
    if (row0 >= p.N) return;
    const int M = (NV == 1) ? 1 : p.M;
    float acc[GV_ROWS][NV], acc2[GV_ROWS][NV], ss[NV];
    float rs0[GV_ROWS], rs1[GV_ROWS];
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        for (int r = 0; r < GV_ROWS; ++r) { acc[r][v] = 0.0f; acc2[r][v] = 0.0f; }
    }
    _Pragma("unroll")
    for (int r = 0; r < GV_ROWS; ++r) {
        if (row0 + r < p.N) {
            rs0[r] = rowScale[row0 + r];
            rs1[r] = paired ? rowScale[row0 + r + p.N] : 0.0f;
        } else {
            rs0[r] = 0.0f;
            rs1[r] = 0.0f;
        }
    }
    if ((p.K & 31) == 0) {
        const int G = p.K >> 5;
        for (int g = int(lane); g < G; g += 32) {
            for (int v = 0; v < NV; ++v) {
                if (v >= M) break;
                float4 xv[8];
                load_x32(xin, normW, p.K, v, g, xv, ss[v]);
                _Pragma("unroll")
                for (int r = 0; r < GV_ROWS; ++r) {
                    if (row0 + r >= p.N) continue;
                    for (int half_ = 0; half_ < (paired ? 2 : 1); ++half_) {
                        const int row = row0 + r + half_ * p.N;
                        device const uint4 *wp =
                            (device const uint4 *)(W + size_t(row) * p.K + size_t(g) * 32);
                        const uint4 w0 = wp[0];
                        const uint4 w1 = wp[1];
                        const float d0 = dot(float4(as_type<char4>(w0.x)), xv[0])
                                       + dot(float4(as_type<char4>(w0.y)), xv[1])
                                       + dot(float4(as_type<char4>(w0.z)), xv[2])
                                       + dot(float4(as_type<char4>(w0.w)), xv[3]);
                        const float d1 = dot(float4(as_type<char4>(w1.x)), xv[4])
                                       + dot(float4(as_type<char4>(w1.y)), xv[5])
                                       + dot(float4(as_type<char4>(w1.z)), xv[6])
                                       + dot(float4(as_type<char4>(w1.w)), xv[7]);
                        const float rsc = (half_ == 0) ? rs0[r] : rs1[r];
                        const float val = (d0 + d1) * rsc;
                        if (half_ == 0) acc[r][v] += val; else acc2[r][v] += val;
                    }
                }
            }
        }
    } else {
        for (int k = int(lane) * 16; k < p.K; k += 512) {
            for (int v = 0; v < NV; ++v) {
                if (v >= M) break;
                float4 x0, x1, x2, x3;
                const size_t xoff = size_t(v) * p.K + k;
                if (NORM_) {
                    device const float4 *xf = (device const float4 *)((device const float *)xin + xoff);
                    x0 = xf[0]; x1 = xf[1]; x2 = xf[2]; x3 = xf[3];
                    ss[v] += dot(x0, x0) + dot(x1, x1) + dot(x2, x2) + dot(x3, x3);
                    device const float4 *nw = (device const float4 *)(normW + k);
                    x0 *= nw[0]; x1 *= nw[1]; x2 *= nw[2]; x3 *= nw[3];
                } else {
                    device const half4 *xh = (device const half4 *)((device const half *)xin + xoff);
                    x0 = float4(xh[0]); x1 = float4(xh[1]); x2 = float4(xh[2]); x3 = float4(xh[3]);
                }
                _Pragma("unroll")
                for (int r = 0; r < GV_ROWS; ++r) {
                    if (row0 + r >= p.N) continue;
                    for (int half_ = 0; half_ < (paired ? 2 : 1); ++half_) {
                        const int row = row0 + r + half_ * p.N;
                        const uint4 w = *(device const uint4 *)(W + size_t(row) * p.K + k);
                        const float rsc = (half_ == 0) ? rs0[r] : rs1[r];
                        const float d = (dot(float4(as_type<char4>(w.x)), x0)
                                       + dot(float4(as_type<char4>(w.y)), x1)
                                       + dot(float4(as_type<char4>(w.z)), x2)
                                       + dot(float4(as_type<char4>(w.w)), x3)) * rsc;
                        if (half_ == 0) acc[r][v] += d; else acc2[r][v] += d;
                    }
                }
            }
        }
    }
    gemv_store<GV_ROWS, NV>(acc, acc2, ss, bias, out, p, M, row0, lane);
}

#define INST_GEMV(FN, WT, ST, NAME) \
    template [[host_name(NAME "_r1")]] kernel void FN<1, 1>(WT, device const void *, ST, device void *, constant GemvParams &, device const DecState *, device const float *, device const float *, uint, uint, uint, uint); \
    template [[host_name(NAME "_r2")]] kernel void FN<2, 1>(WT, device const void *, ST, device void *, constant GemvParams &, device const DecState *, device const float *, device const float *, uint, uint, uint, uint); \
    template [[host_name(NAME "_r4")]] kernel void FN<4, 1>(WT, device const void *, ST, device void *, constant GemvParams &, device const DecState *, device const float *, device const float *, uint, uint, uint, uint); \
    template [[host_name(NAME "_r8")]] kernel void FN<8, 1>(WT, device const void *, ST, device void *, constant GemvParams &, device const DecState *, device const float *, device const float *, uint, uint, uint, uint); \
    template [[host_name(NAME "_r1_rows")]] kernel void FN<1, 8>(WT, device const void *, ST, device void *, constant GemvParams &, device const DecState *, device const float *, device const float *, uint, uint, uint, uint);

INST_GEMV(gemv_q4_affine, device const uint4 *, device const half2 *, "gemv_q4_affine")
INST_GEMV(gemv_q4_0,      device const uint4 *, device const half *,  "gemv_q4_0")
INST_GEMV(gemv_q8_0,      device const uint4 *, device const half *,  "gemv_q8_0")
INST_GEMV(gemv_q8_row,    device const char *,  device const float *, "gemv_q8_row")
#undef INST_GEMV

// On-GPU load-time quantization of fp16 matrices to 4-bit affine group-32.
kernel void quantize_rows_q4_affine(device const half *W [[buffer(0)]],
                                    device uchar *Q [[buffer(1)]],
                                    device half2 *SM [[buffer(2)]],
                                    constant int2 &nk [[buffer(3)]], // (N, K)
                                    uint2 gid [[thread_position_in_grid]])
{
    const int N = nk.x, K = nk.y, G = K / 32;
    const int g = int(gid.x), row = int(gid.y);
    if (g >= G || row >= N) return;
    device const half *w = W + size_t(row) * K + size_t(g) * 32;
    float lo = 65504.0f, hi = -65504.0f;
    for (int j = 0; j < 32; ++j) {
        const float v = float(w[j]);
        lo = min(lo, v);
        hi = max(hi, v);
    }
    const half2 m = half2(half((hi - lo) / 15.0f), half(lo));
    const float scale = float(m.x), offset = float(m.y);
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    device uchar *q = Q + (size_t(row) * G + g) * 16;
    for (int j = 0; j < 16; ++j) {
        const int a = int(clamp(rint((float(w[j]) - offset) * inv), 0.0f, 15.0f));
        const int b = int(clamp(rint((float(w[j + 16]) - offset) * inv), 0.0f, 15.0f));
        q[j] = uchar(a | (b << 4));
    }
    SM[size_t(row) * G + g] = m;
}

// On-GPU load-time symmetric per-row int8 quantization of fp16 matrices.
kernel void quantize_rows_q8_row(device const half *W [[buffer(0)]],
                                 device char *Q [[buffer(1)]],
                                 device float *S [[buffer(2)]],
                                 constant int &K [[buffer(3)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    device const half *w = W + size_t(row) * K;
    float mx = 0.0f;
    for (int i = int(tid); i < K; i += 256) mx = max(mx, fabs(float(w[i])));
    mx = simd_max(mx);
    if (lane == 0) part[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = 0.0f;
    for (int g = 0; g < 8; ++g) M = max(M, part[g]);
    const float inv = (M > 0.0f) ? (127.0f / M) : 0.0f;
    for (int i = int(tid); i < K; i += 256) {
        Q[size_t(row) * K + i] = char(clamp(rint(float(w[i]) * inv), -127.0f, 127.0f));
    }
    if (tid == 0) S[row] = M / 127.0f;
}

// -------------------------------------------------------------------------------------------------
// Per-head RMSNorm + optional RoPE (rotate-half / NEOX), in place.
// One simdgroup (32 threads) per (row, head). Supports separate q_rows and k_rows
// so trailing padding frames match CPU `cohere_v2` exactly.
// -------------------------------------------------------------------------------------------------

struct NormRopeParams {
    int rowStride;
    int qHeads;
    int kHeads;
    int qOff;
    int kOff;
    int qRows;
    int kRows;
    int pos0;
    int rope;
    float eps;
    int pad[2];
};

template <int HD>
inline void norm_rope_head(device const half *v,
                           device const float *w,
                           device const float *cosT,
                           device const float *sinT,
                           int pos,
                           bool do_rope,
                           float eps,
                           uint lane,
                           threadgroup float *t,
                           thread float (&x)[(HD + 31) / 32])
{
    constexpr int PER = (HD + 31) / 32;
    constexpr int HALF = HD / 2;
    float ss = 0.0f;
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) {
        const int d = int(lane) + 32 * i;
        if (d < HD) {
            x[i] = float(v[d]);
            ss += x[i] * x[i];
        } else {
            x[i] = 0.0f;
        }
    }
    const float r = rsqrt(simd_sum(ss) / float(HD) + eps);
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) {
        const int d = int(lane) + 32 * i;
        if (d < HD) {
            x[i] *= r * w[d];
            t[d] = x[i];
        }
    }
    if (do_rope) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) {
            const int d = int(lane) + 32 * i;
            if (d < HD) {
                const int f = (d < HALF) ? d : (d - HALF);
                const float c = cosT[size_t(pos) * HALF + f];
                const float s = sinT[size_t(pos) * HALF + f];
                const float partner = (d < HALF) ? -t[d + HALF] : t[d - HALF];
                x[i] = fma(x[i], c, partner * s);
            }
        }
    }
}

template <int HD>
kernel void qk_norm_rope(device half *buf [[buffer(0)]],
                         device const float *qw [[buffer(1)]],
                         device const float *kw [[buffer(2)]],
                         device const float *cosT [[buffer(3)]],
                         device const float *sinT [[buffer(4)]],
                         constant NormRopeParams &p [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]])
{
    constexpr int PER = (HD + 31) / 32;
    threadgroup float t[HD];
    const int row = int(tg.x), h = int(tg.y);
    const bool isQ = h < p.qHeads;
    if (isQ ? (row >= p.qRows) : (row >= p.kRows)) return;
    device half *v = buf + size_t(row) * p.rowStride
                   + (isQ ? (p.qOff + h * HD) : (p.kOff + (h - p.qHeads) * HD));
    float x[PER];
    norm_rope_head<HD>(v, isQ ? qw : kw, cosT, sinT, p.pos0 + row, p.rope != 0, p.eps, lane, t, x);
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) {
        const int d = int(lane) + 32 * i;
        if (d < HD) v[d] = half(x[i]);
    }
}

template [[host_name("qk_norm_rope64")]]  kernel void qk_norm_rope<64>(device half *, device const float *, device const float *, device const float *, device const float *, constant NormRopeParams &, uint2, uint);
template [[host_name("qk_norm_rope80")]]  kernel void qk_norm_rope<80>(device half *, device const float *, device const float *, device const float *, device const float *, constant NormRopeParams &, uint2, uint);
template [[host_name("qk_norm_rope96")]]  kernel void qk_norm_rope<96>(device half *, device const float *, device const float *, device const float *, device const float *, constant NormRopeParams &, uint2, uint);
template [[host_name("qk_norm_rope128")]] kernel void qk_norm_rope<128>(device half *, device const float *, device const float *, device const float *, device const float *, constant NormRopeParams &, uint2, uint);
template [[host_name("qk_norm_rope160")]] kernel void qk_norm_rope<160>(device half *, device const float *, device const float *, device const float *, device const float *, constant NormRopeParams &, uint2, uint);

// -------------------------------------------------------------------------------------------------
// Encoder bidirectional flash attention (simdgroup_half8x8 + online softmax).
// Parameterized by HD (64, 96, 128, 160) and runtime (T_q, T_k, D, stride).
// Threadgroup memory at HD=160: (2*32*160*2) + (4*256*4) + (4*256*2) + (4*64*4) = 27,648 B <= 32 KB.
// Caller must allocate qkv with at least (T_q + 32) rows so tail simdgroup_load stays in bounds.
// -------------------------------------------------------------------------------------------------

struct AttnEncParams {
    int T_q;
    int T_k;
    int D;
    int qkv_stride;
    int k_off;
    int v_off;
    int pad[2];
};

template <int HD>
kernel void attn_enc(device const half *qkv [[buffer(0)]],
                     device half *out [[buffer(1)]],
                     constant AttnEncParams &p [[buffer(2)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int BK = 32;
    constexpr int DT = HD / 8;
    const int Tq = p.T_q, Tk = p.T_k, D = p.D, ST = p.qkv_stride;
    const int h = int(tg.y);
    const int q0 = int(tg.x) * 32 + int(sg) * 8;

    alignas(16) threadgroup half kv[2 * BK * HD];
    alignas(16) threadgroup float scores[4][8 * BK];
    alignas(16) threadgroup half probs[4][8 * BK];
    alignas(16) threadgroup float diag[4][64];
    threadgroup half *Ks = kv;
    threadgroup half *Vs = kv + BK * HD;

    simdgroup_half8x8 Q[DT];
    for (int d = 0; d < DT; ++d) {
        simdgroup_load(Q[d], qkv + size_t(q0) * ST + h * HD + d * 8, ST);
    }
    simdgroup_float8x8 O[DT];
    for (int d = 0; d < DT; ++d) {
        O[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const float scale = rsqrt(float(HD));
    const int r = int(lane) / 4;
    const int c0 = (int(lane) % 4) * 8;
    float m = -1e30f;
    float l = 0.0f;

    for (int k0 = 0; k0 < Tk; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(tid); i < BK * HD / 4; i += 128) {
            const int row = i / (HD / 4);
            const int col = (i % (HD / 4)) * 4;
            const int j = k0 + row;
            half4 kk = half4(0.0f), vv = half4(0.0f);
            if (j < Tk) {
                kk = *(device const half4 *)(qkv + size_t(j) * ST + p.k_off + h * HD + col);
                vv = *(device const half4 *)(qkv + size_t(j) * ST + p.v_off + h * HD + col);
            }
            *(threadgroup half4 *)(Ks + row * HD + col) = kk;
            *(threadgroup half4 *)(Vs + row * HD + col) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int jt = 0; jt < BK / 8; ++jt) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int d = 0; d < DT; ++d) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, Ks + jt * 8 * HD + d * 8, HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, Q[d], kt, acc);
            }
            simdgroup_store(acc, scores[sg] + jt * 8, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float sv[8], mx = -1e30f;
        _Pragma("unroll")
        for (int c = 0; c < 8; ++c) {
            sv[c] = (k0 + c0 + c < Tk) ? (scores[sg][r * BK + c0 + c] * scale) : -1e30f;
            mx = max(mx, sv[c]);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        const float mn = max(m, mx);
        const float corr = exp(m - mn);
        float sum = 0.0f;
        _Pragma("unroll")
        for (int c = 0; c < 8; ++c) {
            const float pk = (k0 + c0 + c < Tk) ? exp(sv[c] - mn) : 0.0f;
            probs[sg][r * BK + c0 + c] = half(pk);
            sum += pk;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        l = fma(l, corr, sum);
        m = mn;
        if ((lane & 3) == 0) {
            for (int c = 0; c < 8; ++c) diag[sg][r * 8 + c] = (c == r) ? corr : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dm;
        simdgroup_load(dm, diag[sg], 8);
        simdgroup_half8x8 P[BK / 8];
        for (int kt = 0; kt < BK / 8; ++kt) simdgroup_load(P[kt], probs[sg] + kt * 8, BK);
        for (int d = 0; d < DT; ++d) {
            simdgroup_multiply(O[d], dm, O[d]);
            for (int kt = 0; kt < BK / 8; ++kt) {
                simdgroup_half8x8 vt;
                simdgroup_load(vt, Vs + kt * 8 * HD + d * 8, HD);
                simdgroup_multiply_accumulate(O[d], P[kt], vt, O[d]);
            }
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if ((lane & 3) == 0) {
        for (int c = 0; c < 8; ++c) diag[sg][r * 8 + c] = (c == r) ? inv_l : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 dm;
    simdgroup_load(dm, diag[sg], 8);
    threadgroup float *o = (threadgroup float *)kv + sg * 8 * HD;
    for (int d = 0; d < DT; ++d) {
        simdgroup_multiply(O[d], dm, O[d]);
        simdgroup_store(O[d], o + d * 8, HD);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(lane); i < 8 * HD; i += 32) {
        const int row = i / HD, col = i % HD, t = q0 + row;
        if (t < Tq) out[size_t(t) * D + h * HD + col] = half(o[i]);
    }
}

template [[host_name("attn_enc64")]]  kernel void attn_enc<64>(device const half *, device half *, constant AttnEncParams &, uint2, uint, uint, uint);
template [[host_name("attn_enc96")]]  kernel void attn_enc<96>(device const half *, device half *, constant AttnEncParams &, uint2, uint, uint, uint);
template [[host_name("attn_enc128")]] kernel void attn_enc<128>(device const half *, device half *, constant AttnEncParams &, uint2, uint, uint, uint);
template [[host_name("attn_enc160")]] kernel void attn_enc<160>(device const half *, device half *, constant AttnEncParams &, uint2, uint, uint, uint);

// -------------------------------------------------------------------------------------------------
// Depthwise 1D convolution (BatchNorm folded into w and b) + SiLU.
// Masks input rows s >= T_valid to 0 to match Cohere's padding semantics.
// -------------------------------------------------------------------------------------------------

struct DwConvParams {
    int T_full;
    int T_valid;
    int C;
    int KS;
    int pad;
    int unused[3];
};

kernel void dwconv_silu(device const half *g [[buffer(0)]],
                        device const float *w [[buffer(1)]],
                        device const float *b [[buffer(2)]],
                        device half *y [[buffer(3)]],
                        constant DwConvParams &p [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]])
{
    const int c = int(gid.x), t = int(gid.y);
    if (c >= p.C || t >= p.T_full) return;
    float acc = b[c];
    for (int k = 0; k < p.KS; ++k) {
        const int s = t + k - p.pad;
        if (s >= 0 && s < p.T_valid) {
            acc = fma(w[size_t(c) * p.KS + k], float(g[size_t(s) * p.C + c]), acc);
        }
    }
    y[size_t(t) * p.C + c] = half(act_silu(acc));
}

// -------------------------------------------------------------------------------------------------
// GPU log-mel frontend (matches crate::audio::mel::MelFrontend: n_fft=512,
// win=400, hop=160, NB=257, arbitrary mels <= 256) + 3x3 stride-2 subsampler.
// -------------------------------------------------------------------------------------------------

constant int MEL_MF = 8;

struct MelParams {
    int samples;
    int frames;
    int mels;
    int pad;
    float preemphasis;
    float log_guard;
    float pad_f[2];
};

kernel void mel_frames(device const float *audio [[buffer(0)]],
                       device const float *C [[buffer(1)]],   // [400][257] window * cos
                       device const float *Sn [[buffer(2)]],  // [400][257] window * sin
                       device const float *F [[buffer(3)]],   // [mels][257] Slaney filters
                       device float *mel [[buffer(4)]],
                       constant MelParams &p [[buffer(5)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]])
{
    constexpr int HOP = 160, WIN = 400, NB = 257, SPAN = HOP * (MEL_MF - 1) + WIN;
    threadgroup float xs[SPAN];
    threadgroup float pw[MEL_MF][NB];
    const int f0 = int(tg) * MEL_MF;
    const int n = p.samples, T = p.frames, M = p.mels;
    const int s0 = f0 * HOP - 200;
    for (int i = int(tid); i < SPAN; i += 256) {
        const int t = s0 + i;
        float v = 0.0f;
        if (t == 0 && n > 0) v = audio[0];
        else if (t > 0 && t < n) v = fma(-p.preemphasis, audio[t - 1], audio[t]);
        xs[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = int(tid); k < NB; k += 256) {
        float re[MEL_MF], im[MEL_MF];
        for (int j = 0; j < MEL_MF; ++j) { re[j] = 0.0f; im[j] = 0.0f; }
        for (int i = 0; i < WIN; ++i) {
            const float c = C[i * NB + k];
            const float sn = Sn[i * NB + k];
            _Pragma("unroll")
            for (int j = 0; j < MEL_MF; ++j) {
                const float x = xs[j * HOP + i];
                re[j] = fma(x, c, re[j]);
                im[j] = fma(x, sn, im[j]);
            }
        }
        for (int j = 0; j < MEL_MF; ++j) pw[j][k] = fma(re[j], re[j], im[j] * im[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int o = int(tid); o < M * MEL_MF; o += 256) {
        const int j = o / M, b = o % M, f = f0 + j;
        if (f >= T) continue;
        float e = 0.0f;
        for (int k = 0; k < NB; ++k) e = fma(pw[j][k], F[size_t(b) * NB + k], e);
        mel[size_t(f) * M + b] = log(e + p.log_guard);
    }
}

struct MelStatsParams {
    int frames;
    int mels;
    float eps;
    int pad;
};

kernel void mel_stats(device const float *mel [[buffer(0)]],
                      device float2 *stats [[buffer(1)]],
                      constant MelStatsParams &p [[buffer(2)]],
                      uint b [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    const int T = p.frames, M = p.mels;
    float s = 0.0f;
    for (int t = int(tid); t < T; t += 256) s += mel[size_t(t) * M + b];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int g = 0; g < 8; ++g) total += part[g];
    const float mean = (T > 0) ? (total / float(T)) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = 0.0f;
    for (int t = int(tid); t < T; t += 256) {
        const float d = mel[size_t(t) * M + b] - mean;
        v = fma(d, d, v);
    }
    v = simd_sum(v);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float var = 0.0f;
        for (int g = 0; g < 8; ++g) var += part[g];
        const float denom = (T > 1) ? (sqrt(var / float(T - 1)) + p.eps) : p.eps;
        stats[b] = float2(mean, 1.0f / denom);
    }
}

struct SubConvParams {
    int t_in;
    int t_in_valid;
    int t_out;
    int t_out_valid;
    int f_in;
    int f_out;
    int ch;
    int pad;
};

// First stride-2 3x3 conv (1 -> ch) with fused mel normalization and SiLU.
kernel void sub_conv0(device const float *mel [[buffer(0)]],
                      device const float *w [[buffer(1)]],
                      device const float *b [[buffer(2)]],
                      device half *y [[buffer(3)]],
                      constant SubConvParams &p [[buffer(4)]],
                      device const float2 *stats [[buffer(5)]],
                      uint3 gid [[thread_position_in_grid]])
{
    const int c = int(gid.x), f = int(gid.y), t = int(gid.z);
    if (c >= p.ch || f >= p.f_out || t >= p.t_out) return;
    const size_t o = (size_t(t) * p.f_out + f) * p.ch + c;
    if (t >= p.t_out_valid) {
        y[o] = half(0.0f);
        return;
    }
    float acc = b[c];
    for (int dt = 0; dt < 3; ++dt) {
        const int ti = 2 * t + dt - 1;
        // Trailing padded mel frame (ti >= t_in_valid) is zero after normalization.
        if (ti < 0 || ti >= p.t_in_valid) continue;
        for (int df = 0; df < 3; ++df) {
            const int fi = 2 * f + df - 1;
            if (fi < 0 || fi >= p.f_in) continue;
            const float norm_v = (mel[size_t(ti) * p.f_in + fi] - stats[fi].x) * stats[fi].y;
            acc = fma(w[c * 9 + dt * 3 + df], norm_v, acc);
        }
    }
    y[o] = half(act_silu(acc));
}

// Stride-2 3x3 depthwise conv (ch -> ch), channel-last [T][F][ch].
kernel void sub_dw(device const half *x [[buffer(0)]],
                   device const float *w [[buffer(1)]],
                   device const float *b [[buffer(2)]],
                   device half *y [[buffer(3)]],
                   constant SubConvParams &p [[buffer(4)]],
                   uint3 gid [[thread_position_in_grid]])
{
    const int c = int(gid.x), f = int(gid.y), t = int(gid.z);
    if (c >= p.ch || f >= p.f_out || t >= p.t_out) return;
    const size_t o = (size_t(t) * p.f_out + f) * p.ch + c;
    if (t >= p.t_out_valid) {
        y[o] = half(0.0f);
        return;
    }
    float acc = b[c];
    for (int dt = 0; dt < 3; ++dt) {
        const int ti = 2 * t + dt - 1;
        if (ti < 0 || ti >= p.t_in) continue;
        for (int df = 0; df < 3; ++df) {
            const int fi = 2 * f + df - 1;
            if (fi < 0 || fi >= p.f_in) continue;
            acc = fma(w[c * 9 + dt * 3 + df], float(x[(size_t(ti) * p.f_in + fi) * p.ch + c]), acc);
        }
    }
    y[o] = half(acc);
}

// -------------------------------------------------------------------------------------------------
// GPU-resident autoregressive decoder kernels (parameterized for any D, q_heads,
// kv_heads, HD in {64, 96, 128, 160}, vocab V).
// -------------------------------------------------------------------------------------------------

struct DecEmbedParams {
    int M;
    int D;
};

kernel void dec_embed(device const half *E [[buffer(0)]],
                      device const int *tokens [[buffer(1)]],
                      device float *x [[buffer(2)]],
                      device const DecState *st [[buffer(3)]],
                      constant DecEmbedParams &p [[buffer(4)]],
                      uint i [[thread_position_in_grid]])
{
    if (st->done != 0) return;
    const int total = p.M * p.D;
    if (int(i) >= total) return;
    const int row = int(i) / p.D;
    const int d = int(i) % p.D;
    const int tok = tokens[st->pos - (p.M - 1) + row];
    x[i] = float(E[size_t(tok) * p.D + d]);
}

struct DecAttnParams {
    int M;
    int qHeads;
    int kvHeads;
    int qkvStride;
    int kOff;
    int vOff;
    int S;       // cross-attention key count
    float eps;
};

template <int HD>
kernel void dec_prep(device half *qkv [[buffer(0)]],
                     device const float *qw [[buffer(1)]],
                     device const float *kw [[buffer(2)]],
                     device const float *cosT [[buffer(3)]],
                     device const float *sinT [[buffer(4)]],
                     device half *cacheK [[buffer(5)]],
                     device half *cacheV [[buffer(6)]],
                     device const DecState *st [[buffer(7)]],
                     constant DecAttnParams &p [[buffer(8)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]])
{
    if (st->done != 0) return;
    constexpr int PER = HD / 32;
    threadgroup float t[HD];
    const int h = int(tg.x), row = int(tg.y);
    const int pos = st->pos - (p.M - 1) + row;
    const bool isQ = h < p.qHeads;
    device half *base = qkv + size_t(row) * p.qkvStride;
    device half *v = base + (isQ ? (h * HD) : (p.kOff + (h - p.qHeads) * HD));
    float x[PER];
    norm_rope_head<HD>(v, isQ ? qw : kw, cosT, sinT, pos, true, p.eps, lane, t, x);
    if (isQ) {
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) v[lane + 32 * i] = half(x[i]);
    } else {
        const int kvh = h - p.qHeads;
        device half *ck = cacheK + (size_t(kvh) * st->maxLen + pos) * HD;
        device half *cv = cacheV + (size_t(kvh) * st->maxLen + pos) * HD;
        device const half *vv = base + p.vOff + kvh * HD;
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) {
            const int d = int(lane) + 32 * i;
            ck[d] = half(x[i]);
            cv[d] = vv[d];
        }
    }
}

constant int DA_SG = 32;

// 32-simdgroup split-KV online-softmax attention for one query head.
// Optionally folds one extra current-step (k_cur, v_cur) held in threadgroup memory
// so `dec_self_attn_one` needs no device fence and has zero concurrent cache writers.
template <int HD, bool HAS_CUR>
inline float attend_dec(threadgroup const float *q,
                        device const half *K,
                        device const half *V,
                        int stride,
                        int nkeys,
                        threadgroup const half *k_cur,
                        threadgroup const half *v_cur,
                        uint tid,
                        uint lane,
                        uint sg,
                        threadgroup float *red)
{
    constexpr int PER = HD / 32;
    float qv[PER];
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) qv[i] = q[lane + 32 * i];

    float m = -1e30f;
    float l = 0.0f;
    float o[PER];
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) o[i] = 0.0f;

    if (nkeys > 0) {
        if (HD == 128) {
            const float4 q4 = *(threadgroup const float4 *)(q + lane * 4);
            float4 o4 = float4(0.0f);
            for (int j0 = int(sg) * 4; j0 < nkeys; j0 += DA_SG * 4) {
                float s[4];
                half4 v4[4];
                _Pragma("unroll")
                for (int u = 0; u < 4; ++u) {
                    const int j = min(j0 + u, nkeys - 1);
                    s[u] = dot(float4(*(device const half4 *)(K + size_t(j) * stride + lane * 4)), q4);
                    v4[u] = *(device const half4 *)(V + size_t(j) * stride + lane * 4);
                }
                _Pragma("unroll")
                for (int u = 0; u < 4; ++u) s[u] = (j0 + u < nkeys) ? simd_sum(s[u]) : -1e30f;
                const float mn = max(m, max(max(s[0], s[1]), max(s[2], s[3])));
                const float corr = exp(m - mn);
                l *= corr;
                o4 *= corr;
                _Pragma("unroll")
                for (int u = 0; u < 4; ++u) {
                    const float pk = (j0 + u < nkeys) ? exp(s[u] - mn) : 0.0f;
                    l += pk;
                    o4 = fma(float4(pk), float4(v4[u]), o4);
                }
                m = mn;
            }
            if (HAS_CUR && sg == 0) {
                const float sc = simd_sum(dot(float4(*(threadgroup const half4 *)(k_cur + lane * 4)), q4));
                const float mn = max(m, sc);
                const float corr = exp(m - mn);
                const float pk = exp(sc - mn);
                l = fma(l, corr, pk);
                o4 = fma(float4(pk), float4(*(threadgroup const half4 *)(v_cur + lane * 4)), o4 * corr);
                m = mn;
            }
            threadgroup float *rm = red + DA_SG * HD;
            threadgroup float *rl = rm + DA_SG;
            *(threadgroup float4 *)(red + sg * HD + lane * 4) = o4;
            if (lane == 0) { rm[sg] = m; rl[sg] = l; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(tid) >= HD) return 0.0f;
            float M = -1e30f;
            for (int g = 0; g < DA_SG; ++g) M = max(M, rm[g]);
            float acc = 0.0f, L = 0.0f;
            for (int g = 0; g < DA_SG; ++g) {
                const float w = exp(rm[g] - M);
                acc = fma(w, red[g * HD + tid], acc);
                L = fma(w, rl[g], L);
            }
            return (L > 0.0f) ? (acc / L) : 0.0f;
        }
        for (int j0 = int(sg) * 4; j0 < nkeys; j0 += DA_SG * 4) {
            float s[4];
            half vv[4][PER];
            _Pragma("unroll")
            for (int u = 0; u < 4; ++u) {
                const int j = min(j0 + u, nkeys - 1);
                device const half *kr = K + size_t(j) * stride;
                device const half *vr = V + size_t(j) * stride;
                float acc = 0.0f;
                _Pragma("unroll")
                for (int i = 0; i < PER; ++i) {
                    const int d = int(lane) + 32 * i;
                    acc = fma(float(kr[d]), qv[i], acc);
                    vv[u][i] = vr[d];
                }
                s[u] = acc;
            }
            _Pragma("unroll")
            for (int u = 0; u < 4; ++u) s[u] = (j0 + u < nkeys) ? simd_sum(s[u]) : -1e30f;
            const float mn = max(m, max(max(s[0], s[1]), max(s[2], s[3])));
            const float corr = exp(m - mn);
            l *= corr;
            _Pragma("unroll")
            for (int i = 0; i < PER; ++i) o[i] *= corr;
            _Pragma("unroll")
            for (int u = 0; u < 4; ++u) {
                const float pk = (j0 + u < nkeys) ? exp(s[u] - mn) : 0.0f;
                l += pk;
                _Pragma("unroll")
                for (int i = 0; i < PER; ++i) o[i] = fma(pk, float(vv[u][i]), o[i]);
            }
            m = mn;
        }
    }

    // Fold current position directly from threadgroup scratch in simdgroup 0.
    if (HAS_CUR && sg == 0) {
        float acc = 0.0f;
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) acc = fma(float(k_cur[lane + 32 * i]), qv[i], acc);
        const float sc = simd_sum(acc);
        const float mn = max(m, sc);
        const float corr = exp(m - mn);
        const float pk = exp(sc - mn);
        l = fma(l, corr, pk);
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) o[i] = fma(pk, float(v_cur[lane + 32 * i]), o[i] * corr);
        m = mn;
    }

    threadgroup float *rm = red + DA_SG * HD;
    threadgroup float *rl = rm + DA_SG;
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) red[sg * HD + lane + 32 * i] = o[i];
    if (lane == 0) { rm[sg] = m; rl[sg] = l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) >= HD) return 0.0f;
    float M = -1e30f;
    for (int g = 0; g < DA_SG; ++g) M = max(M, rm[g]);
    float acc = 0.0f, L = 0.0f;
    for (int g = 0; g < DA_SG; ++g) {
        const float w = exp(rm[g] - M);
        acc = fma(w, red[g * HD + tid], acc);
        L = fma(w, rl[g], L);
    }
    return (L > 0.0f) ? (acc / L) : 0.0f;
}

template <int HD>
kernel void dec_self_attn(device const half *qkv [[buffer(0)]],
                          device const half *cacheK [[buffer(1)]],
                          device const half *cacheV [[buffer(2)]],
                          device half *out [[buffer(3)]],
                          device const DecState *st [[buffer(4)]],
                          constant DecAttnParams &p [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done != 0) return;
    alignas(16) threadgroup float q[HD];
    alignas(16) threadgroup float red[DA_SG * (HD + 2)];
    const int h = int(tg.x), row = int(tg.y);
    const int pos = st->pos - (p.M - 1) + row;
    const int D = p.qHeads * HD;
    if (int(tid) < HD) {
        q[tid] = float(qkv[size_t(row) * p.qkvStride + h * HD + tid]) * rsqrt(float(HD));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int group = p.qHeads / p.kvHeads;
    const int kvh = h / group;
    const size_t kvo = size_t(kvh) * st->maxLen * HD;
    const float o = attend_dec<HD, false>(
        q, cacheK + kvo, cacheV + kvo, HD, pos + 1,
        static_cast<threadgroup const half *>(nullptr),
        static_cast<threadgroup const half *>(nullptr),
        tid, lane, sg, red);
    if (int(tid) < HD) out[size_t(row) * D + h * HD + tid] = half(o);
}

// Fused 1-token self-attention: norm+rope Q, norm+rope K -> k_cur (and single-writer
// store to cacheK), copy V -> v_cur (and single-writer store to cacheV), then attend
// past [0..pos) from cache + current pos from threadgroup memory (no device fence).
template <int HD>
kernel void dec_self_attn_one(device const half *qkv [[buffer(0)]],
                              device const float *qw [[buffer(1)]],
                              device const float *kw [[buffer(2)]],
                              device const float *cosT [[buffer(3)]],
                              device const float *sinT [[buffer(4)]],
                              device half *cacheK [[buffer(5)]],
                              device half *cacheV [[buffer(6)]],
                              device const DecState *st [[buffer(7)]],
                              constant DecAttnParams &p [[buffer(8)]],
                              device half *out [[buffer(9)]],
                              uint h [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done != 0) return;
    constexpr int PER = HD / 32;
    alignas(16) threadgroup float q[HD];
    threadgroup float tq[HD], tk[HD];
    alignas(16) threadgroup half k_cur[HD];
    alignas(16) threadgroup half v_cur[HD];
    alignas(16) threadgroup float red[DA_SG * (HD + 2)];
    const int pos = st->pos;
    const int group = p.qHeads / p.kvHeads;
    const int kvh = int(h) / group;
    const bool is_writer = (int(h) % group) == 0;
    const size_t kvo = size_t(kvh) * st->maxLen * HD;
    device half *ck = cacheK + kvo;
    device half *cv = cacheV + kvo;
    float x[PER];
    if (sg == 0) {
        norm_rope_head<HD>(qkv + h * HD, qw, cosT, sinT, pos, true, p.eps, lane, tq, x);
        const float sc = rsqrt(float(HD));
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) q[lane + 32 * i] = x[i] * sc;
    } else if (sg == 1) {
        norm_rope_head<HD>(qkv + p.kOff + kvh * HD, kw, cosT, sinT, pos, true, p.eps, lane, tk, x);
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) {
            const int d = int(lane) + 32 * i;
            const half hv = half(x[i]);
            k_cur[d] = hv;
            if (is_writer) ck[size_t(pos) * HD + d] = hv;
        }
    } else if (sg == 2) {
        device const half *vv = qkv + p.vOff + kvh * HD;
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) {
            const int d = int(lane) + 32 * i;
            const half hv = vv[d];
            v_cur[d] = hv;
            if (is_writer) cv[size_t(pos) * HD + d] = hv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float o = attend_dec<HD, true>(q, ck, cv, HD, pos, k_cur, v_cur, tid, lane, sg, red);
    if (int(tid) < HD) out[h * HD + tid] = half(o);
}

template <int HD>
kernel void dec_cross_attn(device const half *qin [[buffer(0)]],
                           device const float *qw [[buffer(1)]],
                           device const half *kv [[buffer(2)]],
                           device half *out [[buffer(3)]],
                           device const DecState *st [[buffer(4)]],
                           constant DecAttnParams &p [[buffer(5)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done != 0) return;
    constexpr int PER = HD / 32;
    alignas(16) threadgroup float q[HD];
    alignas(16) threadgroup float red[DA_SG * (HD + 2)];
    const int h = int(tg.x), row = int(tg.y);
    const int D = p.qHeads * HD;
    if (sg == 0) {
        float x[PER];
        float ss = 0.0f;
        device const half *qr = qin + size_t(row) * D + h * HD;
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) {
            x[i] = float(qr[lane + 32 * i]);
            ss += x[i] * x[i];
        }
        const float r = rsqrt(simd_sum(ss) / float(HD) + p.eps) * rsqrt(float(HD));
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) {
            const int d = int(lane) + 32 * i;
            q[d] = x[i] * r * qw[d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float o = attend_dec<HD, false>(
        q, kv + h * HD, kv + D + h * HD, 2 * D, p.S,
        static_cast<threadgroup const half *>(nullptr),
        static_cast<threadgroup const half *>(nullptr),
        tid, lane, sg, red);
    if (int(tid) < HD) out[size_t(row) * D + h * HD + tid] = half(o);
}

#define INST_DEC_ATTN(HD, SFX) \
    template [[host_name("dec_prep" SFX)]] kernel void dec_prep<HD>(device half *, device const float *, device const float *, device const float *, device const float *, device half *, device half *, device const DecState *, constant DecAttnParams &, uint2, uint); \
    template [[host_name("dec_self_attn" SFX)]] kernel void dec_self_attn<HD>(device const half *, device const half *, device const half *, device half *, device const DecState *, constant DecAttnParams &, uint2, uint, uint, uint); \
    template [[host_name("dec_self_attn_one" SFX)]] kernel void dec_self_attn_one<HD>(device const half *, device const float *, device const float *, device const float *, device const float *, device half *, device half *, device const DecState *, constant DecAttnParams &, device half *, uint, uint, uint, uint); \
    template [[host_name("dec_cross_attn" SFX)]] kernel void dec_cross_attn<HD>(device const half *, device const float *, device const half *, device half *, device const DecState *, constant DecAttnParams &, uint2, uint, uint, uint);

INST_DEC_ATTN(64,  "64")
INST_DEC_ATTN(96,  "96")
INST_DEC_ATTN(128, "128")
INST_DEC_ATTN(160, "160")
#undef INST_DEC_ATTN

// Greedy argmax (lowest id wins ties, fast-math-safe sentinel), EOS/maxLen stop,
// and next-token embedding lookup into fp32 residual `x` for arbitrary decoder width D.
struct DecNextParams {
    int V;
    int D;
};

kernel void dec_next(device const float *logits [[buffer(0)]],
                     device int *tokens [[buffer(1)]],
                     device DecState *st [[buffer(2)]],
                     constant DecNextParams &p [[buffer(3)]],
                     device const half *E [[buffer(4)]],
                     device float *x [[buffer(5)]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done != 0) return;
    threadgroup float bv[32];
    threadgroup int bi[32];
    threadgroup int out_state[2]; // [0] = next token, [1] = finished flag
    const int pos = st->pos;
    float best = -3.40282347e+38f;
    int idx = 0;
    bool have = false;
    for (int i = int(tid); i < p.V; i += 1024) {
        const float v = logits[i];
        if (!have || v > best) { best = v; idx = i; have = true; }
    }
    if (!have) { best = -3.40282347e+38f; idx = p.V; }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best, off);
        const int oi = simd_shuffle_down(idx, off);
        if (oi < p.V && (idx >= p.V || ov > best || (ov == best && oi < idx))) {
            best = ov;
            idx = oi;
        }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float gb = bv[0];
        int gi = bi[0];
        for (int s = 1; s < 32; ++s) {
            if (bi[s] < p.V && (gi >= p.V || bv[s] > gb || (bv[s] == gb && bi[s] < gi))) {
                gb = bv[s];
                gi = bi[s];
            }
        }
        if (gi >= p.V) gi = 0;
        tokens[pos + 1] = gi;
        out_state[0] = gi;
        out_state[1] = (gi == st->eos || pos + 2 >= st->maxLen) ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (out_state[1] != 0) {
        if (tid == 0) st->done = 1;
        return;
    }
    const int next = out_state[0];
    for (int i = int(tid); i < p.D; i += 1024) {
        x[i] = float(E[size_t(next) * p.D + i]);
    }
    if (tid == 0) st->pos = pos + 1;
}
