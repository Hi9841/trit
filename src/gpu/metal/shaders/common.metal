// Trit shared Metal 3.1+ compute kernels for Apple Silicon (M1-M5, macOS 13+).
//
// Modeled on cohere-metal (MIT, Bradley Farquharson), generalized for arbitrary
// model dimensions, native GGML Q4_0/Q8_0 weights, t_valid frame masking, exact
// GELU epilogues, and race-free single-writer GQA KV updates.
//
// Function constants (0, 1, 5 shared with gemm_m4.metal; 8 is G_CONST here, HAS_SCALE in gemm_m4.metal):
//   0: EPI        - epilogue selector (see EPI_* constants below)
//   1: HAS_BIAS   - add per-column fp32 bias vector
//   2: GATED      - early-return when DecState::done != 0 (decoder lookahead)
//   4: NORM       - fuse RMSNorm of fp32 residual input into gemv_*
//   5: MASK_VALID - zero output rows with m >= p.valid_rows in gemm
//   6: TG_CACHE   - cache normalized half4 activations + group sums in threadgroup memory (gemv_q4)
//   7: SKIP_INV   - omit RMSNorm 1/rms factor on EPI_ARGMAX (monotonic positive scale)
//   8: G_CONST    - compile-time K/32 group count for loop unrolling in gemv_q4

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
constant bool TG_CACHE [[function_constant(6)]];
constant bool TG_CACHE_ = is_function_constant_defined(TG_CACHE) ? TG_CACHE : false;
constant bool SKIP_INV [[function_constant(7)]];
constant bool SKIP_INV_ = is_function_constant_defined(SKIP_INV) ? SKIP_INV : false;
constant int G_CONST [[function_constant(8)]];
constant int G_CONST_ = is_function_constant_defined(G_CONST) ? G_CONST : 0;

// EPI_STORE = 0 is the default branch in epilogue writers.
constant int EPI_SWIGLU = 1;
constant int EPI_GLU = 2;
constant int EPI_SILU = 3;
constant int EPI_RESIDUAL = 4;
constant int EPI_FLOAT = 5;
constant int EPI_RELU_FLOAT = 6;
constant int EPI_GELU_EXACT_FLOAT = 7;
constant int EPI_GELU_EXACT_HALF = 8;
constant int EPI_ARGMAX = 9;

constant float NEG_MAX = -3.40282347e+38f;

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

struct ArgmaxPair {
    float val;
    int idx;
};

struct DispatchIndirectArgs {
    uint x;
    uint y;
    uint z;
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
// Normalization: single-read vectorized RMSNorm (64-thread fast path for D=768 / D=1280,
// vectorized/scalar fallback for arbitrary D) and LayerNorm over fp32 rows -> fp16 rows.
// -------------------------------------------------------------------------------------------------

struct NormParams {
    int D;
    float eps;
};

template <int Vectors>
kernel void rmsnorm_rows_t(device const float *x [[buffer(0)]],
                           device const float *w [[buffer(1)]],
                           device half *y [[buffer(2)]],
                           constant NormParams &p [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tpg [[threads_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]])
{
    device const float *xr = x + size_t(row) * p.D;
    device half *yr = y + size_t(row) * p.D;
    if ((p.D & 3) == 0) {
        const int D4 = p.D >> 2;
        device const float4 *xr4 = (device const float4 *)xr;
        device const float4 *w4 = (device const float4 *)w;
        device half4 *yr4 = (device half4 *)yr;
        if (tpg == 64 && D4 == 64 * Vectors) {
            threadgroup float part[2];
            float4 xv[Vectors];
            float ss = 0.0f;
            _Pragma("unroll")
            for (int i = 0; i < Vectors; ++i) {
                xv[i] = xr4[tid + 64 * i];
                ss += dot(xv[i], xv[i]);
            }
            ss = simd_sum(ss);
            if (lane == 0) part[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float r = rsqrt((part[0] + part[1]) / float(p.D) + p.eps);
            _Pragma("unroll")
            for (int i = 0; i < Vectors; ++i) {
                const int idx = int(tid) + 64 * i;
                yr4[idx] = half4(xv[i] * (r * w4[idx]));
            }
            return;
        }
        threadgroup float part[32];
        float ss = 0.0f;
        for (int i = int(tid); i < D4; i += int(tpg)) {
            const float4 v = xr4[i];
            ss += dot(v, v);
        }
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
        for (int i = int(tid); i < D4; i += int(tpg)) yr4[i] = half4(xr4[i] * (r * w4[i]));
        return;
    }
    threadgroup float part[32];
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
    for (int i = int(tid); i < p.D; i += int(tpg)) yr[i] = half(xr[i] * r * w[i]);
}

template [[host_name("rmsnorm_rows")]] kernel void rmsnorm_rows_t<3>(
    device const float *, device const float *, device half *, constant NormParams &, uint, uint, uint, uint, uint);
template [[host_name("rmsnorm_rows1280")]] kernel void rmsnorm_rows_t<5>(
    device const float *, device const float *, device half *, constant NormParams &, uint, uint, uint, uint, uint);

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
// RMSNorm (NORM), TG activation cache (TG_CACHE), SKIP_INV, EPI_ARGMAX,
// paired SwiGLU (EPI_SWIGLU), residual add (EPI_RESIDUAL), fp32 output (EPI_FLOAT),
// bias (HAS_BIAS), GPU done-flag gating (GATED), and sub-simdgroup LANES (8, 16, 32).
// -------------------------------------------------------------------------------------------------

struct GemvParams {
    int N;
    int K;
    int M;       // active rows this step (<= NV)
    float scale; // EPI_RESIDUAL multiplier
    float eps;   // NORM epsilon
    int pad[3];
};

template <int LANES>
inline float lane_sum(float v) {
    if (LANES == 32) return simd_sum(v);
    if (LANES >= 16) v += simd_shuffle_xor(v, 8);
    if (LANES >= 8)  v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

template <int GV_ROWS, int NV, int LANES = 32>
inline void gemv_store(thread float (&acc)[GV_ROWS][NV],
                       thread float (&acc2)[GV_ROWS][NV],
                       thread float (&ss)[NV],
                       device const float *bias,
                       device void *out,
                       constant GemvParams &p,
                       int M,
                       int row0,
                       uint lane,
                       uint slane,
                       uint sg,
                       uint nsg,
                       uint tg,
                       threadgroup ArgmaxPair *tgArg,
                       float invPre = -1.0f)
{
    if (EPI_ == EPI_ARGMAX) {
        const float inv = SKIP_INV_
            ? 1.0f
            : ((invPre >= 0.0f) ? invPre : (NORM_ ? rsqrt(lane_sum<LANES>(ss[0]) / float(p.K) + p.eps) : 1.0f));
        float best = NEG_MAX;
        int bestIdx = 0x7FFFFFFF;
        _Pragma("unroll")
        for (int r = 0; r < GV_ROWS; ++r) {
            float a = lane_sum<LANES>(acc[r][0]) * inv;
            const int n = row0 + r;
            if (slane == 0 && n < p.N) {
                if (HAS_BIAS_) a += bias[n];
                if (bestIdx >= p.N || a > best || (a == best && n < bestIdx)) { best = a; bestIdx = n; }
            }
        }
        for (int off = 16; off >= LANES; off >>= 1) {
            const float ov = simd_shuffle_down(best, off);
            const int oi = simd_shuffle_down(bestIdx, off);
            if (oi < p.N && (bestIdx >= p.N || ov > best || (ov == best && oi < bestIdx))) {
                best = ov;
                bestIdx = oi;
            }
        }
        if (nsg == 1) {
            if (lane == 0) ((device ArgmaxPair *)out)[tg] = { best, bestIdx };
            return;
        }
        if (lane == 0) tgArg[sg] = { best, bestIdx };
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float v = (lane < nsg) ? tgArg[lane].val : NEG_MAX;
            int idx = (lane < nsg) ? tgArg[lane].idx : 0x7FFFFFFF;
            _Pragma("unroll")
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(v, off);
                const int oi = simd_shuffle_down(idx, off);
                if (oi < p.N && (idx >= p.N || ov > v || (ov == v && oi < idx))) {
                    v = ov;
                    idx = oi;
                }
            }
            if (lane == 0) ((device ArgmaxPair *)out)[tg] = { v, idx };
        }
        return;
    }

    const bool paired = (EPI_ == EPI_SWIGLU);
    for (int v = 0; v < NV; ++v) {
        if (v >= M) break;
        const float inv = (invPre >= 0.0f)
            ? invPre
            : (NORM_ ? rsqrt(lane_sum<LANES>(ss[v]) / float(p.K) + p.eps) : 1.0f);
        _Pragma("unroll")
        for (int r = 0; r < GV_ROWS; ++r) {
            const int n = row0 + r;
            float a = lane_sum<LANES>(acc[r][v]) * inv;
            float b = paired ? lane_sum<LANES>(acc2[r][v]) * inv : 0.0f;
            if (slane != 0 || n >= p.N) continue;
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

inline float q4_dot(uint4 w, thread const float4 *xv) {
    const uchar4 b0 = as_type<uchar4>(w.x);
    const uchar4 b1 = as_type<uchar4>(w.y);
    const uchar4 b2 = as_type<uchar4>(w.z);
    const uchar4 b3 = as_type<uchar4>(w.w);
    return dot(float4(b0 & 15), xv[0]) + dot(float4(b1 & 15), xv[1])
         + dot(float4(b2 & 15), xv[2]) + dot(float4(b3 & 15), xv[3])
         + dot(float4(b0 & 0xF0), xv[4]) + dot(float4(b1 & 0xF0), xv[5])
         + dot(float4(b2 & 0xF0), xv[6]) + dot(float4(b3 & 0xF0), xv[7]);
}

inline float q4_dot_half4(uint4 w, thread const half4 *xh) {
    const uchar4 l0 = as_type<uchar4>(w.x & 0x0F0F0F0Fu);
    const uchar4 l1 = as_type<uchar4>(w.y & 0x0F0F0F0Fu);
    const uchar4 l2 = as_type<uchar4>(w.z & 0x0F0F0F0Fu);
    const uchar4 l3 = as_type<uchar4>(w.w & 0x0F0F0F0Fu);
    const uchar4 h0 = as_type<uchar4>(w.x & 0xF0F0F0F0u);
    const uchar4 h1 = as_type<uchar4>(w.y & 0xF0F0F0F0u);
    const uchar4 h2 = as_type<uchar4>(w.z & 0xF0F0F0F0u);
    const uchar4 h3 = as_type<uchar4>(w.w & 0xF0F0F0F0u);
    half4 s0 = half4(l0) * xh[0];
    half4 s1 = half4(h0) * xh[4];
    s0 = fma(half4(l1), xh[1], s0);
    s1 = fma(half4(h1), xh[5], s1);
    s0 = fma(half4(l2), xh[2], s0);
    s1 = fma(half4(h2), xh[6], s1);
    s0 = fma(half4(l3), xh[3], s0);
    s1 = fma(half4(h3), xh[7], s1);
    const float4 f = float4(s0) + float4(s1);
    return (f.x + f.y) + (f.z + f.w);
}

template <bool IS_Q4_0, int GV_ROWS>
inline void q4_accum_group(device const uint4 *W,
                           device const void *scales_raw,
                           device const void *xin,
                           device const float *normW,
                           threadgroup const half4 *xs4,
                           threadgroup const float *xsum_tg,
                           int G,
                           int N,
                           int row0,
                           int g,
                           bool paired,
                           bool needNormSS,
                           thread float (&acc)[GV_ROWS],
                           thread float (&acc2)[GV_ROWS],
                           thread float &ss0)
{
    half4 xh[8];
    float xsum;
    if (TG_CACHE_) {
        _Pragma("unroll")
        for (int i = 0; i < 8; ++i) xh[i] = xs4[i * (G + 1) + g];
        xsum = xsum_tg[g];
    } else if (NORM_) {
        device const float4 *xf = (device const float4 *)((device const float *)xin + size_t(g) * 32);
        device const float4 *nw = (device const float4 *)(normW + size_t(g) * 32);
        float4 xs = 0.0f;
        _Pragma("unroll")
        for (int i = 0; i < 8; ++i) {
            float4 v = xf[i];
            if (needNormSS) ss0 += dot(v, v);
            v *= nw[i];
            xs += v;
            xh[i] = half4(i >= 4 ? (v * 0.0625f) : v);
        }
        xsum = (xs.x + xs.y) + (xs.z + xs.w);
    } else {
        device const half4 *xp = (device const half4 *)((device const half *)xin + size_t(g) * 32);
        float4 xs = 0.0f;
        _Pragma("unroll")
        for (int i = 0; i < 8; ++i) {
            xh[i] = xp[i];
            xs += float4(xh[i]);
            if (i >= 4) xh[i] *= half(0.0625f);
        }
        xsum = (xs.x + xs.y) + (xs.z + xs.w);
    }

    uint4 wg[GV_ROWS], wu[GV_ROWS];
    if (IS_Q4_0) {
        device const half *sc = (device const half *)scales_raw;
        half sg_v[GV_ROWS], su_v[GV_ROWS];
        _Pragma("unroll")
        for (int r = 0; r < GV_ROWS; ++r) {
            if (row0 + r < N) {
                const size_t idx = size_t(row0 + r) * G + g;
                wg[r] = W[idx];
                sg_v[r] = sc[idx];
                if (paired) {
                    const size_t idx2 = size_t(row0 + r + N) * G + g;
                    wu[r] = W[idx2];
                    su_v[r] = sc[idx2];
                }
            }
        }
        const float xsum8 = -8.0f * xsum;
        _Pragma("unroll")
        for (int r = 0; r < GV_ROWS; ++r) {
            if (row0 + r < N) {
                acc[r] += float(sg_v[r]) * (q4_dot_half4(wg[r], xh) + xsum8);
                if (paired) {
                    acc2[r] += float(su_v[r]) * (q4_dot_half4(wu[r], xh) + xsum8);
                }
            }
        }
    } else {
        device const half2 *sm = (device const half2 *)scales_raw;
        half2 mg[GV_ROWS], mu[GV_ROWS];
        _Pragma("unroll")
        for (int r = 0; r < GV_ROWS; ++r) {
            if (row0 + r < N) {
                const size_t idx = size_t(row0 + r) * G + g;
                wg[r] = W[idx];
                mg[r] = sm[idx];
                if (paired) {
                    const size_t idx2 = size_t(row0 + r + N) * G + g;
                    wu[r] = W[idx2];
                    mu[r] = sm[idx2];
                }
            }
        }
        _Pragma("unroll")
        for (int r = 0; r < GV_ROWS; ++r) {
            if (row0 + r < N) {
                const float2 m = float2(mg[r]);
                acc[r] += fma(m.x, q4_dot_half4(wg[r], xh), m.y * xsum);
                if (paired) {
                    const float2 m2 = float2(mu[r]);
                    acc2[r] += fma(m2.x, q4_dot_half4(wu[r], xh), m2.y * xsum);
                }
            }
        }
    }
}

// Unified 4-bit group-32 GEMV for both 4-bit affine (`IS_Q4_0 = false`, half2(scale, offset))
// and native GGML Q4_0 (`IS_Q4_0 = true`, half scale with -8 zero point).
template <bool IS_Q4_0, int GV_ROWS, int NV, int LANES = 32>
kernel void gemv_q4(device const uint4 *W [[buffer(0)]],
                    device const void *xin [[buffer(1)]],
                    device const void *scales_raw [[buffer(2)]],
                    device void *out [[buffer(3)]],
                    constant GemvParams &p [[buffer(4)]],
                    device const DecState *st [[buffer(5)]],
                    device const float *normW [[buffer(6)]],
                    device const float *bias [[buffer(7)]],
                    threadgroup float *tgBuf [[threadgroup(0)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint nsg [[simdgroups_per_threadgroup]])
{
    if (skip_step(st)) return;
    threadgroup ArgmaxPair tgArg[8];
    constexpr int SUBS = 32 / LANES;
    const bool paired = (EPI_ == EPI_SWIGLU);
    const uint sub = lane / LANES;
    const uint slane = lane % LANES;
    const int row0 = int((tg * nsg + sg) * SUBS + sub) * GV_ROWS;
    if (row0 >= p.N && EPI_ != EPI_ARGMAX && !TG_CACHE_) return;
    const bool activeRow = (row0 < p.N);
    const int G = (G_CONST_ > 0) ? G_CONST_ : (p.K / 32);
    const int K = G * 32;
    const int M = (NV == 1) ? 1 : p.M;
    float acc[GV_ROWS][NV], acc2[GV_ROWS][NV], ss[NV];
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        for (int r = 0; r < GV_ROWS; ++r) { acc[r][v] = 0.0f; acc2[r][v] = 0.0f; }
    }
    const bool needNormSS = NORM_ && !(EPI_ == EPI_ARGMAX && SKIP_INV_);

    if (NV == 1) {
        float invPre = -1.0f;
        threadgroup half4 *xs4 = (threadgroup half4 *)tgBuf;
        threadgroup float *xsum_tg = tgBuf + 16 * (G + 1);
        threadgroup float *tg_part = xsum_tg + G;
        if (TG_CACHE_) {
            const uint tid = sg * 32 + lane;
            const uint tpg = nsg * 32;
            float ss_loc = 0.0f;
            for (int i = int(tid) * 4; i < K; i += int(tpg) * 4) {
                float4 v;
                if (NORM_) {
                    v = *(device const float4 *)((device const float *)xin + i);
                    if (needNormSS) ss_loc += dot(v, v);
                    v *= *(device const float4 *)(normW + i);
                } else {
                    v = float4(*(device const half4 *)((device const half *)xin + i));
                }
                float xsum4 = (v.x + v.y) + (v.z + v.w);
                xsum4 += simd_shuffle_xor(xsum4, 4);
                xsum4 += simd_shuffle_xor(xsum4, 2);
                xsum4 += simd_shuffle_xor(xsum4, 1);
                if ((lane & 7) == 0) xsum_tg[i >> 5] = xsum4;
                if (lane & 4) v *= 0.0625f;
                xs4[(lane & 7) * (G + 1) + (i >> 5)] = half4(v);
            }
            if (needNormSS) {
                ss_loc = simd_sum(ss_loc);
                if (lane == 0) tg_part[sg] = ss_loc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (needNormSS) {
                float s = (lane < nsg) ? tg_part[lane] : 0.0f;
                s = simd_sum(s);
                invPre = rsqrt(s / float(K) + p.eps);
            } else {
                invPre = 1.0f;
            }
        }
        if (activeRow) {
            float a[GV_ROWS], a2[GV_ROWS];
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) { a[r] = 0.0f; a2[r] = 0.0f; }
            float ss0 = 0.0f;
            const int nIter = (G_CONST_ > 0 && (G_CONST_ % LANES) == 0) ? (G_CONST_ / LANES) : 0;
            if (nIter > 0) {
                _Pragma("unroll")
                for (int it = 0; it < nIter; ++it) {
                    q4_accum_group<IS_Q4_0, GV_ROWS>(
                        W, scales_raw, xin, normW, xs4, xsum_tg, G, p.N, row0,
                        it * LANES + int(slane), paired, needNormSS, a, a2, ss0);
                }
            } else {
                for (int g = int(slane); g < G; g += LANES) {
                    q4_accum_group<IS_Q4_0, GV_ROWS>(
                        W, scales_raw, xin, normW, xs4, xsum_tg, G, p.N, row0,
                        g, paired, needNormSS, a, a2, ss0);
                }
            }
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) { acc[r][0] = a[r]; acc2[r][0] = a2[r]; }
            ss[0] = ss0;
        }
        gemv_store<GV_ROWS, NV, LANES>(
            acc, acc2, ss, bias, out, p, M, row0, lane, slane, sg, nsg, tg, tgArg, invPre);
    } else {
        // Multi-row prompt step: load weights once outside the token loop.
        for (int g = int(slane); g < G; g += LANES) {
            float4 nw[8];
            if (NORM_) {
                device const float4 *nwp = (device const float4 *)(normW + size_t(g) * 32);
                _Pragma("unroll")
                for (int i = 0; i < 8; ++i) nw[i] = nwp[i];
            }
            uint4 wg[GV_ROWS], wu[GV_ROWS];
            float2 mg[GV_ROWS], mu[GV_ROWS];
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r < p.N) {
                    const size_t idx = size_t(row0 + r) * G + g;
                    wg[r] = W[idx];
                    if (IS_Q4_0) {
                        const float s = float(((device const half *)scales_raw)[idx]);
                        mg[r] = float2(s, -8.0f * s);
                    } else {
                        mg[r] = float2(((device const half2 *)scales_raw)[idx]);
                    }
                    if (paired) {
                        const size_t idx2 = size_t(row0 + r + p.N) * G + g;
                        wu[r] = W[idx2];
                        if (IS_Q4_0) {
                            const float s2 = float(((device const half *)scales_raw)[idx2]);
                            mu[r] = float2(s2, -8.0f * s2);
                        } else {
                            mu[r] = float2(((device const half2 *)scales_raw)[idx2]);
                        }
                    }
                }
            }
            for (int v = 0; v < NV; ++v) {
                if (v >= M) break;
                float4 xv[8];
                const size_t off = size_t(v) * p.K + size_t(g) * 32;
                if (NORM_) {
                    device const float4 *xf = (device const float4 *)((device const float *)xin + off);
                    _Pragma("unroll")
                    for (int i = 0; i < 8; ++i) {
                        xv[i] = xf[i];
                        ss[v] += dot(xv[i], xv[i]);
                        xv[i] *= nw[i];
                    }
                } else {
                    device const half4 *xh = (device const half4 *)((device const half *)xin + off);
                    _Pragma("unroll")
                    for (int i = 0; i < 8; ++i) xv[i] = float4(xh[i]);
                }
                float4 xs4_v = 0.0f;
                _Pragma("unroll")
                for (int i = 0; i < 8; ++i) xs4_v += xv[i];
                const float xsum = (xs4_v.x + xs4_v.y) + (xs4_v.z + xs4_v.w);
                _Pragma("unroll")
                for (int i = 4; i < 8; ++i) xv[i] *= 0.0625f;
                _Pragma("unroll")
                for (int r = 0; r < GV_ROWS; ++r) {
                    if (row0 + r < p.N) {
                        acc[r][v] += fma(mg[r].x, q4_dot(wg[r], xv), mg[r].y * xsum);
                        if (paired) acc2[r][v] += fma(mu[r].x, q4_dot(wu[r], xv), mu[r].y * xsum);
                    }
                }
            }
        }
        gemv_store<GV_ROWS, NV, LANES>(
            acc, acc2, ss, bias, out, p, M, row0, lane, slane, sg, nsg, tg, tgArg);
    }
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
    threadgroup ArgmaxPair tgArg[8];
    const bool paired = (EPI_ == EPI_SWIGLU);
    const int row0 = int(tg * nsg + sg) * GV_ROWS;
    if (row0 >= p.N && EPI_ != EPI_ARGMAX) return;
    const int G = p.K / 32;
    const int M = (NV == 1) ? 1 : p.M;
    float acc[GV_ROWS][NV], acc2[GV_ROWS][NV], ss[NV];
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        for (int r = 0; r < GV_ROWS; ++r) { acc[r][v] = 0.0f; acc2[r][v] = 0.0f; }
    }
    const bool needNormSS = NORM_ && !(EPI_ == EPI_ARGMAX && SKIP_INV_);

    if (row0 < p.N) {
        if (NV == 1) {
            for (int g = int(lane); g < G; g += 32) {
                float4 xv[8];
                const size_t off = size_t(g) * 32;
                if (NORM_) {
                    device const float4 *xf = (device const float4 *)((device const float *)xin + off);
                    device const float4 *nw = (device const float4 *)(normW + off);
                    _Pragma("unroll")
                    for (int i = 0; i < 8; ++i) {
                        xv[i] = xf[i];
                        if (needNormSS) ss[0] += dot(xv[i], xv[i]);
                        xv[i] *= nw[i];
                    }
                } else {
                    device const half4 *xh = (device const half4 *)((device const half *)xin + off);
                    _Pragma("unroll")
                    for (int i = 0; i < 8; ++i) xv[i] = float4(xh[i]);
                }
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
                        if (half_ == 0) acc[r][0] += val; else acc2[r][0] += val;
                    }
                }
            }
        } else {
            for (int g = int(lane); g < G; g += 32) {
                float4 nw[8];
                if (NORM_) {
                    device const float4 *nwp = (device const float4 *)(normW + size_t(g) * 32);
                    _Pragma("unroll")
                    for (int i = 0; i < 8; ++i) nw[i] = nwp[i];
                }
                uint4 wg0[GV_ROWS], wg1[GV_ROWS], wu0[GV_ROWS], wu1[GV_ROWS];
                float sg_v[GV_ROWS], su_v[GV_ROWS];
                _Pragma("unroll")
                for (int r = 0; r < GV_ROWS; ++r) {
                    if (row0 + r < p.N) {
                        const size_t gidx = size_t(row0 + r) * G + g;
                        wg0[r] = W[gidx * 2];
                        wg1[r] = W[gidx * 2 + 1];
                        sg_v[r] = float(scales[gidx]);
                        if (paired) {
                            const size_t gidx2 = size_t(row0 + r + p.N) * G + g;
                            wu0[r] = W[gidx2 * 2];
                            wu1[r] = W[gidx2 * 2 + 1];
                            su_v[r] = float(scales[gidx2]);
                        }
                    }
                }
                for (int v = 0; v < NV; ++v) {
                    if (v >= M) break;
                    float4 xv[8];
                    const size_t off = size_t(v) * p.K + size_t(g) * 32;
                    if (NORM_) {
                        device const float4 *xf = (device const float4 *)((device const float *)xin + off);
                        _Pragma("unroll")
                        for (int i = 0; i < 8; ++i) {
                            xv[i] = xf[i];
                            ss[v] += dot(xv[i], xv[i]);
                            xv[i] *= nw[i];
                        }
                    } else {
                        device const half4 *xh = (device const half4 *)((device const half *)xin + off);
                        _Pragma("unroll")
                        for (int i = 0; i < 8; ++i) xv[i] = float4(xh[i]);
                    }
                    _Pragma("unroll")
                    for (int r = 0; r < GV_ROWS; ++r) {
                        if (row0 + r >= p.N) continue;
                        const float d = dot(float4(as_type<char4>(wg0[r].x)), xv[0])
                                      + dot(float4(as_type<char4>(wg0[r].y)), xv[1])
                                      + dot(float4(as_type<char4>(wg0[r].z)), xv[2])
                                      + dot(float4(as_type<char4>(wg0[r].w)), xv[3])
                                      + dot(float4(as_type<char4>(wg1[r].x)), xv[4])
                                      + dot(float4(as_type<char4>(wg1[r].y)), xv[5])
                                      + dot(float4(as_type<char4>(wg1[r].z)), xv[6])
                                      + dot(float4(as_type<char4>(wg1[r].w)), xv[7]);
                        acc[r][v] += sg_v[r] * d;
                        if (paired) {
                            const float d2 = dot(float4(as_type<char4>(wu0[r].x)), xv[0])
                                           + dot(float4(as_type<char4>(wu0[r].y)), xv[1])
                                           + dot(float4(as_type<char4>(wu0[r].z)), xv[2])
                                           + dot(float4(as_type<char4>(wu0[r].w)), xv[3])
                                           + dot(float4(as_type<char4>(wu1[r].x)), xv[4])
                                           + dot(float4(as_type<char4>(wu1[r].y)), xv[5])
                                           + dot(float4(as_type<char4>(wu1[r].z)), xv[6])
                                           + dot(float4(as_type<char4>(wu1[r].w)), xv[7]);
                            acc2[r][v] += su_v[r] * d2;
                        }
                    }
                }
            }
        }
    }
    gemv_store<GV_ROWS, NV, 32>(acc, acc2, ss, bias, out, p, M, row0, lane, lane, sg, nsg, tg, tgArg);
}

// Per-row symmetric int8 weights (K multiple of 16, float scale per row applied once after K-loop).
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
    threadgroup ArgmaxPair tgArg[8];
    const bool paired = (EPI_ == EPI_SWIGLU);
    const int row0 = int(tg * nsg + sg) * GV_ROWS;
    if (row0 >= p.N && EPI_ != EPI_ARGMAX) return;
    const int M = (NV == 1) ? 1 : p.M;
    float acc[GV_ROWS][NV], acc2[GV_ROWS][NV], ss[NV];
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        for (int r = 0; r < GV_ROWS; ++r) { acc[r][v] = 0.0f; acc2[r][v] = 0.0f; }
    }
    const bool needNormSS = NORM_ && !(EPI_ == EPI_ARGMAX && SKIP_INV_);

    if (row0 < p.N) {
        if (NV == 1) {
            for (int k = int(lane) * 16; k < p.K; k += 512) {
                float4 x0, x1, x2, x3;
                if (NORM_) {
                    device const float4 *xf = (device const float4 *)((device const float *)xin + k);
                    x0 = xf[0]; x1 = xf[1]; x2 = xf[2]; x3 = xf[3];
                    if (needNormSS) ss[0] += dot(x0, x0) + dot(x1, x1) + dot(x2, x2) + dot(x3, x3);
                    device const float4 *nw = (device const float4 *)(normW + k);
                    x0 *= nw[0]; x1 *= nw[1]; x2 *= nw[2]; x3 *= nw[3];
                } else {
                    device const half4 *xh = (device const half4 *)((device const half *)xin + k);
                    x0 = float4(xh[0]); x1 = float4(xh[1]); x2 = float4(xh[2]); x3 = float4(xh[3]);
                }
                _Pragma("unroll")
                for (int r = 0; r < GV_ROWS; ++r) {
                    if (row0 + r >= p.N) continue;
                    for (int half_ = 0; half_ < (paired ? 2 : 1); ++half_) {
                        const int row = row0 + r + half_ * p.N;
                        const uint4 w = *(device const uint4 *)(W + size_t(row) * p.K + k);
                        const float d = dot(float4(as_type<char4>(w.x)), x0)
                                      + dot(float4(as_type<char4>(w.y)), x1)
                                      + dot(float4(as_type<char4>(w.z)), x2)
                                      + dot(float4(as_type<char4>(w.w)), x3);
                        if (half_ == 0) acc[r][0] += d; else acc2[r][0] += d;
                    }
                }
            }
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r >= p.N) continue;
                acc[r][0] *= rowScale[row0 + r];
                if (paired) acc2[r][0] *= rowScale[row0 + r + p.N];
            }
        } else {
            for (int k = int(lane) * 16; k < p.K; k += 512) {
                float4 nw0, nw1, nw2, nw3;
                if (NORM_) {
                    device const float4 *nw = (device const float4 *)(normW + k);
                    nw0 = nw[0]; nw1 = nw[1]; nw2 = nw[2]; nw3 = nw[3];
                }
                uint4 wg[GV_ROWS], wu[GV_ROWS];
                _Pragma("unroll")
                for (int r = 0; r < GV_ROWS; ++r) {
                    if (row0 + r < p.N) {
                        const int row = row0 + r;
                        wg[r] = *(device const uint4 *)(W + size_t(row) * p.K + k);
                        if (paired) wu[r] = *(device const uint4 *)(W + size_t(row + p.N) * p.K + k);
                    }
                }
                for (int v = 0; v < NV; ++v) {
                    if (v >= M) break;
                    float4 x0, x1, x2, x3;
                    const size_t xoff = size_t(v) * p.K + k;
                    if (NORM_) {
                        device const float4 *xf = (device const float4 *)((device const float *)xin + xoff);
                        x0 = xf[0]; x1 = xf[1]; x2 = xf[2]; x3 = xf[3];
                        ss[v] += dot(x0, x0) + dot(x1, x1) + dot(x2, x2) + dot(x3, x3);
                        x0 *= nw0; x1 *= nw1; x2 *= nw2; x3 *= nw3;
                    } else {
                        device const half4 *xh = (device const half4 *)((device const half *)xin + xoff);
                        x0 = float4(xh[0]); x1 = float4(xh[1]); x2 = float4(xh[2]); x3 = float4(xh[3]);
                    }
                    _Pragma("unroll")
                    for (int r = 0; r < GV_ROWS; ++r) {
                        if (row0 + r >= p.N) continue;
                        const uint4 w = wg[r];
                        acc[r][v] += dot(float4(as_type<char4>(w.x)), x0)
                                   + dot(float4(as_type<char4>(w.y)), x1)
                                   + dot(float4(as_type<char4>(w.z)), x2)
                                   + dot(float4(as_type<char4>(w.w)), x3);
                        if (paired) {
                            const uint4 w2 = wu[r];
                            acc2[r][v] += dot(float4(as_type<char4>(w2.x)), x0)
                                        + dot(float4(as_type<char4>(w2.y)), x1)
                                        + dot(float4(as_type<char4>(w2.z)), x2)
                                        + dot(float4(as_type<char4>(w2.w)), x3);
                        }
                    }
                }
            }
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r >= p.N) continue;
                const float sg_s = rowScale[row0 + r];
                const float su_s = paired ? rowScale[row0 + r + p.N] : 0.0f;
                for (int v = 0; v < NV; ++v) {
                    if (v >= M) break;
                    acc[r][v] *= sg_s;
                    if (paired) acc2[r][v] *= su_s;
                }
            }
        }
    }
    gemv_store<GV_ROWS, NV, 32>(acc, acc2, ss, bias, out, p, M, row0, lane, lane, sg, nsg, tg, tgArg);
}

#define INST_GEMV_Q4(IS_Q4_0, NAME) \
    template [[host_name(NAME "_r1")]] kernel void gemv_q4<IS_Q4_0, 1, 1, 32>(device const uint4 *, device const void *, device const void *, device void *, constant GemvParams &, device const DecState *, device const float *, device const float *, threadgroup float *, uint, uint, uint, uint); \
    template [[host_name(NAME "_r2")]] kernel void gemv_q4<IS_Q4_0, 2, 1, 32>(device const uint4 *, device const void *, device const void *, device void *, constant GemvParams &, device const DecState *, device const float *, device const float *, threadgroup float *, uint, uint, uint, uint); \
    template [[host_name(NAME "_l16_r1")]] kernel void gemv_q4<IS_Q4_0, 1, 1, 16>(device const uint4 *, device const void *, device const void *, device void *, constant GemvParams &, device const DecState *, device const float *, device const float *, threadgroup float *, uint, uint, uint, uint); \
    template [[host_name(NAME "_l8_r1")]] kernel void gemv_q4<IS_Q4_0, 1, 1, 8>(device const uint4 *, device const void *, device const void *, device void *, constant GemvParams &, device const DecState *, device const float *, device const float *, threadgroup float *, uint, uint, uint, uint); \
    template [[host_name(NAME "_r1_rows")]] kernel void gemv_q4<IS_Q4_0, 1, 8, 32>(device const uint4 *, device const void *, device const void *, device void *, constant GemvParams &, device const DecState *, device const float *, device const float *, threadgroup float *, uint, uint, uint, uint);

INST_GEMV_Q4(false, "gemv_q4_affine")
INST_GEMV_Q4(true,  "gemv_q4_0")
#undef INST_GEMV_Q4

#define INST_GEMV_Q8(FN, WT, ST, NAME) \
    template [[host_name(NAME "_r2")]] kernel void FN<2, 1>(WT, device const void *, ST, device void *, constant GemvParams &, device const DecState *, device const float *, device const float *, uint, uint, uint, uint); \
    template [[host_name(NAME "_r4")]] kernel void FN<4, 1>(WT, device const void *, ST, device void *, constant GemvParams &, device const DecState *, device const float *, device const float *, uint, uint, uint, uint); \
    template [[host_name(NAME "_r1_rows")]] kernel void FN<1, 8>(WT, device const void *, ST, device void *, constant GemvParams &, device const DecState *, device const float *, device const float *, uint, uint, uint, uint);

INST_GEMV_Q8(gemv_q8_0,   device const uint4 *, device const half *,  "gemv_q8_0")
INST_GEMV_Q8(gemv_q8_row, device const char *,  device const float *, "gemv_q8_row")
#undef INST_GEMV_Q8

// On-GPU load-time vectorized quantization of fp16 matrices to 4-bit affine group-32.
kernel void quantize_rows_q4_affine(device const half *W [[buffer(0)]],
                                    device uchar *Q [[buffer(1)]],
                                    device half2 *SM [[buffer(2)]],
                                    constant int2 &nk [[buffer(3)]], // (N, K)
                                    uint2 gid [[thread_position_in_grid]])
{
    const int N = nk.x, K = nk.y, G = K / 32;
    const int g = int(gid.x), row = int(gid.y);
    if (g >= G || row >= N) return;
    device const half4 *w4 = (device const half4 *)(W + size_t(row) * K + size_t(g) * 32);
    float4 v[8];
    float4 vlo = 65504.0f, vhi = -65504.0f;
    _Pragma("unroll")
    for (int i = 0; i < 8; ++i) {
        v[i] = float4(w4[i]);
        vlo = min(vlo, v[i]);
        vhi = max(vhi, v[i]);
    }
    const float lo = min(min(vlo.x, vlo.y), min(vlo.z, vlo.w));
    const float hi = max(max(vhi.x, vhi.y), max(vhi.z, vhi.w));
    const half2 m = half2(half((hi - lo) / 15.0f), half(lo));
    const float scale = float(m.x), offset = float(m.y);
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    uint packed[4];
    _Pragma("unroll")
    for (int i = 0; i < 4; ++i) {
        const uint4 a = uint4(clamp(rint((v[i] - offset) * inv), 0.0f, 15.0f));
        const uint4 b = uint4(clamp(rint((v[i + 4] - offset) * inv), 0.0f, 15.0f));
        const uint4 p4 = a | (b << 4);
        packed[i] = p4.x | (p4.y << 8) | (p4.z << 16) | (p4.w << 24);
    }
    *(device uint4 *)(Q + (size_t(row) * G + g) * 16) = uint4(packed[0], packed[1], packed[2], packed[3]);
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
// Per-head RMSNorm + optional RoPE (rotate-half / NEOX) with packed float2 cosSin tables.
// Zero threadgroup memory or barriers for HD in {64, 96, 128, 160}.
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
inline void norm_rope_head_reg(device const half *v,
                               device const float *w,
                               device const float2 *cosSin,
                               int pos,
                               bool do_rope,
                               float eps,
                               uint lane,
                               thread float (&x)[HD / 32])
{
    constexpr int PER = HD / 32;
    constexpr int HALF = HD / 2;
    float ss = 0.0f;
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) {
        x[i] = float(v[lane + 32 * i]);
        ss += x[i] * x[i];
    }
    const float r = rsqrt(simd_sum(ss) / float(HD) + eps);
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) x[i] *= r * w[lane + 32 * i];
    if (!do_rope) return;

    device const float2 *cs = cosSin + size_t(pos) * HALF;
    if (HD == 64) {
        const float2 a0 = cs[lane];
        const float x0 = x[0], x1 = x[1];
        x[0] = fma(x0, a0.x, -x1 * a0.y);
        x[1] = fma(x1, a0.x,  x0 * a0.y);
    } else if (HD == 128) {
        const float2 a0 = cs[lane];
        const float2 a1 = cs[lane + 32];
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        x[0] = fma(x0, a0.x, -x2 * a0.y);
        x[1] = fma(x1, a1.x, -x3 * a1.y);
        x[2] = fma(x2, a0.x,  x0 * a0.y);
        x[3] = fma(x3, a1.x,  x1 * a1.y);
    } else {
        // HD % 64 == 32 (96 or 160): partner shifts by 16 lanes in another 32-element stripe.
        float shuffled[PER];
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) shuffled[i] = simd_shuffle_xor(x[i], 16);
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) {
            const int d = 32 * i + int(lane);
            const float partner = shuffled[((d + HALF) % HD) / 32];
            const float2 angle = cs[d % HALF];
            x[i] = fma(x[i], angle.x, (d < HALF ? -partner : partner) * angle.y);
        }
    }
}

template <int HD>
kernel void qk_norm_rope_reg(device half *buf [[buffer(0)]],
                             device const float *qw [[buffer(1)]],
                             device const float *kw [[buffer(2)]],
                             device const float2 *cosSin [[buffer(3)]],
                             constant NormRopeParams &p [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint nsg [[simdgroups_per_threadgroup]])
{
    constexpr int PER = HD / 32;
    const int row = int(tg.x);
    const int h = int(tg.y * nsg + sg);
    if (h >= p.qHeads + p.kHeads) return;
    const bool isQ = h < p.qHeads;
    if (isQ ? (row >= p.qRows) : (row >= p.kRows)) return;
    device half *v = buf + size_t(row) * p.rowStride
                   + (isQ ? (p.qOff + h * HD) : (p.kOff + (h - p.qHeads) * HD));
    float x[PER];
    norm_rope_head_reg<HD>(v, isQ ? qw : kw, cosSin, p.pos0 + row, p.rope != 0, p.eps, lane, x);
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) v[lane + 32 * i] = half(x[i]);
}

template [[host_name("qk_norm_rope64")]]  kernel void qk_norm_rope_reg<64>(device half *, device const float *, device const float *, device const float2 *, constant NormRopeParams &, uint2, uint, uint, uint);
template [[host_name("qk_norm_rope96")]]  kernel void qk_norm_rope_reg<96>(device half *, device const float *, device const float *, device const float2 *, constant NormRopeParams &, uint2, uint, uint, uint);
template [[host_name("qk_norm_rope128")]] kernel void qk_norm_rope_reg<128>(device half *, device const float *, device const float *, device const float2 *, constant NormRopeParams &, uint2, uint, uint, uint);
template [[host_name("qk_norm_rope160")]] kernel void qk_norm_rope_reg<160>(device half *, device const float *, device const float *, device const float2 *, constant NormRopeParams &, uint2, uint, uint, uint);

// -------------------------------------------------------------------------------------------------
// Encoder bidirectional flash attention (BK=16, overlapped scores/probs, exp2,
// register thread_elements() rescaling, and safe tail-query staging).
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
    constexpr int BK = 16;
    constexpr int DT = HD / 8;
    constexpr int PER = BK / 4;
    const int Tq = p.T_q, Tk = p.T_k, D = p.D, ST = p.qkv_stride;
    const int h = int(tg.y);
    const int q0 = int(tg.x) * 32 + int(sg) * 8;

    alignas(16) threadgroup half kv[2 * BK * HD];
    alignas(16) threadgroup float sp[4][8 * BK];
    threadgroup half *Ks = kv;
    threadgroup half *Vs = kv + BK * HD;

    simdgroup_half8x8 Q[DT];
    if (q0 + 8 <= Tq) {
        _Pragma("unroll")
        for (int d = 0; d < DT; ++d) {
            simdgroup_load(Q[d], qkv + size_t(q0) * ST + h * HD + d * 8, ST);
        }
    } else {
        threadgroup half *qs = kv + sg * 8 * HD;
        for (int i = int(lane); i < 8 * HD; i += 32) {
            const int t = q0 + i / HD;
            qs[i] = (t < Tq) ? qkv[size_t(t) * ST + h * HD + (i % HD)] : half(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll")
        for (int d = 0; d < DT; ++d) simdgroup_load(Q[d], qs + d * 8, HD);
    }

    simdgroup_float8x8 O[DT];
    _Pragma("unroll")
    for (int d = 0; d < DT; ++d) O[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const float scaleLog2 = rsqrt(float(HD)) * M_LOG2E_F;
    const int r = int(lane) / 4;
    const int c0 = (int(lane) % 4) * PER;
    const int mat_row = ((int(lane) & 16) >> 2) | ((int(lane) >> 1) & 3);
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

        _Pragma("unroll")
        for (int jt = 0; jt < BK / 8; ++jt) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int d = 0; d < DT; ++d) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, Ks + jt * 8 * HD + d * 8, HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, Q[d], kt, acc);
            }
            simdgroup_store(acc, sp[sg] + jt * 8, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float sv[PER], mx = -1e30f;
        _Pragma("unroll")
        for (int c = 0; c < PER; ++c) {
            sv[c] = (k0 + c0 + c < Tk) ? (sp[sg][r * BK + c0 + c] * scaleLog2) : -1e30f;
            mx = max(mx, sv[c]);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        const float mn = max(m, mx);
        const float corr = exp2(m - mn);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half *pr = (threadgroup half *)sp[sg];
        float sum = 0.0f;
        _Pragma("unroll")
        for (int c = 0; c < PER; ++c) {
            const float pk = (k0 + c0 + c < Tk) ? exp2(sv[c] - mn) : 0.0f;
            pr[r * BK + c0 + c] = half(pk);
            sum += pk;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        l = fma(l, corr, sum);
        m = mn;
        const float o_corr = simd_shuffle(corr, mat_row * 4);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 P[BK / 8];
        _Pragma("unroll")
        for (int kt = 0; kt < BK / 8; ++kt) simdgroup_load(P[kt], pr + kt * 8, BK);
        for (int d = 0; d < DT; ++d) {
            O[d].thread_elements()[0] *= o_corr;
            O[d].thread_elements()[1] *= o_corr;
            _Pragma("unroll")
            for (int kt = 0; kt < BK / 8; ++kt) {
                simdgroup_half8x8 vt;
                simdgroup_load(vt, Vs + kt * 8 * HD + d * 8, HD);
                simdgroup_multiply_accumulate(O[d], P[kt], vt, O[d]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_l_row = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const float inv_l = simd_shuffle(inv_l_row, mat_row * 4);
    threadgroup half *o = kv + sg * 8 * HD;
    for (int d = 0; d < DT; ++d) {
        simdgroup_half8x8 oh;
        oh.thread_elements()[0] = half(O[d].thread_elements()[0] * inv_l);
        oh.thread_elements()[1] = half(O[d].thread_elements()[1] * inv_l);
        simdgroup_store(oh, o + d * 8, HD);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(lane); i < 8 * HD; i += 32) {
        const int row = i / HD, col = i % HD, t = q0 + row;
        if (t < Tq) out[size_t(t) * D + h * HD + col] = o[i];
    }
}

template [[host_name("attn_enc64")]]  kernel void attn_enc<64>(device const half *, device half *, constant AttnEncParams &, uint2, uint, uint, uint);
template [[host_name("attn_enc96")]]  kernel void attn_enc<96>(device const half *, device half *, constant AttnEncParams &, uint2, uint, uint, uint);
template [[host_name("attn_enc128")]] kernel void attn_enc<128>(device const half *, device half *, constant AttnEncParams &, uint2, uint, uint, uint);
template [[host_name("attn_enc160")]] kernel void attn_enc<160>(device const half *, device half *, constant AttnEncParams &, uint2, uint, uint, uint);

// -------------------------------------------------------------------------------------------------
// Depthwise 1D convolution (BatchNorm folded into coalesced w[KS][C] and b[C]) + SiLU.
// Computes 4 time steps per thread with a sliding register window when KS == 9 && pad == 4.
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
    constexpr int TW = 4;
    const int c = int(gid.x);
    const int t0 = int(gid.y) * TW;
    if (c >= p.C || t0 >= p.T_full) return;
    const float bc = b[c];

    if (p.KS == 9 && p.pad == 4) {
        float wk[9];
        _Pragma("unroll")
        for (int k = 0; k < 9; ++k) wk[k] = w[size_t(k) * p.C + c];
        float win[8];
        _Pragma("unroll")
        for (int i = 0; i < 8; ++i) {
            const int s = t0 - 4 + i;
            win[i] = (s >= 0 && s < p.T_valid) ? float(g[size_t(s) * p.C + c]) : 0.0f;
        }
        for (int u = 0; u < TW; ++u) {
            const int t = t0 + u;
            if (t >= p.T_full) break;
            const int s_in = t + 4;
            const float newest = (s_in < p.T_valid) ? float(g[size_t(s_in) * p.C + c]) : 0.0f;
            const float acc = bc
                + wk[0] * win[0] + wk[1] * win[1] + wk[2] * win[2] + wk[3] * win[3]
                + wk[4] * win[4] + wk[5] * win[5] + wk[6] * win[6] + wk[7] * win[7]
                + wk[8] * newest;
            y[size_t(t) * p.C + c] = half(act_silu(acc));
            _Pragma("unroll")
            for (int i = 0; i < 7; ++i) win[i] = win[i + 1];
            win[7] = newest;
        }
        return;
    }

    for (int u = 0; u < TW; ++u) {
        const int t = t0 + u;
        if (t >= p.T_full) break;
        float acc = bc;
        for (int k = 0; k < p.KS; ++k) {
            const int s = t + k - p.pad;
            if (s >= 0 && s < p.T_valid) {
                acc = fma(w[size_t(k) * p.C + c], float(g[size_t(s) * p.C + c]), acc);
            }
        }
        y[size_t(t) * p.C + c] = half(act_silu(acc));
    }
}

// -------------------------------------------------------------------------------------------------
// GPU log-mel frontend: 512-point real FFT (256-pt radix-2 DIF complex FFT in registers +
// simd_shuffle_xor), sparse mel filterbank ranges, and coalesced 32-bin-per-TG mel_stats.
// -------------------------------------------------------------------------------------------------

constant int MEL_MF = 4;

inline float2 cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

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
                       device const float *win [[buffer(1)]],      // [400] Hann window
                       device const float2 *tw [[buffer(2)]],      // [256] W_512^k
                       device const float *F [[buffer(3)]],        // [mels][257] mel filters
                       device const int2 *binRange [[buffer(4)]],  // [mels] (k_start, k_end)
                       device float *mel [[buffer(5)]],
                       constant MelParams &p [[buffer(6)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int HOP = 160, NB = 257, SPAN = HOP * (MEL_MF - 1) + 400;
    threadgroup float xs[SPAN];
    threadgroup float2 Z[MEL_MF][256];

    const int f0 = int(tg) * MEL_MF;
    const int n = p.samples, T = p.frames, M = p.mels;
    const int s0 = f0 * HOP - 200;
    for (int i = int(tid); i < SPAN; i += MEL_MF * 32) {
        const int t = s0 + i;
        float v = 0.0f;
        if (t == 0 && n > 0) v = audio[0];
        else if (t > 0 && t < n) v = fma(-p.preemphasis, audio[t - 1], audio[t]);
        xs[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 a[8];
    const int xoff = int(sg) * HOP - 56;
    _Pragma("unroll")
    for (int r = 0; r < 8; ++r) {
        const int m = r * 32 + int(lane), i0 = 2 * m, i1 = i0 + 1;
        a[r] = float2((i0 >= 56 && i0 < 456) ? (xs[xoff + i0] * win[i0 - 56]) : 0.0f,
                      (i1 >= 56 && i1 < 456) ? (xs[xoff + i1] * win[i1 - 56]) : 0.0f);
    }

    // 256-point complex DIF FFT in registers + simd_shuffle_xor.
    _Pragma("unroll")
    for (int r = 0; r < 4; ++r) {
        const int j = r * 32 + int(lane);
        const float2 u = a[r], v = a[r + 4];
        a[r] = u + v;
        a[r + 4] = cmul(u - v, tw[2 * j]);
    }
    _Pragma("unroll")
    for (int b = 0; b < 8; b += 4) {
        _Pragma("unroll")
        for (int r = 0; r < 2; ++r) {
            const int j = r * 32 + int(lane);
            const float2 u = a[b + r], v = a[b + r + 2];
            a[b + r] = u + v;
            a[b + r + 2] = cmul(u - v, tw[4 * j]);
        }
    }
    _Pragma("unroll")
    for (int b = 0; b < 8; b += 2) {
        const float2 u = a[b], v = a[b + 1];
        a[b] = u + v;
        a[b + 1] = cmul(u - v, tw[8 * int(lane)]);
    }
    _Pragma("unroll")
    for (int r = 0; r < 8; ++r) {
        float2 x = a[r];
        { const float2 o = simd_shuffle_xor(x, 16); x = (lane & 16) == 0 ? (x + o) : cmul(o - x, tw[16 * int(lane & 15)]); }
        { const float2 o = simd_shuffle_xor(x, 8);  x = (lane & 8) == 0  ? (x + o) : cmul(o - x, tw[32 * int(lane & 7)]); }
        { const float2 o = simd_shuffle_xor(x, 4);  x = (lane & 4) == 0  ? (x + o) : cmul(o - x, tw[64 * int(lane & 3)]); }
        { const float2 o = simd_shuffle_xor(x, 2);  x = (lane & 2) == 0  ? (x + o) : cmul(o - x, tw[128 * int(lane & 1)]); }
        { const float2 o = simd_shuffle_xor(x, 1);  x = (lane & 1) == 0  ? (x + o) : (o - x); }
        Z[sg][reverse_bits(uint(r * 32 + int(lane))) >> 24] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Unpack 512-point real FFT power spectrum [0..256].
    float plo[4], phi[4];
    float p128 = 0.0f;
    _Pragma("unroll")
    for (int r = 0; r < 4; ++r) {
        const int k = r * 32 + int(lane);
        if (k == 0) {
            const float2 z0 = Z[sg][0];
            const float p0 = z0.x + z0.y, p256 = z0.x - z0.y;
            plo[r] = p0 * p0;
            phi[r] = p256 * p256;
            p128 = dot(Z[sg][128], Z[sg][128]);
        } else {
            const float2 za = Z[sg][k], zb = Z[sg][256 - k];
            const float2 E = 0.5f * float2(za.x + zb.x, za.y - zb.y);
            const float2 O = 0.5f * float2(za.y + zb.y, zb.x - za.x);
            const float2 WO = cmul(tw[k], O);
            const float2 Xk = E + WO, Xmk = E - WO;
            plo[r] = dot(Xk, Xk);
            phi[r] = dot(Xmk, Xmk);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *pw = (threadgroup float *)Z[sg];
    _Pragma("unroll")
    for (int r = 0; r < 4; ++r) {
        const int k = r * 32 + int(lane);
        pw[k] = plo[r];
        pw[256 - k] = phi[r];
    }
    if (lane == 0) pw[128] = p128;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int f = f0 + int(sg);
    if (f >= T) return;

    // Sparse mel filterbank + log.
    for (int b = int(lane); b < M; b += 32) {
        const int2 rng = binRange[b];
        float m = 0.0f;
        for (int k = rng.x; k < rng.y; ++k) m = fma(pw[k], F[size_t(b) * NB + k], m);
        mel[size_t(f) * M + b] = log(m + p.log_guard);
    }
}

struct MelStatsParams {
    int frames;
    int mels;
    float eps;
    int pad;
};

// Coalesced per-bin mean and 1 / (unbiased std + eps): ceil(mels / 32) threadgroups of 256 (8 sgs x 32 bins).
kernel void mel_stats(device const float *mel [[buffer(0)]],
                      device float2 *stats [[buffer(1)]],
                      constant MelStatsParams &p [[buffer(2)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8][32];
    const int T = p.frames, M = p.mels;
    const int b = int(tg) * 32 + int(lane);
    const bool valid = (b < M);
    float s = 0.0f;
    if (valid) {
        for (int t = int(sg); t < T; t += 8) s += mel[size_t(t) * M + b];
    }
    part[sg][lane] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float total = 0.0f;
        _Pragma("unroll")
        for (int g = 0; g < 8; ++g) total += part[g][lane];
        part[0][lane] = (T > 0) ? (total / float(T)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = part[0][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = 0.0f;
    if (valid) {
        for (int t = int(sg); t < T; t += 8) {
            const float d = mel[size_t(t) * M + b] - mean;
            v = fma(d, d, v);
        }
    }
    part[sg][lane] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && valid) {
        float var = 0.0f;
        _Pragma("unroll")
        for (int g = 0; g < 8; ++g) var += part[g][lane];
        const float denom = (T > 1) ? (sqrt(var / float(T - 1)) + p.eps) : p.eps;
        stats[b] = float2(mean, 1.0f / denom);
    }
}

// -------------------------------------------------------------------------------------------------
// Coalesced multi-output 3x3 stride-2 subsampler convolutions (weights stored [9][ch]).
// Each thread computes 4 frequency outputs; sub_conv0 stages a 3x9 normalized mel patch in TG mem.
// -------------------------------------------------------------------------------------------------

struct SubConvParams {
    int t_in;
    int t_in_valid;
    int t_out;
    int t_out_valid;
    int f_in;
    int f_out;
    int ch;
    int first_row;
    int pad_t;
    int pad[3];
};

kernel void sub_conv0(device const float *mel [[buffer(0)]],
                      device const float *w [[buffer(1)]],
                      device const float *b [[buffer(2)]],
                      device half *y [[buffer(3)]],
                      constant SubConvParams &p [[buffer(4)]],
                      device const float2 *stats [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint tpg [[threads_per_threadgroup]])
{
    const int c = int(tg.x) * int(tpg) + int(tid);
    const int f0 = int(tg.y) * 4;
    const int t = int(tg.z);
    if (t >= p.t_out || f0 >= p.f_out) return;

    if (t + p.first_row >= p.t_out_valid) {
        if (c < p.ch) {
            _Pragma("unroll")
            for (int u = 0; u < 4; ++u) {
                const int f = f0 + u;
                if (f < p.f_out) y[(size_t(t) * p.f_out + f) * p.ch + c] = half(0.0f);
            }
        }
        return;
    }

    threadgroup float patch[3][9];
    for (int i = int(tid); i < 27; i += int(tpg)) {
        const int dt = i / 9, df = i % 9;
        const int ti = 2 * (t + p.first_row) + dt - 1;
        const int fi = 2 * f0 + df - 1;
        patch[dt][df] = (ti >= 0 && ti < p.t_in_valid && fi >= 0 && fi < p.f_in)
            ? ((mel[size_t(ti) * p.f_in + fi] - stats[fi].x) * stats[fi].y)
            : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c >= p.ch) return;
    const float bc = b[c];
    float wk[9];
    _Pragma("unroll")
    for (int k = 0; k < 9; ++k) wk[k] = w[size_t(k) * p.ch + c];

    _Pragma("unroll")
    for (int u = 0; u < 4; ++u) {
        const int f = f0 + u;
        if (f >= p.f_out) break;
        float acc = bc;
        _Pragma("unroll")
        for (int dt = 0; dt < 3; ++dt) {
            _Pragma("unroll")
            for (int df = 0; df < 3; ++df) {
                acc = fma(wk[dt * 3 + df], patch[dt][2 * u + df], acc);
            }
        }
        y[(size_t(t) * p.f_out + f) * p.ch + c] = half(act_silu(acc));
    }
}

kernel void sub_dw(device const half *x [[buffer(0)]],
                   device const float *w [[buffer(1)]],
                   device const float *b [[buffer(2)]],
                   device half *y [[buffer(3)]],
                   constant SubConvParams &p [[buffer(4)]],
                   uint3 tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint tpg [[threads_per_threadgroup]])
{
    const int c = int(tg.x) * int(tpg) + int(tid);
    const int f0 = int(tg.y) * 4;
    const int t = int(tg.z);
    if (c >= p.ch || t >= p.t_out || f0 >= p.f_out) return;

    if (t + p.first_row >= p.t_out_valid) {
        _Pragma("unroll")
        for (int u = 0; u < 4; ++u) {
            const int f = f0 + u;
            if (f < p.f_out) y[(size_t(t) * p.f_out + f) * p.ch + c] = half(0.0f);
        }
        return;
    }

    const float bc = b[c];
    float wk[9];
    _Pragma("unroll")
    for (int k = 0; k < 9; ++k) wk[k] = w[size_t(k) * p.ch + c];
    float acc[4] = { bc, bc, bc, bc };

    const int ti_lim = min(p.t_in, p.t_in_valid);
    _Pragma("unroll")
    for (int dt = 0; dt < 3; ++dt) {
        const int ti = 2 * t + dt - p.pad_t;
        if (ti < 0 || ti >= ti_lim) continue;
        float row[9];
        _Pragma("unroll")
        for (int df = 0; df < 9; ++df) {
            const int fi = 2 * f0 + df - 1;
            row[df] = (fi >= 0 && fi < p.f_in) ? float(x[(size_t(ti) * p.f_in + fi) * p.ch + c]) : 0.0f;
        }
        _Pragma("unroll")
        for (int u = 0; u < 4; ++u) {
            acc[u] += wk[dt * 3 + 0] * row[2 * u + 0]
                    + wk[dt * 3 + 1] * row[2 * u + 1]
                    + wk[dt * 3 + 2] * row[2 * u + 2];
        }
    }
    _Pragma("unroll")
    for (int u = 0; u < 4; ++u) {
        const int f = f0 + u;
        if (f < p.f_out) y[(size_t(t) * p.f_out + f) * p.ch + c] = half(acc[u]);
    }
}

// -------------------------------------------------------------------------------------------------
// Fused cross-attention K per-head RMSNorm + transpose into head-first interleaved
// [L][H][strideT3][2][HD] layout (512 contiguous bytes per frame for HD=128: K then V).
// -------------------------------------------------------------------------------------------------

struct CrossKVParams {
    int T3;
    int strideT3;
    int L;
    int H;
    float eps;
    int pad[3];
};

template <int HD>
kernel void cross_kv_norm_transpose(device const half *src [[buffer(0)]],
                                    device const float *kn [[buffer(1)]],
                                    device half *dst [[buffer(2)]],
                                    constant CrossKVParams &p [[buffer(3)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]])
{
    const int t = int(tg.x), l = int(tg.y), h = int(sg);
    if (t >= p.T3 || l >= p.L || h >= p.H) return;
    const size_t srcBase = (size_t(t) * p.L + l) * (2 * size_t(p.H) * HD);
    const size_t dstBase = ((size_t(l) * p.H + h) * size_t(p.strideT3) + t) * (2 * HD);
    if (HD == 128) {
        device const half4 *kIn = (device const half4 *)(src + srcBase + h * HD);
        device const half4 *vIn = (device const half4 *)(src + srcBase + (p.H + h) * HD);
        device const float4 *w = (device const float4 *)(kn + size_t(l) * HD);
        float4 kv = float4(kIn[lane]);
        const half4 vv = vIn[lane];
        const float r = rsqrt(simd_sum(dot(kv, kv)) / float(HD) + p.eps);
        kv *= r * w[lane];
        device half4 *kvOut = (device half4 *)(dst + dstBase);
        kvOut[lane] = half4(kv);
        kvOut[32 + lane] = vv;
        return;
    }
    constexpr int PER = HD / 32;
    device const half *kIn = src + srcBase + h * HD;
    device const half *vIn = src + srcBase + (p.H + h) * HD;
    device const float *w = kn + size_t(l) * HD;
    float kv[PER];
    float ss = 0.0f;
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) {
        kv[i] = float(kIn[lane + 32 * i]);
        ss += kv[i] * kv[i];
    }
    const float r = rsqrt(simd_sum(ss) / float(HD) + p.eps);
    device half *kvOut = dst + dstBase;
    _Pragma("unroll")
    for (int i = 0; i < PER; ++i) {
        const int d = int(lane) + 32 * i;
        kvOut[d] = half(kv[i] * r * w[d]);
        kvOut[HD + d] = vIn[d];
    }
}

template [[host_name("cross_kv_norm_transpose64")]]  kernel void cross_kv_norm_transpose<64>(device const half *, device const float *, device half *, constant CrossKVParams &, uint2, uint, uint);
template [[host_name("cross_kv_norm_transpose96")]]  kernel void cross_kv_norm_transpose<96>(device const half *, device const float *, device half *, constant CrossKVParams &, uint2, uint, uint);
template [[host_name("cross_kv_norm_transpose128")]] kernel void cross_kv_norm_transpose<128>(device const half *, device const float *, device half *, constant CrossKVParams &, uint2, uint, uint);
template [[host_name("cross_kv_norm_transpose160")]] kernel void cross_kv_norm_transpose<160>(device const half *, device const float *, device half *, constant CrossKVParams &, uint2, uint, uint);

// -------------------------------------------------------------------------------------------------
// GPU-resident autoregressive decoder kernels: 4/8-simdgroup exp2 attention with parallel SIMD
// merge, 4-frame software-pipelined interleaved cross-attention, and indirect-zeroing dec_next.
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
    int S;        // cross-attention active key count
    int kvStride; // cross-attention head stride in frames
    float eps;
    int pad[3];
};

template <int HD>
kernel void dec_prep(device half *qkv [[buffer(0)]],
                     device const float *qw [[buffer(1)]],
                     device const float *kw [[buffer(2)]],
                     device const float2 *cosSin [[buffer(3)]],
                     device half *cacheK [[buffer(4)]],
                     device half *cacheV [[buffer(5)]],
                     device const DecState *st [[buffer(6)]],
                     constant DecAttnParams &p [[buffer(7)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]])
{
    if (st->done != 0) return;
    constexpr int PER = HD / 32;
    const int h = int(tg.x), row = int(tg.y);
    const int pos = st->pos - (p.M - 1) + row;
    const bool isQ = h < p.qHeads;
    device half *base = qkv + size_t(row) * p.qkvStride;
    device half *v = base + (isQ ? (h * HD) : (p.kOff + (h - p.qHeads) * HD));
    float x[PER];
    norm_rope_head_reg<HD>(v, isQ ? qw : kw, cosSin, pos, true, p.eps, lane, x);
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

// NSG-simdgroup split-KV online-softmax attention (exp2 + parallel SIMD merge).
// Writes output row directly into `outRow` so HD=160 works cleanly at NSG=4 (128 threads).
template <int HD, int NSG, bool HAS_CUR>
inline void attend_dec(threadgroup const float *q,
                       device const half *K,
                       device const half *V,
                       int stride,
                       int nkeys,
                       threadgroup const half *k_cur,
                       threadgroup const half *v_cur,
                       device half *outRow,
                       uint tid,
                       uint lane,
                       uint sg,
                       threadgroup float *red)
{
    constexpr int PER = HD / 32;
    constexpr int TPG = NSG * 32;
    float m = -1e30f;
    float l = 0.0f;

    if (HD == 128) {
        const float4 q4 = *(threadgroup const float4 *)(q + lane * 4);
        float4 o4 = float4(0.0f);
        if (nkeys > 0) {
            for (int j0 = int(sg) * 4; j0 < nkeys; j0 += NSG * 4) {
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
                const float corr = exp2(m - mn);
                l *= corr;
                o4 *= corr;
                _Pragma("unroll")
                for (int u = 0; u < 4; ++u) {
                    const float pk = (j0 + u < nkeys) ? exp2(s[u] - mn) : 0.0f;
                    l += pk;
                    o4 = fma(float4(pk), float4(v4[u]), o4);
                }
                m = mn;
            }
        }
        if (HAS_CUR && sg == 0) {
            const float sc = simd_sum(dot(float4(*(threadgroup const half4 *)(k_cur + lane * 4)), q4));
            const float mn = max(m, sc);
            const float corr = exp2(m - mn);
            const float pk = exp2(sc - mn);
            l = fma(l, corr, pk);
            o4 = fma(float4(pk), float4(*(threadgroup const half4 *)(v_cur + lane * 4)), o4 * corr);
            m = mn;
        }
        *(threadgroup float4 *)(red + sg * HD + lane * 4) = o4;
    } else {
        float qv[PER];
        float o[PER];
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) {
            qv[i] = q[lane + 32 * i];
            o[i] = 0.0f;
        }
        if (nkeys > 0) {
            for (int j0 = int(sg) * 4; j0 < nkeys; j0 += NSG * 4) {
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
                const float corr = exp2(m - mn);
                l *= corr;
                _Pragma("unroll")
                for (int i = 0; i < PER; ++i) o[i] *= corr;
                _Pragma("unroll")
                for (int u = 0; u < 4; ++u) {
                    const float pk = (j0 + u < nkeys) ? exp2(s[u] - mn) : 0.0f;
                    l += pk;
                    _Pragma("unroll")
                    for (int i = 0; i < PER; ++i) o[i] = fma(pk, float(vv[u][i]), o[i]);
                }
                m = mn;
            }
        }
        if (HAS_CUR && sg == 0) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int i = 0; i < PER; ++i) acc = fma(float(k_cur[lane + 32 * i]), qv[i], acc);
            const float sc = simd_sum(acc);
            const float mn = max(m, sc);
            const float corr = exp2(m - mn);
            const float pk = exp2(sc - mn);
            l = fma(l, corr, pk);
            _Pragma("unroll")
            for (int i = 0; i < PER; ++i) o[i] = fma(pk, float(v_cur[lane + 32 * i]), o[i] * corr);
            m = mn;
        }
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) red[sg * HD + lane + 32 * i] = o[i];
    }

    threadgroup float *rm = red + NSG * HD;
    threadgroup float *rl = rm + NSG;
    if (lane == 0) { rm[sg] = m; rl[sg] = l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float my_m = (int(lane) < NSG) ? rm[lane] : -1e30f;
        const float my_l = (int(lane) < NSG) ? rl[lane] : 0.0f;
        const float M = simd_max(my_m);
        const float w = (int(lane) < NSG) ? exp2(my_m - M) : 0.0f;
        const float L = simd_sum(w * my_l);
        if (int(lane) < NSG) rm[lane] = (L > 0.0f) ? (w / L) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int d = int(tid); d < HD; d += TPG) {
        float acc = 0.0f;
        _Pragma("unroll")
        for (int g = 0; g < NSG; ++g) acc = fma(rm[g], red[g * HD + d], acc);
        outRow[d] = half(acc);
    }
}

// Interleaved-KV software-pipelined cross-attention for HD=128: KV is [strideT3][2][128]
// (512 contiguous bytes per frame: K then V), qv lives in registers (zero Q TG barrier).
template <int NSG>
inline float attend_dec_kv128(float4 qv,
                              device const half4 *KV,
                              int nkeys,
                              uint tid,
                              uint lane,
                              uint sg,
                              threadgroup float *red)
{
    float m = -1e30f, l = 0.0f;
    float4 o = float4(0.0f);
    int j0 = int(sg) * 4;
    if (j0 < nkeys) {
        if (j0 + 3 < nkeys) {
            half4 kc[4], vc[4];
            _Pragma("unroll")
            for (int u = 0; u < 4; ++u) {
                device const half4 *p = KV + size_t(j0 + u) * 64 + lane;
                kc[u] = p[0];
                vc[u] = p[32];
            }
            while (true) {
                float s[4];
                _Pragma("unroll")
                for (int u = 0; u < 4; ++u) s[u] = dot(float4(kc[u]), qv);
                const int nextJ0 = j0 + NSG * 4;
                const bool hasNextFull = (nextJ0 + 3 < nkeys);
                half4 kn[4], vn[4];
                if (hasNextFull) {
                    _Pragma("unroll")
                    for (int u = 0; u < 4; ++u) {
                        device const half4 *p = KV + size_t(nextJ0 + u) * 64 + lane;
                        kn[u] = p[0];
                        vn[u] = p[32];
                    }
                }
                _Pragma("unroll")
                for (int u = 0; u < 4; ++u) s[u] = simd_sum(s[u]);
                const float mn = max(m, max(max(s[0], s[1]), max(s[2], s[3])));
                const float corr = exp2(m - mn);
                l *= corr;
                o *= corr;
                _Pragma("unroll")
                for (int u = 0; u < 4; ++u) {
                    const float pk = exp2(s[u] - mn);
                    l += pk;
                    o = fma(float4(pk), float4(vc[u]), o);
                }
                m = mn;
                j0 = nextJ0;
                if (!hasNextFull) break;
                _Pragma("unroll")
                for (int u = 0; u < 4; ++u) { kc[u] = kn[u]; vc[u] = vn[u]; }
            }
        }
        if (j0 < nkeys) {
            float s[4];
            half4 v[4];
            _Pragma("unroll")
            for (int u = 0; u < 4; ++u) {
                const int j = min(j0 + u, nkeys - 1);
                device const half4 *p = KV + size_t(j) * 64 + lane;
                s[u] = dot(float4(p[0]), qv);
                v[u] = p[32];
            }
            _Pragma("unroll")
            for (int u = 0; u < 4; ++u) s[u] = (j0 + u < nkeys) ? simd_sum(s[u]) : -1e30f;
            const float mn = max(m, max(max(s[0], s[1]), max(s[2], s[3])));
            const float corr = exp2(m - mn);
            l *= corr;
            o *= corr;
            _Pragma("unroll")
            for (int u = 0; u < 4; ++u) {
                const float pk = (j0 + u < nkeys) ? exp2(s[u] - mn) : 0.0f;
                l += pk;
                o = fma(float4(pk), float4(v[u]), o);
            }
            m = mn;
        }
    }
    threadgroup float *rm = red + NSG * 128;
    threadgroup float *rl = rm + NSG;
    *(threadgroup float4 *)(red + sg * 128 + lane * 4) = o;
    if (lane == 0) { rm[sg] = m; rl[sg] = l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float my_m = (int(lane) < NSG) ? rm[lane] : -1e30f;
        const float my_l = (int(lane) < NSG) ? rl[lane] : 0.0f;
        const float M = simd_max(my_m);
        const float w = (int(lane) < NSG) ? exp2(my_m - M) : 0.0f;
        const float L = simd_sum(w * my_l);
        if (int(lane) < NSG) rm[lane] = (L > 0.0f) ? (w / L) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 128) return 0.0f;
    float acc = 0.0f;
    _Pragma("unroll")
    for (int g = 0; g < NSG; ++g) acc = fma(rm[g], red[g * 128 + tid], acc);
    return acc;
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
    constexpr int NSG = 4;
    constexpr int TPG = NSG * 32;
    alignas(16) threadgroup float q[HD];
    alignas(16) threadgroup float red[NSG * (HD + 2)];
    const int h = int(tg.x), row = int(tg.y);
    const int pos = st->pos - (p.M - 1) + row;
    const int D = p.qHeads * HD;
    const float scaleLog2 = rsqrt(float(HD)) * M_LOG2E_F;
    for (int d = int(tid); d < HD; d += TPG) {
        q[d] = float(qkv[size_t(row) * p.qkvStride + h * HD + d]) * scaleLog2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int group = p.qHeads / p.kvHeads;
    const int kvh = h / group;
    const size_t kvo = size_t(kvh) * st->maxLen * HD;
    attend_dec<HD, NSG, false>(
        q, cacheK + kvo, cacheV + kvo, HD, pos + 1,
        static_cast<threadgroup const half *>(nullptr),
        static_cast<threadgroup const half *>(nullptr),
        out + size_t(row) * D + h * HD, tid, lane, sg, red);
}

// Fused 1-token self-attention (8 simdgroups = 256 threads): single-writer GQA cache store +
// threadgroup k_cur/v_cur (zero device fence) + register RoPE.
template <int HD>
kernel void dec_self_attn_one(device const half *qkv [[buffer(0)]],
                              device const float *qw [[buffer(1)]],
                              device const float *kw [[buffer(2)]],
                              device const float2 *cosSin [[buffer(3)]],
                              device half *cacheK [[buffer(4)]],
                              device half *cacheV [[buffer(5)]],
                              device const DecState *st [[buffer(6)]],
                              constant DecAttnParams &p [[buffer(7)]],
                              device half *out [[buffer(8)]],
                              uint h [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done != 0) return;
    constexpr int NSG = 8;
    constexpr int PER = HD / 32;
    alignas(16) threadgroup float q[HD];
    alignas(16) threadgroup half k_cur[HD];
    alignas(16) threadgroup half v_cur[HD];
    alignas(16) threadgroup float red[NSG * (HD + 2)];
    const int pos = st->pos;
    const int group = p.qHeads / p.kvHeads;
    const int kvh = int(h) / group;
    const bool is_writer = (int(h) % group) == 0;
    const size_t kvo = size_t(kvh) * st->maxLen * HD;
    device half *ck = cacheK + kvo;
    device half *cv = cacheV + kvo;
    float x[PER];
    if (sg == 0) {
        norm_rope_head_reg<HD>(qkv + h * HD, qw, cosSin, pos, true, p.eps, lane, x);
        const float sc = rsqrt(float(HD)) * M_LOG2E_F;
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) q[lane + 32 * i] = x[i] * sc;
    } else if (sg == 1) {
        norm_rope_head_reg<HD>(qkv + p.kOff + kvh * HD, kw, cosSin, pos, true, p.eps, lane, x);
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
    attend_dec<HD, NSG, true>(
        q, ck, cv, HD, pos, k_cur, v_cur, out + h * HD, tid, lane, sg, red);
}

// Cross-attention over head-first interleaved KV layout [H][kvStride][2][HD] (8 simdgroups = 256 threads).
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
    constexpr int NSG = 8;
    const int h = int(tg.x), row = int(tg.y);
    const int D = p.qHeads * HD;
    if (HD == 128) {
        alignas(16) threadgroup float red[NSG * (128 + 2)];
        const float4 xv = float4(*(device const half4 *)(qin + size_t(row) * D + h * 128 + lane * 4));
        const float r = rsqrt(simd_sum(dot(xv, xv)) / 128.0f + p.eps) * (0.08838834764831844f * M_LOG2E_F);
        const float4 qv = xv * r * *(device const float4 *)(qw + lane * 4);
        const float o = attend_dec_kv128<NSG>(
            qv, (device const half4 *)(kv + size_t(h) * size_t(p.kvStride) * 256),
            p.S, tid, lane, sg, red);
        if (tid < 128) out[size_t(row) * D + h * 128 + tid] = half(o);
        return;
    }
    constexpr int PER = HD / 32;
    alignas(16) threadgroup float q[HD];
    alignas(16) threadgroup float red[NSG * (HD + 2)];
    if (sg == 0) {
        float x[PER];
        float ss = 0.0f;
        device const half *qr = qin + size_t(row) * D + h * HD;
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) {
            x[i] = float(qr[lane + 32 * i]);
            ss += x[i] * x[i];
        }
        const float r = rsqrt(simd_sum(ss) / float(HD) + p.eps) * (rsqrt(float(HD)) * M_LOG2E_F);
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) {
            const int d = int(lane) + 32 * i;
            q[d] = x[i] * r * qw[d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half *kvH = kv + size_t(h) * size_t(p.kvStride) * (2 * HD);
    attend_dec<HD, NSG, false>(
        q, kvH, kvH + HD, 2 * HD, p.S,
        static_cast<threadgroup const half *>(nullptr),
        static_cast<threadgroup const half *>(nullptr),
        out + size_t(row) * D + h * HD, tid, lane, sg, red);
}

#define INST_DEC_ATTN(HD, SFX) \
    template [[host_name("dec_prep" SFX)]] kernel void dec_prep<HD>(device half *, device const float *, device const float *, device const float2 *, device half *, device half *, device const DecState *, constant DecAttnParams &, uint2, uint); \
    template [[host_name("dec_self_attn" SFX)]] kernel void dec_self_attn<HD>(device const half *, device const half *, device const half *, device half *, device const DecState *, constant DecAttnParams &, uint2, uint, uint, uint); \
    template [[host_name("dec_self_attn_one" SFX)]] kernel void dec_self_attn_one<HD>(device const half *, device const float *, device const float *, device const float2 *, device half *, device half *, device const DecState *, constant DecAttnParams &, device half *, uint, uint, uint, uint); \
    template [[host_name("dec_cross_attn" SFX)]] kernel void dec_cross_attn<HD>(device const half *, device const float *, device const half *, device half *, device const DecState *, constant DecAttnParams &, uint2, uint, uint, uint);

INST_DEC_ATTN(64,  "64")
INST_DEC_ATTN(96,  "96")
INST_DEC_ATTN(128, "128")
INST_DEC_ATTN(160, "160")
#undef INST_DEC_ATTN

// End-of-step kernel (256 threads): reduces ArgmaxPair partials from lm_head, writes tokens[pos+1],
// zeroes indirectArgs on EOS/maxLen so queued idle steps dispatch 0 threadgroups in hardware, or
// copies next token's embedding into fp32 residual x and advances pos.
struct DecNextParams {
    int numPairs;
    int D;
    int numIndirect;
    int pad;
};

kernel void dec_next(device const ArgmaxPair *pairs [[buffer(0)]],
                     device int *tokens [[buffer(1)]],
                     device DecState *st [[buffer(2)]],
                     constant DecNextParams &p [[buffer(3)]],
                     device const half *E [[buffer(4)]],
                     device float *x [[buffer(5)]],
                     device DispatchIndirectArgs *indirectArgs [[buffer(6)]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]])
{
    if (st->done != 0) return;
    threadgroup float bv[8];
    threadgroup int bi[8];
    threadgroup int out_state[2]; // [0] = next token, [1] = finished flag
    const int pos = st->pos;
    float best = NEG_MAX;
    int idx = 0x7FFFFFFF;
    for (int i = int(tid); i < p.numPairs; i += 256) {
        const ArgmaxPair ap = pairs[i];
        if (ap.idx != 0x7FFFFFFF && (idx == 0x7FFFFFFF || ap.val > best || (ap.val == best && ap.idx < idx))) {
            best = ap.val;
            idx = ap.idx;
        }
    }
    _Pragma("unroll")
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best, off);
        const int oi = simd_shuffle_down(idx, off);
        if (oi != 0x7FFFFFFF && (idx == 0x7FFFFFFF || ov > best || (ov == best && oi < idx))) {
            best = ov;
            idx = oi;
        }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float gb = (lane < 8) ? bv[lane] : NEG_MAX;
        int gi = (lane < 8) ? bi[lane] : 0x7FFFFFFF;
        _Pragma("unroll")
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(gb, off);
            const int oi = simd_shuffle_down(gi, off);
            if (oi != 0x7FFFFFFF && (gi == 0x7FFFFFFF || ov > gb || (ov == gb && oi < gi))) {
                gb = ov;
                gi = oi;
            }
        }
        if (lane == 0) {
            if (gi == 0x7FFFFFFF) gi = 0;
            tokens[pos + 1] = gi;
            out_state[0] = gi;
            out_state[1] = (gi == st->eos || pos + 2 >= st->maxLen) ? 1 : 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (out_state[1] != 0) {
        if (tid == 0) st->done = 1;
        if (int(tid) < p.numIndirect) {
            indirectArgs[tid] = { 0, 0, 0 };
        }
        return;
    }
    const int next = out_state[0];
    if ((p.D & 3) == 0) {
        const int D4 = p.D >> 2;
        device float4 *x4 = (device float4 *)x;
        device const half4 *e4 = (device const half4 *)(E + size_t(next) * p.D);
        for (int i = int(tid); i < D4; i += 256) x4[i] = float4(e4[i]);
    } else {
        for (int i = int(tid); i < p.D; i += 256) x[i] = float(E[size_t(next) * p.D + i]);
    }
    if (tid == 0) st->pos = pos + 1;
}
