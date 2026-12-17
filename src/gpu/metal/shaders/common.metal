// Trit core Metal 3.1+ shared compute kernels for Apple Silicon (M1-M5, macOS 13+).
//
// Contains only the model-agnostic kernels used by MetalGpu, Layer, FastConformer,
// and AudioEncoder (`f32_to_f16`, `gemm_m3`, `layernorm_rows`). Cohere V2 kernels
// live in `cohere_v2.metal` and are compiled lazily on first Cohere V2 load.
//
// Function constants (shared with gemm_m4.metal):
//   0: EPI        - epilogue selector (see EPI_* constants below)
//   1: HAS_BIAS   - add per-column fp32 bias vector
//   5: MASK_VALID - zero output rows with m >= p.valid_rows in gemm

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant int EPI [[function_constant(0)]];
constant int EPI_ = is_function_constant_defined(EPI) ? EPI : 0;
constant bool HAS_BIAS [[function_constant(1)]];
constant bool HAS_BIAS_ = is_function_constant_defined(HAS_BIAS) ? HAS_BIAS : false;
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
// LayerNorm over fp32 rows -> fp16 rows (shared by FastConformer and AudioEncoder).
// -------------------------------------------------------------------------------------------------

struct NormParams {
    int D;
    float eps;
};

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
