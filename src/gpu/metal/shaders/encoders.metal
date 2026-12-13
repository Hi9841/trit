// =================================================================================================
// Trit Metal encoder & quantized kernels (Apple Silicon, Metal 3.1+).
// Standalone MTLLibrary compiled with -std=metal3.1 -Wall -Werror.
// =================================================================================================

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant int EPI [[function_constant(0)]];
constant int EPI_ = is_function_constant_defined(EPI) ? EPI : 0;
constant bool HAS_BIAS [[function_constant(1)]];
constant bool HAS_BIAS_ = is_function_constant_defined(HAS_BIAS) ? HAS_BIAS : false;
constant bool MASK_VALID [[function_constant(5)]];
constant bool MASK_VALID_ = is_function_constant_defined(MASK_VALID) ? MASK_VALID : false;
constant int GROUP_SHIFT [[function_constant(6)]];
constant uint GROUP_SHIFT_ = is_function_constant_defined(GROUP_SHIFT) ? uint(GROUP_SHIFT) : 5u;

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

struct NormParams {
    int D;
    float eps;
};

struct ConvColsParams {
    uint in_len;
    uint in_ch;
    uint out_len;
    uint stride;
};

struct FlashAttnParams {
    uint T;
    uint D;
    uint heads;
    float scale;
};

struct SplitHeadsParams {
    uint rows;
    uint heads;
    uint hd;
    uint pad;
};

struct RelPosParams {
    uint T;
    uint D;
    uint heads;
    uint hd;
    uint reach;
    float scale;
};

struct SoftmaxParams {
    uint rows;
    uint cols;
};

struct WeightedSumParams {
    uint T;
    uint D;
    uint heads;
    uint hd;
};

struct DwConvParams {
    uint T;
    uint D;
    uint ksize;
    uint pad;
};

struct VecScalarParams {
    uint count;
    float scale;
};

inline float act_silu(float x) { return x / (1.0f + exp(-x)); }
inline float act_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// Exact-form GELU (0.5 * x * (1 + erf(x / sqrt(2)))) matching Trit CPU and
// `common.metal` (MSL lacks built-in `erf`).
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

// Finite-only IEEE bit check safe under MTLMathMode::Fast (rejects NaN and +-Inf).
inline bool is_finite_f32(float v) {
    return (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u;
}

inline float zero_nonfinite(float v) {
    return is_finite_f32(v) ? v : 0.0f;
}

inline void quantize_group128_write(thread const float *v,
                                    float local_peak,
                                    device half *out,
                                    uint group_col,
                                    size_t row_base,
                                    uint k,
                                    uint lane)
{
    const float peak = simd_max(local_peak);
    const bool use_inv = is_finite_f32(peak) && peak >= 1e-35f;
    if (!use_inv) {
        _Pragma("unroll")
        for (uint s = 0u; s < 4u; ++s) {
            const uint off = s * 32u + lane;
            if (group_col + off < k) {
                out[row_base + off] = half(0.0f);
            }
        }
        return;
    }
    const float scale = peak / 127.0f;
    const float inv = 127.0f / peak;
    _Pragma("unroll")
    for (uint s = 0u; s < 4u; ++s) {
        const uint off = s * 32u + lane;
        if (group_col + off < k) {
            const float q = clamp(rint(v[s] * inv), -127.0f, 127.0f) * scale;
            out[row_base + off] = half(q);
        }
    }
}

// =================================================================================================
// 1. Group-128 BitNet Activation Quantization (matching CPU & quantize_group128.wgsl)
// =================================================================================================

kernel void quantize_group128_f32_to_half(device const float *x [[buffer(0)]],
                                          device half *out [[buffer(1)]],
                                          constant uint &k [[buffer(2)]],
                                          uint2 tgid [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]])
{
    const uint group_col = tgid.x * 128u;
    const size_t base = size_t(tgid.y) * k + group_col;
    float v[4];
    float local_peak = 0.0f;
    _Pragma("unroll")
    for (uint s = 0u; s < 4u; ++s) {
        const uint col = group_col + s * 32u + lane;
        const float raw = (col < k) ? zero_nonfinite(x[size_t(tgid.y) * k + col]) : 0.0f;
        v[s] = raw;
        local_peak = max(local_peak, fabs(raw));
    }
    quantize_group128_write(v, local_peak, out, group_col, base, k, lane);
}

kernel void quantize_group128_half(device const half *x [[buffer(0)]],
                                   device half *out [[buffer(1)]],
                                   constant uint &k [[buffer(2)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]])
{
    const uint group_col = tgid.x * 128u;
    const size_t base = size_t(tgid.y) * k + group_col;
    float v[4];
    float local_peak = 0.0f;
    _Pragma("unroll")
    for (uint s = 0u; s < 4u; ++s) {
        const uint col = group_col + s * 32u + lane;
        const float raw = (col < k) ? zero_nonfinite(float(x[size_t(tgid.y) * k + col])) : 0.0f;
        v[s] = raw;
        local_peak = max(local_peak, fabs(raw));
    }
    quantize_group128_write(v, local_peak, out, group_col, base, k, lane);
}

// =================================================================================================
// 2. Hardware MMA Quantized GEMM: Int8 (group 32/128) & Ternary 2-bit (group 128)
// =================================================================================================

inline void load_x_tile(device const half *X,
                        threadgroup half *As,
                        int m0, int k0, int M, int K,
                        int TM, int BK, int BK_PAD, int TPG,
                        uint tid, bool vec_k, bool full_m)
{
    const int BKV = BK / 8;
    if (vec_k && full_m) {
        for (int idx = int(tid); idx < TM * BKV; idx += TPG) {
            const int r = idx / BKV;
            const int c = (idx % BKV) * 8;
            *(threadgroup uint4 *)(As + r * BK_PAD + c) =
                *(device const uint4 *)(X + size_t(m0 + r) * K + k0 + c);
        }
    } else if (vec_k) {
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
}

inline void load_w_int8_tile(device const char *W,
                             device const float *scales,
                             threadgroup half *Bs,
                             int n0, int row_off, int k0, int N, int K,
                             size_t groups_per_row, int TN, int BK_PAD, int TPG, uint tid)
{
    // 4 chunks of 8 weights per row (BK = 32): each thread decodes 8 i8 weights per iteration.
    for (int idx = int(tid); idx < TN * 4; idx += TPG) {
        const int r = idx >> 2;
        const int c = (idx & 3) * 8;
        const int gr_local = n0 + r;
        const int gk = k0 + c;
        if (GROUP_SHIFT_ >= 3u && gr_local < N && gk + 7 < K) {
            const int gr = gr_local + row_off;
            const float sc = scales[size_t(gr) * groups_per_row + (uint(gk) >> GROUP_SHIFT_)];
            const device char *wp = W + size_t(gr) * K + gk;
            const packed_char4 q0 = *(const device packed_char4 *)(wp);
            const packed_char4 q1 = *(const device packed_char4 *)(wp + 4);
            *(threadgroup half4 *)(Bs + r * BK_PAD + c) =
                half4(float4(float(q0.x), float(q0.y), float(q0.z), float(q0.w)) * sc);
            *(threadgroup half4 *)(Bs + r * BK_PAD + c + 4) =
                half4(float4(float(q1.x), float(q1.y), float(q1.z), float(q1.w)) * sc);
        } else {
            const int gr = gr_local + row_off;
            for (int i = 0; i < 8; ++i) {
                half val = half(0.0f);
                if (gr_local < N && (gk + i) < K) {
                    const float sc = scales[size_t(gr) * groups_per_row + (uint(gk + i) >> GROUP_SHIFT_)];
                    val = half(float(W[size_t(gr) * K + gk + i]) * sc);
                }
                Bs[r * BK_PAD + c + i] = val;
            }
        }
    }
}

inline void load_w_ternary_tile(device const uint *codes,
                                device const float *scales,
                                threadgroup half *Bs,
                                int n0, int row_off, int k0, int N, int K,
                                size_t words_per_row, size_t groups_per_row,
                                int TN, int BK_PAD, int TPG, uint tid)
{
    // 2 uint32 words of 16 2-bit codes per row (BK = 32).
    for (int idx = int(tid); idx < TN * 2; idx += TPG) {
        const int r = idx >> 1;
        const int c = (idx & 1) * 16;
        const int gr_local = n0 + r;
        const int gk = k0 + c;
        threadgroup half4 *dst4 = (threadgroup half4 *)(Bs + r * BK_PAD + c);
        if (gr_local < N && gk + 15 < K) {
            const int gr = gr_local + row_off;
            const uint word = codes[size_t(gr) * words_per_row + (uint(gk) >> 4u)];
            const float sc = scales[size_t(gr) * groups_per_row + (uint(gk) >> 7u)];
            const half h_sc = half(sc);
            const half lut[4] = { -h_sc, half(0.0f), h_sc, half(2.0f * sc) };
            _Pragma("unroll")
            for (uint q4 = 0u; q4 < 4u; ++q4) {
                const uint sh = q4 * 8u;
                dst4[q4] = half4(
                    lut[(word >> sh) & 3u],
                    lut[(word >> (sh + 2u)) & 3u],
                    lut[(word >> (sh + 4u)) & 3u],
                    lut[(word >> (sh + 6u)) & 3u]
                );
            }
        } else if (gr_local < N && gk < K) {
            const int gr = gr_local + row_off;
            const uint word = codes[size_t(gr) * words_per_row + (uint(gk) >> 4u)];
            const float sc = scales[size_t(gr) * groups_per_row + (uint(gk) >> 7u)];
            const half h_sc = half(sc);
            const half lut[4] = { -h_sc, half(0.0f), h_sc, half(2.0f * sc) };
            for (uint i = 0u; i < 16u; ++i) {
                Bs[r * BK_PAD + c + int(i)] =
                    (gk + int(i) < K) ? lut[(word >> (i * 2u)) & 3u] : half(0.0f);
            }
        } else {
            *(threadgroup uint4 *)dst4 = uint4(0u);
            *(threadgroup uint4 *)(dst4 + 2) = uint4(0u);
        }
    }
}

template <int RM, int RN>
inline void finish_gemm_m3(thread simdgroup_float8x8 (&acc)[RM][RN],
                           thread simdgroup_float8x8 (&acc2)[RM][RN],
                           threadgroup half *As,
                           threadgroup half *Bs,
                           device const float *bias,
                           device void *out,
                           constant GemmParams &p,
                           int m0, int n0, int sm0, int sn0,
                           uint sg, uint lane, bool paired)
{
    threadgroup float *s0 = (threadgroup float *)As + sg * 64u;
    threadgroup float *s1 = (threadgroup float *)Bs + sg * 64u;
    const int M = p.M;
    const int N = p.N;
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

template <int TM, int TN, int SG_M, int SG_N>
kernel void gemm_m3_int8(device const half *X [[buffer(0)]],
                         device const char *W [[buffer(1)]],
                         device const float *bias [[buffer(2)]],
                         device void *out [[buffer(3)]],
                         constant GemmParams &p [[buffer(4)]],
                         device const float *scales [[buffer(5)]],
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

    const int M = p.M, N = p.N, K = p.K;
    const size_t groups_per_row = (size_t(uint(K)) + ((1u << GROUP_SHIFT_) - 1u)) >> GROUP_SHIFT_;
    const bool aligned_xk = (K & 7) == 0 && (ulong(X) & 15) == 0;
    const bool full_m = m0 + TM <= M;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool vec_k = aligned_xk && (k0 + BK <= K);
        load_x_tile(X, As, m0, k0, M, K, TM, BK, BK_PAD, TPG, tid, vec_k, full_m);
        load_w_int8_tile(W, scales, Bs, n0, 0, k0, N, K, groups_per_row, TN, BK_PAD, TPG, tid);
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
            load_w_int8_tile(W, scales, Bs, n0, N, k0, N, K, groups_per_row, TN, BK_PAD, TPG, tid);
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

    finish_gemm_m3<RM, RN>(acc, acc2, As, Bs, bias, out, p, m0, n0, sm0, sn0, sg, lane, paired);
}

template [[host_name("gemm_m3_int8_32x32_4")]] kernel void gemm_m3_int8<32, 32, 2, 2>(
    device const half *, device const char *, device const float *, device void *,
    constant GemmParams &, device const float *, uint2, uint, uint, uint);
template [[host_name("gemm_m3_int8_32x64_4")]] kernel void gemm_m3_int8<32, 64, 2, 2>(
    device const half *, device const char *, device const float *, device void *,
    constant GemmParams &, device const float *, uint2, uint, uint, uint);
template [[host_name("gemm_m3_int8_64x32_4")]] kernel void gemm_m3_int8<64, 32, 2, 2>(
    device const half *, device const char *, device const float *, device void *,
    constant GemmParams &, device const float *, uint2, uint, uint, uint);
template [[host_name("gemm_m3_int8_64x64_4")]] kernel void gemm_m3_int8<64, 64, 2, 2>(
    device const half *, device const char *, device const float *, device void *,
    constant GemmParams &, device const float *, uint2, uint, uint, uint);

template <int TM, int TN, int SG_M, int SG_N>
kernel void gemm_m3_ternary(device const half *X [[buffer(0)]],
                            device const uint *codes [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device void *out [[buffer(3)]],
                            constant GemmParams &p [[buffer(4)]],
                            device const float *scales [[buffer(5)]],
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

    const int M = p.M, N = p.N, K = p.K;
    const size_t words_per_row = (size_t(uint(K)) + 15u) >> 4u;
    const size_t groups_per_row = (size_t(uint(K)) + 127u) >> 7u;
    const bool aligned_xk = (K & 7) == 0 && (ulong(X) & 15) == 0;
    const bool full_m = m0 + TM <= M;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool vec_k = aligned_xk && (k0 + BK <= K);
        load_x_tile(X, As, m0, k0, M, K, TM, BK, BK_PAD, TPG, tid, vec_k, full_m);
        load_w_ternary_tile(
            codes, scales, Bs, n0, 0, k0, N, K, words_per_row, groups_per_row, TN, BK_PAD, TPG, tid);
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
            load_w_ternary_tile(
                codes, scales, Bs, n0, N, k0, N, K, words_per_row, groups_per_row, TN, BK_PAD, TPG, tid);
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

    finish_gemm_m3<RM, RN>(acc, acc2, As, Bs, bias, out, p, m0, n0, sm0, sn0, sg, lane, paired);
}

template [[host_name("gemm_m3_ternary_32x32_4")]] kernel void gemm_m3_ternary<32, 32, 2, 2>(
    device const half *, device const uint *, device const float *, device void *,
    constant GemmParams &, device const float *, uint2, uint, uint, uint);
template [[host_name("gemm_m3_ternary_32x64_4")]] kernel void gemm_m3_ternary<32, 64, 2, 2>(
    device const half *, device const uint *, device const float *, device void *,
    constant GemmParams &, device const float *, uint2, uint, uint, uint);
template [[host_name("gemm_m3_ternary_64x32_4")]] kernel void gemm_m3_ternary<64, 32, 2, 2>(
    device const half *, device const uint *, device const float *, device void *,
    constant GemmParams &, device const float *, uint2, uint, uint, uint);
template [[host_name("gemm_m3_ternary_64x64_4")]] kernel void gemm_m3_ternary<64, 64, 2, 2>(
    device const half *, device const uint *, device const float *, device void *,
    constant GemmParams &, device const float *, uint2, uint, uint, uint);

// =================================================================================================
// 3. Final Float32 LayerNorm & Elementwise Stream Helpers
// =================================================================================================

kernel void layernorm_rows_f32(device const float *x [[buffer(0)]],
                               device const float *w [[buffer(1)]],
                               device const float *b [[buffer(2)]],
                               device float *y [[buffer(3)]],
                               constant NormParams &p [[buffer(4)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]],
                               uint tpg [[threads_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[32];
    device const float *xr = x + size_t(row) * p.D;
    const uint nsg = (tpg + 31u) / 32u;
    float s = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) s += xr[i];
    s = simd_sum(s);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = lane < nsg ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = part[0] / float(p.D);
    float vv = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        const float d = xr[i] - mean;
        vv += d * d;
    }
    vv = simd_sum(vv);
    if (lane == 0u) part[sg] = vv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = lane < nsg ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(part[0] / float(p.D) + p.eps);
    device float *yr = y + size_t(row) * p.D;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float val = (xr[i] - mean) * inv * w[i];
        if (HAS_BIAS_) val += b[i];
        yr[i] = val;
    }
}

kernel void layernorm_quant_g128_f32_to_half(device const float *x [[buffer(0)]],
                                             device const float *w [[buffer(1)]],
                                             device const float *b [[buffer(2)]],
                                             device half *out [[buffer(3)]],
                                             constant NormParams &p [[buffer(4)]],
                                             uint row [[threadgroup_position_in_grid]],
                                             uint tid [[thread_position_in_threadgroup]],
                                             uint tpg [[threads_per_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[32];
    const uint d = uint(p.D);
    device const float *xr = x + size_t(row) * d;
    const uint nsg = (tpg + 31u) / 32u;
    const size_t row_off = size_t(row) * d;

    if (d <= nsg * 128u) {
        const uint group_col = sg * 128u;
        float raw[4];
        float s = 0.0f;
        _Pragma("unroll")
        for (uint k = 0u; k < 4u; ++k) {
            const uint col = group_col + k * 32u + lane;
            const float val = (col < d) ? xr[col] : 0.0f;
            raw[k] = val;
            s += val;
        }
        s = simd_sum(s);
        if (lane == 0u) part[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = (lane < nsg) ? part[lane] : 0.0f;
            t = simd_sum(t);
            if (lane == 0u) part[0] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = part[0] / float(d);

        float vv = 0.0f;
        _Pragma("unroll")
        for (uint k = 0u; k < 4u; ++k) {
            const uint col = group_col + k * 32u + lane;
            if (col < d) {
                const float diff = raw[k] - mean;
                vv = fma(diff, diff, vv);
            }
        }
        vv = simd_sum(vv);
        if (lane == 0u) part[sg] = vv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = (lane < nsg) ? part[lane] : 0.0f;
            t = simd_sum(t);
            if (lane == 0u) part[0] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt(part[0] / float(d) + p.eps);

        if (group_col < d) {
            float v[4];
            float local_peak = 0.0f;
            _Pragma("unroll")
            for (uint k = 0u; k < 4u; ++k) {
                const uint col = group_col + k * 32u + lane;
                float qv = 0.0f;
                if (col < d) {
                    float nv = (raw[k] - mean) * inv * w[col];
                    if (HAS_BIAS_) nv += b[col];
                    qv = zero_nonfinite(nv);
                }
                v[k] = qv;
                local_peak = max(local_peak, fabs(qv));
            }
            quantize_group128_write(v, local_peak, out, group_col, row_off + group_col, d, lane);
        }
        return;
    }

    float s = 0.0f;
    for (uint i = tid; i < d; i += tpg) s += xr[i];
    s = simd_sum(s);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < nsg) ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = part[0] / float(d);

    float vv = 0.0f;
    for (uint i = tid; i < d; i += tpg) {
        const float diff = xr[i] - mean;
        vv = fma(diff, diff, vv);
    }
    vv = simd_sum(vv);
    if (lane == 0u) part[sg] = vv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < nsg) ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(part[0] / float(d) + p.eps);

    for (uint group_col = sg * 128u; group_col < d; group_col += nsg * 128u) {
        float v[4];
        float local_peak = 0.0f;
        _Pragma("unroll")
        for (uint k = 0u; k < 4u; ++k) {
            const uint col = group_col + k * 32u + lane;
            float qv = 0.0f;
            if (col < d) {
                float nv = (xr[col] - mean) * inv * w[col];
                if (HAS_BIAS_) nv += b[col];
                qv = zero_nonfinite(nv);
            }
            v[k] = qv;
            local_peak = max(local_peak, fabs(qv));
        }
        quantize_group128_write(v, local_peak, out, group_col, row_off + group_col, d, lane);
    }
}

kernel void scale_f32_inplace(device float *x [[buffer(0)]],
                              constant VecScalarParams &p [[buffer(1)]],
                              uint gid [[thread_position_in_grid]])
{
    if (gid < p.count) x[gid] *= p.scale;
}

kernel void add_f32_inplace(device const float *src [[buffer(0)]],
                            device float *dst [[buffer(1)]],
                            constant uint &count [[buffer(2)]],
                            uint gid [[thread_position_in_grid]])
{
    if (gid < count) dst[gid] += src[gid];
}

// =================================================================================================
// 4. AudioEncoder Kernels (Whisper / Voxtral / MOSS): Conv Columns & Flash Attention (HD == 64)
// =================================================================================================

kernel void conv_columns_f32_to_half(device const float *x [[buffer(0)]],
                                     device half *cols [[buffer(1)]],
                                     constant ConvColsParams &p [[buffer(2)]],
                                     uint gid [[thread_position_in_grid]])
{
    const uint row_stride = 3u * p.in_ch;
    const uint total = p.out_len * row_stride;
    if (gid >= total) return;
    const uint t = gid / row_stride;
    const uint rem = gid - t * row_stride;
    const uint c = rem / 3u;
    const uint k = rem - c * 3u;
    const int src_t = int(t * p.stride + k) - 1;
    half val = half(0.0f);
    if (src_t >= 0 && uint(src_t) < p.in_len) {
        val = half(x[size_t(src_t) * p.in_ch + c]);
    }
    cols[gid] = val;
}

kernel void conv_columns_half(device const half *x [[buffer(0)]],
                              device half *cols [[buffer(1)]],
                              constant ConvColsParams &p [[buffer(2)]],
                              uint gid [[thread_position_in_grid]])
{
    const uint row_stride = 3u * p.in_ch;
    const uint total = p.out_len * row_stride;
    if (gid >= total) return;
    const uint t = gid / row_stride;
    const uint rem = gid - t * row_stride;
    const uint c = rem / 3u;
    const uint k = rem - c * 3u;
    const int src_t = int(t * p.stride + k) - 1;
    half val = half(0.0f);
    if (src_t >= 0 && uint(src_t) < p.in_len) {
        val = x[size_t(src_t) * p.in_ch + c];
    }
    cols[gid] = val;
}

kernel void flash_attn_whisper_half(device const half *qkv [[buffer(0)]],
                                    device half *out [[buffer(1)]],
                                    constant FlashAttnParams &p [[buffer(2)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]])
{
    // 4 SIMD groups (128 threads total); BQ=32, BK=32, HD=64 hardware simdgroup_half8x8 FA2.
    constexpr uint HD = 64u;
    constexpr uint HD_PAD = 72u;
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint DT = HD / 8u;
    constexpr uint KT = BK / 8u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint h = tgid.y;
    const uint q0_tg = tgid.x * BQ;
    const uint q0_sg = q0_tg + sg * 8u;
    const uint head_off = h * HD;
    const size_t qkv_stride = size_t(p.D) * 3u;
    const bool qkv_vec_ok = ((p.D & 7u) == 0u) && ((ulong(qkv) & 15u) == 0u);
    const bool out_vec_ok = ((p.D & 7u) == 0u) && ((ulong(out) & 15u) == 0u);

    alignas(16) threadgroup half KVs[BQ * HD_PAD];
    alignas(16) threadgroup float Ps[4u * 256u];
    alignas(16) threadgroup half Ph[4u * 256u];

    // Load Q[32 x 64] cooperatively into KVs and pull into sg's q_frag[8].
    for (uint idx = tid; idx < BQ * 8u; idx += 128u) {
        const uint lr = idx >> 3u;
        const uint lc = (idx & 7u) * 8u;
        const uint gr = q0_tg + lr;
        threadgroup half *dst = KVs + lr * HD_PAD + lc;
        if (gr < p.T) {
            const size_t q_off = size_t(gr) * qkv_stride + head_off + lc;
            if (qkv_vec_ok) {
                *(threadgroup uint4 *)dst = *(device const uint4 *)(qkv + q_off);
            } else {
                _Pragma("unroll")
                for (uint i = 0u; i < 8u; ++i) dst[i] = qkv[q_off + i];
            }
        } else {
            *(threadgroup uint4 *)dst = uint4(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_frag[DT];
    _Pragma("unroll")
    for (uint d = 0u; d < DT; ++d) {
        simdgroup_load(q_frag[d], KVs + (sg * 8u) * HD_PAD + d * 8u, HD_PAD);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[DT];
    _Pragma("unroll")
    for (uint d = 0u; d < DT; ++d) {
        acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const float scale_log2 = p.scale * LOG2E;
    const uint r = lane >> 2u;
    const uint c_base = (lane & 3u) * 8u;
    float m_row = 0.0f;
    float l_row = 0.0f;
    bool has_row = false;

    for (uint k_start = 0u; k_start < p.T; k_start += BK) {
        const uint kv_len = min(BK, p.T - k_start);

        // 1. Load K[32 x 64] into KVs.
        for (uint idx = tid; idx < BK * 8u; idx += 128u) {
            const uint lr = idx >> 3u;
            const uint lc = (idx & 7u) * 8u;
            threadgroup half *dst = KVs + lr * HD_PAD + lc;
            if (lr < kv_len) {
                const size_t k_off = size_t(k_start + lr) * qkv_stride + p.D + head_off + lc;
                if (qkv_vec_ok) {
                    *(threadgroup uint4 *)dst = *(device const uint4 *)(qkv + k_off);
                } else {
                    _Pragma("unroll")
                    for (uint i = 0u; i < 8u; ++i) dst[i] = qkv[k_off + i];
                }
            } else {
                *(threadgroup uint4 *)dst = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[8 x 32] = Q[8 x 64] @ K[32 x 64]^T -> Ps[sg * 256].
        _Pragma("unroll")
        for (uint kt = 0u; kt < KT; ++kt) {
            simdgroup_float8x8 s_frag = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            _Pragma("unroll")
            for (uint d = 0u; d < DT; ++d) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, KVs + kt * 8u * HD_PAD + d * 8u, HD_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_frag, q_frag[d], k_frag, s_frag);
            }
            simdgroup_store(s_frag, Ps + sg * 256u + kt * 8u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Load V[32 x 64] into KVs while each SIMD group computes online softmax in Ps -> Ph.
        for (uint idx = tid; idx < BK * 8u; idx += 128u) {
            const uint lr = idx >> 3u;
            const uint lc = (idx & 7u) * 8u;
            threadgroup half *dst = KVs + lr * HD_PAD + lc;
            if (lr < kv_len) {
                const size_t v_off = size_t(k_start + lr) * qkv_stride + p.D * 2u + head_off + lc;
                if (qkv_vec_ok) {
                    *(threadgroup uint4 *)dst = *(device const uint4 *)(qkv + v_off);
                } else {
                    _Pragma("unroll")
                    for (uint i = 0u; i < 8u; ++i) dst[i] = qkv[v_off + i];
                }
            } else {
                *(threadgroup uint4 *)dst = uint4(0u);
            }
        }

        float sv[8];
        float local_max = 0.0f;
        uint local_valid = 0u;
        _Pragma("unroll")
        for (uint c = 0u; c < 8u; ++c) {
            const uint kc = c_base + c;
            if (kc < kv_len) {
                const float s = Ps[sg * 256u + r * 32u + kc] * scale_log2;
                sv[c] = s;
                local_max = (local_valid != 0u) ? max(local_max, s) : s;
                local_valid = 1u;
            } else {
                sv[c] = 0.0f;
            }
        }
        _Pragma("unroll")
        for (ushort mask = 1u; mask <= 2u; mask <<= 1u) {
            const float other_max = simd_shuffle_xor(local_max, mask);
            const uint other_valid = simd_shuffle_xor(local_valid, mask);
            if (other_valid != 0u) {
                local_max = (local_valid != 0u) ? max(local_max, other_max) : other_max;
                local_valid = 1u;
            }
        }

        const float m_old = m_row;
        const bool has_old = has_row;
        const float m_new = has_old ? max(m_old, local_max) : local_max;
        const float alpha = has_old ? exp2(m_old - m_new) : 0.0f;
        m_row = m_new;
        has_row = true;

        float local_sum = 0.0f;
        _Pragma("unroll")
        for (uint c = 0u; c < 8u; ++c) {
            const uint kc = c_base + c;
            float w = 0.0f;
            if (kc < kv_len) {
                w = exp2(sv[c] - m_new);
                local_sum += w;
            }
            Ph[sg * 256u + r * 32u + kc] = half(w);
        }
        local_sum += simd_shuffle_xor(local_sum, 1u);
        local_sum += simd_shuffle_xor(local_sum, 2u);
        l_row = fma(l_row, alpha, local_sum);

        if (simd_any(has_old && (m_new > m_old))) {
            _Pragma("unroll")
            for (uint d_off = 0u; d_off < DT; d_off += 4u) {
                _Pragma("unroll")
                for (uint ic = 0u; ic < 4u; ++ic) {
                    simdgroup_store(acc[d_off + ic], Ps + sg * 256u + ic * 8u, 32u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup float4 *p4 = (threadgroup float4 *)(Ps + sg * 256u + r * 32u + c_base);
                p4[0] *= alpha;
                p4[1] *= alpha;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("unroll")
                for (uint ic = 0u; ic < 4u; ++ic) {
                    simdgroup_load(acc[d_off + ic], Ps + sg * 256u + ic * 8u, 32u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. acc[8] += Ph[8 x 32] @ V[32 x 64].
        _Pragma("unroll")
        for (uint kt = 0u; kt < KT; ++kt) {
            simdgroup_half8x8 p_frag;
            simdgroup_load(p_frag, Ph + sg * 256u + kt * 8u, 32u);
            _Pragma("unroll")
            for (uint d = 0u; d < DT; ++d) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, KVs + kt * 8u * HD_PAD + d * 8u, HD_PAD);
                simdgroup_multiply_accumulate(acc[d], p_frag, v_frag, acc[d]);
            }
        }
        if (k_start + BK < p.T) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float inv_l = (has_row && l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
    const uint out_r = q0_sg + r;
    _Pragma("unroll")
    for (uint d_off = 0u; d_off < DT; d_off += 4u) {
        _Pragma("unroll")
        for (uint ic = 0u; ic < 4u; ++ic) {
            simdgroup_store(acc[d_off + ic], Ps + sg * 256u + ic * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (out_r < p.T) {
            threadgroup const float4 *p4 =
                (threadgroup const float4 *)(Ps + sg * 256u + r * 32u + c_base);
            const half4 h0 = half4(p4[0] * inv_l);
            const half4 h1 = half4(p4[1] * inv_l);
            const size_t o_base = size_t(out_r) * p.D + head_off + d_off * 8u + c_base;
            if (out_vec_ok) {
                *(device half4 *)(out + o_base) = h0;
                *(device half4 *)(out + o_base + 4u) = h1;
            } else {
                out[o_base + 0u] = h0.x;
                out[o_base + 1u] = h0.y;
                out[o_base + 2u] = h0.z;
                out[o_base + 3u] = h0.w;
                out[o_base + 4u] = h1.x;
                out[o_base + 5u] = h1.y;
                out[o_base + 6u] = h1.z;
                out[o_base + 7u] = h1.w;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =================================================================================================
// 5. FastConformer Kernels (Parakeet / Canary): Relative Pos Attention & Depthwise Conv
// =================================================================================================

kernel void split_heads_half(device const half *src [[buffer(0)]],
                             device half *dst [[buffer(1)]],
                             constant SplitHeadsParams &p [[buffer(2)]],
                             uint gid [[thread_position_in_grid]])
{
    const uint d = p.heads * p.hd;
    const uint total = p.rows * d;
    if (gid >= total) return;
    const uint r = gid / d;
    const uint col = gid - r * d;
    const uint h = col / p.hd;
    const uint hd_idx = col - h * p.hd;
    dst[(size_t(h) * p.rows + r) * p.hd + hd_idx] = src[gid];
}

kernel void rel_pos_scores_half(device const half *qkv [[buffer(0)]],
                                device const half *rel [[buffer(1)]],
                                device const float *bias_u [[buffer(2)]],
                                device const float *bias_v [[buffer(3)]],
                                device float *scores [[buffer(4)]],
                                constant RelPosParams &p [[buffer(5)]],
                                uint3 tgid [[threadgroup_position_in_grid]],
                                uint3 lid [[thread_position_in_threadgroup]])
{
    const uint tx = lid.x;
    const uint ty = lid.y;
    const uint tid = ty * 16u + tx;
    const uint j0 = tgid.x * 16u;
    const uint i0 = tgid.y * 16u;
    const uint h = tgid.z;
    const uint i = i0 + ty;
    const uint j = j0 + tx;

    const size_t qkv_stride = size_t(p.D) * 3u;
    const size_t rel_len = size_t(p.reach) * 2u + 1u;
    const int pos_min = int(p.reach) + int(j0) - int(i0) - 15;

    alignas(16) threadgroup float Qu[16][32];
    alignas(16) threadgroup float Qv[16][32];
    alignas(16) threadgroup half Ks[16][32];
    alignas(16) threadgroup half Rs[31][32];

    float acc = 0.0f;
    for (uint d_base = 0u; d_base < p.hd; d_base += 32u) {
        for (uint idx = tid; idx < 16u * 32u; idx += 256u) {
            const uint r = idx >> 5u;
            const uint dd = idx & 31u;
            const uint d = d_base + dd;
            if (d < p.hd) {
                const float bu = bias_u[size_t(h) * p.hd + d];
                const float bv = bias_v[size_t(h) * p.hd + d];
                const float qv = (i0 + r < p.T)
                    ? float(qkv[size_t(i0 + r) * qkv_stride + h * p.hd + d])
                    : 0.0f;
                Qu[r][dd] = qv + bu;
                Qv[r][dd] = qv + bv;
                Ks[r][dd] = (j0 + r < p.T)
                    ? qkv[size_t(j0 + r) * qkv_stride + p.D + h * p.hd + d]
                    : half(0.0f);
            } else {
                Qu[r][dd] = 0.0f;
                Qv[r][dd] = 0.0f;
                Ks[r][dd] = half(0.0f);
            }
        }
        for (uint idx = tid; idx < 31u * 32u; idx += 256u) {
            const uint rr = idx >> 5u;
            const uint dd = idx & 31u;
            const uint d = d_base + dd;
            const int pos = pos_min + int(rr);
            half rv = half(0.0f);
            if (pos >= 0 && pos <= int(2u * p.reach) && d < p.hd) {
                rv = rel[(size_t(h) * rel_len + uint(pos)) * p.hd + d];
            }
            Rs[rr][dd] = rv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint d_len = min(32u, p.hd - d_base);
        const uint r_idx = 15u + tx - ty;
        for (uint dd = 0u; dd < d_len; ++dd) {
            acc = fma(Qu[ty][dd], float(Ks[tx][dd]), fma(Qv[ty][dd], float(Rs[r_idx][dd]), acc));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (i < p.T && j < p.T) {
        scores[(size_t(h) * p.T + i) * p.T + j] = acc * p.scale;
    }
}

kernel void softmax_rows_f32(device float *scores [[buffer(0)]],
                             constant SoftmaxParams &p [[buffer(1)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint tpg [[threads_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows || p.cols == 0u) return;
    threadgroup float part[32];
    device float *rptr = scores + size_t(row) * p.cols;
    const uint nsg = (tpg + 31u) / 32u;

    float m = (tid < p.cols) ? rptr[tid] : rptr[0];
    for (uint c = tid + tpg; c < p.cols; c += tpg) {
        m = max(m, rptr[c]);
    }
    m = simd_max(m);
    if (lane == 0u) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < nsg) ? part[lane] : part[0];
        t = simd_max(t);
        if (lane == 0u) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rmax = part[0];

    float ss = 0.0f;
    for (uint c = tid; c < p.cols; c += tpg) {
        ss += exp(rptr[c] - rmax);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < nsg) ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float denom = part[0];
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    for (uint c = tid; c < p.cols; c += tpg) {
        rptr[c] = exp(rptr[c] - rmax) * inv;
    }
}

kernel void attn_weighted_sum_half(device const float *scores [[buffer(0)]],
                                   device const half *qkv [[buffer(1)]],
                                   device half *out [[buffer(2)]],
                                   constant WeightedSumParams &p [[buffer(3)]],
                                   uint3 tgid [[threadgroup_position_in_grid]],
                                   uint3 lid [[thread_position_in_threadgroup]])
{
    constexpr uint BJ = 32u;
    const uint tx = lid.x;
    const uint ty = lid.y;
    const uint tid = ty * 16u + tx;
    const uint d0 = tgid.x * 16u;
    const uint i0 = tgid.y * 16u;
    const uint h = tgid.z;
    const uint d = d0 + tx;
    const uint i = i0 + ty;
    const size_t qkv_stride = size_t(p.D) * 3u;
    const size_t s_base = size_t(h) * p.T * p.T;

    alignas(16) threadgroup float Ss[16][32];
    alignas(16) threadgroup half Vs[32][16];

    float acc = 0.0f;
    for (uint j0 = 0u; j0 < p.T; j0 += BJ) {
        for (uint idx = tid; idx < 16u * 32u; idx += 256u) {
            const uint rr = idx >> 5u;
            const uint cc = idx & 31u;
            const uint gr = i0 + rr;
            const uint gc = j0 + cc;
            Ss[rr][cc] = (gr < p.T && gc < p.T) ? scores[s_base + size_t(gr) * p.T + gc] : 0.0f;
        }
        for (uint idx = tid; idx < 32u * 16u; idx += 256u) {
            const uint rr = idx >> 4u;
            const uint cc = idx & 15u;
            const uint gj = j0 + rr;
            const uint gd = d0 + cc;
            Vs[rr][cc] = (gj < p.T && gd < p.hd)
                ? qkv[size_t(gj) * qkv_stride + p.D * 2u + h * p.hd + gd]
                : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint j_len = min(BJ, p.T - j0);
        for (uint jj = 0u; jj < j_len; ++jj) {
            acc = fma(Ss[ty][jj], float(Vs[jj][tx]), acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (i < p.T && d < p.hd) {
        out[size_t(i) * p.D + h * p.hd + d] = half(acc);
    }
}

kernel void dwconv_bn_silu_half(device const half *x [[buffer(0)]],
                                device const float *dw [[buffer(1)]],
                                device const float *bn_scale [[buffer(2)]],
                                device const float *bn_shift [[buffer(3)]],
                                device half *out [[buffer(4)]],
                                constant DwConvParams &p [[buffer(5)]],
                                uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.D || t >= p.T) return;
    const int half_k = int((p.ksize - 1u) / 2u);
    float acc = 0.0f;
    for (uint k = 0u; k < p.ksize; ++k) {
        const int src = int(t) + int(k) - half_k;
        if (src >= 0 && uint(src) < p.T) {
            acc = fma(dw[size_t(k) * p.D + c], float(x[size_t(src) * p.D + c]), acc);
        }
    }
    const float y = fma(acc, bn_scale[c], bn_shift[c]);
    out[size_t(t) * p.D + c] = half(act_silu(y));
}

template <int HD>
kernel void rel_pos_flash_attn_half(device const half *qkv [[buffer(0)]],
                                    device const half *rel [[buffer(1)]],
                                    device const float *bias_u [[buffer(2)]],
                                    device const float *bias_v [[buffer(3)]],
                                    device half *out [[buffer(4)]],
                                    constant RelPosParams &p [[buffer(5)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]])
{
    // 4 SIMD groups (128 threads); BQ=32, BK=32, BD=32 fused Transformer-XL relative-pos FA2.
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint BD = 32u;
    constexpr uint BD_PAD = 40u;
    constexpr uint DT = uint(HD) / 8u;
    constexpr uint KT = BK / 8u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint q0_tg = tgid.x * BQ;
    const uint h = tgid.y;
    const uint q0_sg = q0_tg + sg * 8u;
    const uint head_off = h * uint(HD);
    const size_t qkv_stride = size_t(p.D) * 3u;
    const size_t rel_len = size_t(p.reach) * 2u + 1u;
    const size_t rel_head_off = size_t(h) * rel_len * uint(HD);

    const bool qkv_vec_ok = ((p.D & 7u) == 0u) && ((ulong(qkv) & 15u) == 0u);
    const bool rel_vec_ok = ((uint(HD) & 7u) == 0u) && ((ulong(rel) & 15u) == 0u);
    const bool bias_vec_ok =
        ((p.D & 7u) == 0u) && (((ulong(bias_u) | ulong(bias_v)) & 15u) == 0u);
    const bool out_vec_ok = ((p.D & 7u) == 0u) && ((ulong(out) & 15u) == 0u);

    alignas(16) threadgroup half Qbuf[2u * BQ * BD_PAD];
    alignas(16) threadgroup half KVs[BK * BD_PAD];
    alignas(16) threadgroup half Rs[64u * BD_PAD];
    alignas(16) threadgroup float Ps[4u * 320u];
    alignas(16) threadgroup half Ph[4u * 256u];

    threadgroup half *Qus = Qbuf;
    threadgroup half *Qvs = Qbuf + BQ * BD_PAD;

    simdgroup_float8x8 acc[DT];
    _Pragma("unroll")
    for (uint d = 0u; d < DT; ++d) {
        acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const float scale_log2 = p.scale * LOG2E;
    const uint r = lane >> 2u;
    const uint c_base = (lane & 3u) * 8u;
    const uint rel_shift = 7u - r;
    const uint r_sg_base = (3u - sg) * 8u;
    float m_row = 0.0f;
    float l_row = 0.0f;
    bool has_row = false;

    for (uint k_start = 0u; k_start < p.T; k_start += BK) {
        const uint kv_len = min(BK, p.T - k_start);
        const int pos_base_tg = int(p.reach) + int(k_start) - int(q0_tg) - 31;

        simdgroup_float8x8 s_frag[KT];
        simdgroup_float8x8 r_frag[5];
        _Pragma("unroll")
        for (uint kt = 0u; kt < KT; ++kt) {
            s_frag[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        _Pragma("unroll")
        for (uint rt = 0u; rt < 5u; ++rt) {
            r_frag[rt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        // 1. Accumulate Qu @ K^T (s_frag[4]) and Qv @ R^T (r_frag[5]) across d_base chunks of 32.
        for (uint d_base = 0u; d_base < uint(HD); d_base += BD) {
            const uint lr = tid >> 2u;
            const uint lc = (tid & 3u) * 8u;

            const uint q_gr = q0_tg + lr;
            const bool q_in = (q_gr < p.T);
            if (q_in) {
                float4 qf0, qf1;
                const size_t q_off = size_t(q_gr) * qkv_stride + head_off + d_base + lc;
                if (qkv_vec_ok) {
                    const uint4 raw = *(device const uint4 *)(qkv + q_off);
                    qf0 = float4(as_type<half4>(raw.xy));
                    qf1 = float4(as_type<half4>(raw.zw));
                } else {
                    qf0 = float4(float(qkv[q_off + 0u]), float(qkv[q_off + 1u]),
                                 float(qkv[q_off + 2u]), float(qkv[q_off + 3u]));
                    qf1 = float4(float(qkv[q_off + 4u]), float(qkv[q_off + 5u]),
                                 float(qkv[q_off + 6u]), float(qkv[q_off + 7u]));
                }
                const size_t b_off = size_t(head_off) + d_base + lc;
                float4 bu0, bu1, bv0, bv1;
                if (bias_vec_ok) {
                    bu0 = *(device const float4 *)(bias_u + b_off);
                    bu1 = *(device const float4 *)(bias_u + b_off + 4u);
                    bv0 = *(device const float4 *)(bias_v + b_off);
                    bv1 = *(device const float4 *)(bias_v + b_off + 4u);
                } else {
                    bu0 = float4(bias_u[b_off + 0u], bias_u[b_off + 1u],
                                 bias_u[b_off + 2u], bias_u[b_off + 3u]);
                    bu1 = float4(bias_u[b_off + 4u], bias_u[b_off + 5u],
                                 bias_u[b_off + 6u], bias_u[b_off + 7u]);
                    bv0 = float4(bias_v[b_off + 0u], bias_v[b_off + 1u],
                                 bias_v[b_off + 2u], bias_v[b_off + 3u]);
                    bv1 = float4(bias_v[b_off + 4u], bias_v[b_off + 5u],
                                 bias_v[b_off + 6u], bias_v[b_off + 7u]);
                }
                *(threadgroup half4 *)(Qus + lr * BD_PAD + lc) = half4(qf0 + bu0);
                *(threadgroup half4 *)(Qus + lr * BD_PAD + lc + 4u) = half4(qf1 + bu1);
                *(threadgroup half4 *)(Qvs + lr * BD_PAD + lc) = half4(qf0 + bv0);
                *(threadgroup half4 *)(Qvs + lr * BD_PAD + lc + 4u) = half4(qf1 + bv1);
            } else {
                *(threadgroup uint4 *)(Qus + lr * BD_PAD + lc) = uint4(0u);
                *(threadgroup uint4 *)(Qvs + lr * BD_PAD + lc) = uint4(0u);
            }

            threadgroup half *k_dst = KVs + lr * BD_PAD + lc;
            if (lr < kv_len) {
                const size_t k_off =
                    size_t(k_start + lr) * qkv_stride + p.D + head_off + d_base + lc;
                if (qkv_vec_ok) {
                    *(threadgroup uint4 *)k_dst = *(device const uint4 *)(qkv + k_off);
                } else {
                    _Pragma("unroll")
                    for (uint i = 0u; i < 8u; ++i) k_dst[i] = qkv[k_off + i];
                }
            } else {
                *(threadgroup uint4 *)k_dst = uint4(0u);
            }

            _Pragma("unroll")
            for (uint iter = 0u; iter < 2u; ++iter) {
                const uint idx = tid + iter * 128u;
                const uint rr = idx >> 2u;
                const uint rc = (idx & 3u) * 8u;
                const int pos = pos_base_tg + int(rr);
                threadgroup half *r_dst = Rs + rr * BD_PAD + rc;
                if (rr < 63u && pos >= 0 && pos <= int(2u * p.reach)) {
                    const size_t r_off = rel_head_off + size_t(pos) * uint(HD) + d_base + rc;
                    if (rel_vec_ok) {
                        *(threadgroup uint4 *)r_dst = *(device const uint4 *)(rel + r_off);
                    } else {
                        _Pragma("unroll")
                        for (uint i = 0u; i < 8u; ++i) r_dst[i] = rel[r_off + i];
                    }
                } else {
                    *(threadgroup uint4 *)r_dst = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("unroll")
            for (uint kk = 0u; kk < BD; kk += 8u) {
                simdgroup_half8x8 qu_f, qv_f;
                simdgroup_load(qu_f, Qus + (sg * 8u) * BD_PAD + kk, BD_PAD);
                simdgroup_load(qv_f, Qvs + (sg * 8u) * BD_PAD + kk, BD_PAD);
                _Pragma("unroll")
                for (uint kt = 0u; kt < KT; ++kt) {
                    simdgroup_half8x8 k_f;
                    simdgroup_load(k_f, KVs + kt * 8u * BD_PAD + kk, BD_PAD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_frag[kt], qu_f, k_f, s_frag[kt]);
                }
                _Pragma("unroll")
                for (uint rt = 0u; rt < 5u; ++rt) {
                    simdgroup_half8x8 r_f;
                    simdgroup_load(
                        r_f, Rs + (r_sg_base + rt * 8u) * BD_PAD + kk, BD_PAD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(r_frag[rt], qv_f, r_f, r_frag[rt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2. Store s_frag -> Ss (aliased onto dead Qbuf) and r_frag -> Ps, then online softmax.
        threadgroup float *Ss = (threadgroup float *)Qbuf;
        _Pragma("unroll")
        for (uint kt = 0u; kt < KT; ++kt) {
            simdgroup_store(s_frag[kt], Ss + sg * 256u + kt * 8u, 32u);
        }
        _Pragma("unroll")
        for (uint rt = 0u; rt < 5u; ++rt) {
            simdgroup_store(r_frag[rt], Ps + sg * 320u + rt * 8u, 40u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float sv[8];
        float local_max = 0.0f;
        uint local_valid = 0u;
        _Pragma("unroll")
        for (uint c = 0u; c < 8u; ++c) {
            const uint kc = c_base + c;
            if (kc < kv_len) {
                const float s_raw =
                    Ss[sg * 256u + r * 32u + kc] + Ps[sg * 320u + r * 40u + rel_shift + kc];
                const float s = s_raw * scale_log2;
                sv[c] = s;
                local_max = (local_valid != 0u) ? max(local_max, s) : s;
                local_valid = 1u;
            } else {
                sv[c] = 0.0f;
            }
        }
        _Pragma("unroll")
        for (ushort mask = 1u; mask <= 2u; mask <<= 1u) {
            const float other_max = simd_shuffle_xor(local_max, mask);
            const uint other_valid = simd_shuffle_xor(local_valid, mask);
            if (other_valid != 0u) {
                local_max = (local_valid != 0u) ? max(local_max, other_max) : other_max;
                local_valid = 1u;
            }
        }

        const float m_old = m_row;
        const bool has_old = has_row;
        const float m_new = has_old ? max(m_old, local_max) : local_max;
        const float alpha = has_old ? exp2(m_old - m_new) : 0.0f;
        m_row = m_new;
        has_row = true;

        float local_sum = 0.0f;
        _Pragma("unroll")
        for (uint c = 0u; c < 8u; ++c) {
            const uint kc = c_base + c;
            float w = 0.0f;
            if (kc < kv_len) {
                w = exp2(sv[c] - m_new);
                local_sum += w;
            }
            Ph[sg * 256u + r * 32u + kc] = half(w);
        }
        local_sum += simd_shuffle_xor(local_sum, 1u);
        local_sum += simd_shuffle_xor(local_sum, 2u);
        l_row = fma(l_row, alpha, local_sum);

        if (simd_any(has_old && (m_new > m_old))) {
            for (uint d_off = 0u; d_off < DT; d_off += 4u) {
                _Pragma("unroll")
                for (uint ic = 0u; ic < 4u; ++ic) {
                    simdgroup_store(acc[d_off + ic], Ps + sg * 320u + ic * 8u, 32u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup float4 *p4 = (threadgroup float4 *)(Ps + sg * 320u + r * 32u + c_base);
                p4[0] *= alpha;
                p4[1] *= alpha;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("unroll")
                for (uint ic = 0u; ic < 4u; ++ic) {
                    simdgroup_load(acc[d_off + ic], Ps + sg * 320u + ic * 8u, 32u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // 3. Stream V[32 x BD] slices through KVs and accumulate acc += Ph @ V.
        for (uint d_base = 0u; d_base < uint(HD); d_base += BD) {
            const uint lr = tid >> 2u;
            const uint lc = (tid & 3u) * 8u;
            threadgroup half *v_dst = KVs + lr * BD_PAD + lc;
            if (lr < kv_len) {
                const size_t v_off =
                    size_t(k_start + lr) * qkv_stride + p.D * 2u + head_off + d_base + lc;
                if (qkv_vec_ok) {
                    *(threadgroup uint4 *)v_dst = *(device const uint4 *)(qkv + v_off);
                } else {
                    _Pragma("unroll")
                    for (uint i = 0u; i < 8u; ++i) v_dst[i] = qkv[v_off + i];
                }
            } else {
                *(threadgroup uint4 *)v_dst = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint d_tile = d_base >> 3u;
            _Pragma("unroll")
            for (uint kt = 0u; kt < KT; ++kt) {
                simdgroup_half8x8 p_frag;
                simdgroup_load(p_frag, Ph + sg * 256u + kt * 8u, 32u);
                _Pragma("unroll")
                for (uint dt = 0u; dt < 4u; ++dt) {
                    simdgroup_half8x8 v_frag;
                    simdgroup_load(v_frag, KVs + kt * 8u * BD_PAD + dt * 8u, BD_PAD);
                    simdgroup_multiply_accumulate(
                        acc[d_tile + dt], p_frag, v_frag, acc[d_tile + dt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float inv_l = (has_row && l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
    const uint out_r = q0_sg + r;
    for (uint d_off = 0u; d_off < DT; d_off += 4u) {
        _Pragma("unroll")
        for (uint ic = 0u; ic < 4u; ++ic) {
            simdgroup_store(acc[d_off + ic], Ps + sg * 320u + ic * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (out_r < p.T) {
            threadgroup const float4 *p4 =
                (threadgroup const float4 *)(Ps + sg * 320u + r * 32u + c_base);
            const half4 h0 = half4(p4[0] * inv_l);
            const half4 h1 = half4(p4[1] * inv_l);
            const size_t o_base = size_t(out_r) * p.D + head_off + d_off * 8u + c_base;
            if (out_vec_ok) {
                *(device half4 *)(out + o_base) = h0;
                *(device half4 *)(out + o_base + 4u) = h1;
            } else {
                out[o_base + 0u] = h0.x;
                out[o_base + 1u] = h0.y;
                out[o_base + 2u] = h0.z;
                out[o_base + 3u] = h0.w;
                out[o_base + 4u] = h1.x;
                out[o_base + 5u] = h1.y;
                out[o_base + 6u] = h1.z;
                out[o_base + 7u] = h1.w;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("rel_pos_flash_attn_half64")]] kernel void rel_pos_flash_attn_half<64>(
    device const half *, device const half *, device const float *, device const float *,
    device half *, constant RelPosParams &, uint2, uint, uint, uint);
template [[host_name("rel_pos_flash_attn_half128")]] kernel void rel_pos_flash_attn_half<128>(
    device const half *, device const half *, device const float *, device const float *,
    device half *, constant RelPosParams &, uint2, uint, uint, uint);
