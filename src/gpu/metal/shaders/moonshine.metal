// =================================================================================================
// Trit resident Metal kernels for Moonshine (Useful Sensors, tiny & base, Apple Silicon Metal 3.1+).
// Standalone MTLLibrary compiled with -std=metal3.1 -Wall -Werror.
// =================================================================================================

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint MS_EPI_HALF = 0u;
constant uint MS_EPI_GELU_EXACT_HALF = 1u;
constant uint MS_EPI_GELU_TANH_HALF = 2u;
constant uint MS_EPI_F32 = 3u;
constant uint MS_EPI_RESIDUAL_F32 = 4u;
constant uint MS_EPI_TANH_HALF = 5u;
constant uint MS_EPI_TANH_F32 = 6u;
constant uint MS_EPI_GELU_EXACT_F32 = 7u;

struct MsConvColsParams {
    uint in_len;
    uint in_ch;
    uint out_len;
    uint ksize;
    uint stride;
    uint pad;
    uint pad0;
    uint pad1;
};

struct MsGnReduceParams {
    uint total;
    uint num_tg;
    uint pad0;
    uint pad1;
};

struct MsGnFinalizeParams {
    uint num_partials;
    uint total;
    uint mode;
    float eps;
};

struct MsGnApplyParams {
    uint total;
    uint d;
    uint pad0;
    uint pad1;
};

struct MsNormParams {
    uint rows;
    uint d;
    float eps;
    uint flags;
};

struct MsGemmParams {
    int M;
    int N;
    int K;
    uint epi;
    uint has_bias;
    float scale;
    uint pad0;
    uint pad1;
};

struct MsRopeParams {
    uint rows;
    uint row_stride;
    uint k_off;
    uint heads;
    uint hd;
    uint rotary_half;
    uint pos_offset;
    uint pos_step;
    uint table_len;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MsEncAttnParams {
    uint frames;
    uint d;
    uint heads;
    uint hd;
};

struct MsEmbedParams {
    uint m;
    uint d;
    uint pad0;
    uint pad1;
};

struct MsGemvParams {
    int N;
    int K;
    uint epi;
    uint has_bias;
};

struct MsMlpActParams {
    uint m;
    uint ffn;
    uint pad0;
    uint pad1;
};

struct MsKvAppendParams {
    uint m;
    uint heads;
    uint hd;
    uint d;
    uint pos;
    uint t_base;
    uint src_bank;
    uint dst_bank;
    uint bank_stride;
    uint beam_stride;
    uint layer_off;
    uint head_stride;
};

struct MsDecSelfAttnParams {
    uint m;
    uint heads;
    uint hd;
    uint d;
    uint nkeys;
    uint bank_off;
    uint beam_stride;
    uint layer_off;
    uint head_stride;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MsDecCrossAttnParams {
    uint m;
    uint heads;
    uint hd;
    uint d;
    uint frames;
    uint pad0;
    uint pad1;
    uint pad2;
};

inline float ms_tanh(float x) {
    const float ax = fabs(x);
    if (ax >= 10.0f) return (x >= 0.0f) ? 1.0f : -1.0f;
    const float e = exp(-2.0f * ax);
    const float t = (1.0f - e) / (1.0f + e);
    return (x >= 0.0f) ? t : -t;
}

inline float ms_silu(float x) {
    return (x < -80.0f) ? 0.0f : (x / (1.0f + exp(-x)));
}

// Exact-form GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`) matching Trit CPU `activation::gelu`.
inline float ms_gelu_exact(float x) {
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

inline float ms_gelu_tanh(float x) {
    const float x3 = x * x * x;
    const float inner = 0.7978846f * fma(0.044715f, x3, x);
    return 0.5f * x * (1.0f + ms_tanh(inner));
}

// =================================================================================================
// 1. Conv1d im2col & 1-Group GroupNorm
// =================================================================================================

kernel void ms_conv_cols_f32_to_half(device const float *x [[buffer(0)]],
                                     device half *cols [[buffer(1)]],
                                     constant MsConvColsParams &p [[buffer(2)]],
                                     uint gid [[thread_position_in_grid]])
{
    const uint row_stride = p.in_ch * p.ksize;
    const size_t total = size_t(p.out_len) * size_t(row_stride);
    if (size_t(gid) >= total) return;
    const uint t = gid / row_stride;
    const uint rem = gid - t * row_stride;
    const uint c = rem / p.ksize;
    const uint tap = rem - c * p.ksize;
    const int src_t = int(t * p.stride + tap) - int(p.pad);
    half val = half(0.0f);
    if (src_t >= 0 && uint(src_t) < p.in_len) {
        val = half(x[size_t(src_t) * p.in_ch + c]);
    }
    cols[gid] = val;
}

kernel void ms_conv_cols_half(device const half *x [[buffer(0)]],
                              device half *cols [[buffer(1)]],
                              constant MsConvColsParams &p [[buffer(2)]],
                              uint gid [[thread_position_in_grid]])
{
    const uint row_stride = p.in_ch * p.ksize;
    const size_t total = size_t(p.out_len) * size_t(row_stride);
    if (size_t(gid) >= total) return;
    const uint t = gid / row_stride;
    const uint rem = gid - t * row_stride;
    const uint c = rem / p.ksize;
    const uint tap = rem - c * p.ksize;
    const int src_t = int(t * p.stride + tap) - int(p.pad);
    half val = half(0.0f);
    if (src_t >= 0 && uint(src_t) < p.in_len) {
        val = x[size_t(src_t) * p.in_ch + c];
    }
    cols[gid] = val;
}

kernel void ms_gn_sum_partials(device const float *x [[buffer(0)]],
                               device float *partials [[buffer(1)]],
                               constant MsGnReduceParams &p [[buffer(2)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint tpg [[threads_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smem[32];
    const size_t stride = size_t(p.num_tg) * size_t(tpg);
    float s = 0.0f;
    for (size_t i = size_t(tgid) * size_t(tpg) + size_t(tid); i < size_t(p.total); i += stride) {
        s += x[i];
    }
    s = simd_sum(s);
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint nsg = (tpg + 31u) >> 5u;
        float t = (lane < nsg) ? smem[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) partials[tgid] = t;
    }
}

kernel void ms_gn_var_partials(device const float *x [[buffer(0)]],
                               device const float *stats [[buffer(1)]],
                               device float *partials [[buffer(2)]],
                               constant MsGnReduceParams &p [[buffer(3)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint tpg [[threads_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smem[32];
    const float mean = stats[0];
    const size_t stride = size_t(p.num_tg) * size_t(tpg);
    float vv = 0.0f;
    for (size_t i = size_t(tgid) * size_t(tpg) + size_t(tid); i < size_t(p.total); i += stride) {
        const float d = x[i] - mean;
        vv = fma(d, d, vv);
    }
    vv = simd_sum(vv);
    if (lane == 0u) smem[sg] = vv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint nsg = (tpg + 31u) >> 5u;
        float t = (lane < nsg) ? smem[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) partials[tgid] = t;
    }
}

kernel void ms_gn_finalize(device const float *partials [[buffer(0)]],
                           device float *stats [[buffer(1)]],
                           constant MsGnFinalizeParams &p [[buffer(2)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint tpg [[threads_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smem[32];
    float s = 0.0f;
    for (uint i = tid; i < p.num_partials; i += tpg) {
        s += partials[i];
    }
    s = simd_sum(s);
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint nsg = (tpg + 31u) >> 5u;
        float t = (lane < nsg) ? smem[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) {
            const float avg = (p.total > 0u) ? (t / float(p.total)) : 0.0f;
            if (p.mode == 0u) {
                stats[0] = avg;
            } else {
                stats[1] = rsqrt(avg + p.eps);
            }
        }
    }
}

kernel void ms_groupnorm1_f32_to_half(device const float *x [[buffer(0)]],
                                      device const float *stats [[buffer(1)]],
                                      device const float *w [[buffer(2)]],
                                      device const float *b [[buffer(3)]],
                                      device half *out [[buffer(4)]],
                                      constant MsGnApplyParams &p [[buffer(5)]],
                                      uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total) return;
    const float mean = stats[0];
    const float inv = stats[1];
    const uint c = gid % p.d;
    out[gid] = half(fma((x[gid] - mean) * inv, w[c], b[c]));
}

// =================================================================================================
// 2. LayerNorm / RMSNorm (with optional residual add)
// =================================================================================================

kernel void ms_ln_f32_to_half(device const float *x [[buffer(0)]],
                              device const float *w [[buffer(1)]],
                              device const float *b [[buffer(2)]],
                              device half *y [[buffer(3)]],
                              constant MsNormParams &p [[buffer(4)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint tpg [[threads_per_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smem[32];
    if (row >= p.rows || p.d == 0u) return;
    device const float *xr = x + size_t(row) * p.d;
    const uint nsg = (tpg + 31u) >> 5u;
    const bool has_bias = (p.flags & 1u) != 0u;
    const bool is_rms = (p.flags & 2u) != 0u;

    float mean = 0.0f;
    float vv = 0.0f;
    if (is_rms) {
        for (uint i = tid; i < p.d; i += tpg) {
            const float v = xr[i];
            vv = fma(v, v, vv);
        }
    } else {
        float s = 0.0f;
        for (uint i = tid; i < p.d; i += tpg) {
            s += xr[i];
        }
        s = simd_sum(s);
        if (lane == 0u) smem[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = (lane < nsg) ? smem[lane] : 0.0f;
            t = simd_sum(t);
            if (lane == 0u) smem[0] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mean = smem[0] / float(p.d);
        for (uint i = tid; i < p.d; i += tpg) {
            const float d = xr[i] - mean;
            vv = fma(d, d, vv);
        }
    }
    vv = simd_sum(vv);
    if (lane == 0u) smem[sg] = vv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < nsg) ? smem[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) smem[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(smem[0] / float(p.d) + p.eps);
    device half *yr = y + size_t(row) * p.d;
    for (uint i = tid; i < p.d; i += tpg) {
        float val = (xr[i] - mean) * inv * w[i];
        if (has_bias) val += b[i];
        yr[i] = half(val);
    }
}

kernel void ms_res_ln_f32_to_half(device float *x [[buffer(0)]],
                                  device const float *res [[buffer(1)]],
                                  device const float *w [[buffer(2)]],
                                  device const float *b [[buffer(3)]],
                                  device half *y [[buffer(4)]],
                                  constant MsNormParams &p [[buffer(5)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint tpg [[threads_per_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smem[32];
    if (row >= p.rows || p.d == 0u) return;
    const size_t base = size_t(row) * p.d;
    device float *xr = x + base;
    device const float *rr = res + base;
    const uint nsg = (tpg + 31u) >> 5u;
    const bool has_bias = (p.flags & 1u) != 0u;
    const bool is_rms = (p.flags & 2u) != 0u;

    for (uint i = tid; i < p.d; i += tpg) {
        xr[i] += rr[i];
    }

    float mean = 0.0f;
    float vv = 0.0f;
    if (is_rms) {
        for (uint i = tid; i < p.d; i += tpg) {
            const float v = xr[i];
            vv = fma(v, v, vv);
        }
    } else {
        float s = 0.0f;
        for (uint i = tid; i < p.d; i += tpg) {
            s += xr[i];
        }
        s = simd_sum(s);
        if (lane == 0u) smem[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = (lane < nsg) ? smem[lane] : 0.0f;
            t = simd_sum(t);
            if (lane == 0u) smem[0] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mean = smem[0] / float(p.d);
        for (uint i = tid; i < p.d; i += tpg) {
            const float d = xr[i] - mean;
            vv = fma(d, d, vv);
        }
    }
    vv = simd_sum(vv);
    if (lane == 0u) smem[sg] = vv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < nsg) ? smem[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) smem[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(smem[0] / float(p.d) + p.eps);
    device half *yr = y + base;
    for (uint i = tid; i < p.d; i += tpg) {
        float val = (xr[i] - mean) * inv * w[i];
        if (has_bias) val += b[i];
        yr[i] = half(val);
    }
}

// =================================================================================================
// 3. Tiled simdgroup_half8x8 GEMM (arbitrary M, N, K with bounds-checked 0.0h padding)
// =================================================================================================

inline void ms_write_gemm_scalar(device void *out, size_t idx, float y, uint epi, float scale) {
    if (epi == MS_EPI_HALF) {
        ((device half *)out)[idx] = half(y);
    } else if (epi == MS_EPI_GELU_EXACT_HALF) {
        ((device half *)out)[idx] = half(ms_gelu_exact(y));
    } else if (epi == MS_EPI_GELU_TANH_HALF) {
        ((device half *)out)[idx] = half(ms_gelu_tanh(y));
    } else if (epi == MS_EPI_F32) {
        ((device float *)out)[idx] = y;
    } else if (epi == MS_EPI_RESIDUAL_F32) {
        ((device float *)out)[idx] += scale * y;
    } else if (epi == MS_EPI_TANH_HALF) {
        ((device half *)out)[idx] = half(ms_tanh(y));
    } else if (epi == MS_EPI_TANH_F32) {
        ((device float *)out)[idx] = ms_tanh(y);
    } else if (epi == MS_EPI_GELU_EXACT_F32) {
        ((device float *)out)[idx] = ms_gelu_exact(y);
    } else {
        ((device half *)out)[idx] = half(y);
    }
}

template <int TM, int TN, int SG_M, int SG_N>
kernel void ms_gemm_f16(device const half *X [[buffer(0)]],
                        device const half *W [[buffer(1)]],
                        device const float *bias [[buffer(2)]],
                        device void *out [[buffer(3)]],
                        constant MsGemmParams &p [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int BK = 32;
    constexpr int BK_PAD = 40;
    constexpr int BKV = BK / 8;
    constexpr int NSG = SG_M * SG_N;
    constexpr int TPG = NSG * 32;
    constexpr int WM = TM / SG_M;
    constexpr int WN = TN / SG_N;
    constexpr int RM = WM / 8;
    constexpr int RN = WN / 8;

    alignas(16) threadgroup half As[TM * BK_PAD];
    alignas(16) threadgroup half Bs[TN * BK_PAD];

    const int m0 = int(tg.y) * TM;
    const int n0 = int(tg.x) * TN;
    const int M = p.M, N = p.N, K = p.K;
    if (m0 >= M || n0 >= N) return;

    const int sg_m = int(sg) / SG_N;
    const int sg_n = int(sg) % SG_N;
    const int sm0 = sg_m * WM;
    const int sn0 = sg_n * WN;

    simdgroup_float8x8 acc[RM][RN];
    _Pragma("unroll")
    for (int im = 0; im < RM; ++im) {
        _Pragma("unroll")
        for (int in_ = 0; in_ < RN; ++in_) {
            acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const bool aligned_xk = (K & 7) == 0 && (ulong(X) & 15ul) == 0ul;
    const bool aligned_wk = (K & 7) == 0 && (ulong(W) & 15ul) == 0ul;
    const bool full_m = m0 + TM <= M;
    const bool full_n = n0 + TN <= N;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool vec_x = aligned_xk && (k0 + BK <= K);
        const bool vec_w = aligned_wk && (k0 + BK <= K);
        if (vec_x && full_m) {
            _Pragma("unroll")
            for (int idx = int(tid); idx < TM * BKV; idx += TPG) {
                const int r = idx / BKV;
                const int c = (idx % BKV) * 8;
                *(threadgroup uint4 *)(As + r * BK_PAD + c) =
                    *(device const uint4 *)(X + size_t(m0 + r) * K + k0 + c);
            }
        } else if (vec_x) {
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

        if (vec_w && full_n) {
            _Pragma("unroll")
            for (int idx = int(tid); idx < TN * BKV; idx += TPG) {
                const int r = idx / BKV;
                const int c = (idx % BKV) * 8;
                *(threadgroup uint4 *)(Bs + r * BK_PAD + c) =
                    *(device const uint4 *)(W + size_t(n0 + r) * K + k0 + c);
            }
        } else if (vec_w) {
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *s0 = (threadgroup float *)As + sg * 64;
    const bool has_bias = p.has_bias != 0u;
    for (int im = 0; im < RM; ++im) {
        for (int in_ = 0; in_ < RN; ++in_) {
            simdgroup_store(acc[im][in_], s0, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("unroll")
            for (int e = 0; e < 2; ++e) {
                const int idx = int(lane) + e * 32;
                const int r = idx >> 3;
                const int c = idx & 7;
                const int gm = m0 + sm0 + im * 8 + r;
                const int gn = n0 + sn0 + in_ * 8 + c;
                if (gm >= M || gn >= N) continue;
                float y = s0[idx];
                if (has_bias) y += bias[gn];
                ms_write_gemm_scalar(out, size_t(gm) * N + gn, y, p.epi, p.scale);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("ms_gemm_f16_32x32")]] kernel void ms_gemm_f16<32, 32, 2, 2>(
    device const half *, device const half *, device const float *, device void *,
    constant MsGemmParams &, uint2, uint, uint, uint);
template [[host_name("ms_gemm_f16_32x64")]] kernel void ms_gemm_f16<32, 64, 2, 2>(
    device const half *, device const half *, device const float *, device void *,
    constant MsGemmParams &, uint2, uint, uint, uint);
template [[host_name("ms_gemm_f16_64x64")]] kernel void ms_gemm_f16<64, 64, 2, 2>(
    device const half *, device const half *, device const float *, device void *,
    constant MsGemmParams &, uint2, uint, uint, uint);

// =================================================================================================
// 4. Partial Interleaved RoPE & Encoder Attention (arbitrary even hd <= 128)
// =================================================================================================

kernel void ms_rope_interleaved_half(device half *qkv [[buffer(0)]],
                                     device const float *cos_t [[buffer(1)]],
                                     device const float *sin_t [[buffer(2)]],
                                     device const float *inv_freq [[buffer(3)]],
                                     constant MsRopeParams &p [[buffer(4)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint3 lid [[thread_position_in_threadgroup]])
{
    const uint i = lid.x;
    if (i >= p.rotary_half) return;
    const uint row = tgid.x;
    const uint hqk = tgid.y;
    if (row >= p.rows || hqk >= 2u * p.heads) return;

    const bool is_k = hqk >= p.heads;
    const uint h = is_k ? (hqk - p.heads) : hqk;
    const uint pos = p.pos_offset + row * p.pos_step;

    float c_val;
    float s_val;
    if (pos < p.table_len) {
        const size_t t_off = size_t(pos) * p.rotary_half + i;
        c_val = cos_t[t_off];
        s_val = sin_t[t_off];
    } else {
        const float angle = float(pos) * inv_freq[i];
        c_val = cos(angle);
        s_val = sin(angle);
    }

    const size_t off = size_t(row) * p.row_stride
                     + (is_k ? size_t(p.k_off) : size_t(0))
                     + size_t(h) * p.hd
                     + 2u * i;
    const float a = float(qkv[off]);
    const float b = float(qkv[off + 1u]);
    qkv[off] = half(fma(a, c_val, -b * s_val));
    qkv[off + 1u] = half(fma(b, c_val, a * s_val));
}

template <uint MAX_HD>
kernel void ms_enc_attn_half(device const half *qkv [[buffer(0)]],
                             device half *out [[buffer(1)]],
                             constant MsEncAttnParams &p [[buffer(2)]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint KV_TILE = 32u;
    constexpr uint PER = MAX_HD / 32u;
    const uint h = tgid.y;
    const uint q_row = tgid.x * 4u + sg;
    const uint head_off = h * p.hd;
    const size_t qkv_stride = size_t(p.d) * 3u;

    alignas(16) threadgroup half Ks[KV_TILE * MAX_HD];
    alignas(16) threadgroup half Vs[KV_TILE * MAX_HD];

    float qv[PER];
    _Pragma("unroll")
    for (uint i = 0u; i < PER; ++i) qv[i] = 0.0f;
    if (q_row < p.frames) {
        const size_t q_base = size_t(q_row) * qkv_stride + head_off;
        _Pragma("unroll")
        for (uint i = 0u; i < PER; ++i) {
            const uint col = lane + i * 32u;
            if (col < p.hd) qv[i] = float(qkv[q_base + col]);
        }
    }

    const float scale_log2 = rsqrt(float(p.hd)) * 1.4426950408889634f;
    float m_i = 0.0f;
    float l_i = 0.0f;
    float acc[PER];
    _Pragma("unroll")
    for (uint i = 0u; i < PER; ++i) acc[i] = 0.0f;

    for (uint k_start = 0u; k_start < p.frames; k_start += KV_TILE) {
        for (uint row = sg; row < KV_TILE; row += 4u) {
            const uint k_global = k_start + row;
            if (k_global < p.frames) {
                const size_t k_base = size_t(k_global) * qkv_stride + p.d + head_off;
                const size_t v_base = size_t(k_global) * qkv_stride + p.d * 2u + head_off;
                for (uint col = lane; col < p.hd; col += 32u) {
                    Ks[row * MAX_HD + col] = qkv[k_base + col];
                    Vs[row * MAX_HD + col] = qkv[v_base + col];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_row < p.frames) {
            const uint kv_len = min(KV_TILE, p.frames - k_start);
            uint kv = 0u;
            while (kv + 4u <= kv_len) {
                float s[4];
                half vv[4][PER];
                _Pragma("unroll")
                for (uint u = 0u; u < 4u; ++u) {
                    const uint k_off = (kv + u) * MAX_HD;
                    float dot_u = 0.0f;
                    _Pragma("unroll")
                    for (uint i = 0u; i < PER; ++i) {
                        const uint col = lane + i * 32u;
                        if (col < p.hd) {
                            dot_u = fma(qv[i], float(Ks[k_off + col]), dot_u);
                            vv[u][i] = Vs[k_off + col];
                        } else {
                            vv[u][i] = half(0.0f);
                        }
                    }
                    s[u] = simd_sum(dot_u) * scale_log2;
                }
                const float m4 = max(max(s[0], s[1]), max(s[2], s[3]));
                const bool first = (l_i == 0.0f);
                const float m_new = first ? m4 : max(m_i, m4);
                const float alpha = first ? 0.0f : exp2(m_i - m_new);
                const float w0 = exp2(s[0] - m_new);
                const float w1 = exp2(s[1] - m_new);
                const float w2 = exp2(s[2] - m_new);
                const float w3 = exp2(s[3] - m_new);
                l_i = fma(l_i, alpha, (w0 + w1) + (w2 + w3));
                _Pragma("unroll")
                for (uint i = 0u; i < PER; ++i) {
                    float a_i = acc[i] * alpha;
                    a_i = fma(w0, float(vv[0][i]), a_i);
                    a_i = fma(w1, float(vv[1][i]), a_i);
                    a_i = fma(w2, float(vv[2][i]), a_i);
                    a_i = fma(w3, float(vv[3][i]), a_i);
                    acc[i] = a_i;
                }
                m_i = m_new;
                kv += 4u;
            }
            for (; kv < kv_len; ++kv) {
                const uint k_off = kv * MAX_HD;
                float dot_k = 0.0f;
                _Pragma("unroll")
                for (uint i = 0u; i < PER; ++i) {
                    const uint col = lane + i * 32u;
                    if (col < p.hd) dot_k = fma(qv[i], float(Ks[k_off + col]), dot_k);
                }
                const float score = simd_sum(dot_k) * scale_log2;
                const bool first = (l_i == 0.0f);
                const float m_new = first ? score : max(m_i, score);
                const float alpha = first ? 0.0f : exp2(m_i - m_new);
                const float w = exp2(score - m_new);
                m_i = m_new;
                l_i = fma(l_i, alpha, w);
                _Pragma("unroll")
                for (uint i = 0u; i < PER; ++i) {
                    const uint col = lane + i * 32u;
                    const float v_val = (col < p.hd) ? float(Vs[k_off + col]) : 0.0f;
                    acc[i] = fma(acc[i], alpha, w * v_val);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_row < p.frames) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const size_t o_base = size_t(q_row) * p.d + head_off;
        _Pragma("unroll")
        for (uint i = 0u; i < PER; ++i) {
            const uint col = lane + i * 32u;
            if (col < p.hd) out[o_base + col] = half(acc[i] * inv_l);
        }
    }
}

template [[host_name("ms_enc_attn_half64")]] kernel void ms_enc_attn_half<64u>(
    device const half *, device half *, constant MsEncAttnParams &, uint2, uint, uint, uint);
template [[host_name("ms_enc_attn_half128")]] kernel void ms_enc_attn_half<128u>(
    device const half *, device half *, constant MsEncAttnParams &, uint2, uint, uint, uint);

// =================================================================================================
// 5. Resident Batched Decoder Kernels (M in 1..=8 beams)
// =================================================================================================

kernel void ms_embed_lookup(device const half *embed [[buffer(0)]],
                            device const uint *tokens [[buffer(1)]],
                            device float *out [[buffer(2)]],
                            constant MsEmbedParams &p [[buffer(3)]],
                            uint gid [[thread_position_in_grid]])
{
    const size_t total = size_t(p.m) * p.d;
    if (size_t(gid) >= total) return;
    const uint b = gid / p.d;
    const uint c = gid - b * p.d;
    const uint tok = tokens[b];
    out[gid] = float(embed[size_t(tok) * p.d + c]);
}

template <int BM>
kernel void ms_gemv_f16_m(device const half *W [[buffer(0)]],
                          device const half *X [[buffer(1)]],
                          device const float *bias [[buffer(2)]],
                          device void *out [[buffer(3)]],
                          constant MsGemvParams &p [[buffer(4)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint nsg [[simdgroups_per_threadgroup]])
{
    const int n = int(tg * nsg + sg);
    if (n >= p.N) return;

    float acc[BM];
    _Pragma("unroll")
    for (int b = 0; b < BM; ++b) acc[b] = 0.0f;

    const bool vec8 = ((p.K & 7) == 0) && (((ulong(W) | ulong(X)) & 15ul) == 0ul);
    if (vec8) {
        const int k8 = p.K >> 3;
        device const uint4 *w4 = (device const uint4 *)(W + size_t(n) * p.K);
        for (int idx = int(lane); idx < k8; idx += 32) {
            const uint4 wr = w4[idx];
            const float4 w_lo = float4(as_type<half4>(wr.xy));
            const float4 w_hi = float4(as_type<half4>(wr.zw));
            _Pragma("unroll")
            for (int b = 0; b < BM; ++b) {
                device const uint4 *x4 = (device const uint4 *)(X + size_t(b) * p.K);
                const uint4 xr = x4[idx];
                const float4 x_lo = float4(as_type<half4>(xr.xy));
                const float4 x_hi = float4(as_type<half4>(xr.zw));
                acc[b] += dot(x_lo, w_lo) + dot(x_hi, w_hi);
            }
        }
    } else {
        device const half *wr = W + size_t(n) * p.K;
        for (int k = int(lane); k < p.K; k += 32) {
            const float wv = float(wr[k]);
            _Pragma("unroll")
            for (int b = 0; b < BM; ++b) {
                acc[b] = fma(float(X[size_t(b) * p.K + k]), wv, acc[b]);
            }
        }
    }

    const bool has_bias = p.has_bias != 0u;
    _Pragma("unroll")
    for (int b = 0; b < BM; ++b) {
        float y = simd_sum(acc[b]);
        if (lane == 0u) {
            if (has_bias) y += bias[n];
            const size_t o = size_t(b) * p.N + n;
            if (p.epi == MS_EPI_RESIDUAL_F32) {
                ((device float *)out)[o] += y;
            } else if (p.epi == MS_EPI_F32) {
                ((device float *)out)[o] = y;
            } else {
                ((device half *)out)[o] = half(y);
            }
        }
    }
}

#define MS_INST_GEMV(BM, NAME) \
    template [[host_name(NAME)]] kernel void ms_gemv_f16_m<BM>( \
        device const half *, device const half *, device const float *, device void *, \
        constant MsGemvParams &, uint, uint, uint, uint);

MS_INST_GEMV(1, "ms_gemv_f16_m1")
MS_INST_GEMV(2, "ms_gemv_f16_m2")
MS_INST_GEMV(3, "ms_gemv_f16_m3")
MS_INST_GEMV(4, "ms_gemv_f16_m4")
MS_INST_GEMV(5, "ms_gemv_f16_m5")
MS_INST_GEMV(6, "ms_gemv_f16_m6")
MS_INST_GEMV(7, "ms_gemv_f16_m7")
MS_INST_GEMV(8, "ms_gemv_f16_m8")
#undef MS_INST_GEMV

// Moonshine decoder MLP: value half [0..ffn], gate half [ffn..2*ffn] -> value * silu(gate).
kernel void ms_dec_mlp_act_half(device const half *wide [[buffer(0)]],
                                device half *out [[buffer(1)]],
                                constant MsMlpActParams &p [[buffer(2)]],
                                uint gid [[thread_position_in_grid]])
{
    const size_t total = size_t(p.m) * p.ffn;
    if (size_t(gid) >= total) return;
    const uint b = gid / p.ffn;
    const uint j = gid - b * p.ffn;
    const size_t row = size_t(b) * (2u * p.ffn);
    const float val = float(wide[row + j]);
    const float gate = float(wide[row + p.ffn + j]);
    out[gid] = half(val * ms_silu(gate));
}

kernel void ms_dec_mlp_act_f32_to_half(device const float *wide [[buffer(0)]],
                                       device half *out [[buffer(1)]],
                                       constant MsMlpActParams &p [[buffer(2)]],
                                       uint gid [[thread_position_in_grid]])
{
    const size_t total = size_t(p.m) * p.ffn;
    if (size_t(gid) >= total) return;
    const uint b = gid / p.ffn;
    const uint j = gid - b * p.ffn;
    const size_t row = size_t(b) * (2u * p.ffn);
    const float val = wide[row + j];
    const float gate = wide[row + p.ffn + j];
    out[gid] = half(val * ms_silu(gate));
}

kernel void ms_kv_reorder_append(device const half *qkv [[buffer(0)]],
                                 device const uint *parents [[buffer(1)]],
                                 device half *cache_k [[buffer(2)]],
                                 device half *cache_v [[buffer(3)]],
                                 constant MsKvAppendParams &p [[buffer(4)]],
                                 uint3 tgid [[threadgroup_position_in_grid]],
                                 uint3 tpg [[threadgroups_per_grid]],
                                 uint3 lid [[thread_position_in_threadgroup]])
{
    const uint h = tgid.y;
    const uint b = tgid.z;
    const uint c = lid.x;
    if (b >= p.m || h >= p.heads || c >= p.hd) return;

    const uint pb = parents[b];
    const bool copy_lane = !(p.src_bank == p.dst_bank && pb == b);
    const size_t dst_head = size_t(p.dst_bank) * p.bank_stride
                          + size_t(b) * p.beam_stride
                          + size_t(p.layer_off)
                          + size_t(h) * p.head_stride
                          + c;
    const size_t src_head = size_t(p.src_bank) * p.bank_stride
                          + size_t(pb) * p.beam_stride
                          + size_t(p.layer_off)
                          + size_t(h) * p.head_stride
                          + c;

    for (uint t = p.t_base + tgid.x; t <= p.pos; t += tpg.x) {
        const size_t dst_off = dst_head + size_t(t) * p.hd;
        if (t < p.pos) {
            if (!copy_lane) continue;
            const size_t src_off = src_head + size_t(t) * p.hd;
            cache_k[dst_off] = cache_k[src_off];
            cache_v[dst_off] = cache_v[src_off];
        } else {
            const size_t qkv_base = size_t(b) * (3u * p.d) + size_t(h) * p.hd + c;
            cache_k[dst_off] = qkv[qkv_base + p.d];
            cache_v[dst_off] = qkv[qkv_base + 2u * p.d];
        }
    }
}

template <uint MAX_HD>
inline void ms_splitk_attn(thread const float (&qv)[MAX_HD / 32u],
                           device const half *K,
                           device const half *V,
                           uint kv_stride,
                           uint nkeys,
                           uint hd,
                           float scale_log2,
                           uint tid,
                           uint lane,
                           uint sg,
                           threadgroup float *red,
                           device half *out_head)
{
    constexpr uint NSG = 4u;
    constexpr uint PER = MAX_HD / 32u;

    float m = 0.0f;
    float l = 0.0f;
    float o[PER];
    _Pragma("unroll")
    for (uint i = 0u; i < PER; ++i) o[i] = 0.0f;

    for (uint j0 = sg * 4u; j0 < nkeys; j0 += NSG * 4u) {
        if (j0 + 4u <= nkeys) {
            float s[4];
            half vv[4][PER];
            _Pragma("unroll")
            for (uint u = 0u; u < 4u; ++u) {
                device const half *kr = K + size_t(j0 + u) * kv_stride;
                device const half *vr = V + size_t(j0 + u) * kv_stride;
                float dot_u = 0.0f;
                _Pragma("unroll")
                for (uint i = 0u; i < PER; ++i) {
                    const uint col = lane + i * 32u;
                    if (col < hd) {
                        dot_u = fma(qv[i], float(kr[col]), dot_u);
                        vv[u][i] = vr[col];
                    } else {
                        vv[u][i] = half(0.0f);
                    }
                }
                s[u] = simd_sum(dot_u) * scale_log2;
            }
            const float m4 = max(max(s[0], s[1]), max(s[2], s[3]));
            const bool first = (l == 0.0f);
            const float mn = first ? m4 : max(m, m4);
            const float corr = first ? 0.0f : exp2(m - mn);
            const float w0 = exp2(s[0] - mn);
            const float w1 = exp2(s[1] - mn);
            const float w2 = exp2(s[2] - mn);
            const float w3 = exp2(s[3] - mn);
            l = fma(l, corr, (w0 + w1) + (w2 + w3));
            _Pragma("unroll")
            for (uint i = 0u; i < PER; ++i) {
                float acc_i = o[i] * corr;
                acc_i = fma(w0, float(vv[0][i]), acc_i);
                acc_i = fma(w1, float(vv[1][i]), acc_i);
                acc_i = fma(w2, float(vv[2][i]), acc_i);
                acc_i = fma(w3, float(vv[3][i]), acc_i);
                o[i] = acc_i;
            }
            m = mn;
        } else {
            for (uint j = j0; j < nkeys; ++j) {
                device const half *kr = K + size_t(j) * kv_stride;
                device const half *vr = V + size_t(j) * kv_stride;
                float dot_j = 0.0f;
                _Pragma("unroll")
                for (uint i = 0u; i < PER; ++i) {
                    const uint col = lane + i * 32u;
                    if (col < hd) dot_j = fma(qv[i], float(kr[col]), dot_j);
                }
                const float sc = simd_sum(dot_j) * scale_log2;
                const bool first = (l == 0.0f);
                const float mn = first ? sc : max(m, sc);
                const float corr = first ? 0.0f : exp2(m - mn);
                const float w = exp2(sc - mn);
                l = fma(l, corr, w);
                _Pragma("unroll")
                for (uint i = 0u; i < PER; ++i) {
                    const uint col = lane + i * 32u;
                    const float vv = (col < hd) ? float(vr[col]) : 0.0f;
                    o[i] = fma(o[i], corr, w * vv);
                }
                m = mn;
            }
        }
    }

    threadgroup float *rm = red + NSG * MAX_HD;
    threadgroup float *rl = rm + NSG;
    _Pragma("unroll")
    for (uint i = 0u; i < PER; ++i) {
        const uint col = lane + i * 32u;
        if (col < hd) red[sg * MAX_HD + col] = o[i];
    }
    if (lane == 0u) {
        rm[sg] = m;
        rl[sg] = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < hd) {
        float M = 0.0f;
        bool any = false;
        _Pragma("unroll")
        for (uint g = 0u; g < NSG; ++g) {
            if (rl[g] > 0.0f) {
                M = any ? max(M, rm[g]) : rm[g];
                any = true;
            }
        }
        if (!any) {
            out_head[tid] = half(0.0f);
            return;
        }
        float acc = 0.0f;
        float L = 0.0f;
        _Pragma("unroll")
        for (uint g = 0u; g < NSG; ++g) {
            if (rl[g] > 0.0f) {
                const float w = exp2(rm[g] - M);
                acc = fma(w, red[g * MAX_HD + tid], acc);
                L = fma(w, rl[g], L);
            }
        }
        const float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;
        out_head[tid] = half(acc * inv_l);
    }
}

template <uint MAX_HD>
kernel void ms_dec_self_attn_m(device const half *qkv [[buffer(0)]],
                               device const half *cache_k [[buffer(1)]],
                               device const half *cache_v [[buffer(2)]],
                               device half *out [[buffer(3)]],
                               constant MsDecSelfAttnParams &p [[buffer(4)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint PER = MAX_HD / 32u;
    alignas(16) threadgroup float red[4 * MAX_HD + 8];
    const uint h = tgid.x;
    const uint b = tgid.y;
    if (h >= p.heads || b >= p.m) return;

    device const half *qh = qkv + size_t(b) * (3u * p.d) + size_t(h) * p.hd;
    float qv[PER];
    _Pragma("unroll")
    for (uint i = 0u; i < PER; ++i) {
        const uint col = lane + i * 32u;
        qv[i] = (col < p.hd) ? float(qh[col]) : 0.0f;
    }
    const size_t kvo = size_t(p.bank_off)
                     + size_t(b) * p.beam_stride
                     + size_t(p.layer_off)
                     + size_t(h) * p.head_stride;
    const float scale_log2 = rsqrt(float(p.hd)) * 1.4426950408889634f;
    device half *out_head = out + size_t(b) * p.d + size_t(h) * p.hd;
    ms_splitk_attn<MAX_HD>(qv, cache_k + kvo, cache_v + kvo, p.hd, p.nkeys, p.hd,
                           scale_log2, tid, lane, sg, red, out_head);
}

template <uint MAX_HD>
kernel void ms_dec_cross_attn_m(device const half *dq [[buffer(0)]],
                                device const half *cross_kv [[buffer(1)]],
                                device half *out [[buffer(2)]],
                                constant MsDecCrossAttnParams &p [[buffer(3)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint PER = MAX_HD / 32u;
    alignas(16) threadgroup float red[4 * MAX_HD + 8];
    const uint h = tgid.x;
    const uint b = tgid.y;
    if (h >= p.heads || b >= p.m) return;

    device const half *qh = dq + size_t(b) * p.d + size_t(h) * p.hd;
    float qv[PER];
    _Pragma("unroll")
    for (uint i = 0u; i < PER; ++i) {
        const uint col = lane + i * 32u;
        qv[i] = (col < p.hd) ? float(qh[col]) : 0.0f;
    }
    const size_t head_off = size_t(h) * p.hd;
    device const half *K = cross_kv + head_off;
    device const half *V = cross_kv + size_t(p.d) + head_off;
    const float scale_log2 = rsqrt(float(p.hd)) * 1.4426950408889634f;
    device half *out_head = out + size_t(b) * p.d + head_off;
    ms_splitk_attn<MAX_HD>(qv, K, V, 2u * p.d, p.frames, p.hd,
                           scale_log2, tid, lane, sg, red, out_head);
}

template [[host_name("ms_dec_self_attn_m64")]] kernel void ms_dec_self_attn_m<64u>(
    device const half *, device const half *, device const half *, device half *,
    constant MsDecSelfAttnParams &, uint2, uint, uint, uint);
template [[host_name("ms_dec_self_attn_m128")]] kernel void ms_dec_self_attn_m<128u>(
    device const half *, device const half *, device const half *, device half *,
    constant MsDecSelfAttnParams &, uint2, uint, uint, uint);

template [[host_name("ms_dec_cross_attn_m64")]] kernel void ms_dec_cross_attn_m<64u>(
    device const half *, device const half *, device half *,
    constant MsDecCrossAttnParams &, uint2, uint, uint, uint);
template [[host_name("ms_dec_cross_attn_m128")]] kernel void ms_dec_cross_attn_m<128u>(
    device const half *, device const half *, device half *,
    constant MsDecCrossAttnParams &, uint2, uint, uint, uint);
