// =================================================================================================
// Trit Metal encoder & quantized kernels (Apple Silicon, Metal 3.1+).
// Standalone MTLLibrary compiled with -std=metal3.1 -Wall -Werror.
// =================================================================================================

constant int GROUP_SHIFT [[function_constant(6)]];
constant uint GROUP_SHIFT_ = is_function_constant_defined(GROUP_SHIFT) ? uint(GROUP_SHIFT) : 5u;
// `Int8Layout::run_shift`: 0 for int8 weights row after row, else blocks of 8 rows.
constant int RUN_SHIFT [[function_constant(7)]];
constant uint RUN_SHIFT_ = is_function_constant_defined(RUN_SHIFT) ? uint(RUN_SHIFT) : 0u;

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
    uint bias_first;
    uint bias_end;
    float bias_log;
    uint pad;
};

struct GatherEmbedParams {
    uint rows;
    uint D;
    uint pad0;
    uint pad1;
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
                                    uint row_base,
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
    const uint base = tgid.y * k + group_col;
    float v[4];
    float local_peak = 0.0f;
    _Pragma("unroll")
    for (uint s = 0u; s < 4u; ++s) {
        const uint col = group_col + s * 32u + lane;
        const float raw = (col < k) ? zero_nonfinite(x[tgid.y * k + col]) : 0.0f;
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
    const uint base = tgid.y * k + group_col;
    float v[4];
    float local_peak = 0.0f;
    _Pragma("unroll")
    for (uint s = 0u; s < 4u; ++s) {
        const uint col = group_col + s * 32u + lane;
        const float raw = (col < k) ? zero_nonfinite(float(x[tgid.y * k + col])) : 0.0f;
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

// Where the weight of (`row`, `k`) and its scale lie: `Path::at` of the CPU's int8 kernels.
inline size_t int8_at(uint row, uint k, uint K)
{
    if (RUN_SHIFT_ == 0u) return size_t(row) * K + k;
    const size_t run = size_t(row >> 3u) * (K >> RUN_SHIFT_) + (k >> RUN_SHIFT_);
    return ((run * 8u + (row & 7u)) << RUN_SHIFT_) + (k & ((1u << RUN_SHIFT_) - 1u));
}

inline size_t int8_scale_at(uint row, uint k, size_t groups_per_row)
{
    const size_t g = k >> GROUP_SHIFT_;
    if (RUN_SHIFT_ == 0u) return size_t(row) * groups_per_row + g;
    return (size_t(row >> 3u) * groups_per_row + g) * 8u + (row & 7u);
}

inline void load_w_int8_tile(device const char *W,
                             device const float *scales,
                             threadgroup half *Bs,
                             int n0, int row_off, int k0, int N, int K,
                             size_t groups_per_row, int TN, int BK_PAD, int TPG, uint tid, bool packed)
{
    if (packed) {
        // Each SIMD group reads four adjacent 8x8 i8mm blocks. Reorder the
        // rows in threadgroup memory, keeping the device reads contiguous.
        const uint row = (tid >> 5) * 8 + (tid & 7);
        const uint col = ((tid >> 3) & 3) * 8;
        const uint gr = n0 + row_off + row;
        const device char *src = W + int8_at(gr, k0 + col, K);
        const float sc = scales[int8_scale_at(gr, k0, groups_per_row)];
        threadgroup half4 *dst = (threadgroup half4 *)(Bs + row * BK_PAD + col);
        dst[0] = half4(float4(*(device const packed_char4 *)src) * sc);
        dst[1] = half4(float4(*(device const packed_char4 *)(src + 4)) * sc);
        return;
    }
    // 4 chunks of 8 weights per row (BK = 32): each thread decodes 8 i8 weights per iteration.
    for (int idx = int(tid); idx < TN * 4; idx += TPG) {
        const int r = idx >> 2;
        const int c = (idx & 3) * 8;
        const int gr_local = n0 + r;
        const int gk = k0 + c;
        if (GROUP_SHIFT_ >= 3u && gr_local < N && gk + 7 < K) {
            const int gr = gr_local + row_off;
            const float sc = scales[int8_scale_at(gr, gk, groups_per_row)];
            const packed_char4 q0 = *(const device packed_char4 *)(W + int8_at(gr, gk, K));
            const packed_char4 q1 = *(const device packed_char4 *)(W + int8_at(gr, gk + 4, K));
            *(threadgroup half4 *)(Bs + r * BK_PAD + c) =
                half4(float4(float(q0.x), float(q0.y), float(q0.z), float(q0.w)) * sc);
            *(threadgroup half4 *)(Bs + r * BK_PAD + c + 4) =
                half4(float4(float(q1.x), float(q1.y), float(q1.z), float(q1.w)) * sc);
        } else {
            const int gr = gr_local + row_off;
            for (int i = 0; i < 8; ++i) {
                half val = half(0.0f);
                if (gr_local < N && (gk + i) < K) {
                    const float sc = scales[int8_scale_at(gr, gk + i, groups_per_row)];
                    val = half(float(W[int8_at(gr, gk + i, K)]) * sc);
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
        if (gr_local < N && gk + 15 < K) {
            const int gr = gr_local + row_off;
            const uint word = codes[size_t(gr) * words_per_row + (uint(gk) >> 4u)];
            const float sc = scales[size_t(gr) * groups_per_row + (uint(gk) >> 7u)];
            _Pragma("unroll")
            for (uint i = 0u; i < 16u; ++i) {
                const int q = int((word >> (i * 2u)) & 3u) - 1;
                Bs[r * BK_PAD + c + int(i)] = half(float(q) * sc);
            }
        } else if (gr_local < N && gk < K) {
            const int gr = gr_local + row_off;
            const uint word = codes[size_t(gr) * words_per_row + (uint(gk) >> 4u)];
            const float sc = scales[size_t(gr) * groups_per_row + (uint(gk) >> 7u)];
            for (uint i = 0u; i < 16u; ++i) {
                half val = half(0.0f);
                if (gk + int(i) < K) {
                    const int q = int((word >> (i * 2u)) & 3u) - 1;
                    val = half(float(q) * sc);
                }
                Bs[r * BK_PAD + c + int(i)] = val;
            }
        } else {
            for (int i = 0; i < 16; ++i) {
                Bs[r * BK_PAD + c + i] = half(0.0f);
            }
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

template <int TM, int TN, int SG_M, int SG_N, bool PACKED = false>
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
    constexpr int BK_PAD = PACKED ? BK : BK + 8;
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
        if (PACKED) {
            // pick_int8_tile guarantees 16-byte alignment and full K tiles.
            // Duplicate the last input row for lanes whose output is discarded.
            const int row = min(m0 + int(tid >> 2), M - 1);
            const device half *src = X + size_t(row) * K + k0 + (tid & 3) * 8;
            ((threadgroup uint4 *)As)[tid] = *(device const uint4 *)src;
        } else {
            const bool vec_k = aligned_xk && (k0 + BK <= K);
            load_x_tile(X, As, m0, k0, M, K, TM, BK, BK_PAD, TPG, tid, vec_k, full_m);
        }
        load_w_int8_tile(W, scales, Bs, n0, 0, k0, N, K, groups_per_row, TN, BK_PAD, TPG, tid, PACKED);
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
            load_w_int8_tile(W, scales, Bs, n0, N, k0, N, K, groups_per_row, TN, BK_PAD, TPG, tid, PACKED);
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

template [[host_name("gemm_m3_int8_packed_16x16_2")]] kernel void gemm_m3_int8<16, 16, 2, 1, true>(
    device const half *, device const char *, device const float *, device void *,
    constant GemmParams &, device const float *, uint2, uint, uint, uint);
template [[host_name("gemm_m3_int8_packed_32x32_4")]] kernel void gemm_m3_int8<32, 32, 2, 2, true>(
    device const half *, device const char *, device const float *, device void *,
    constant GemmParams &, device const float *, uint2, uint, uint, uint);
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
    // The second sums have their own places: with `part`, SIMD group 0 could write its
    // second sum before a late group had read the first result.
    threadgroup float part[32];
    threadgroup float part2[32];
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
    if (lane == 0u) part2[sg] = vv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = lane < nsg ? part2[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) part2[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(part2[0] / float(p.D) + p.eps);
    device float *yr = y + size_t(row) * p.D;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float val = (xr[i] - mean) * inv * w[i];
        if (HAS_BIAS_) val += b[i];
        yr[i] = val;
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

kernel void gather_add_embed_f32(device const float *conv2 [[buffer(0)]],
                                 device const float *embed [[buffer(1)]],
                                 device const uint *row_map [[buffer(2)]],
                                 device const uint *pos_map [[buffer(3)]],
                                 device float *out [[buffer(4)]],
                                 constant GatherEmbedParams &p [[buffer(5)]],
                                 uint gid [[thread_position_in_grid]])
{
    const uint total = p.rows * p.D;
    if (gid >= total) return;
    const uint i = gid / p.D;
    const uint col = gid - i * p.D;
    const uint src_r = row_map[i];
    const uint pos_r = pos_map[i];
    out[gid] = conv2[size_t(src_r) * p.D + col] + embed[size_t(pos_r) * p.D + col];
}

kernel void flash_attn_whisper_half(device const half *qkv [[buffer(0)]],
                                    device half *out [[buffer(1)]],
                                    constant FlashAttnParams &p [[buffer(2)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]])
{
    // 4 SIMD groups per threadgroup (128 threads total); each SIMD group handles 1 query row.
    // Assumes HD == 64 (verified at AudioEncoder::build).
    constexpr uint HD = 64u;
    constexpr uint KV_TILE = 32u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint h = tgid.y;
    const uint q_row = tgid.x * 4u + sg;
    const uint head_off = h * HD;
    const size_t qkv_stride = size_t(p.D) * 3u;

    alignas(16) threadgroup half Ks[KV_TILE * HD];
    alignas(16) threadgroup half Vs[KV_TILE * HD];

    float q0 = 0.0f;
    float q1 = 0.0f;
    if (q_row < p.T) {
        const size_t q_base = size_t(q_row) * qkv_stride + head_off;
        q0 = float(qkv[q_base + lane]);
        q1 = float(qkv[q_base + lane + 32u]);
    }

    float m_i = 0.0f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const uint load_row = tid >> 2u;         // 0..31
    const uint load_col = (tid & 3u) * 16u;  // 0, 16, 32, 48

    for (uint k_start = 0u; k_start < p.T; k_start += KV_TILE) {
        const uint k_global = k_start + load_row;
        const size_t kv_dst = size_t(load_row) * HD + load_col;
        if (k_global < p.T) {
            const size_t k_base = size_t(k_global) * qkv_stride + p.D + head_off + load_col;
            const size_t v_base = size_t(k_global) * qkv_stride + p.D * 2u + head_off + load_col;
            _Pragma("unroll")
            for (uint i = 0u; i < 16u; ++i) {
                Ks[kv_dst + i] = qkv[k_base + i];
                Vs[kv_dst + i] = qkv[v_base + i];
            }
        } else {
            _Pragma("unroll")
            for (uint i = 0u; i < 16u; ++i) {
                Ks[kv_dst + i] = half(0.0f);
                Vs[kv_dst + i] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_row < p.T) {
            const uint kv_len = min(KV_TILE, p.T - k_start);
            for (uint kv = 0u; kv < kv_len; ++kv) {
                const uint k_idx = k_start + kv;
                const size_t k_off = size_t(kv) * HD;
                const float partial = fma(q0, float(Ks[k_off + lane]), q1 * float(Ks[k_off + lane + 32u]));
                float score = simd_sum(partial) * p.scale;
                if (k_idx >= p.bias_first && k_idx < p.bias_end) {
                    score += p.bias_log;
                }
                const bool first = (l_i == 0.0f);
                const float m_new = first ? score : max(m_i, score);
                const float alpha = first ? 0.0f : exp(m_i - m_new);
                const float w = exp(score - m_new);
                m_i = m_new;
                l_i = fma(l_i, alpha, w);
                acc0 = fma(acc0, alpha, w * float(Vs[k_off + lane]));
                acc1 = fma(acc1, alpha, w * float(Vs[k_off + lane + 32u]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_row < p.T) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const size_t o_base = size_t(q_row) * p.D + head_off;
        out[o_base + lane] = half(acc0 * inv_l);
        out[o_base + lane + 32u] = half(acc1 * inv_l);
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
    // Each thread handles two queries and two keys, 16 apart. The two
    // diagonal scores use the same relative position.
    const uint j0 = tgid.x * 32u;
    const uint i0 = tgid.y * 32u;
    const uint h = tgid.z;
    const uint i = i0 + ty;
    const uint j = j0 + tx;

    const size_t qkv_stride = size_t(p.D) * 3u;
    const size_t rel_len = size_t(p.reach) * 2u + 1u;
    const int pos_min = int(p.reach) + int(j0) - int(i0) - 31;

    alignas(16) threadgroup float Qu[32][32];
    alignas(16) threadgroup float Qv[32][32];
    // Adjacent threads read the same column of different rows.
    alignas(16) threadgroup half Ks[32][34];
    alignas(16) threadgroup half Rs[63][34];

    float2 acc0 = 0.0f, acc1 = 0.0f;
    for (uint d_base = 0u; d_base < p.hd; d_base += 32u) {
        for (uint idx = tid; idx < 32u * 32u; idx += 256u) {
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
        for (uint idx = tid; idx < 63u * 32u; idx += 256u) {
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

        // The tile loads zero-fill missing channels. A fixed trip count lets
        // Metal unroll the products without changing the order of the FMAs.
        const uint r_idx = 31u + tx - ty;
        _Pragma("unroll 8")
        for (uint dd = 0u; dd < 32u; ++dd) {
            const float2 k = float2(Ks[tx][dd], Ks[tx + 16u][dd]);
            const float r = float(Rs[r_idx][dd]);
            const float2 r0 = float2(r, Rs[r_idx + 16u][dd]);
            const float2 r1 = float2(Rs[r_idx - 16u][dd], r);
            acc0 = fma(float2(Qu[ty][dd]), k, fma(float2(Qv[ty][dd]), r0, acc0));
            acc1 = fma(float2(Qu[ty + 16u][dd]), k, fma(float2(Qv[ty + 16u][dd]), r1, acc1));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (i >= p.T || j >= p.T) return;
    const size_t base = (size_t(h) * p.T + i) * p.T + j;
    scores[base] = acc0.x * p.scale;
    if (j + 16u < p.T) scores[base + 16u] = acc0.y * p.scale;
    if (i + 16u < p.T) {
        const size_t next = base + size_t(16u) * p.T;
        scores[next] = acc1.x * p.scale;
        if (j + 16u < p.T) scores[next + 16u] = acc1.y * p.scale;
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
    // The second sums have their own places: with `part`, SIMD group 0 could write its
    // second sum before a late group had read the first result.
    threadgroup float part[32];
    threadgroup float part2[32];
    device float *rptr = scores + size_t(row) * p.cols;
    const uint nsg = (tpg + 31u) / 32u;

    // Keep the first score and exponential live across reductions. Most
    // rows fit in one group, so each score is read and exponentiated once.
    const float first = (tid < p.cols) ? rptr[tid] : rptr[0];
    float m = first;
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

    const float weight = (tid < p.cols) ? exp(first - rmax) : 0.0f;
    float ss = weight;
    for (uint c = tid + tpg; c < p.cols; c += tpg) {
        ss += exp(rptr[c] - rmax);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part2[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < nsg) ? part2[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) part2[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float denom = part2[0];
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    if (tid < p.cols) rptr[tid] = weight * inv;
    for (uint c = tid + tpg; c < p.cols; c += tpg) {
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
    const uint d0 = tgid.x * 32u;
    const uint i0 = tgid.y * 32u;
    const uint h = tgid.z;
    const uint d = d0 + tx;
    const uint i = i0 + ty;
    const size_t qkv_stride = size_t(p.D) * 3u;
    const size_t s_base = size_t(h) * p.T * p.T;

    // Reuse each score for 32 channels and each value for 32 queries.
    alignas(16) threadgroup float Ss[32][33];
    alignas(16) threadgroup half Vs[32][32];

    float2 acc0 = 0.0f, acc1 = 0.0f;
    for (uint j0 = 0u; j0 < p.T; j0 += BJ) {
        for (uint idx = tid; idx < 32u * 32u; idx += 256u) {
            const uint rr = idx >> 5u;
            const uint cc = idx & 31u;
            const uint gr = i0 + rr;
            const uint gc = j0 + cc;
            Ss[rr][cc] = (gr < p.T && gc < p.T) ? scores[s_base + size_t(gr) * p.T + gc] : 0.0f;
            const uint gj = j0 + rr;
            const uint gd = d0 + cc;
            Vs[rr][cc] = (gj < p.T && gd < p.hd)
                ? qkv[size_t(gj) * qkv_stride + p.D * 2u + h * p.hd + gd]
                : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Both operands are zero in the tail of the last tile.
        _Pragma("unroll 8")
        for (uint jj = 0u; jj < BJ; ++jj) {
            const float2 v = float2(Vs[jj][tx], Vs[jj][tx + 16u]);
            acc0 = fma(float2(Ss[ty][jj]), v, acc0);
            acc1 = fma(float2(Ss[ty + 16u][jj]), v, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (i >= p.T || d >= p.hd) return;
    const size_t base = size_t(i) * p.D + h * p.hd + d;
    out[base] = half(acc0.x);
    if (d + 16u < p.hd) out[base + 16u] = half(acc0.y);
    if (i + 16u < p.T) {
        const size_t next = base + size_t(16u) * p.D;
        out[next] = half(acc1.x);
        if (d + 16u < p.hd) out[next + 16u] = half(acc1.y);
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
