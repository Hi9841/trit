// =================================================================================================
// Trit Metal Whisper resident batched beam decoder kernels (Apple Silicon, Metal 3.1+).
// Standalone MTLLibrary compiled with -std=metal3.1 -Wall -Werror.
// =================================================================================================

#include <metal_stdlib>
using namespace metal;

constant int EPI [[function_constant(0)]];
constant int EPI_ = is_function_constant_defined(EPI) ? EPI : 0;
constant bool HAS_BIAS [[function_constant(1)]];
constant bool HAS_BIAS_ = is_function_constant_defined(HAS_BIAS) ? HAS_BIAS : false;
constant int GROUP_SHIFT [[function_constant(6)]];
constant uint GROUP_SHIFT_ = is_function_constant_defined(GROUP_SHIFT) ? uint(GROUP_SHIFT) : 5u;

constant int EPI_RESIDUAL = 4;
constant int EPI_FLOAT = 5;
constant int EPI_GELU_EXACT_HALF = 8;

struct DecEmbedPosParams {
    uint M;
    uint D;
    uint max_tokens;
    uint pad;
};

struct DecLnParams {
    uint D;
    uint select_rows;
    uint row0;
    uint row1;
    float eps;
    uint pad[3];
};

struct DecGemvParams {
    int N;
    int K;
    int M;
    int pad;
};

struct DecKvGatherParams {
    uint layers;
    uint heads;
    uint max_tokens;
    uint max_slots;
    uint src_bank;
    uint dst_bank;
    uint m;
    uint pad;
};

struct DecKvScatterParams {
    uint D;
    uint heads;
    uint max_tokens;
    uint max_slots;
    uint layers;
    uint bank;
    uint slot;
    uint layer;
    uint pos0;
    uint m;
    uint pad0;
    uint pad1;
};

struct DecSelfAttnParams {
    uint D;
    uint heads;
    uint max_tokens;
    uint max_slots;
    uint layers;
    uint bank;
    uint layer;
    uint m;
    uint causal_pos0;
    uint pad0;
    float scale;
    float pad1;
};

struct DecCrossAttnParams {
    uint T;
    uint D;
    uint heads;
    uint M;
    float scale;
    uint pad[3];
};

// Exact-form GELU (0.5 * x * (1 + erf(x / sqrt(2)))) matching Trit CPU and `common.metal`.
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

kernel void whisper_embed_pos(device const half *embed [[buffer(0)]],
                              device const float *dec_pos [[buffer(1)]],
                              device const uint *tokens [[buffer(2)]],
                              device const uint *positions [[buffer(3)]],
                              device float *x [[buffer(4)]],
                              constant DecEmbedPosParams &p [[buffer(5)]],
                              uint gid [[thread_position_in_grid]])
{
    const uint total = p.M * p.D;
    if (gid >= total) return;
    const uint m = gid / p.D;
    const uint c = gid - m * p.D;
    const uint tok = tokens[m];
    const uint pos = min(positions[m], p.max_tokens - 1u);
    x[gid] = float(embed[size_t(tok) * p.D + c]) + dec_pos[size_t(pos) * p.D + c];
}

kernel void whisper_ln_f32_to_half(device const float *x [[buffer(0)]],
                                   device const float *w [[buffer(1)]],
                                   device const float *b [[buffer(2)]],
                                   device half *y [[buffer(3)]],
                                   constant DecLnParams &p [[buffer(4)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint tpg [[threads_per_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[32];
    const uint src_row = (p.select_rows != 0u) ? ((row == 0u) ? p.row0 : p.row1) : row;
    device const float *xr = x + size_t(src_row) * p.D;
    const uint nsg = (tpg + 31u) / 32u;

    float s = 0.0f;
    for (uint i = tid; i < p.D; i += tpg) s += xr[i];
    s = simd_sum(s);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < nsg) ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = part[0] / float(p.D);

    float vv = 0.0f;
    for (uint i = tid; i < p.D; i += tpg) {
        const float d = xr[i] - mean;
        vv = fma(d, d, vv);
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
    const float inv = rsqrt(part[0] / float(p.D) + p.eps);

    device half *yr = y + size_t(row) * p.D;
    for (uint i = tid; i < p.D; i += tpg) {
        float val = (xr[i] - mean) * inv * w[i];
        if (HAS_BIAS_) val += b[i];
        yr[i] = half(val);
    }
}

template <int GV_ROWS, int NV>
inline void whisper_gemv_store(thread float (&acc)[GV_ROWS][NV],
                               device const float *bias,
                               device void *out,
                               constant DecGemvParams &p,
                               int M,
                               int row0,
                               uint lane)
{
    for (int v = 0; v < NV; ++v) {
        if (v >= M) break;
        _Pragma("unroll")
        for (int r = 0; r < GV_ROWS; ++r) {
            const int n = row0 + r;
            float y = simd_sum(acc[r][v]);
            if (lane != 0u || n >= p.N) continue;
            if (HAS_BIAS_) y += bias[n];
            const size_t o = size_t(v) * p.N + n;
            if (EPI_ == EPI_RESIDUAL) {
                ((device float *)out)[o] += y;
            } else if (EPI_ == EPI_FLOAT) {
                ((device float *)out)[o] = y;
            } else if (EPI_ == EPI_GELU_EXACT_HALF) {
                ((device half *)out)[o] = half(act_gelu_exact(y));
            } else {
                ((device half *)out)[o] = half(y);
            }
        }
    }
}

template <int GV_ROWS, int NV>
kernel void whisper_gemv_int8_m(device const half *X [[buffer(0)]],
                                device const char *W [[buffer(1)]],
                                device const float *scales [[buffer(2)]],
                                device const float *bias [[buffer(3)]],
                                device void *out [[buffer(4)]],
                                constant DecGemvParams &p [[buffer(5)]],
                                uint tg [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint nsg [[simdgroups_per_threadgroup]])
{
    if (p.M <= 0 || p.N <= 0 || p.K <= 0) return;
    const int row0 = int(tg * nsg + sg) * GV_ROWS;
    if (row0 >= p.N) return;
    const int M = (NV == 1) ? 1 : min(p.M, NV);
    float acc[GV_ROWS][NV];
    _Pragma("unroll")
    for (int r = 0; r < GV_ROWS; ++r) {
        _Pragma("unroll")
        for (int v = 0; v < NV; ++v) acc[r][v] = 0.0f;
    }

    const size_t groups_per_row =
        (size_t(uint(p.K)) + ((1u << GROUP_SHIFT_) - 1u)) >> GROUP_SHIFT_;
    const bool vec_k =
        ((p.K & 15) == 0) && ((ulong(X) & 15u) == 0u) && ((ulong(W) & 15u) == 0u) &&
        (GROUP_SHIFT_ >= 4u);

    if (vec_k) {
        for (int k = int(lane) * 16; k < p.K; k += 512) {
            const uint g_idx = uint(k) >> GROUP_SHIFT_;
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) {
                const int n = row0 + r;
                if (n >= p.N) continue;
                const uint4 w = *(device const uint4 *)(W + size_t(n) * p.K + k);
                const float sc = scales[size_t(n) * groups_per_row + g_idx];
                const float4 w0 = float4(as_type<char4>(w.x));
                const float4 w1 = float4(as_type<char4>(w.y));
                const float4 w2 = float4(as_type<char4>(w.z));
                const float4 w3 = float4(as_type<char4>(w.w));
                for (int v = 0; v < NV; ++v) {
                    if (v >= M) break;
                    device const uint4 *xp =
                        (device const uint4 *)(X + size_t(v) * p.K + k);
                    const uint4 xr0 = xp[0];
                    const uint4 xr1 = xp[1];
                    const float d = dot(w0, float4(as_type<half4>(xr0.xy)))
                                  + dot(w1, float4(as_type<half4>(xr0.zw)))
                                  + dot(w2, float4(as_type<half4>(xr1.xy)))
                                  + dot(w3, float4(as_type<half4>(xr1.zw)));
                    acc[r][v] = fma(d, sc, acc[r][v]);
                }
            }
        }
    } else {
        for (int k = int(lane); k < p.K; k += 32) {
            const uint g_idx = uint(k) >> GROUP_SHIFT_;
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) {
                const int n = row0 + r;
                if (n >= p.N) continue;
                const float w_f = float(W[size_t(n) * p.K + k]) *
                                  scales[size_t(n) * groups_per_row + g_idx];
                for (int v = 0; v < NV; ++v) {
                    if (v >= M) break;
                    acc[r][v] = fma(w_f, float(X[size_t(v) * p.K + k]), acc[r][v]);
                }
            }
        }
    }

    whisper_gemv_store<GV_ROWS, NV>(acc, bias, out, p, M, row0, lane);
}

template <int GV_ROWS, int NV>
kernel void whisper_gemv_f16_m(device const half *X [[buffer(0)]],
                               device const half *W [[buffer(1)]],
                               device const float *bias [[buffer(2)]],
                               device void *out [[buffer(3)]],
                               constant DecGemvParams &p [[buffer(4)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint nsg [[simdgroups_per_threadgroup]])
{
    if (p.M <= 0 || p.N <= 0 || p.K <= 0) return;
    const int row0 = int(tg * nsg + sg) * GV_ROWS;
    if (row0 >= p.N) return;
    const int M = (NV == 1) ? 1 : min(p.M, NV);
    float acc[GV_ROWS][NV];
    _Pragma("unroll")
    for (int r = 0; r < GV_ROWS; ++r) {
        _Pragma("unroll")
        for (int v = 0; v < NV; ++v) acc[r][v] = 0.0f;
    }

    const bool vec_k =
        ((p.K & 7) == 0) && ((ulong(X) & 15u) == 0u) && ((ulong(W) & 15u) == 0u);
    if (vec_k) {
        for (int k = int(lane) * 8; k < p.K; k += 256) {
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) {
                const int n = row0 + r;
                if (n >= p.N) continue;
                const uint4 w = *(device const uint4 *)(W + size_t(n) * p.K + k);
                const float4 w0 = float4(as_type<half4>(w.xy));
                const float4 w1 = float4(as_type<half4>(w.zw));
                for (int v = 0; v < NV; ++v) {
                    if (v >= M) break;
                    const uint4 xr = *(device const uint4 *)(X + size_t(v) * p.K + k);
                    const float d = dot(w0, float4(as_type<half4>(xr.xy)))
                                  + dot(w1, float4(as_type<half4>(xr.zw)));
                    acc[r][v] += d;
                }
            }
        }
    } else {
        for (int k = int(lane); k < p.K; k += 32) {
            _Pragma("unroll")
            for (int r = 0; r < GV_ROWS; ++r) {
                const int n = row0 + r;
                if (n >= p.N) continue;
                const float w_f = float(W[size_t(n) * p.K + k]);
                for (int v = 0; v < NV; ++v) {
                    if (v >= M) break;
                    acc[r][v] = fma(w_f, float(X[size_t(v) * p.K + k]), acc[r][v]);
                }
            }
        }
    }

    whisper_gemv_store<GV_ROWS, NV>(acc, bias, out, p, M, row0, lane);
}

#define INST_WHISPER_GEMV_INT8(R, V, NAME) \
    template [[host_name(NAME)]] kernel void whisper_gemv_int8_m<R, V>( \
        device const half *, device const char *, device const float *, device const float *, \
        device void *, constant DecGemvParams &, uint, uint, uint, uint);

INST_WHISPER_GEMV_INT8(1, 1, "whisper_gemv_int8_r1_m1")
INST_WHISPER_GEMV_INT8(2, 1, "whisper_gemv_int8_r2_m1")
INST_WHISPER_GEMV_INT8(1, 8, "whisper_gemv_int8_r1_m8")
INST_WHISPER_GEMV_INT8(2, 8, "whisper_gemv_int8_r2_m8")
#undef INST_WHISPER_GEMV_INT8

#define INST_WHISPER_GEMV_F16(R, V, NAME) \
    template [[host_name(NAME)]] kernel void whisper_gemv_f16_m<R, V>( \
        device const half *, device const half *, device const float *, \
        device void *, constant DecGemvParams &, uint, uint, uint, uint);

INST_WHISPER_GEMV_F16(1, 1, "whisper_gemv_f16_r1_m1")
INST_WHISPER_GEMV_F16(2, 1, "whisper_gemv_f16_r2_m1")
INST_WHISPER_GEMV_F16(1, 8, "whisper_gemv_f16_r1_m8")
INST_WHISPER_GEMV_F16(2, 8, "whisper_gemv_f16_r2_m8")
#undef INST_WHISPER_GEMV_F16

kernel void whisper_kv_gather(device half *cache_kv [[buffer(0)]],
                              device const uint *src_slots [[buffer(1)]],
                              device const uint *dst_slots [[buffer(2)]],
                              device const uint *prefix_lens [[buffer(3)]],
                              constant DecKvGatherParams &p [[buffer(4)]],
                              uint2 tgid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint tpg [[threads_per_threadgroup]])
{
    const uint b = tgid.y;
    if (b >= p.m) return;
    const uint n_pos = prefix_lens[b];
    if (n_pos == 0u) return;

    const uint lkh = tgid.x;
    const uint heads2 = 2u * p.heads;
    const uint layer = lkh / heads2;
    const uint rem = lkh - layer * heads2;
    const uint kv = rem / p.heads;
    const uint h = rem - kv * p.heads;

    const size_t head_elems = size_t(p.max_tokens) * 64u;
    const size_t kv_plane_elems = size_t(p.heads) * head_elems;
    const size_t layer_elems = 2u * kv_plane_elems;
    const size_t slot_elems = size_t(p.layers) * layer_elems;
    const size_t bank_elems = size_t(p.max_slots) * slot_elems;
    const size_t in_slot_off =
        size_t(layer) * layer_elems + size_t(kv) * kv_plane_elems + size_t(h) * head_elems;

    device const half *src =
        cache_kv + size_t(p.src_bank) * bank_elems + size_t(src_slots[b]) * slot_elems + in_slot_off;
    device half *dst =
        cache_kv + size_t(p.dst_bank) * bank_elems + size_t(dst_slots[b]) * slot_elems + in_slot_off;

    const uint vecs = n_pos * 8u;
    for (uint idx = tid; idx < vecs; idx += tpg) {
        ((device uint4 *)dst)[idx] = ((device const uint4 *)src)[idx];
    }
}

kernel void whisper_kv_scatter(device const half *qkv [[buffer(0)]],
                               device half *cache_kv [[buffer(1)]],
                               constant DecKvScatterParams &p [[buffer(2)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]])
{
    const uint r = tgid.x;
    const uint h = tgid.y;
    if (r >= p.m || h >= p.heads || tid >= 64u) return;

    const size_t qkv_stride = size_t(p.D) * 3u;
    const size_t q_off = size_t(r) * qkv_stride + size_t(h) * 64u;
    const size_t head_elems = size_t(p.max_tokens) * 64u;
    const size_t kv_plane_elems = size_t(p.heads) * head_elems;
    const size_t layer_elems = 2u * kv_plane_elems;
    const size_t slot_elems = size_t(p.layers) * layer_elems;
    const size_t bank_elems = size_t(p.max_slots) * slot_elems;
    const size_t pos_off = size_t(p.pos0 + r) * 64u + tid;
    const size_t k_dst = size_t(p.bank) * bank_elems + size_t(p.slot) * slot_elems
                       + size_t(p.layer) * layer_elems + size_t(h) * head_elems + pos_off;
    const size_t v_dst = k_dst + kv_plane_elems;

    cache_kv[k_dst] = qkv[q_off + p.D + tid];
    cache_kv[v_dst] = qkv[q_off + p.D * 2u + tid];
}

template <bool FUSE_SCATTER>
kernel void whisper_self_attn(device const half *qkv [[buffer(0)]],
                              device half *cache_kv [[buffer(1)]],
                              device const uint *slots [[buffer(2)]],
                              device const uint *positions [[buffer(3)]],
                              device half *out [[buffer(4)]],
                              constant DecSelfAttnParams &p [[buffer(5)]],
                              uint2 tgid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr float LOG2E = 1.4426950408889634f;
    alignas(16) threadgroup float red_acc[4u * 64u];
    alignas(16) threadgroup float red_m[4u];
    alignas(16) threadgroup float red_l[4u];
    const uint h = tgid.x;
    const uint b = tgid.y;
    if (h >= p.heads || b >= p.m) return;

    const uint slot = FUSE_SCATTER ? slots[b] : slots[0];
    const uint pos = FUSE_SCATTER ? positions[b] : (p.causal_pos0 + b);

    const size_t qkv_stride = size_t(p.D) * 3u;
    const size_t q_off = size_t(b) * qkv_stride + size_t(h) * 64u;
    const float scale_log2 = p.scale * LOG2E;
    const float q0 = float(qkv[q_off + lane]) * scale_log2;
    const float q1 = float(qkv[q_off + lane + 32u]) * scale_log2;

    const size_t head_elems = size_t(p.max_tokens) * 64u;
    const size_t kv_plane_elems = size_t(p.heads) * head_elems;
    const size_t layer_elems = 2u * kv_plane_elems;
    const size_t slot_elems = size_t(p.layers) * layer_elems;
    const size_t bank_elems = size_t(p.max_slots) * slot_elems;
    const size_t k_base = size_t(p.bank) * bank_elems + size_t(slot) * slot_elems
                        + size_t(p.layer) * layer_elems + size_t(h) * head_elems;
    const size_t v_base = k_base + kv_plane_elems;

    const uint n_past = FUSE_SCATTER ? pos : (pos + 1u);
    float m_i = 0.0f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint t = sg; t < n_past; t += 4u) {
        const size_t off = size_t(t) * 64u;
        const float k0 = float(cache_kv[k_base + off + lane]);
        const float k1 = float(cache_kv[k_base + off + lane + 32u]);
        const float v0 = float(cache_kv[v_base + off + lane]);
        const float v1 = float(cache_kv[v_base + off + lane + 32u]);
        const float sc = simd_sum(fma(q0, k0, q1 * k1));
        const bool first = (l_i == 0.0f);
        const float m_new = first ? sc : max(m_i, sc);
        const float alpha = first ? 0.0f : exp2(m_i - m_new);
        const float w = exp2(sc - m_new);
        m_i = m_new;
        l_i = fma(l_i, alpha, w);
        acc0 = fma(acc0, alpha, w * v0);
        acc1 = fma(acc1, alpha, w * v1);
    }

    if (FUSE_SCATTER && sg == 0u) {
        const half hk0 = qkv[q_off + p.D + lane];
        const half hk1 = qkv[q_off + p.D + lane + 32u];
        const half hv0 = qkv[q_off + p.D * 2u + lane];
        const half hv1 = qkv[q_off + p.D * 2u + lane + 32u];
        const size_t cur_off = size_t(pos) * 64u;
        cache_kv[k_base + cur_off + lane] = hk0;
        cache_kv[k_base + cur_off + lane + 32u] = hk1;
        cache_kv[v_base + cur_off + lane] = hv0;
        cache_kv[v_base + cur_off + lane + 32u] = hv1;

        const float sc = simd_sum(fma(q0, float(hk0), q1 * float(hk1)));
        const bool first = (l_i == 0.0f);
        const float m_new = first ? sc : max(m_i, sc);
        const float alpha = first ? 0.0f : exp2(m_i - m_new);
        const float w = exp2(sc - m_new);
        m_i = m_new;
        l_i = fma(l_i, alpha, w);
        acc0 = fma(acc0, alpha, w * float(hv0));
        acc1 = fma(acc1, alpha, w * float(hv1));
    }

    red_acc[sg * 64u + lane] = acc0;
    red_acc[sg * 64u + lane + 32u] = acc1;
    if (lane == 0u) {
        red_m[sg] = m_i;
        red_l[sg] = l_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        float mg = 0.0f;
        bool has_g = false;
        _Pragma("unroll")
        for (uint g = 0u; g < 4u; ++g) {
            if (red_l[g] > 0.0f) {
                mg = has_g ? max(mg, red_m[g]) : red_m[g];
                has_g = true;
            }
        }
        float sum_acc = 0.0f;
        float sum_l = 0.0f;
        if (has_g) {
            _Pragma("unroll")
            for (uint g = 0u; g < 4u; ++g) {
                if (red_l[g] > 0.0f) {
                    const float w = exp2(red_m[g] - mg);
                    sum_acc = fma(w, red_acc[g * 64u + tid], sum_acc);
                    sum_l = fma(w, red_l[g], sum_l);
                }
            }
        }
        const float inv_l = (sum_l > 0.0f) ? (1.0f / sum_l) : 0.0f;
        out[size_t(b) * p.D + size_t(h) * 64u + tid] = half(sum_acc * inv_l);
    }
}

template [[host_name("whisper_self_attn_step")]] kernel void whisper_self_attn<true>(
    device const half *, device half *, device const uint *, device const uint *,
    device half *, constant DecSelfAttnParams &, uint2, uint, uint, uint);
template [[host_name("whisper_self_attn_causal")]] kernel void whisper_self_attn<false>(
    device const half *, device half *, device const uint *, device const uint *,
    device half *, constant DecSelfAttnParams &, uint2, uint, uint, uint);

template <uint NV>
kernel void whisper_cross_attn(device const half *q [[buffer(0)]],
                               device const half *cross_kv [[buffer(1)]],
                               device half *out [[buffer(2)]],
                               constant DecCrossAttnParams &p [[buffer(3)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr float LOG2E = 1.4426950408889634f;
    alignas(16) threadgroup float red_acc[4u * 64u];
    alignas(16) threadgroup float red_m[4u];
    alignas(16) threadgroup float red_l[4u];
    const uint h = tgid.x;
    const uint m0 = tgid.y * NV;
    if (h >= p.heads || m0 >= p.M) return;
    const uint m_cnt = min(NV, p.M - m0);

    const float scale_log2 = p.scale * LOG2E;
    float q0[NV], q1[NV];
    float m_i[NV], l_i[NV];
    float acc0[NV], acc1[NV];
    _Pragma("unroll")
    for (uint v = 0u; v < NV; ++v) {
        if (v < m_cnt) {
            const size_t q_off = size_t(m0 + v) * p.D + size_t(h) * 64u;
            q0[v] = float(q[q_off + lane]) * scale_log2;
            q1[v] = float(q[q_off + lane + 32u]) * scale_log2;
        } else {
            q0[v] = 0.0f;
            q1[v] = 0.0f;
        }
        m_i[v] = 0.0f;
        l_i[v] = 0.0f;
        acc0[v] = 0.0f;
        acc1[v] = 0.0f;
    }

    const size_t kv_stride = size_t(p.D) * 2u;
    for (uint s = sg; s < p.T; s += 4u) {
        const size_t k_off = size_t(s) * kv_stride + size_t(h) * 64u;
        const size_t v_off = k_off + p.D;
        const float k0 = float(cross_kv[k_off + lane]);
        const float k1 = float(cross_kv[k_off + lane + 32u]);
        const float v0 = float(cross_kv[v_off + lane]);
        const float v1 = float(cross_kv[v_off + lane + 32u]);

        for (uint v = 0u; v < NV; ++v) {
            if (v >= m_cnt) break;
            const float sc = simd_sum(fma(q0[v], k0, q1[v] * k1));
            const bool first = (l_i[v] == 0.0f);
            const float m_new = first ? sc : max(m_i[v], sc);
            const float alpha = first ? 0.0f : exp2(m_i[v] - m_new);
            const float w = exp2(sc - m_new);
            m_i[v] = m_new;
            l_i[v] = fma(l_i[v], alpha, w);
            acc0[v] = fma(acc0[v], alpha, w * v0);
            acc1[v] = fma(acc1[v], alpha, w * v1);
        }
    }

    for (uint v = 0u; v < NV; ++v) {
        if (v >= m_cnt) break;
        red_acc[sg * 64u + lane] = acc0[v];
        red_acc[sg * 64u + lane + 32u] = acc1[v];
        if (lane == 0u) {
            red_m[sg] = m_i[v];
            red_l[sg] = l_i[v];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            float mg = 0.0f;
            bool has_g = false;
            _Pragma("unroll")
            for (uint g = 0u; g < 4u; ++g) {
                if (red_l[g] > 0.0f) {
                    mg = has_g ? max(mg, red_m[g]) : red_m[g];
                    has_g = true;
                }
            }
            float sum_acc = 0.0f;
            float sum_l = 0.0f;
            if (has_g) {
                _Pragma("unroll")
                for (uint g = 0u; g < 4u; ++g) {
                    if (red_l[g] > 0.0f) {
                        const float w = exp2(red_m[g] - mg);
                        sum_acc = fma(w, red_acc[g * 64u + tid], sum_acc);
                        sum_l = fma(w, red_l[g], sum_l);
                    }
                }
            }
            const float inv_l = (sum_l > 0.0f) ? (1.0f / sum_l) : 0.0f;
            out[size_t(m0 + v) * p.D + size_t(h) * 64u + tid] = half(sum_acc * inv_l);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("whisper_cross_attn_m1")]] kernel void whisper_cross_attn<1u>(
    device const half *, device const half *, device half *,
    constant DecCrossAttnParams &, uint2, uint, uint, uint);
template [[host_name("whisper_cross_attn_m8")]] kernel void whisper_cross_attn<8u>(
    device const half *, device const half *, device half *,
    constant DecCrossAttnParams &, uint2, uint, uint, uint);
