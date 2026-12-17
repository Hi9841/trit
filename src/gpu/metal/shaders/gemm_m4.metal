// Trit Metal 4.0 tensor-op GEMM kernels (macOS 26+ Apple Silicon, including
// M5 neural/matrix accelerators via MetalPerformancePrimitives).
//
// Compiled only when runtime macOS major version >= 26 (unless TRIT_METAL_GEMM=m3).
// Supports fp16 (`gemm_m4`), native int8 (`gemm_m4_q8`), and Split-K (SK=2, 4)
// variants. Function constants 0, 1, 5 match common.metal; index 8 is HAS_SCALE here.
//
// Modeled on cohere-metal (MIT, Bradley Farquharson).

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant int EPI [[function_constant(0)]];
constant int EPI_ = is_function_constant_defined(EPI) ? EPI : 0;
constant bool HAS_BIAS [[function_constant(1)]];
constant bool HAS_BIAS_ = is_function_constant_defined(HAS_BIAS) ? HAS_BIAS : false;
constant bool MASK_VALID [[function_constant(5)]];
constant bool MASK_VALID_ = is_function_constant_defined(MASK_VALID) ? MASK_VALID : false;
constant bool HAS_SCALE [[function_constant(8)]];
constant bool HAS_SCALE_ = is_function_constant_defined(HAS_SCALE) ? HAS_SCALE : false;

// EPI_STORE = 0 is the default branch in the epilogue.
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

inline float4 act_gelu_exact4(float4 x) {
    return float4(act_gelu_exact(x.x), act_gelu_exact(x.y), act_gelu_exact(x.z), act_gelu_exact(x.w));
}

inline void write_epilogue_scalar(device void *out, size_t o, float y, float scale, bool masked) {
    if (EPI_ == EPI_RESIDUAL) {
        if (!masked) ((device float *)out)[o] += scale * y;
    } else if (EPI_ == EPI_FLOAT) {
        ((device float *)out)[o] = masked ? 0.0f : y;
    } else if (EPI_ == EPI_RELU_FLOAT) {
        ((device float *)out)[o] = masked ? 0.0f : max(y, 0.0f);
    } else if (EPI_ == EPI_GELU_EXACT_FLOAT) {
        ((device float *)out)[o] = masked ? 0.0f : act_gelu_exact(y);
    } else if (EPI_ == EPI_GELU_EXACT_HALF) {
        ((device half *)out)[o] = masked ? half(0.0f) : half(act_gelu_exact(y));
    } else if (EPI_ == EPI_SILU) {
        ((device half *)out)[o] = masked ? half(0.0f) : half(act_silu(y));
    } else {
        ((device half *)out)[o] = masked ? half(0.0f) : half(y);
    }
}

// -------------------------------------------------------------------------------------------------
// fp16 sequence GEMM: Y[M, N] = X[M, K] * W[N, K]^T + epilogue.
// -------------------------------------------------------------------------------------------------

template <int TM, int TN, int NSG>
kernel void gemm_m4(device const half *X [[buffer(0)]],
                    device const half *W [[buffer(1)]],
                    device const float *bias [[buffer(2)]],
                    device void *out [[buffer(3)]],
                    constant GemmParams &p [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]])
{
    const bool paired = (EPI_ == EPI_SWIGLU || EPI_ == EPI_GLU);
    const int m0 = int(tg.y) * TM;
    const int n0 = int(tg.x) * TN;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)X, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)W, dextents<int32_t, 2>(p.K, paired ? 2 * p.N : p.N));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    const bool inside = (m0 + TM <= p.M) && (n0 + TN <= p.N);

    if (paired) {
        auto mW2 = tW.slice(0, n0 + p.N);
        auto acc2 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW2), float>();
        op.run(mX, mW2, acc2);
        device half *Y = (device half *)out;
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + idx[0];
            const int m = m0 + idx[1];
            if (!inside && (n >= p.N || m >= p.M)) continue;
            const size_t o = size_t(m) * p.N + n;
            if (MASK_VALID_ && m >= p.valid_rows) {
                Y[o] = half(0.0f);
                continue;
            }
            float a = acc[i];
            float b = acc2[i];
            if (HAS_BIAS_) { a += bias[n]; b += bias[n + p.N]; }
            Y[o] = half((EPI_ == EPI_SWIGLU) ? (act_silu(a) * b) : (a * act_sigmoid(b)));
        }
        return;
    }

    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (!inside && (n >= p.N || m >= p.M)) continue;
        const bool masked = MASK_VALID_ && (m >= p.valid_rows);
        const size_t o = size_t(m) * p.N + n;
        float y = acc[i];
        if (HAS_BIAS_) y += bias[n];
        write_epilogue_scalar(out, o, y, p.scale, masked);
    }
}

// -------------------------------------------------------------------------------------------------
// Native Metal 4 int8 sequence GEMM: Y[M, N] = (X_half[M, K] * W_i8[N, K]^T) * rowScale[n] + bias.
// -------------------------------------------------------------------------------------------------

template <int TM, int TN, int NSG>
kernel void gemm_m4_q8(device const half *X [[buffer(0)]],
                       device const int8_t *W [[buffer(1)]],
                       device const float *bias [[buffer(2)]],
                       device void *out [[buffer(3)]],
                       constant GemmParams &p [[buffer(4)]],
                       device const float *rowScale [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]])
{
    const bool paired = (EPI_ == EPI_SWIGLU || EPI_ == EPI_GLU);
    const int m0 = int(tg.y) * TM;
    const int n0 = int(tg.x) * TN;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)X, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t *)W, dextents<int32_t, 2>(p.K, paired ? 2 * p.N : p.N));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    const bool inside = (m0 + TM <= p.M) && (n0 + TN <= p.N);

    if (paired) {
        auto mW2 = tW.slice(0, n0 + p.N);
        auto acc2 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW2), float>();
        op.run(mX, mW2, acc2);
        device half *Y = (device half *)out;
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + idx[0];
            const int m = m0 + idx[1];
            if (!inside && (n >= p.N || m >= p.M)) continue;
            const size_t o = size_t(m) * p.N + n;
            if (MASK_VALID_ && m >= p.valid_rows) {
                Y[o] = half(0.0f);
                continue;
            }
            float a = acc[i] * rowScale[n];
            float b = acc2[i] * rowScale[n + p.N];
            if (HAS_BIAS_) { a += bias[n]; b += bias[n + p.N]; }
            Y[o] = half((EPI_ == EPI_SWIGLU) ? (act_silu(a) * b) : (a * act_sigmoid(b)));
        }
        return;
    }

    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (!inside && (n >= p.N || m >= p.M)) continue;
        const bool masked = MASK_VALID_ && (m >= p.valid_rows);
        const size_t o = size_t(m) * p.N + n;
        float y = acc[i] * rowScale[n];
        if (HAS_BIAS_) y += bias[n];
        write_epilogue_scalar(out, o, y, p.scale, masked);
    }
}

// -------------------------------------------------------------------------------------------------
// Split-K partial GEMM (fp16 and native int8) + fused epilogue reduction.
// grid.z = SK; writes float[SK, M, N] (or float[2, SK, M, N] when paired).
// -------------------------------------------------------------------------------------------------

template <typename WType, int TM, int TN, int NSG, int SK>
inline void gemm_m4_splitk_impl(device const half *X,
                                device const WType *W,
                                device float *part,
                                constant GemmParams &p,
                                uint3 tg)
{
    const bool paired = (EPI_ == EPI_SWIGLU || EPI_ == EPI_GLU);
    const int m0 = int(tg.y) * TM;
    const int n0 = int(tg.x) * TN;
    const int sk = int(tg.z);
    const int kChunk = (((p.K + SK - 1) / SK) + 15) / 16 * 16;
    const int k0 = sk * kChunk;
    const int kLen = min(kChunk, p.K - k0);
    const bool inside = (m0 + TM <= p.M) && (n0 + TN <= p.N);
    const size_t sliceStride = size_t(p.M) * size_t(p.N);
    device float *out = part + size_t(sk) * sliceStride;

    if (kLen <= 0) {
        // Zero empty trailing K slices if a caller ever invokes Split-K on tiny K.
        auto tX0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            (device half *)X, dextents<int32_t, 2>(p.K, p.M));
        auto tW0 = tensor<device WType, dextents<int32_t, 2>, tensor_inline>(
            (device WType *)W, dextents<int32_t, 2>(p.K, paired ? 2 * p.N : p.N));
        constexpr auto desc = matmul2d_descriptor(
            TM, TN, static_cast<int>(dynamic_extent), false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<NSG>> op;
        auto acc = op.template get_destination_cooperative_tensor<decltype(tX0.slice(0, m0)), decltype(tW0.slice(0, n0)), float>();
        device float *out2 = part + size_t(SK + sk) * sliceStride;
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + idx[0];
            const int m = m0 + idx[1];
            if (inside || (n < p.N && m < p.M)) {
                out[size_t(m) * p.N + n] = 0.0f;
                if (paired) out2[size_t(m) * p.N + n] = 0.0f;
            }
        }
        return;
    }

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)X + k0, dextents<int32_t, 2>(kLen, p.M), array<int32_t, 2>{1, p.K});
    auto tW = tensor<device WType, dextents<int32_t, 2>, tensor_inline>(
        (device WType *)W + k0, dextents<int32_t, 2>(kLen, paired ? 2 * p.N : p.N),
        array<int32_t, 2>{1, p.K});
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (inside || (n < p.N && m < p.M)) out[size_t(m) * p.N + n] = acc[i];
    }

    if (paired) {
        auto mW2 = tW.slice(0, n0 + p.N);
        auto acc2 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW2), float>();
        op.run(mX, mW2, acc2);
        device float *out2 = part + size_t(SK + sk) * sliceStride;
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc2.get_capacity(); ++i) {
            if (!acc2.is_valid_element(i)) continue;
            auto idx = acc2.get_multidimensional_index(i);
            const int n = n0 + idx[0];
            const int m = m0 + idx[1];
            if (inside || (n < p.N && m < p.M)) out2[size_t(m) * p.N + n] = acc2[i];
        }
    }
}

template <int TM, int TN, int NSG, int SK>
kernel void gemm_m4_splitk(device const half *X [[buffer(0)]],
                           device const half *W [[buffer(1)]],
                           device float *part [[buffer(2)]],
                           constant GemmParams &p [[buffer(3)]],
                           uint3 tg [[threadgroup_position_in_grid]])
{
    gemm_m4_splitk_impl<half, TM, TN, NSG, SK>(X, W, part, p, tg);
}

template <int TM, int TN, int NSG, int SK>
kernel void gemm_m4_q8_splitk(device const half *X [[buffer(0)]],
                              device const int8_t *W [[buffer(1)]],
                              device float *part [[buffer(2)]],
                              constant GemmParams &p [[buffer(3)]],
                              uint3 tg [[threadgroup_position_in_grid]])
{
    gemm_m4_splitk_impl<int8_t, TM, TN, NSG, SK>(X, W, part, p, tg);
}

template <int SK>
kernel void gemm_m4_splitk_reduce(device const float4 *part [[buffer(0)]],
                                  device const float4 *bias [[buffer(1)]],
                                  device void *out [[buffer(2)]],
                                  constant GemmParams &p [[buffer(3)]],
                                  device const float4 *rowScale [[buffer(4)]],
                                  uint2 gid [[thread_position_in_grid]])
{
    const int n4 = int(gid.x);
    const int m = int(gid.y);
    const int N4 = p.N / 4;
    if (n4 >= N4 || m >= p.M) return;
    const size_t stride = size_t(p.M) * size_t(N4);
    const size_t idx = size_t(m) * size_t(N4) + n4;
    const bool masked = MASK_VALID_ && (m >= p.valid_rows);

    if (EPI_ == EPI_SWIGLU || EPI_ == EPI_GLU) {
        if (masked) {
            ((device half4 *)out)[idx] = half4(0.0f);
            return;
        }
        float4 a = part[idx];
        float4 b = part[size_t(SK) * stride + idx];
        _Pragma("unroll")
        for (int s = 1; s < SK; ++s) {
            a += part[size_t(s) * stride + idx];
            b += part[size_t(SK + s) * stride + idx];
        }
        if (HAS_SCALE_) {
            a *= rowScale[n4];
            b *= rowScale[n4 + N4];
        }
        if (HAS_BIAS_) {
            a += bias[n4];
            b += bias[n4 + N4];
        }
        const float4 y = (EPI_ == EPI_SWIGLU)
            ? ((a / (1.0f + exp(-a))) * b)
            : (a * (1.0f / (1.0f + exp(-b))));
        ((device half4 *)out)[idx] = half4(y);
        return;
    }

    float4 y = part[idx];
    _Pragma("unroll")
    for (int s = 1; s < SK; ++s) y += part[size_t(s) * stride + idx];
    if (HAS_SCALE_) y *= rowScale[n4];
    if (HAS_BIAS_) y += bias[n4];
    if (EPI_ == EPI_RESIDUAL) {
        if (!masked) ((device float4 *)out)[idx] += p.scale * y;
    } else if (EPI_ == EPI_FLOAT) {
        ((device float4 *)out)[idx] = masked ? float4(0.0f) : y;
    } else if (EPI_ == EPI_RELU_FLOAT) {
        ((device float4 *)out)[idx] = masked ? float4(0.0f) : max(y, float4(0.0f));
    } else if (EPI_ == EPI_GELU_EXACT_FLOAT) {
        ((device float4 *)out)[idx] = masked ? float4(0.0f) : act_gelu_exact4(y);
    } else if (EPI_ == EPI_GELU_EXACT_HALF) {
        ((device half4 *)out)[idx] = masked ? half4(0.0f) : half4(act_gelu_exact4(y));
    } else if (EPI_ == EPI_SILU) {
        ((device half4 *)out)[idx] = masked ? half4(0.0f) : half4(y / (1.0f + exp(-y)));
    } else {
        ((device half4 *)out)[idx] = masked ? half4(0.0f) : half4(y);
    }
}

// -------------------------------------------------------------------------------------------------
// Explicit tile instantiations across Apple9/Apple10 compact and wide GPU profiles.
// -------------------------------------------------------------------------------------------------

#define INST_M4(TM, TN, NSG, NAME) \
    template [[host_name(NAME)]] kernel void gemm_m4<TM, TN, NSG>( \
        device const half *, device const half *, device const float *, \
        device void *, constant GemmParams &, uint2);

INST_M4(8,   32,  2, "gemm_m4_8x32_2")
INST_M4(8,   64,  2, "gemm_m4_8x64_2")
INST_M4(8,   64,  4, "gemm_m4_8x64_4")
INST_M4(16,  32,  1, "gemm_m4_16x32_1")
INST_M4(16,  32,  2, "gemm_m4_16x32_2")
INST_M4(16,  32,  4, "gemm_m4_16x32_4")
INST_M4(16,  64,  2, "gemm_m4_16x64_2")
INST_M4(16,  64,  4, "gemm_m4_16x64_4")
INST_M4(32,  16,  4, "gemm_m4_32x16_4")
INST_M4(32,  32,  1, "gemm_m4_32x32_1")
INST_M4(32,  32,  2, "gemm_m4_32x32_2")
INST_M4(32,  32,  4, "gemm_m4_32x32_4")
INST_M4(32,  64,  2, "gemm_m4_32x64_2")
INST_M4(32,  64,  4, "gemm_m4_32x64_4")
INST_M4(64,  32,  4, "gemm_m4_64x32_4")
INST_M4(64,  64,  4, "gemm_m4_64x64_4")
INST_M4(64,  64,  8, "gemm_m4_64x64_8")
INST_M4(64,  128, 4, "gemm_m4_64x128_4")
#undef INST_M4

#define INST_M4_Q8(TM, TN, NSG, NAME) \
    template [[host_name(NAME)]] kernel void gemm_m4_q8<TM, TN, NSG>( \
        device const half *, device const int8_t *, device const float *, \
        device void *, constant GemmParams &, device const float *, uint2);

INST_M4_Q8(8,   32,  2, "gemm_m4_q8_8x32_2")
INST_M4_Q8(8,   64,  2, "gemm_m4_q8_8x64_2")
INST_M4_Q8(8,   64,  4, "gemm_m4_q8_8x64_4")
INST_M4_Q8(16,  16,  1, "gemm_m4_q8_16x16_1")
INST_M4_Q8(32,  16,  1, "gemm_m4_q8_32x16_1")
INST_M4_Q8(16,  32,  1, "gemm_m4_q8_16x32_1")
INST_M4_Q8(16,  32,  2, "gemm_m4_q8_16x32_2")
INST_M4_Q8(16,  32,  4, "gemm_m4_q8_16x32_4")
INST_M4_Q8(16,  64,  2, "gemm_m4_q8_16x64_2")
INST_M4_Q8(16,  64,  4, "gemm_m4_q8_16x64_4")
INST_M4_Q8(16,  128, 4, "gemm_m4_q8_16x128_4")
INST_M4_Q8(32,  16,  4, "gemm_m4_q8_32x16_4")
INST_M4_Q8(32,  32,  1, "gemm_m4_q8_32x32_1")
INST_M4_Q8(32,  32,  2, "gemm_m4_q8_32x32_2")
INST_M4_Q8(32,  32,  4, "gemm_m4_q8_32x32_4")
INST_M4_Q8(32,  64,  2, "gemm_m4_q8_32x64_2")
INST_M4_Q8(32,  64,  4, "gemm_m4_q8_32x64_4")
INST_M4_Q8(64,  32,  4, "gemm_m4_q8_64x32_4")
INST_M4_Q8(64,  64,  4, "gemm_m4_q8_64x64_4")
INST_M4_Q8(64,  64,  8, "gemm_m4_q8_64x64_8")
INST_M4_Q8(64,  128, 4, "gemm_m4_q8_64x128_4")
#undef INST_M4_Q8

#define INST_SPLITK_F16(TM, TN, NSG, SK, NAME) \
    template [[host_name(NAME)]] kernel void gemm_m4_splitk<TM, TN, NSG, SK>( \
        device const half *, device const half *, device float *, constant GemmParams &, uint3);

#define INST_SPLITK_Q8(TM, TN, NSG, SK, NAME) \
    template [[host_name(NAME)]] kernel void gemm_m4_q8_splitk<TM, TN, NSG, SK>( \
        device const half *, device const int8_t *, device float *, constant GemmParams &, uint3);

INST_SPLITK_F16(8,  32, 2, 2, "gemm_m4_splitk2_8x32_2")
INST_SPLITK_F16(16, 32, 1, 2, "gemm_m4_splitk2_16x32_1")
INST_SPLITK_F16(16, 32, 2, 2, "gemm_m4_splitk2_16x32_2")
INST_SPLITK_F16(16, 64, 4, 2, "gemm_m4_splitk2_16x64_4")
INST_SPLITK_F16(32, 32, 2, 2, "gemm_m4_splitk2_32x32_2")
INST_SPLITK_F16(8,  32, 2, 4, "gemm_m4_splitk4_8x32_2")
INST_SPLITK_F16(8,  64, 2, 4, "gemm_m4_splitk4_8x64_2")
INST_SPLITK_F16(16, 32, 1, 4, "gemm_m4_splitk4_16x32_1")
INST_SPLITK_F16(16, 32, 2, 4, "gemm_m4_splitk4_16x32_2")
INST_SPLITK_F16(16, 64, 2, 4, "gemm_m4_splitk4_16x64_2")
INST_SPLITK_F16(16, 64, 4, 4, "gemm_m4_splitk4_16x64_4")

INST_SPLITK_Q8(8,  32, 2, 2, "gemm_m4_q8_splitk2_8x32_2")
INST_SPLITK_Q8(16, 32, 2, 2, "gemm_m4_q8_splitk2_16x32_2")
INST_SPLITK_Q8(16, 64, 4, 2, "gemm_m4_q8_splitk2_16x64_4")
INST_SPLITK_Q8(8,  32, 2, 4, "gemm_m4_q8_splitk4_8x32_2")
INST_SPLITK_Q8(16, 32, 2, 4, "gemm_m4_q8_splitk4_16x32_2")
INST_SPLITK_Q8(16, 64, 2, 4, "gemm_m4_q8_splitk4_16x64_2")
INST_SPLITK_Q8(16, 64, 4, 4, "gemm_m4_q8_splitk4_16x64_4")
#undef INST_SPLITK_F16
#undef INST_SPLITK_Q8

template [[host_name("gemm_m4_splitk2_reduce")]] kernel void gemm_m4_splitk_reduce<2>(
    device const float4 *, device const float4 *, device void *, constant GemmParams &,
    device const float4 *, uint2);
template [[host_name("gemm_m4_splitk4_reduce")]] kernel void gemm_m4_splitk_reduce<4>(
    device const float4 *, device const float4 *, device void *, constant GemmParams &,
    device const float4 *, uint2);
