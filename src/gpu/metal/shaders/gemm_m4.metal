// Trit Metal 4.0 tensor-op GEMM kernels (macOS 26+ Apple Silicon, including
// M5 neural/matrix accelerators via MetalPerformancePrimitives).
//
// Compiled only when runtime macOS major version >= 26 (unless TRIT_METAL_GEMM=m3).
// Supports fp16 (`gemm_m4`) and native per-row int8 (`gemm_m4_q8`) sequence GEMMs.
// Function constants 0, 1, and 5 match common.metal.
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

template <typename WType, int TM, int TN, int NSG, bool HAS_ROW_SCALE>
inline void gemm_m4_impl(device const half *X,
                         device const WType *W,
                         device const float *bias,
                         device void *out,
                         constant GemmParams &p,
                         device const float *rowScale,
                         uint2 tg)
{
    const bool paired = (EPI_ == EPI_SWIGLU || EPI_ == EPI_GLU);
    const int m0 = int(tg.y) * TM;
    const int n0 = int(tg.x) * TN;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)X, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<device WType, dextents<int32_t, 2>, tensor_inline>(
        (device WType *)W, dextents<int32_t, 2>(p.K, paired ? 2 * p.N : p.N));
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
            float a = HAS_ROW_SCALE ? (acc[i] * rowScale[n]) : acc[i];
            float b = HAS_ROW_SCALE ? (acc2[i] * rowScale[n + p.N]) : acc2[i];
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
        float y = HAS_ROW_SCALE ? (acc[i] * rowScale[n]) : acc[i];
        if (HAS_BIAS_) y += bias[n];
        write_epilogue_scalar(out, o, y, p.scale, masked);
    }
}

template <int TM, int TN, int NSG>
kernel void gemm_m4(device const half *X [[buffer(0)]],
                    device const half *W [[buffer(1)]],
                    device const float *bias [[buffer(2)]],
                    device void *out [[buffer(3)]],
                    constant GemmParams &p [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]])
{
    gemm_m4_impl<half, TM, TN, NSG, false>(X, W, bias, out, p, nullptr, tg);
}

template <int TM, int TN, int NSG>
kernel void gemm_m4_q8(device const half *X [[buffer(0)]],
                       device const int8_t *W [[buffer(1)]],
                       device const float *bias [[buffer(2)]],
                       device void *out [[buffer(3)]],
                       constant GemmParams &p [[buffer(4)]],
                       device const float *rowScale [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]])
{
    gemm_m4_impl<int8_t, TM, TN, NSG, true>(X, W, bias, out, p, rowScale, tg);
}

#define INST_M4(TM, TN, NSG, NAME) \
    template [[host_name(NAME)]] kernel void gemm_m4<TM, TN, NSG>( \
        device const half *, device const half *, device const float *, \
        device void *, constant GemmParams &, uint2);

#define INST_M4_Q8(TM, TN, NSG, NAME) \
    template [[host_name(NAME)]] kernel void gemm_m4_q8<TM, TN, NSG>( \
        device const half *, device const int8_t *, device const float *, \
        device void *, constant GemmParams &, device const float *, uint2);

INST_M4(16,  32,  2, "gemm_m4_16x32_2")
INST_M4(32,  32,  4, "gemm_m4_32x32_4")
INST_M4(32,  64,  2, "gemm_m4_32x64_2")
INST_M4(32,  64,  4, "gemm_m4_32x64_4")
INST_M4(64,  64,  4, "gemm_m4_64x64_4")
INST_M4(64,  128, 4, "gemm_m4_64x128_4")

INST_M4_Q8(16,  32,  2, "gemm_m4_q8_16x32_2")
INST_M4_Q8(32,  32,  4, "gemm_m4_q8_32x32_4")
INST_M4_Q8(32,  64,  2, "gemm_m4_q8_32x64_2")
INST_M4_Q8(32,  64,  4, "gemm_m4_q8_32x64_4")
INST_M4_Q8(64,  64,  4, "gemm_m4_q8_64x64_4")
INST_M4_Q8(64,  128, 4, "gemm_m4_q8_64x128_4")
#undef INST_M4
#undef INST_M4_Q8
