// Trit Metal 4.0 tensor-op GEMM kernels (macOS 26+ Apple Silicon, including
// M5 neural/matrix accelerators via MetalPerformancePrimitives).
//
// Compiled only when runtime macOS major version >= 26 (unless TRIT_METAL_GEMM=m3).
// Shares the exact function constant indices and GemmParams ABI with common.metal.
//
// Inspired by cohere-metal (MIT, Bradley Farquharson).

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
        TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    op.run(mX, mW, acc);

    if (paired) {
        auto mW2 = tW.slice(0, n0 + p.N);
        auto acc2 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW2), float>();
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc2.get_capacity(); ++i) {
            if (acc2.is_valid_element(i)) acc2[i] = 0.0f;
        }
        op.run(mX, mW2, acc2);
        device half *Y = (device half *)out;
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i); // (n, m) within tile
            const int n = n0 + idx[0];
            const int m = m0 + idx[1];
            if (n >= p.N || m >= p.M) continue;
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
        if (n >= p.N || m >= p.M) continue;
        const bool masked = MASK_VALID_ && (m >= p.valid_rows);
        const size_t o = size_t(m) * p.N + n;
        float y = acc[i];
        if (HAS_BIAS_) y += bias[n];
        if (EPI_ == EPI_RESIDUAL) {
            if (!masked) ((device float *)out)[o] += p.scale * y;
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
}

#define INST_M4(TM, TN, NSG, NAME) \
    template [[host_name(NAME)]] kernel void gemm_m4<TM, TN, NSG>( \
        device const half *, device const half *, device const float *, \
        device void *, constant GemmParams &, uint2);

INST_M4(64,  32,  4, "gemm_m4_64x32_4")
INST_M4(32,  32,  4, "gemm_m4_32x32_4")
INST_M4(32,  64,  4, "gemm_m4_32x64_4")
INST_M4(64,  64,  4, "gemm_m4_64x64_4")
INST_M4(16,  32,  4, "gemm_m4_16x32_4")
INST_M4(32,  32,  2, "gemm_m4_32x32_2")
INST_M4(64,  32,  2, "gemm_m4_64x32_2")
INST_M4(16,  32,  2, "gemm_m4_16x32_2")
INST_M4(32,  128, 4, "gemm_m4_32x128_4")
#undef INST_M4
