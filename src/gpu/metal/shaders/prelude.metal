// The start of three Metal libraries: `metal/mod.rs` puts this file before common.metal,
// encoders.metal, and gemm_m4.metal. What follows a product (its epilogue) is the same in each.
//
// Function constants:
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
