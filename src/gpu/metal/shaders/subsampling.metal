#include <metal_stdlib>
using namespace metal;

// The CPU's spatial convolutions round each product before adding it.
// The pointwise projections below explicitly use the NEON FMA order.
#pragma clang fp contract(off)

struct SubsampleParams {
    uint frames;
    uint bins;
    uint first;
    uint transpose;
};

// The first convolution broadcasts a mel value to all 256 channels.
// Later convolutions read the same channel at each of the nine taps.
kernel void sub_stride2(device const float *x [[buffer(0)]],
                        device const float *weights [[buffer(1)]],
                        device const float *bias [[buffer(2)]],
                        device float *dst [[buffer(3)]],
                        constant SubsampleParams &p [[buffer(4)]],
                        uint3 tid [[thread_position_in_grid]])
{
    const uint channel = tid.x;
    const uint cols = p.bins / 2;
    float taps[9];
    _Pragma("unroll")
    for (uint k = 0; k < 9; ++k) taps[k] = weights[k * 256 + channel];

    // All three output widths (64, 32, 16) are multiples of four.
    _Pragma("unroll")
    for (uint i = 0; i < 4; ++i) {
        const uint col = tid.z * 4 + i;
        float acc = bias[channel];
        _Pragma("unroll")
        for (uint k = 0; k < 9; ++k) {
            const uint t = tid.y * 2 + k / 3 - 1;
            const uint f = col * 2 + k % 3 - 1;
            if (t < p.frames && f < p.bins) {
                const uint cell = t * p.bins + f;
                acc += taps[k] * x[p.first ? cell : cell * 256 + channel];
            }
        }
        dst[(tid.y * cols + col) * 256 + channel] = p.first ? max(0.0f, acc) : acc;
    }
}

inline float sub_sum(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

// Each thread handles two adjacent input cells and two output channels.
// The second projection writes [time, channel, bin] for the CPU linear layer.
kernel void sub_pointwise(device const float4 *x [[buffer(0)]],
                          device const float4 *weights [[buffer(1)]],
                          device const float *bias [[buffer(2)]],
                          device float *dst [[buffer(3)]],
                          constant SubsampleParams &p [[buffer(4)]],
                          uint2 tid [[thread_position_in_grid]])
{
    const uint channel = tid.x * 2;
    const uint row = tid.y * 2;
    if (row >= p.frames * p.bins) return;
    float4 a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    _Pragma("unroll 8")
    for (uint k = 0; k < 64; ++k) {
        const float4 x0 = x[row * 64 + k], x1 = x[(row + 1) * 64 + k];
        const float4 w0 = weights[channel * 64 + k], w1 = weights[(channel + 1) * 64 + k];
        a00 = fma(x0, w0, a00);
        a01 = fma(x0, w1, a01);
        a10 = fma(x1, w0, a10);
        a11 = fma(x1, w1, a11);
    }
    const float2 b = float2(bias[channel], bias[channel + 1]);
    const float2 y0 = max(float2(0.0f), float2(sub_sum(a00), sub_sum(a01)) + b);
    const float2 y1 = max(float2(0.0f), float2(sub_sum(a10), sub_sum(a11)) + b);
    // Both supported bin counts are even. A pair never crosses a time step.
    const uint base = p.transpose ? (row / p.bins * 256 + channel) * p.bins + row % p.bins
                                  : row * 256 + channel;
    const uint dc = p.transpose ? p.bins : 1;
    const uint dr = p.transpose ? 1 : 256;
    dst[base] = y0.x;
    dst[base + dc] = y0.y;
    dst[base + dr] = y1.x;
    dst[base + dr + dc] = y1.y;
}
