// Batched depthwise 1D convolution (tap-major [kernel, d]) + folded BatchNorm + SiLU.
// Masks input taps outside [0, heard_w) per window wid.z to match Cohere V2 padding semantics.
// Dispatch: (ceil(d / 256), max_rows, windows)

struct Params {
    total_rows: u32,
    max_rows: u32,
    d: u32,
    kernel_size: u32,
    pad: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> gated: array<f32>;
@group(0) @binding(1) var<storage, read> taps: array<f32>;
@group(0) @binding(2) var<storage, read> bn_scale: array<f32>;
@group(0) @binding(3) var<storage, read> bn_shift: array<f32>;
@group(0) @binding(4) var<storage, read> win_meta: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn dwconv1d_bn_silu(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let c = wid.x * 256u + lid.x;
    let local_t = wid.y;
    let w = wid.z;
    let start = win_meta[w * 4u];
    let rows = win_meta[w * 4u + 1u];
    let heard = win_meta[w * 4u + 2u];
    if (c >= p.d || local_t >= rows) {
        return;
    }
    var acc: f32 = 0.0;
    let ti = i32(local_t);
    let pad_i = i32(p.pad);
    let tv_i = i32(heard);
    for (var k = 0u; k < p.kernel_size; k = k + 1u) {
        let s = ti + i32(k) - pad_i;
        if (s >= 0 && s < tv_i) {
            acc = fma(gated[(start + u32(s)) * p.d + c], taps[k * p.d + c], acc);
        }
    }
    let y = fma(acc, bn_scale[c], bn_shift[c]);
    out[(start + local_t) * p.d + c] = y / (1.0 + exp(-y));
}
