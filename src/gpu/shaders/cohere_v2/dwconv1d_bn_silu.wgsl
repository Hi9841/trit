// Depthwise 1D convolution (tap-major [kernel, d]) + folded BatchNorm + SiLU.
// Masks input taps outside [0, t_valid) to match Cohere V2 padding semantics.
// Dispatch: (ceil(d / 256), t_full, 1)

struct Params {
    t_full: u32,
    t_valid: u32,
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
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn dwconv1d_bn_silu(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let c = wid.x * 256u + lid.x;
    let t = wid.y;
    if (c >= p.d || t >= p.t_full) {
        return;
    }
    var acc: f32 = 0.0;
    let ti = i32(t);
    let pad_i = i32(p.pad);
    let tv_i = i32(p.t_valid);
    for (var k = 0u; k < p.kernel_size; k = k + 1u) {
        let s = ti + i32(k) - pad_i;
        if (s >= 0 && s < tv_i) {
            acc = fma(gated[u32(s) * p.d + c], taps[k * p.d + c], acc);
        }
    }
    let y = fma(acc, bn_scale[c], bn_shift[c]);
    out[t * p.d + c] = y / (1.0 + exp(-y));
}
