// Flatten subsampler output [h, w, ch] -> [h, ch, w].
// Dispatch: (ceil(h * w * ch / 256), 1, 1)

struct Params {
    h: u32,
    w: u32,
    ch: u32,
    pad0: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn sub_flatten(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = p.h * p.w * p.ch;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let c = idx % p.ch;
    let hw = idx / p.ch;
    let ow = hw % p.w;
    let oh = hw / p.w;
    y[oh * (p.ch * p.w) + c * p.w + ow] = x[idx];
}
