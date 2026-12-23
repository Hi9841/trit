// Transpose subsampling channels-last [h, w, ch] to channel-major [h, ch, w].
// Workgroup: (256, 1, 1). Dispatch: (ceil(h * ch * w / 256), 1, 1).

struct Params {
    h: u32,
    w: u32,
    ch: u32,
    _p0: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn sub_flatten(@builtin(global_invocation_id) gid: vec3<u32>) {
    let chw = p.ch * p.w;
    let total = p.h * chw;
    let i = gid.x;
    if (i >= total) {
        return;
    }
    let oh = i / chw;
    let rem = i - oh * chw;
    let c = rem / p.w;
    let ow = rem - c * p.w;
    y[i] = x[(oh * p.w + ow) * p.ch + c];
}
