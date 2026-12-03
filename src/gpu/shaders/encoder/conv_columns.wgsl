// Im2col for a 1-D convolution (kernel = 3, pad = 1) matching `crate::layers::conv_columns`:
// input `x` of shape `[frames, channels]` -> output `y` of shape `[out_frames, channels * 3]`.

struct Params {
    frames: u32,
    channels: u32,
    out_frames: u32,
    stride: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256)
fn conv_columns(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let group = wid.y * p.grid_x + wid.x;
    let idx = group * 256u + lid.x;
    let total = p.out_frames * p.channels;
    if (idx >= total) {
        return;
    }
    let t = idx / p.channels;
    let c = idx % p.channels;
    let out_base = idx * 3u;
    for (var tap: u32 = 0u; tap < 3u; tap = tap + 1u) {
        let pos = t * p.stride + tap;
        var val = 0.0;
        if (pos >= 1u && pos - 1u < p.frames) {
            val = x[(pos - 1u) * p.channels + c];
        }
        y[out_base + tap] = val;
    }
}
