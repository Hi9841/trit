// Parakeet Conv2d subsampling depthwise 3x3 stride-2 conv (no ReLU).
// Input x is [h, width, ch]; weight w is [9, ch] (tap-major); output y is [oh, ow, ch].
// Workgroup: (256, 1, 1) handles 4 output frequency bins x 256 channels.
// Dispatch: (oh * ceil(ow / 4), ceil(ch / 256), 1).

struct Params {
    h: u32,
    width: u32,
    ch: u32,
    pad: u32,
    ow: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn sub_dw2d(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let c = wid.y * 256u + lid.x;
    if (c >= p.ch) {
        return;
    }
    let tiles_w = (p.ow + 3u) >> 2u;
    let oh = wid.x / tiles_w;
    let f0 = (wid.x - oh * tiles_w) * 4u;

    let bias = b[c];
    var s0 = bias;
    var s1 = bias;
    var s2 = bias;
    var s3 = bias;

    for (var dt = 0u; dt < 3u; dt = dt + 1u) {
        let ih = i32(oh * 2u + dt) - i32(p.pad);
        if (ih >= 0 && u32(ih) < p.h) {
            let row_off = u32(ih) * p.width;
            let b0 = i32(f0 * 2u) - i32(p.pad);
            let r0 = select(0.0, x[(row_off + u32(clamp(b0 + 0, 0, i32(p.width) - 1))) * p.ch + c], b0 + 0 >= 0 && u32(b0 + 0) < p.width);
            let r1 = select(0.0, x[(row_off + u32(clamp(b0 + 1, 0, i32(p.width) - 1))) * p.ch + c], b0 + 1 >= 0 && u32(b0 + 1) < p.width);
            let r2 = select(0.0, x[(row_off + u32(clamp(b0 + 2, 0, i32(p.width) - 1))) * p.ch + c], b0 + 2 >= 0 && u32(b0 + 2) < p.width);
            let r3 = select(0.0, x[(row_off + u32(clamp(b0 + 3, 0, i32(p.width) - 1))) * p.ch + c], b0 + 3 >= 0 && u32(b0 + 3) < p.width);
            let r4 = select(0.0, x[(row_off + u32(clamp(b0 + 4, 0, i32(p.width) - 1))) * p.ch + c], b0 + 4 >= 0 && u32(b0 + 4) < p.width);
            let r5 = select(0.0, x[(row_off + u32(clamp(b0 + 5, 0, i32(p.width) - 1))) * p.ch + c], b0 + 5 >= 0 && u32(b0 + 5) < p.width);
            let r6 = select(0.0, x[(row_off + u32(clamp(b0 + 6, 0, i32(p.width) - 1))) * p.ch + c], b0 + 6 >= 0 && u32(b0 + 6) < p.width);
            let r7 = select(0.0, x[(row_off + u32(clamp(b0 + 7, 0, i32(p.width) - 1))) * p.ch + c], b0 + 7 >= 0 && u32(b0 + 7) < p.width);
            let r8 = select(0.0, x[(row_off + u32(clamp(b0 + 8, 0, i32(p.width) - 1))) * p.ch + c], b0 + 8 >= 0 && u32(b0 + 8) < p.width);
            let w0 = w[(dt * 3u + 0u) * p.ch + c];
            let w1 = w[(dt * 3u + 1u) * p.ch + c];
            let w2 = w[(dt * 3u + 2u) * p.ch + c];
            s0 = fma(r0, w0, fma(r1, w1, fma(r2, w2, s0)));
            s1 = fma(r2, w0, fma(r3, w1, fma(r4, w2, s1)));
            s2 = fma(r4, w0, fma(r5, w1, fma(r6, w2, s2)));
            s3 = fma(r6, w0, fma(r7, w1, fma(r8, w2, s3)));
        }
    }

    let row_base = oh * p.ow + f0;
    if (f0 < p.ow) { y[row_base * p.ch + c] = s0; }
    if (f0 + 1u < p.ow) { y[(row_base + 1u) * p.ch + c] = s1; }
    if (f0 + 2u < p.ow) { y[(row_base + 2u) * p.ch + c] = s2; }
    if (f0 + 3u < p.ow) { y[(row_base + 3u) * p.ch + c] = s3; }
}
