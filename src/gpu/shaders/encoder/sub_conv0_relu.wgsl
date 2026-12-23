// Parakeet Conv2d subsampling stage 0: 1 -> ch channels, 3x3 stride 2, ReLU.
// Weight layout is [9, ch] (tap-major: tap = dt * 3 + df).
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

var<workgroup> xin: array<f32, 27>;

@compute @workgroup_size(256, 1, 1)
fn sub_conv0_relu(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tiles_w = (p.ow + 3u) >> 2u;
    let oh = wid.x / tiles_w;
    let f0 = (wid.x - oh * tiles_w) * 4u;
    let c = wid.y * 256u + lid.x;

    if (lid.x < 27u) {
        let dt = lid.x / 9u;
        let df = lid.x - dt * 9u;
        let ih = i32(oh * 2u + dt) - i32(p.pad);
        let iw = i32(f0 * 2u + df) - i32(p.pad);
        var val = 0.0;
        if (ih >= 0 && u32(ih) < p.h && iw >= 0 && u32(iw) < p.width) {
            val = x[u32(ih) * p.width + u32(iw)];
        }
        xin[lid.x] = val;
    }
    workgroupBarrier();

    if (c >= p.ch) {
        return;
    }

    let bias = b[c];
    var s0 = bias;
    var s1 = bias;
    var s2 = bias;
    var s3 = bias;
    for (var dt = 0u; dt < 3u; dt = dt + 1u) {
        let rb = dt * 9u;
        let w0 = w[(dt * 3u + 0u) * p.ch + c];
        let w1 = w[(dt * 3u + 1u) * p.ch + c];
        let w2 = w[(dt * 3u + 2u) * p.ch + c];
        s0 = fma(xin[rb + 0u], w0, fma(xin[rb + 1u], w1, fma(xin[rb + 2u], w2, s0)));
        s1 = fma(xin[rb + 2u], w0, fma(xin[rb + 3u], w1, fma(xin[rb + 4u], w2, s1)));
        s2 = fma(xin[rb + 4u], w0, fma(xin[rb + 5u], w1, fma(xin[rb + 6u], w2, s2)));
        s3 = fma(xin[rb + 6u], w0, fma(xin[rb + 7u], w1, fma(xin[rb + 8u], w2, s3)));
    }

    let row_base = oh * p.ow + f0;
    if (f0 < p.ow) { y[row_base * p.ch + c] = max(s0, 0.0); }
    if (f0 + 1u < p.ow) { y[(row_base + 1u) * p.ch + c] = max(s1, 0.0); }
    if (f0 + 2u < p.ow) { y[(row_base + 2u) * p.ch + c] = max(s2, 0.0); }
    if (f0 + 3u < p.ow) { y[(row_base + 3u) * p.ch + c] = max(s3, 0.0); }
}
