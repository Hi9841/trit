// Convolutions of 3 x 3 with a stride of 2 in the subsampler of Cohere. Rows
// after the audio (`hv_out`) are zero. `Ops::build` makes two shaders of it: the
// first reads one channel of features and ends with SiLU, and the depthwise ones
// read the channel that they write.
// Weights stored tap-major [9, ch] for coalesced channel reads.
// Dispatch: (h_out * ceil(w_out / 4), ceil(ch / 256), 1)

struct Params {
    h: u32,
    w: u32,
    ch: u32,
    h_out: u32,
    hv_out: u32,
    w_out: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn sub_conv(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let c = wid.y * 256u + lid.x;
    if (c >= p.ch) {
        return;
    }
    let w_tiles = (p.w_out + 3u) >> 2u;
    let oh = wid.x / w_tiles;
    let ow0 = (wid.x % w_tiles) * 4u;
    if (oh >= p.h_out) {
        return;
    }
    if (oh >= p.hv_out) {
        for (var u = 0u; u < 4u; u = u + 1u) {
            let ow = ow0 + u;
            if (ow < p.w_out) {
                y[(oh * p.w_out + ow) * p.ch + c] = 0.0;
            }
        }
        return;
    }
    let bc = bias[c];
    let w0 = weight[0u * p.ch + c]; let w1 = weight[1u * p.ch + c]; let w2 = weight[2u * p.ch + c];
    let w3 = weight[3u * p.ch + c]; let w4 = weight[4u * p.ch + c]; let w5 = weight[5u * p.ch + c];
    let w6 = weight[6u * p.ch + c]; let w7 = weight[7u * p.ch + c]; let w8 = weight[8u * p.ch + c];
    let h0_ok = oh > 0u;
    let h1_ok = 2u * oh < p.h;
    let h2_ok = 2u * oh + 1u < p.h;
    let r0 = select(0u, (2u * oh - 1u) * p.w, h0_ok);
    let r1 = select(0u, (2u * oh) * p.w, h1_ok);
    let r2 = select(0u, (2u * oh + 1u) * p.w, h2_ok);
    for (var u = 0u; u < 4u; u = u + 1u) {
        let ow = ow0 + u;
        if (ow >= p.w_out) {
            break;
        }
        let j0_ok = ow > 0u;
        let j1_ok = 2u * ow < p.w;
        let j2_ok = 2u * ow + 1u < p.w;
        let j0 = select(0u, 2u * ow - 1u, j0_ok);
        let j1 = 2u * ow;
        let j2 = 2u * ow + 1u;
        var acc = bc;
        if (h0_ok) {
            if (j0_ok) { acc = fma(w0, x[(r0 + j0) * CHANNELS + CHANNEL], acc); }
            if (j1_ok) { acc = fma(w1, x[(r0 + j1) * CHANNELS + CHANNEL], acc); }
            if (j2_ok) { acc = fma(w2, x[(r0 + j2) * CHANNELS + CHANNEL], acc); }
        }
        if (h1_ok) {
            if (j0_ok) { acc = fma(w3, x[(r1 + j0) * CHANNELS + CHANNEL], acc); }
            if (j1_ok) { acc = fma(w4, x[(r1 + j1) * CHANNELS + CHANNEL], acc); }
            if (j2_ok) { acc = fma(w5, x[(r1 + j2) * CHANNELS + CHANNEL], acc); }
        }
        if (h2_ok) {
            if (j0_ok) { acc = fma(w6, x[(r2 + j0) * CHANNELS + CHANNEL], acc); }
            if (j1_ok) { acc = fma(w7, x[(r2 + j1) * CHANNELS + CHANNEL], acc); }
            if (j2_ok) { acc = fma(w8, x[(r2 + j2) * CHANNELS + CHANNEL], acc); }
        }
        y[(oh * p.w_out + ow) * p.ch + c] = ACTIVATION(acc);
    }
}
