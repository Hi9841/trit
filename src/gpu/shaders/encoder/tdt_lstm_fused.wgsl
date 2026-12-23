// Fused LSTM gate GEMV (packed F16) + cell update + next-layer input staging.
// Replaces separate tdt_f16_gemv (4*dh rows) + tdt_lstm_cell dispatches:
// loads joined_in [2*dh] once into SMEM per 4 gates, eliminates gates DRAM buffer,
// and cuts 2 dispatches per layer down to 1.
// 128 threads/WG = 8 hidden units x 16 lanes. Requires dh % 8 == 0 and dh <= 1024.
// Workgroup memory: 10.2 KB (< 16 KB). Dispatch: (ceil(dh / 8), 1, 1).

struct Params {
    dh: u32,
    layer: u32,
    n_layers: u32,
    _p0: u32,
}

@group(0) @binding(0) var<storage, read> joined_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> state_ctrl: array<u32>;
@group(0) @binding(4) var<storage, read_write> h_state: array<f32>;
@group(0) @binding(5) var<storage, read_write> c_state: array<f32>;
@group(0) @binding(6) var<storage, read_write> joined_out: array<f32>;
@group(0) @binding(7) var<uniform> p: Params;

var<workgroup> xs: array<vec4<f32>, 512>;
var<workgroup> red0: array<f32, 128>;
var<workgroup> red1: array<f32, 128>;
var<workgroup> red2: array<f32, 128>;
var<workgroup> red3: array<f32, 128>;
var<workgroup> wg_skip: u32;

@compute @workgroup_size(128, 1, 1)
fn tdt_lstm_fused(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (lid == 0u) {
        let done = state_ctrl[0];
        let need = state_ctrl[4];
        wg_skip = select(0u, 1u, done != 0u || need == 0u);
    }
    if (workgroupUniformLoad(&wg_skip) != 0u) {
        return;
    }

    let k4 = p.dh >> 1u;
    for (var i = lid; i < k4; i = i + 128u) {
        xs[i] = joined_in[i];
    }
    workgroupBarrier();

    let g = lid >> 4u;
    let lane = lid & 15u;
    let u = wid.x * 8u + g;
    let k8 = p.dh >> 2u;
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    if (u < p.dh) {
        let wb0 = u * k8;
        let wb1 = (p.dh + u) * k8;
        let wb2 = (2u * p.dh + u) * k8;
        let wb3 = (3u * p.dh + u) * k8;
        for (var c = lane; c < k8; c = c + 16u) {
            let x0 = xs[c * 2u];
            let x1 = xs[c * 2u + 1u];

            let wv0 = w[wb0 + c];
            let p00 = unpack2x16float(wv0.x);
            let p01 = unpack2x16float(wv0.y);
            let p02 = unpack2x16float(wv0.z);
            let p03 = unpack2x16float(wv0.w);
            acc0 = fma(p00.x, x0.x, fma(p00.y, x0.y, acc0));
            acc0 = fma(p01.x, x0.z, fma(p01.y, x0.w, acc0));
            acc0 = fma(p02.x, x1.x, fma(p02.y, x1.y, acc0));
            acc0 = fma(p03.x, x1.z, fma(p03.y, x1.w, acc0));

            let wv1 = w[wb1 + c];
            let p10 = unpack2x16float(wv1.x);
            let p11 = unpack2x16float(wv1.y);
            let p12 = unpack2x16float(wv1.z);
            let p13 = unpack2x16float(wv1.w);
            acc1 = fma(p10.x, x0.x, fma(p10.y, x0.y, acc1));
            acc1 = fma(p11.x, x0.z, fma(p11.y, x0.w, acc1));
            acc1 = fma(p12.x, x1.x, fma(p12.y, x1.y, acc1));
            acc1 = fma(p13.x, x1.z, fma(p13.y, x1.w, acc1));

            let wv2 = w[wb2 + c];
            let p20 = unpack2x16float(wv2.x);
            let p21 = unpack2x16float(wv2.y);
            let p22 = unpack2x16float(wv2.z);
            let p23 = unpack2x16float(wv2.w);
            acc2 = fma(p20.x, x0.x, fma(p20.y, x0.y, acc2));
            acc2 = fma(p21.x, x0.z, fma(p21.y, x0.w, acc2));
            acc2 = fma(p22.x, x1.x, fma(p22.y, x1.y, acc2));
            acc2 = fma(p23.x, x1.z, fma(p23.y, x1.w, acc2));

            let wv3 = w[wb3 + c];
            let p30 = unpack2x16float(wv3.x);
            let p31 = unpack2x16float(wv3.y);
            let p32 = unpack2x16float(wv3.z);
            let p33 = unpack2x16float(wv3.w);
            acc3 = fma(p30.x, x0.x, fma(p30.y, x0.y, acc3));
            acc3 = fma(p31.x, x0.z, fma(p31.y, x0.w, acc3));
            acc3 = fma(p32.x, x1.x, fma(p32.y, x1.y, acc3));
            acc3 = fma(p33.x, x1.z, fma(p33.y, x1.w, acc3));
        }
    }

    red0[lid] = acc0;
    red1[lid] = acc1;
    red2[lid] = acc2;
    red3[lid] = acc3;
    workgroupBarrier();
    if (lane < 8u) {
        red0[lid] = red0[lid] + red0[lid + 8u];
        red1[lid] = red1[lid] + red1[lid + 8u];
        red2[lid] = red2[lid] + red2[lid + 8u];
        red3[lid] = red3[lid] + red3[lid + 8u];
    }
    workgroupBarrier();
    if (lane < 4u) {
        red0[lid] = red0[lid] + red0[lid + 4u];
        red1[lid] = red1[lid] + red1[lid + 4u];
        red2[lid] = red2[lid] + red2[lid + 4u];
        red3[lid] = red3[lid] + red3[lid + 4u];
    }
    workgroupBarrier();
    if (lane < 2u) {
        red0[lid] = red0[lid] + red0[lid + 2u];
        red1[lid] = red1[lid] + red1[lid + 2u];
        red2[lid] = red2[lid] + red2[lid + 2u];
        red3[lid] = red3[lid] + red3[lid + 2u];
    }
    workgroupBarrier();

    if (lane == 0u && u < p.dh) {
        let g0 = (red0[lid] + red0[lid + 1u]) + bias[u];
        let g1 = (red1[lid] + red1[lid + 1u]) + bias[p.dh + u];
        let g2 = (red2[lid] + red2[lid + 1u]) + bias[2u * p.dh + u];
        let g3 = (red3[lid] + red3[lid + 1u]) + bias[3u * p.dh + u];
        let ig = 1.0 / (1.0 + exp(-g0));
        let fg = 1.0 / (1.0 + exp(-g1));
        let gg = tanh(clamp(g2, -20.0, 20.0));
        let og = 1.0 / (1.0 + exp(-g3));
        let off = p.layer * p.dh + u;
        let c_new = fma(fg, c_state[off], ig * gg);
        let h_new = tanh(clamp(c_new, -20.0, 20.0)) * og;
        c_state[off] = c_new;
        h_state[off] = h_new;
        joined_out[u] = h_new;
        if (p.layer + 1u < p.n_layers) {
            joined_out[p.dh + u] = h_state[(p.layer + 1u) * p.dh + u];
        }
    }
}
