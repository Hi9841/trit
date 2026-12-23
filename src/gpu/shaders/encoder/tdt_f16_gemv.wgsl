// Packed-F16 GEMV + bias for TDT/RNNT LSTM gates and decoder_projector.
// Skips immediately when state_ctrl[0] != 0 (done) or state_ctrl[4] == 0 (need_dec == 0).
// 128 threads/WG = 8 rows/WG x 16 lanes/row, coalesced 128-bit weight loads, SMEM x.
// Requires k % 8 == 0 and k <= 2048. Workgroup memory: 8.7 KB (< 16 KB).
// Dispatch: (ceil(n / 8), 1, 1).

struct Params {
    n: u32,
    k: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> state_ctrl: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> xs: array<vec4<f32>, 512>;
var<workgroup> red: array<f32, 128>;
var<workgroup> wg_skip: u32;

@compute @workgroup_size(128, 1, 1)
fn tdt_f16_gemv(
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

    let k4 = p.k >> 2u;
    for (var i = lid; i < k4; i = i + 128u) {
        xs[i] = x[i];
    }
    workgroupBarrier();

    let g = lid >> 4u;
    let lane = lid & 15u;
    let row = wid.x * 8u + g;
    let k8 = p.k >> 3u;
    var acc = 0.0;
    if (row < p.n) {
        let wbase = row * k8;
        for (var c = lane; c < k8; c = c + 16u) {
            let wv = w[wbase + c];
            let x0 = xs[c * 2u];
            let x1 = xs[c * 2u + 1u];
            let p0 = unpack2x16float(wv.x);
            let p1 = unpack2x16float(wv.y);
            let p2 = unpack2x16float(wv.z);
            let p3 = unpack2x16float(wv.w);
            acc = fma(p0.x, x0.x, fma(p0.y, x0.y, acc));
            acc = fma(p1.x, x0.z, fma(p1.y, x0.w, acc));
            acc = fma(p2.x, x1.x, fma(p2.y, x1.y, acc));
            acc = fma(p3.x, x1.z, fma(p3.y, x1.w, acc));
        }
    }
    red[lid] = acc;
    workgroupBarrier();
    if (lane < 8u) { red[lid] = red[lid] + red[lid + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { red[lid] = red[lid] + red[lid + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { red[lid] = red[lid] + red[lid + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < p.n) {
        y[row] = (red[lid] + red[lid + 1u]) + bias[row];
    }
}
