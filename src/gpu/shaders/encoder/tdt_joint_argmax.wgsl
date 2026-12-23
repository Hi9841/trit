// Fused ReLU(enc_proj[frame] + dec) -> packed-F16 joint.head GEMV + bias + banned mask
// + per-workgroup (best_tok, best_dur) argmax reduction.
// 128 threads/WG = 8 groups x 16 lanes, 2 rows per group = 16 rows/WG.
// Requires dh % 8 == 0 and dh <= 1024. Workgroup memory: 5.2 KB (< 16 KB).
// Dispatch: (ceil(joint_n / 16), 1, 1).

struct Params {
    dh: u32,
    vocab: u32,
    joint_n: u32,
    has_banned: u32,
}

@group(0) @binding(0) var<storage, read> enc_proj: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> dec: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> banned: array<u32>;
@group(0) @binding(5) var<storage, read> state_ctrl: array<u32>;
@group(0) @binding(6) var<storage, read_write> partials: array<u32>;
@group(0) @binding(7) var<uniform> p: Params;

var<workgroup> xs: array<vec4<f32>, 256>;
var<workgroup> red0: array<f32, 128>;
var<workgroup> red1: array<f32, 128>;
var<workgroup> sg_tv: array<f32, 8>;
var<workgroup> sg_ti: array<u32, 8>;
var<workgroup> sg_dv: array<f32, 8>;
var<workgroup> sg_di: array<u32, 8>;
var<workgroup> wg_done: u32;
var<workgroup> wg_frame: u32;

fn neg_inf() -> f32 {
    return bitcast<f32>(0xff800000u);
}

fn better(va: f32, ia: u32, vb: f32, ib: u32) -> bool {
    if (ia == 0xffffffffu) { return false; }
    if (ib == 0xffffffffu) { return true; }
    return (va > vb) || (va == vb && ia < ib);
}

@compute @workgroup_size(128, 1, 1)
fn tdt_joint_argmax(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (lid == 0u) {
        wg_done = state_ctrl[0];
        wg_frame = state_ctrl[1];
    }
    if (workgroupUniformLoad(&wg_done) != 0u) {
        return;
    }
    let frame = workgroupUniformLoad(&wg_frame);

    let dh4 = p.dh >> 2u;
    let enc_base = frame * dh4;
    for (var i = lid; i < dh4; i = i + 128u) {
        xs[i] = max(enc_proj[enc_base + i] + dec[i], vec4<f32>(0.0));
    }
    workgroupBarrier();

    let g = lid >> 4u;
    let lane = lid & 15u;
    let r0 = wid.x * 16u + g;
    let r1 = r0 + 8u;
    let k8 = p.dh >> 3u;
    let ok0 = r0 < p.joint_n;
    let ok1 = r1 < p.joint_n;

    var acc0 = 0.0;
    var acc1 = 0.0;
    if (ok0 && ok1) {
        let wb0 = r0 * k8;
        let wb1 = r1 * k8;
        for (var c = lane; c < k8; c = c + 16u) {
            let x0 = xs[c * 2u];
            let x1 = xs[c * 2u + 1u];
            let wv0 = w[wb0 + c];
            let wv1 = w[wb1 + c];
            let a0 = unpack2x16float(wv0.x);
            let a1 = unpack2x16float(wv0.y);
            let a2 = unpack2x16float(wv0.z);
            let a3 = unpack2x16float(wv0.w);
            acc0 = fma(a0.x, x0.x, fma(a0.y, x0.y, acc0));
            acc0 = fma(a1.x, x0.z, fma(a1.y, x0.w, acc0));
            acc0 = fma(a2.x, x1.x, fma(a2.y, x1.y, acc0));
            acc0 = fma(a3.x, x1.z, fma(a3.y, x1.w, acc0));
            let b0 = unpack2x16float(wv1.x);
            let b1 = unpack2x16float(wv1.y);
            let b2 = unpack2x16float(wv1.z);
            let b3 = unpack2x16float(wv1.w);
            acc1 = fma(b0.x, x0.x, fma(b0.y, x0.y, acc1));
            acc1 = fma(b1.x, x0.z, fma(b1.y, x0.w, acc1));
            acc1 = fma(b2.x, x1.x, fma(b2.y, x1.y, acc1));
            acc1 = fma(b3.x, x1.z, fma(b3.y, x1.w, acc1));
        }
    } else if (ok0) {
        let wb0 = r0 * k8;
        for (var c = lane; c < k8; c = c + 16u) {
            let x0 = xs[c * 2u];
            let x1 = xs[c * 2u + 1u];
            let wv0 = w[wb0 + c];
            let a0 = unpack2x16float(wv0.x);
            let a1 = unpack2x16float(wv0.y);
            let a2 = unpack2x16float(wv0.z);
            let a3 = unpack2x16float(wv0.w);
            acc0 = fma(a0.x, x0.x, fma(a0.y, x0.y, acc0));
            acc0 = fma(a1.x, x0.z, fma(a1.y, x0.w, acc0));
            acc0 = fma(a2.x, x1.x, fma(a2.y, x1.y, acc0));
            acc0 = fma(a3.x, x1.z, fma(a3.y, x1.w, acc0));
        }
    }

    red0[lid] = acc0;
    red1[lid] = acc1;
    workgroupBarrier();
    if (lane < 8u) {
        red0[lid] = red0[lid] + red0[lid + 8u];
        red1[lid] = red1[lid] + red1[lid + 8u];
    }
    workgroupBarrier();
    if (lane < 4u) {
        red0[lid] = red0[lid] + red0[lid + 4u];
        red1[lid] = red1[lid] + red1[lid + 4u];
    }
    workgroupBarrier();
    if (lane < 2u) {
        red0[lid] = red0[lid] + red0[lid + 2u];
        red1[lid] = red1[lid] + red1[lid + 2u];
    }
    workgroupBarrier();

    if (lane == 0u) {
        var btv = neg_inf();
        var bti = 0xffffffffu;
        var bdv = neg_inf();
        var bdi = 0xffffffffu;
        if (ok0) {
            let v0 = (red0[lid] + red0[lid + 1u]) + bias[r0];
            if (r0 < p.vocab) {
                var skip = false;
                if (p.has_banned != 0u) {
                    skip = ((banned[r0 >> 5u] >> (r0 & 31u)) & 1u) != 0u;
                }
                if (!skip && better(v0, r0, btv, bti)) {
                    btv = v0;
                    bti = r0;
                }
            } else {
                let di = r0 - p.vocab;
                if (better(v0, di, bdv, bdi)) {
                    bdv = v0;
                    bdi = di;
                }
            }
        }
        if (ok1) {
            let v1 = (red1[lid] + red1[lid + 1u]) + bias[r1];
            if (r1 < p.vocab) {
                var skip = false;
                if (p.has_banned != 0u) {
                    skip = ((banned[r1 >> 5u] >> (r1 & 31u)) & 1u) != 0u;
                }
                if (!skip && better(v1, r1, btv, bti)) {
                    btv = v1;
                    bti = r1;
                }
            } else {
                let di = r1 - p.vocab;
                if (better(v1, di, bdv, bdi)) {
                    bdv = v1;
                    bdi = di;
                }
            }
        }
        sg_tv[g] = btv;
        sg_ti[g] = bti;
        sg_dv[g] = bdv;
        sg_di[g] = bdi;
    }
    workgroupBarrier();

    if (lid == 0u) {
        var btv = sg_tv[0];
        var bti = sg_ti[0];
        var bdv = sg_dv[0];
        var bdi = sg_di[0];
        for (var i = 1u; i < 8u; i = i + 1u) {
            if (better(sg_tv[i], sg_ti[i], btv, bti)) {
                btv = sg_tv[i];
                bti = sg_ti[i];
            }
            if (better(sg_dv[i], sg_di[i], bdv, bdi)) {
                bdv = sg_dv[i];
                bdi = sg_di[i];
            }
        }
        let base = wid.x * 4u;
        partials[base + 0u] = bitcast<u32>(btv);
        partials[base + 1u] = bti;
        partials[base + 2u] = bitcast<u32>(bdv);
        partials[base + 3u] = bdi;
    }
}
