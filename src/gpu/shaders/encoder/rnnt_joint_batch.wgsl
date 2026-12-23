// 4-frame speculative batched RNNT joint argmax for n_dur == 0 (Parakeet Unified).
// Evaluates frames [frame .. min(frame + 4, t)) in one pass over joint.head weights,
// achieving 4x weight reuse and skipping up to 4 consecutive blanks per step.
// Bit-for-bit identical to sequential greedy RNNT because blanks never change dec.
// 128 threads/WG = 8 vocab rows x 16 lanes. Requires dh % 8 == 0 and dh <= 768.
// Workgroup memory: 14.6 KB (< 16 KB). Dispatch: (ceil(vocab / 8), 1, 1).

struct Params {
    dh: u32,
    vocab: u32,
    t: u32,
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

var<workgroup> xs: array<vec4<f32>, 768>;
var<workgroup> red0: array<f32, 128>;
var<workgroup> red1: array<f32, 128>;
var<workgroup> red2: array<f32, 128>;
var<workgroup> red3: array<f32, 128>;
var<workgroup> sg_v: array<f32, 32>;
var<workgroup> sg_i: array<u32, 32>;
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
fn rnnt_joint_batch(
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
    let last_f = p.t - 1u;
    let f0 = min(frame, last_f);
    let f1 = min(frame + 1u, last_f);
    let f2 = min(frame + 2u, last_f);
    let f3 = min(frame + 3u, last_f);

    let dh4 = p.dh >> 2u;
    let b0 = f0 * dh4;
    let b1 = f1 * dh4;
    let b2 = f2 * dh4;
    let b3 = f3 * dh4;
    for (var i = lid; i < dh4; i = i + 128u) {
        let dv = dec[i];
        xs[i] = max(enc_proj[b0 + i] + dv, vec4<f32>(0.0));
        xs[dh4 + i] = max(enc_proj[b1 + i] + dv, vec4<f32>(0.0));
        xs[2u * dh4 + i] = max(enc_proj[b2 + i] + dv, vec4<f32>(0.0));
        xs[3u * dh4 + i] = max(enc_proj[b3 + i] + dv, vec4<f32>(0.0));
    }
    workgroupBarrier();

    let g = lid >> 4u;
    let lane = lid & 15u;
    let r = wid.x * 8u + g;
    let k8 = p.dh >> 3u;
    let ok = r < p.vocab;

    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    if (ok) {
        let wb = r * k8;
        for (var c = lane; c < k8; c = c + 16u) {
            let wv = w[wb + c];
            let a0 = unpack2x16float(wv.x);
            let a1 = unpack2x16float(wv.y);
            let a2 = unpack2x16float(wv.z);
            let a3 = unpack2x16float(wv.w);
            let off = c * 2u;

            let x00 = xs[off];
            let x01 = xs[off + 1u];
            acc0 = fma(a0.x, x00.x, fma(a0.y, x00.y, acc0));
            acc0 = fma(a1.x, x00.z, fma(a1.y, x00.w, acc0));
            acc0 = fma(a2.x, x01.x, fma(a2.y, x01.y, acc0));
            acc0 = fma(a3.x, x01.z, fma(a3.y, x01.w, acc0));

            let x10 = xs[dh4 + off];
            let x11 = xs[dh4 + off + 1u];
            acc1 = fma(a0.x, x10.x, fma(a0.y, x10.y, acc1));
            acc1 = fma(a1.x, x10.z, fma(a1.y, x10.w, acc1));
            acc1 = fma(a2.x, x11.x, fma(a2.y, x11.y, acc1));
            acc1 = fma(a3.x, x11.z, fma(a3.y, x11.w, acc1));

            let x20 = xs[2u * dh4 + off];
            let x21 = xs[2u * dh4 + off + 1u];
            acc2 = fma(a0.x, x20.x, fma(a0.y, x20.y, acc2));
            acc2 = fma(a1.x, x20.z, fma(a1.y, x20.w, acc2));
            acc2 = fma(a2.x, x21.x, fma(a2.y, x21.y, acc2));
            acc2 = fma(a3.x, x21.z, fma(a3.y, x21.w, acc2));

            let x30 = xs[3u * dh4 + off];
            let x31 = xs[3u * dh4 + off + 1u];
            acc3 = fma(a0.x, x30.x, fma(a0.y, x30.y, acc3));
            acc3 = fma(a1.x, x30.z, fma(a1.y, x30.w, acc3));
            acc3 = fma(a2.x, x31.x, fma(a2.y, x31.y, acc3));
            acc3 = fma(a3.x, x31.z, fma(a3.y, x31.w, acc3));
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

    if (lane == 0u) {
        var skip = !ok;
        if (ok && p.has_banned != 0u) {
            skip = ((banned[r >> 5u] >> (r & 31u)) & 1u) != 0u;
        }
        if (skip) {
            sg_v[g] = neg_inf(); sg_i[g] = 0xffffffffu;
            sg_v[8u + g] = neg_inf(); sg_i[8u + g] = 0xffffffffu;
            sg_v[16u + g] = neg_inf(); sg_i[16u + g] = 0xffffffffu;
            sg_v[24u + g] = neg_inf(); sg_i[24u + g] = 0xffffffffu;
        } else {
            let bv = bias[r];
            sg_v[g] = (red0[lid] + red0[lid + 1u]) + bv; sg_i[g] = r;
            sg_v[8u + g] = (red1[lid] + red1[lid + 1u]) + bv; sg_i[8u + g] = r;
            sg_v[16u + g] = (red2[lid] + red2[lid + 1u]) + bv; sg_i[16u + g] = r;
            sg_v[24u + g] = (red3[lid] + red3[lid + 1u]) + bv; sg_i[24u + g] = r;
        }
    }
    workgroupBarrier();

    if (lid < 4u) {
        let base = lid * 8u;
        var bv = sg_v[base];
        var bi = sg_i[base];
        for (var j = 1u; j < 8u; j = j + 1u) {
            if (better(sg_v[base + j], sg_i[base + j], bv, bi)) {
                bv = sg_v[base + j];
                bi = sg_i[base + j];
            }
        }
        let out_off = (wid.x * 4u + lid) * 2u;
        partials[out_off] = bitcast<u32>(bv);
        partials[out_off + 1u] = bi;
    }
}
