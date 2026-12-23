// Finalize 4-frame batched RNNT step: reduce per-WG argmax partials for up to 4 frames,
// skip all leading blanks in one step, emit the first non-blank token, and stage
// [embed[tok], h_state[0]] into joined[] when a token is emitted.
// Workgroup: (256, 1, 1). Dispatch: (1, 1, 1). Workgroup memory: 8.2 KB (< 16 KB).

struct Params {
    num_wgs: u32,
    t: u32,
    dh: u32,
    blank: u32,
    n_dur: u32,
    max_symbols: u32,
    start_zero: u32,
    max_out: u32,
}

@group(0) @binding(0) var<storage, read> partials: array<u32>;
@group(0) @binding(1) var<storage, read> durations: array<u32>;
@group(0) @binding(2) var<storage, read> embed: array<f32>;
@group(0) @binding(3) var<storage, read> h_state: array<f32>;
@group(0) @binding(4) var<storage, read_write> state_ctrl: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(6) var<storage, read_write> joined: array<f32>;
@group(0) @binding(7) var<uniform> p: Params;

var<workgroup> sv0: array<f32, 256>;
var<workgroup> si0: array<u32, 256>;
var<workgroup> sv1: array<f32, 256>;
var<workgroup> si1: array<u32, 256>;
var<workgroup> sv2: array<f32, 256>;
var<workgroup> si2: array<u32, 256>;
var<workgroup> sv3: array<f32, 256>;
var<workgroup> si3: array<u32, 256>;
var<workgroup> wg_done: u32;
var<workgroup> wg_need: u32;
var<workgroup> wg_tok: u32;

fn neg_inf() -> f32 {
    return bitcast<f32>(0xff800000u);
}

fn better(va: f32, ia: u32, vb: f32, ib: u32) -> bool {
    if (ia == 0xffffffffu) { return false; }
    if (ib == 0xffffffffu) { return true; }
    return (va > vb) || (va == vb && ia < ib);
}

fn reduce_step(lid: u32, stride: u32) {
    if (lid < stride) {
        let o = lid + stride;
        if (better(sv0[o], si0[o], sv0[lid], si0[lid])) { sv0[lid] = sv0[o]; si0[lid] = si0[o]; }
        if (better(sv1[o], si1[o], sv1[lid], si1[lid])) { sv1[lid] = sv1[o]; si1[lid] = si1[o]; }
        if (better(sv2[o], si2[o], sv2[lid], si2[lid])) { sv2[lid] = sv2[o]; si2[lid] = si2[o]; }
        if (better(sv3[o], si3[o], sv3[lid], si3[lid])) { sv3[lid] = sv3[o]; si3[lid] = si3[o]; }
    }
    workgroupBarrier();
}

@compute @workgroup_size(256, 1, 1)
fn rnnt_step_update(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    if (lid == 0u) {
        wg_done = state_ctrl[0];
    }
    if (workgroupUniformLoad(&wg_done) != 0u) {
        return;
    }

    var bv0 = neg_inf(); var bi0 = 0xffffffffu;
    var bv1 = neg_inf(); var bi1 = 0xffffffffu;
    var bv2 = neg_inf(); var bi2 = 0xffffffffu;
    var bv3 = neg_inf(); var bi3 = 0xffffffffu;
    for (var i = lid; i < p.num_wgs; i = i + 256u) {
        let base = i * 8u;
        let v0 = bitcast<f32>(partials[base + 0u]); let i0 = partials[base + 1u];
        let v1 = bitcast<f32>(partials[base + 2u]); let i1 = partials[base + 3u];
        let v2 = bitcast<f32>(partials[base + 4u]); let i2 = partials[base + 5u];
        let v3 = bitcast<f32>(partials[base + 6u]); let i3 = partials[base + 7u];
        if (better(v0, i0, bv0, bi0)) { bv0 = v0; bi0 = i0; }
        if (better(v1, i1, bv1, bi1)) { bv1 = v1; bi1 = i1; }
        if (better(v2, i2, bv2, bi2)) { bv2 = v2; bi2 = i2; }
        if (better(v3, i3, bv3, bi3)) { bv3 = v3; bi3 = i3; }
    }
    sv0[lid] = bv0; si0[lid] = bi0;
    sv1[lid] = bv1; si1[lid] = bi1;
    sv2[lid] = bv2; si2[lid] = bi2;
    sv3[lid] = bv3; si3[lid] = bi3;
    workgroupBarrier();

    reduce_step(lid, 128u);
    reduce_step(lid, 64u);
    reduce_step(lid, 32u);
    reduce_step(lid, 16u);
    reduce_step(lid, 8u);
    reduce_step(lid, 4u);
    reduce_step(lid, 2u);
    reduce_step(lid, 1u);

    if (lid == 0u) {
        let _keep_dur = durations[0];
        var frame = state_ctrl[1];
        var symbols = state_ctrl[2];
        var count = state_ctrl[3];
        var last_tok = state_ctrl[5];
        var overflow = state_ctrl[6];
        var need_dec = 0u;
        let rem = min(4u, p.t - frame);

        if (rem > 0u) {
            let tok = select(si0[0], p.blank, si0[0] == 0xffffffffu);
            if (tok == p.blank) {
                frame = frame + 1u;
                symbols = 0u;
            } else {
                if (count < p.max_out) {
                    out_buf[count] = tok;
                    out_buf[p.max_out + count] = frame;
                    count = count + 1u;
                } else {
                    overflow = 1u;
                }
                need_dec = 1u;
                last_tok = tok;
                symbols = symbols + 1u;
                if (symbols >= p.max_symbols) {
                    frame = frame + 1u;
                    symbols = 0u;
                }
            }
        }
        if (need_dec == 0u && rem > 1u) {
            let tok = select(si1[0], p.blank, si1[0] == 0xffffffffu);
            if (tok == p.blank) {
                frame = frame + 1u;
                symbols = 0u;
            } else {
                if (count < p.max_out) {
                    out_buf[count] = tok;
                    out_buf[p.max_out + count] = frame;
                    count = count + 1u;
                } else {
                    overflow = 1u;
                }
                need_dec = 1u;
                last_tok = tok;
                symbols = symbols + 1u;
                if (symbols >= p.max_symbols) {
                    frame = frame + 1u;
                    symbols = 0u;
                }
            }
        }
        if (need_dec == 0u && rem > 2u) {
            let tok = select(si2[0], p.blank, si2[0] == 0xffffffffu);
            if (tok == p.blank) {
                frame = frame + 1u;
                symbols = 0u;
            } else {
                if (count < p.max_out) {
                    out_buf[count] = tok;
                    out_buf[p.max_out + count] = frame;
                    count = count + 1u;
                } else {
                    overflow = 1u;
                }
                need_dec = 1u;
                last_tok = tok;
                symbols = symbols + 1u;
                if (symbols >= p.max_symbols) {
                    frame = frame + 1u;
                    symbols = 0u;
                }
            }
        }
        if (need_dec == 0u && rem > 3u) {
            let tok = select(si3[0], p.blank, si3[0] == 0xffffffffu);
            if (tok == p.blank) {
                frame = frame + 1u;
                symbols = 0u;
            } else {
                if (count < p.max_out) {
                    out_buf[count] = tok;
                    out_buf[p.max_out + count] = frame;
                    count = count + 1u;
                } else {
                    overflow = 1u;
                }
                need_dec = 1u;
                last_tok = tok;
                symbols = symbols + 1u;
                if (symbols >= p.max_symbols) {
                    frame = frame + 1u;
                    symbols = 0u;
                }
            }
        }

        let done = select(0u, 1u, overflow != 0u || frame >= p.t);
        if (done != 0u) {
            need_dec = 0u;
        }
        state_ctrl[0] = done;
        state_ctrl[1] = frame;
        state_ctrl[2] = symbols;
        state_ctrl[3] = count;
        state_ctrl[4] = need_dec;
        state_ctrl[5] = last_tok;
        state_ctrl[6] = overflow;
        wg_need = need_dec;
        wg_tok = last_tok;
    }

    let need = workgroupUniformLoad(&wg_need);
    let tok = workgroupUniformLoad(&wg_tok);
    if (need != 0u) {
        let emb_base = tok * p.dh;
        for (var c = lid; c < p.dh; c = c + 256u) {
            var ev = 0.0;
            if (p.start_zero == 0u || tok != p.blank) {
                ev = embed[emb_base + c];
            }
            joined[c] = ev;
            joined[p.dh + c] = h_state[c];
        }
    }
}
