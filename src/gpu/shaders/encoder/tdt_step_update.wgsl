// Finalize TDT/RNNT greedy step: reduce per-WG argmax partials, update frame/symbols/output,
// and stage [embed[tok], h_state[0]] into joined[] when a non-blank token is emitted.
// Workgroup: (256, 1, 1). Dispatch: (1, 1, 1). Workgroup memory: 4.1 KB (< 16 KB).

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

var<workgroup> sm_tv: array<f32, 256>;
var<workgroup> sm_ti: array<u32, 256>;
var<workgroup> sm_dv: array<f32, 256>;
var<workgroup> sm_di: array<u32, 256>;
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
        if (better(sm_tv[o], sm_ti[o], sm_tv[lid], sm_ti[lid])) {
            sm_tv[lid] = sm_tv[o];
            sm_ti[lid] = sm_ti[o];
        }
        if (better(sm_dv[o], sm_di[o], sm_dv[lid], sm_di[lid])) {
            sm_dv[lid] = sm_dv[o];
            sm_di[lid] = sm_di[o];
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(256, 1, 1)
fn tdt_step_update(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    if (lid == 0u) {
        wg_done = state_ctrl[0];
    }
    if (workgroupUniformLoad(&wg_done) != 0u) {
        return;
    }

    var btv = neg_inf();
    var bti = 0xffffffffu;
    var bdv = neg_inf();
    var bdi = 0xffffffffu;
    for (var i = lid; i < p.num_wgs; i = i + 256u) {
        let base = i * 4u;
        let tv = bitcast<f32>(partials[base + 0u]);
        let ti = partials[base + 1u];
        let dv = bitcast<f32>(partials[base + 2u]);
        let di = partials[base + 3u];
        if (better(tv, ti, btv, bti)) {
            btv = tv;
            bti = ti;
        }
        if (better(dv, di, bdv, bdi)) {
            bdv = dv;
            bdi = di;
        }
    }
    sm_tv[lid] = btv;
    sm_ti[lid] = bti;
    sm_dv[lid] = bdv;
    sm_di[lid] = bdi;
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
        let tok = select(sm_ti[0], p.blank, sm_ti[0] == 0xffffffffu);
        var dur = 0u;
        if (p.n_dur > 0u) {
            let di = select(sm_di[0], 0u, sm_di[0] == 0xffffffffu);
            dur = durations[di];
        }
        let frame = state_ctrl[1];
        var symbols = state_ctrl[2];
        var count = state_ctrl[3];
        var need_dec = 0u;
        var overflow = state_ctrl[6];
        if (tok == p.blank) {
            if (dur < 1u) {
                dur = 1u;
            }
        } else {
            if (count < p.max_out) {
                out_buf[count] = tok;
                out_buf[p.max_out + count] = frame;
                count = count + 1u;
            } else {
                overflow = 1u;
            }
            need_dec = 1u;
            symbols = symbols + 1u;
            if (dur == 0u && symbols >= p.max_symbols) {
                dur = 1u;
            }
        }
        if (dur > 0u) {
            symbols = 0u;
        }
        let next_frame = frame + dur;
        let done = select(0u, 1u, overflow != 0u || next_frame >= p.t);
        if (done != 0u) {
            need_dec = 0u;
        }
        state_ctrl[0] = done;
        state_ctrl[1] = next_frame;
        state_ctrl[2] = symbols;
        state_ctrl[3] = count;
        state_ctrl[4] = need_dec;
        state_ctrl[5] = tok;
        state_ctrl[6] = overflow;
        wg_need = need_dec;
        wg_tok = tok;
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
