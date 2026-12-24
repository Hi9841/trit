// End-of-step batched decoder controller (one workgroup of 256 threads per window wid.x).
// State stride is 12 u32 per window.
// Dispatch: (windows, 1, 1)

const STATE_STRIDE: u32 = 12u;

struct Params {
    num_partials: u32,
    d: u32,
    is_q8: u32,
    prompt_stride: u32,
}

@group(0) @binding(0) var<storage, read> partials: array<f32>;
@group(0) @binding(1) var<storage, read> prompt: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_tokens: array<u32>;
@group(0) @binding(3) var<storage, read_write> st: array<u32>;
@group(0) @binding(4) var<storage, read> embed_codes: array<u32>;
@group(0) @binding(5) var<storage, read> embed_scales: array<f32>;
@group(0) @binding(6) var<storage, read_write> dec_x: array<f32>;
@group(0) @binding(7) var<uniform> p: Params;

var<workgroup> red_v: array<f32, 256>;
var<workgroup> red_i: array<u32, 256>;
var<workgroup> next_tok_sh: u32;
var<workgroup> done_sh: u32;
var<workgroup> wg_done: u32;
var<workgroup> wg_prefill: u32;

fn embed(w: u32, lid: u32, token: u32) {
    let dst_base = w * p.d;
    for (var c = lid; c < p.d; c = c + 256u) {
        if (p.is_q8 != 0u) {
            let word = embed_codes[token * (p.d >> 2u) + (c >> 2u)];
            let code = f32(extractBits(i32(word), (c & 3u) * 8u, 8u));
            dec_x[dst_base + c] = code * embed_scales[token * (p.d >> 5u) + (c >> 5u)];
        } else {
            let pair = unpack2x16float(embed_codes[token * (p.d >> 1u) + (c >> 1u)]);
            dec_x[dst_base + c] = pair[c & 1u];
        }
    }
}

fn halve(lid: u32, count: u32) {
    if (lid < count && better(red_v[lid + count], red_i[lid + count], red_v[lid], red_i[lid])) {
        red_v[lid] = red_v[lid + count];
        red_i[lid] = red_i[lid + count];
    }
    workgroupBarrier();
}

@compute @workgroup_size(256, 1, 1)
fn dec_next(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let w = wid.x;
    let lid = lid_v.x;
    let sbase = w * STATE_STRIDE;
    if (lid == 0u) {
        wg_done = st[sbase + 1u];
        wg_prefill = select(0u, 1u, st[sbase] + 1u < st[sbase + 5u]);
    }
    if (workgroupUniformLoad(&wg_done) != 0u) {
        return;
    }
    let pos = st[sbase];

    if (workgroupUniformLoad(&wg_prefill) != 0u) {
        let next_tok = prompt[w * p.prompt_stride + pos + 1u];
        embed(w, lid, next_tok);
        workgroupBarrier();
        if (lid == 0u) {
            st[sbase] = pos + 1u;
        }
        return;
    }

    let pbase = w * p.num_partials;
    var bv: f32 = -3.40282347e+38;
    var bi: u32 = NONE;
    for (var i = lid; i < p.num_partials; i = i + 256u) {
        let idx = (pbase + i) * 2u;
        let pv = partials[idx];
        let pi = bitcast<u32>(partials[idx + 1u]);
        if (better(pv, pi, bv, bi)) {
            bv = pv;
            bi = pi;
        }
    }
    red_v[lid] = bv;
    red_i[lid] = bi;
    workgroupBarrier();

    halve(lid, $u);  //for 128 64 32 16 8 4 2 1

    if (lid == 0u) {
        var best = red_i[0];
        if (best == NONE) {
            best = 0u;
        }
        let eos = st[sbase + 3u];
        let max_len = st[sbase + 4u];
        let out_stride = st[sbase + 9u];
        if (best == eos || pos + 1u >= max_len) {
            st[sbase + 1u] = 1u;
            done_sh = 1u;
        } else {
            let cnt = st[sbase + 2u];
            out_tokens[w * out_stride + cnt] = best;
            st[sbase + 2u] = cnt + 1u;
            st[sbase] = pos + 1u;
            next_tok_sh = best;
            done_sh = 0u;
        }
    }
    workgroupBarrier();

    if (done_sh != 0u) {
        return;
    }
    let next_tok = next_tok_sh;
    embed(w, lid, next_tok);
}
