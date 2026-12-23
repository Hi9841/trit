// End-of-step decoder controller (single workgroup of 256 threads):
// - During prompt prefill (st[0] + 1 < st[5]): embeds prompt[st[0] + 1] into dec_x and advances pos.
// - After last prompt token & every decode step: reduces argmax partials, checks EOS / max_length,
//   appends next token to out_tokens, advances pos, and embeds the next token into dec_x.
// Workgroup storage: 2,056 bytes.
// Dispatch: (1, 1, 1)

struct Params {
    num_partials: u32,
    d: u32,
    is_q8: u32,
    pad0: u32,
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

@compute @workgroup_size(256, 1, 1)
fn dec_next(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    if (lid == 0u) {
        wg_done = st[1];
        wg_prefill = select(0u, 1u, st[0] + 1u < st[5]);
    }
    if (workgroupUniformLoad(&wg_done) != 0u) {
        return;
    }
    let pos = st[0];

    if (workgroupUniformLoad(&wg_prefill) != 0u) {
        let next_tok = prompt[pos + 1u];
        for (var c = lid; c < p.d; c = c + 256u) {
            if (p.is_q8 != 0u) {
                let word = embed_codes[next_tok * (p.d >> 2u) + (c >> 2u)];
                let shift = (c & 3u) * 8u;
                let q = f32(extractBits(i32(word), shift, 8u));
                let sc = embed_scales[next_tok * (p.d >> 5u) + (c >> 5u)];
                dec_x[c] = q * sc;
            } else {
                let pair = unpack2x16float(embed_codes[next_tok * (p.d >> 1u) + (c >> 1u)]);
                dec_x[c] = select(pair.x, pair.y, (c & 1u) != 0u);
            }
        }
        workgroupBarrier();
        if (lid == 0u) {
            st[0] = pos + 1u;
        }
        return;
    }

    var bv: f32 = -3.40282347e+38;
    var bi: u32 = 0xFFFFFFFFu;
    for (var i = lid; i < p.num_partials; i = i + 256u) {
        let pv = partials[i * 2u];
        let pi = bitcast<u32>(partials[i * 2u + 1u]);
        if (pi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || pv > bv || (pv == bv && pi < bi))) {
            bv = pv;
            bi = pi;
        }
    }
    red_v[lid] = bv;
    red_i[lid] = bi;
    workgroupBarrier();

    var s = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid < s) {
            let ov = red_v[lid + s];
            let oi = red_i[lid + s];
            let cv = red_v[lid];
            let ci = red_i[lid];
            if (oi != 0xFFFFFFFFu && (ci == 0xFFFFFFFFu || ov > cv || (ov == cv && oi < ci))) {
                red_v[lid] = ov;
                red_i[lid] = oi;
            }
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (lid == 0u) {
        var best = red_i[0];
        if (best == 0xFFFFFFFFu) {
            best = 0u;
        }
        let eos = st[3];
        let max_len = st[4];
        if (best == eos || pos + 1u >= max_len) {
            st[1] = 1u;
            done_sh = 1u;
        } else {
            let cnt = st[2];
            out_tokens[cnt] = best;
            st[2] = cnt + 1u;
            st[0] = pos + 1u;
            next_tok_sh = best;
            done_sh = 0u;
        }
    }
    workgroupBarrier();

    if (done_sh != 0u) {
        return;
    }
    let next_tok = next_tok_sh;
    for (var c = lid; c < p.d; c = c + 256u) {
        if (p.is_q8 != 0u) {
            let word = embed_codes[next_tok * (p.d >> 2u) + (c >> 2u)];
            let shift = (c & 3u) * 8u;
            let q = f32(extractBits(i32(word), shift, 8u));
            let sc = embed_scales[next_tok * (p.d >> 5u) + (c >> 5u)];
            dec_x[c] = q * sc;
        } else {
            let pair = unpack2x16float(embed_codes[next_tok * (p.d >> 1u) + (c >> 1u)]);
            dec_x[c] = select(pair.x, pair.y, (c & 1u) != 0u);
        }
    }
}
