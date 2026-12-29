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
    vocab: u32,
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

/// The row of `token` in the table is the next input.
fn embed(lid: u32, token: u32) {
    for (var c = lid; c < p.d; c = c + 256u) {
        if (p.is_q8 != 0u) {
            let word = embed_codes[token * (p.d >> 2u) + (c >> 2u)];
            let code = f32(extractBits(i32(word), (c & 3u) * 8u, 8u));
            dec_x[c] = code * embed_scales[token * (p.d >> 5u) + (c >> 5u)];
        } else {
            let pair = unpack2x16float(embed_codes[token * (p.d >> 1u) + (c >> 1u)]);
            dec_x[c] = pair[c & 1u];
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
        embed(lid, next_tok);
        workgroupBarrier();
        if (lid == 0u) {
            st[0] = pos + 1u;
        }
        return;
    }

    var bv: f32 = -3.40282347e+38;
    var bi: u32 = NONE;
    for (var i = lid; i < p.num_partials; i = i + 256u) {
        let pv = partials[i * 2u];
        let pi = bitcast<u32>(partials[i * 2u + 1u]);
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
        let own = best;
        // Bias::gpu_words follows the 32 prompt slots.
        if (st[8] != 0u) {
            let node = st[9];
            let floor_score = red_v[0] - bitcast<f32>(prompt[34]);
            let children = select(0u, prompt[32u + node], node != 0u);
            let starts = select(0u, prompt[35], (prompt[36u + own] & 1u) != 0u);
            var high = red_v[0];
            for (var i = 0u; i < starts + children; i++) {
                var tok = 0u;
                if (i < starts) {
                    tok = prompt[36u + p.vocab + i];
                    var child = false;
                    for (var j = 0u; j < children; j++) {
                        child = child || prompt[34u + node + 2u*j] == tok;
                    }
                    if (child) { continue; }
                } else {
                    if (prompt[33u + node] == 0u) { continue; }
                    tok = prompt[34u + node + 2u*(i-starts)];
                }
                let raw = partials[2u*p.num_partials + tok];
                let score = raw + bitcast<f32>(prompt[select(33u, 32u, i < starts)]);
                if (raw >= floor_score && better(score, tok, high, best)) {
                    high = score;
                    best = tok;
                }
            }
            var next = prompt[36u + best] >> 1u;
            for (var j = 0u; j < children; j++) {
                if (prompt[34u + node + 2u*j] == best) { next = prompt[35u + node + 2u*j]; }
            }
            st[9] = next;
        }
        let eos = st[3];
        let max_len = st[4];
        if (best == eos || pos + 1u >= max_len) {
            st[1] = 1u;
            done_sh = 1u;
        } else {
            let cnt = st[2];
            out_tokens[cnt] = best | select(0u, 0x80000000u, own != best);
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
    embed(lid, next_tok);
}
