// The end of a step of the RNNT decoder: `rnnt_joint_batch` scored four frames
// with the state before them. Blank frames change no state, so all of them up to
// the first token count at once. That token goes to the output, and its
// embedding and the hidden state to `joined`, for the network.
// Dispatch: (1, 1, 1). Workgroup memory: 8.2 KB.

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

const NONE: u32 = 0xffffffffu;

/// The best score of each frame so far, and its token.
var<workgroup> scores: array<vec4<f32>, 256>;
var<workgroup> tokens: array<vec4<u32>, 256>;
var<workgroup> wg_done: u32;
var<workgroup> wg_need: u32;
var<workgroup> wg_tok: u32;

/// For each frame, whether `a` is better: a higher score, or the first of two
/// tokens with the same.
fn better(a: vec4<f32>, i: vec4<u32>, b: vec4<f32>, j: vec4<u32>) -> vec4<bool> {
    let wins = (a > b) | ((a == b) & (i < j));
    return (i != vec4<u32>(NONE)) & ((j == vec4<u32>(NONE)) | wins);
}

fn reduce_step(lid: u32, stride: u32) {
    if (lid < stride) {
        let o = lid + stride;
        let take = better(scores[o], tokens[o], scores[lid], tokens[lid]);
        scores[lid] = select(scores[lid], scores[o], take);
        tokens[lid] = select(tokens[lid], tokens[o], take);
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

    var score = vec4<f32>(0.0);
    var token = vec4<u32>(NONE);
    for (var i = lid; i < p.num_wgs; i = i + 256u) {
        let at = i * 8u;
        let new_score = bitcast<vec4<f32>>(vec4<u32>(partials[at], partials[at + 2u], partials[at + 4u], partials[at + 6u]));
        let new_token = vec4<u32>(partials[at + 1u], partials[at + 3u], partials[at + 5u], partials[at + 7u]);
        let take = better(new_score, new_token, score, token);
        score = select(score, new_score, take);
        token = select(token, new_token, take);
    }
    scores[lid] = score;
    tokens[lid] = token;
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
        var frame = state_ctrl[1];
        var symbols = state_ctrl[2];
        var count = state_ctrl[3];
        var last_tok = state_ctrl[5];
        var overflow = state_ctrl[6];
        var need_dec = 0u;
        let best = tokens[0];
        let frames = min(4u, p.t - frame);
        for (var i = 0u; i < frames && need_dec == 0u; i = i + 1u) {
            if (best[i] == p.blank || best[i] == NONE) {
                frame = frame + 1u;
                symbols = 0u;
                continue;
            }
            if (count < p.max_out) {
                out_buf[count] = best[i];
                out_buf[p.max_out + count] = frame;
                count = count + 1u;
            } else {
                overflow = 1u;
            }
            need_dec = 1u;
            last_tok = best[i];
            symbols = symbols + 1u;
            if (symbols >= p.max_symbols) {
                frame = frame + 1u;
                symbols = 0u;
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
