// The end of a step of the greedy decoder. The joint network gave the best token
// of `frames` frames with the state before them: four for RNNT, one for TDT, whose
// second pair is the best duration. A blank changes no state, so all blanks up to
// the first token count at once. That token goes to the output, and its embedding
// and the hidden state to `joined`, for the network.
// Dispatch: (1, streams, 1). Workgroup memory: 2.1 KB.

struct Params {
    num_wgs: u32,
    t: u32,
    dh: u32,
    blank: u32,
    n_dur: u32,
    max_symbols: u32,
    start_zero: u32,
    max_out: u32,
    frames: u32,
    layers: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> partials: array<u32>;
@group(0) @binding(1) var<storage, read> durations: array<u32>;
@group(0) @binding(2) var<storage, read> embed: array<f32>;
@group(0) @binding(3) var<storage, read> h_state: array<f32>;
@group(0) @binding(4) var<storage, read_write> state_ctrl: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(6) var<storage, read_write> joined: array<f32>;
@group(0) @binding(7) var<uniform> p: Params;

/// The best score of each frame so far, and its token.
var<workgroup> scores: array<vec4<f32>, 64>;
var<workgroup> tokens: array<vec4<u32>, 64>;
var<workgroup> wg_done: u32;
var<workgroup> wg_tok: u32;

fn reduce_step(lid: u32, stride: u32) {
    if (lid < stride) {
        let o = lid + stride;
        let take = better4(scores[o], tokens[o], scores[lid], tokens[lid]);
        scores[lid] = select(scores[lid], scores[o], take);
        tokens[lid] = select(tokens[lid], tokens[o], take);
    }
    workgroupBarrier();
}

@compute @workgroup_size(64, 1, 1)
fn step_update(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid_v: vec3<u32>) {
    let stream = wid.y;
    let ctrl = stream * 8u;
    let lid = lid_v.x;
    if (lid == 0u) {
        wg_done = state_ctrl[ctrl + 0u];
    }
    if (workgroupUniformLoad(&wg_done) != 0u) {
        return;
    }

    var score = vec4<f32>(0.0);
    var token = vec4<u32>(NONE);
    for (var i = lid; i < p.num_wgs; i = i + 64u) {
        let at = (stream * p.num_wgs + i) * 8u;
        let new_score = bitcast<vec4<f32>>(vec4<u32>(partials[at], partials[at + 2u], partials[at + 4u], partials[at + 6u]));
        let new_token = vec4<u32>(partials[at + 1u], partials[at + 3u], partials[at + 5u], partials[at + 7u]);
        let take = better4(new_score, new_token, score, token);
        score = select(score, new_score, take);
        token = select(token, new_token, take);
    }
    scores[lid] = score;
    tokens[lid] = token;
    workgroupBarrier();

    reduce_step(lid, $u);  //for 32 16 8 4 2 1

    if (lid == 0u) {
        var frame = state_ctrl[ctrl + 1u];
        var symbols = state_ctrl[ctrl + 2u];
        var count = state_ctrl[ctrl + 3u];
        var last_tok = state_ctrl[ctrl + 5u];
        var overflow = state_ctrl[ctrl + 6u];
        var need_dec = 0u;
        let best = tokens[0];
        // How far the decoder moves, 0 for RNNT.
        var duration = 0u;
        if (p.n_dur > 0u) { duration = durations[select(best.y, 0u, best.y == NONE)]; }
        let frames = min(p.frames, state_ctrl[ctrl + 7u] - frame);
        for (var i = 0u; i < frames && need_dec == 0u; i = i + 1u) {
            var step = duration;
            if (best[i] == p.blank || best[i] == NONE) {
                step = max(step, 1u);
            } else {
                if (count < p.max_out) {
                    out_buf[stream * 2u * p.max_out + count] = best[i];
                    out_buf[stream * 2u * p.max_out + p.max_out + count] = frame;
                    count = count + 1u;
                } else {
                    overflow = 1u;
                }
                need_dec = 1u;
                last_tok = best[i];
                symbols = symbols + 1u;
                if (step == 0u && symbols >= p.max_symbols) { step = 1u; }
            }
            if (step > 0u) { symbols = 0u; }
            frame = frame + step;
        }

        let done = select(0u, 1u, overflow != 0u || frame >= state_ctrl[ctrl + 7u]);
        if (done != 0u) {
            need_dec = 0u;
        }
        state_ctrl[ctrl + 0u] = done;
        state_ctrl[ctrl + 1u] = frame;
        state_ctrl[ctrl + 2u] = symbols;
        state_ctrl[ctrl + 3u] = count;
        state_ctrl[ctrl + 4u] = need_dec;
        state_ctrl[ctrl + 5u] = last_tok;
        state_ctrl[ctrl + 6u] = overflow;
        wg_tok = select(NONE, last_tok, need_dec != 0u);
    }

    let tok = workgroupUniformLoad(&wg_tok);
    if (tok != NONE) {
        let emb_base = tok * p.dh;
        for (var c = lid; c < p.dh; c = c + 64u) {
            var ev = 0.0;
            if (p.start_zero == 0u || tok != p.blank) {
                ev = embed[emb_base + c];
            }
            joined[stream * 2u * p.dh + c] = ev;
            joined[stream * 2u * p.dh + p.dh + c] = h_state[stream * p.layers * p.dh + c];
        }
    }
}
