// The best tokens of each row and the log of the sum of its exponentials, so a
// step reads back 64 bytes for a beam and not the logits of 51,866 tokens.
//   binding 0  storage read        logits   [ROWS, vocab]
//   binding 1  storage read        blocked  one bit for each token
//   binding 2  storage read_write  out      [ROWS, 16]: max, sum, then (token, logit) pairs
//   binding 3  uniform             { vocab, count, pad, pad }, count at most 6
// Dispatch: (rows, 1, 1)
// The sum is over all tokens, the best are over those that are not blocked.
// Of equal logits the lower token comes first, as in `beam::top`.

struct Params { vocab: u32, count: u32, _pad0: u32, _pad1: u32 }

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> blocked: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<uniform> p: Params;

const NONE: u32 = 0xffffffffu;
const LOW: f32 = -3e38;

var<workgroup> value: array<f32, 256>;
var<workgroup> token: array<u32, 256>;

@compute @workgroup_size(256)
fn top_tokens(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let base = wid.x * p.vocab;
    var best = array<f32, 6>(LOW, LOW, LOW, LOW, LOW, LOW);
    var name = array<u32, 6>(NONE, NONE, NONE, NONE, NONE, NONE);
    var top = LOW;
    for (var i = lane; i < p.vocab; i = i + 256u) {
        let v = logits[base + i];
        top = max(top, v);
        if (v > best[5] && ((blocked[i >> 5u] >> (i & 31u)) & 1u) == 0u) {
            var at = 5u;
            while (at > 0u && v > best[at - 1u]) {
                best[at] = best[at - 1u];
                name[at] = name[at - 1u];
                at = at - 1u;
            }
            best[at] = v;
            name[at] = i;
        }
    }
    value[lane] = top;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) { value[lane] = max(value[lane], value[lane + stride]); }
        workgroupBarrier();
    }
    top = value[0];
    workgroupBarrier();
    var sum = 0.0;
    for (var i = lane; i < p.vocab; i = i + 256u) { sum = sum + exp(logits[base + i] - top); }
    value[lane] = sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) { value[lane] = value[lane] + value[lane + stride]; }
        workgroupBarrier();
    }
    if (lane == 0u) {
        out[wid.x * 16u] = bitcast<u32>(top);
        out[wid.x * 16u + 1u] = bitcast<u32>(value[0]);
    }
    workgroupBarrier();
    var next = 0u;
    for (var round = 0u; round < 6u; round = round + 1u) {
        value[lane] = LOW;
        token[lane] = NONE;
        if (next < 6u) {
            value[lane] = best[next];
            token[lane] = name[next];
        }
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
            if (lane < stride) {
                let other = value[lane + stride];
                let id = token[lane + stride];
                if (other > value[lane] || (other == value[lane] && id < token[lane])) {
                    value[lane] = other;
                    token[lane] = id;
                }
            }
            workgroupBarrier();
        }
        let won = token[0];
        if (lane == 0u && round < p.count) {
            out[wid.x * 16u + 2u + 2u * round] = won;
            out[wid.x * 16u + 3u + 2u * round] = bitcast<u32>(value[0]);
        }
        if (next < 6u && won != NONE && name[next] == won) { next = next + 1u; }
        workgroupBarrier();
    }
}
