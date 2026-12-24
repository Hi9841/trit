// Self-attention of one decoder step: head wid.x of row wid.y.
// The history of a beam is a list of cache rows, so no beam copies its cache.
//   binding 0  storage read        qkv    [ROWS, 3 * d]
//   binding 1  storage read        cache  [positions * ROWS, 2 * d]
//   binding 2  storage read        state  [8 + ROWS * tokens]: positions, then the cache rows of each row
//   binding 3  storage read_write  out    [ROWS, d]
//   binding 4  uniform             { d, heads, tokens, pad }
// Dispatch: (heads, rows, 1). Head size 64, at most 448 tokens.

struct Params { d: u32, heads: u32, tokens: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> cache: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> state: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> scores: array<f32, 448>;
var<workgroup> parts: array<f32, 64>;
var<workgroup> sums: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn self_attention(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let h = wid.x;
    let b = wid.y;
    let quads = p.d >> 2u;
    let seen = min(state[b] + 1u, p.tokens);
    let rows = 8u + b * p.tokens;
    let q = b * 3u * quads + h * 16u;
    var top = -1e30;
    for (var j = lane; j < seen; j = j + 64u) {
        let k = state[rows + j] * 2u * quads + h * 16u;
        var s = 0.0;
        for (var i = 0u; i < 16u; i = i + 1u) { s = s + dot(qkv[q + i], cache[k + i]); }
        s = s * 0.125;
        scores[j] = s;
        top = max(top, s);
    }
    parts[lane] = top;
    workgroupBarrier();
    for (var i = 0u; i < 64u; i = i + 1u) { top = max(top, parts[i]); }
    workgroupBarrier();
    var sum = 0.0;
    for (var j = lane; j < seen; j = j + 64u) {
        let e = exp(scores[j] - top);
        scores[j] = e;
        sum = sum + e;
    }
    parts[lane] = sum;
    workgroupBarrier();
    sum = 0.0;
    for (var i = 0u; i < 64u; i = i + 1u) { sum = sum + parts[i]; }
    let quad = lane & 15u;
    let part = lane >> 4u;
    var v = vec4<f32>(0.0);
    for (var j = part; j < seen; j = j + 4u) {
        v = v + scores[j] * cache[state[rows + j] * 2u * quads + quads + h * 16u + quad];
    }
    sums[lane] = v;
    workgroupBarrier();
    if (part == 0u) {
        out[b * quads + h * 16u + quad] =
            (sums[quad] + sums[quad + 16u] + sums[quad + 32u] + sums[quad + 48u]) / sum;
    }
}
