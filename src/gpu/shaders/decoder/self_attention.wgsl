// Self-attention of one batched decoder step: head wid.x of active row wid.y.
// Keys and values are packed f16 (8 per vec4<u32>), partitioned per window slot.
// The history of a beam is a list of (pos * ROWS + beam) indices within its window slot.
//   binding 0  storage read        qkv    [total_rows, 3 * d] as vec4<f32>
//   binding 1  storage read        cache  [max_windows * room * ROWS, 2 * d] as f16 (vec4<u32>)
//   binding 2  storage read        state  [total_rows * 4 metadata] then history lists
//   binding 3  storage read_write  out    [total_rows, d] as vec4<f32>
//   binding 4  uniform             { d, heads, room, pad }
// Dispatch: (heads, total_rows, 1). Head size 64, at most 448 tokens.

const ROWS: u32 = 5u;

struct Params { d: u32, heads: u32, room: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> cache: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> state: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> scores: array<f32, 448>;
var<workgroup> parts: array<f32, 64>;
var<workgroup> sums: array<vec4<f32>, 64>;

fn low(v: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)); }
fn high(v: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(v.z), unpack2x16float(v.w)); }

@compute @workgroup_size(64)
fn self_attention(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let h = wid.x;
    let b = wid.y;
    let quads = p.d >> 2u;
    let eights = p.d >> 3u;
    let batch_slot = state[b * 4u];
    let seen = min(state[b * 4u + 2u] + 1u, p.room);
    let hist = state[b * 4u + 3u];
    let win_base = batch_slot * p.room * ROWS;
    let q = b * 3u * quads + h * 16u;
    var top = -1e30;
    for (var j = lane; j < seen; j = j + 64u) {
        let k = (win_base + state[hist + j]) * quads + h * 8u;
        var s = 0.0;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let v = cache[k + i];
            s = s + dot(qkv[q + 2u * i], low(v)) + dot(qkv[q + 2u * i + 1u], high(v));
        }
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
    let eight = lane & 7u;
    let part = lane >> 3u;
    var lo = vec4<f32>(0.0);
    var hi = vec4<f32>(0.0);
    for (var j = part; j < seen; j = j + 8u) {
        let v = cache[(win_base + state[hist + j]) * quads + eights + h * 8u + eight];
        let w = scores[j];
        lo = lo + w * low(v);
        hi = hi + w * high(v);
    }
    sums[lane] = lo;
    workgroupBarrier();
    if (lane < 16u && (lane & 1u) == 0u) {
        let e = lane >> 1u;
        var v = vec4<f32>(0.0);
        for (var p0 = 0u; p0 < 8u; p0 = p0 + 1u) { v = v + sums[p0 * 8u + e]; }
        out[b * quads + h * 16u + lane] = v / sum;
    }
    workgroupBarrier();
    sums[lane] = hi;
    workgroupBarrier();
    if (lane < 16u && (lane & 1u) == 1u) {
        let e = lane >> 1u;
        var v = vec4<f32>(0.0);
        for (var p0 = 0u; p0 < 8u; p0 = p0 + 1u) { v = v + sums[p0 * 8u + e]; }
        out[b * quads + h * 16u + lane] = v / sum;
    }
}
