// Self-attention of the Whisper encoder, without a mask, for head size 64.
// out = softmax(q * k^T * scale) * v, one head and 256 queries in a workgroup.
//
// Each invocation has one query and keeps its maximum, sum, and output, so no
// step goes across lanes. All queries of a workgroup share one read of the keys
// and values. With 16 queries they were read 8 times as often: 46 GB for one
// window of large-v3-turbo, which is most of the time on any adapter.
//
// The softmax runs along the tiles of keys: a tile with a new maximum scales
// what the tiles before it gave.
//
// The steps over the 16 vec4 of a head are written out: with `array` and a loop,
// the values of a lane were not in registers and the shader took 1.4 times as long.
//
// Group 0:
//   binding 0  storage read        qkv  [t, 3 * d]
//   binding 1  storage read_write  out  [t, d]
//   binding 2  uniform             Params { t, d, heads, scale }, and the keys that
//                                  stand for several positions (`parts/silence.rs`)
//
// Entry point: flash_attn
// Dispatch: (ceil(t / 256), heads, 1)
// Workgroup memory: 16,384 bytes, the least that WebGPU gives.

const QUERIES: u32 = 256u;
/// Keys of one tile, and the vec4 of one head.
const KEYS: u32 = 32u;
const QUADS: u32 = 16u;

struct Params { t: u32, d: u32, heads: u32, scale: f32, counted: u32, counted_end: u32, count_log: f32, _pad: u32 }

@group(0) @binding(0) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: Params;

var<workgroup> keys: array<vec4<f32>, 512>;
var<workgroup> values: array<vec4<f32>, 512>;

@compute @workgroup_size(QUERIES)
fn flash_attn(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let query = wid.x * QUERIES + lane;
    let d4 = p.d >> 2u;
    let head = wid.y * QUADS;
    let live = query < p.t;

    let start = min(query, p.t - 1u) * 3u * d4 + head;
    let q0 = qkv[start + 0u] * p.scale;
    let q1 = qkv[start + 1u] * p.scale;
    let q2 = qkv[start + 2u] * p.scale;
    let q3 = qkv[start + 3u] * p.scale;
    let q4 = qkv[start + 4u] * p.scale;
    let q5 = qkv[start + 5u] * p.scale;
    let q6 = qkv[start + 6u] * p.scale;
    let q7 = qkv[start + 7u] * p.scale;
    let q8 = qkv[start + 8u] * p.scale;
    let q9 = qkv[start + 9u] * p.scale;
    let q10 = qkv[start + 10u] * p.scale;
    let q11 = qkv[start + 11u] * p.scale;
    let q12 = qkv[start + 12u] * p.scale;
    let q13 = qkv[start + 13u] * p.scale;
    let q14 = qkv[start + 14u] * p.scale;
    let q15 = qkv[start + 15u] * p.scale;
    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);
    var o2 = vec4<f32>(0.0);
    var o3 = vec4<f32>(0.0);
    var o4 = vec4<f32>(0.0);
    var o5 = vec4<f32>(0.0);
    var o6 = vec4<f32>(0.0);
    var o7 = vec4<f32>(0.0);
    var o8 = vec4<f32>(0.0);
    var o9 = vec4<f32>(0.0);
    var o10 = vec4<f32>(0.0);
    var o11 = vec4<f32>(0.0);
    var o12 = vec4<f32>(0.0);
    var o13 = vec4<f32>(0.0);
    var o14 = vec4<f32>(0.0);
    var o15 = vec4<f32>(0.0);
    var top = -3e38;
    var sum = 0.0;

    for (var first = 0u; first < p.t; first = first + KEYS) {
        // 512 vec4 of keys and as many of values: 2 of each for a lane.
        for (var n = lane; n < KEYS * QUADS; n = n + QUERIES) {
            let key = first + (n >> 4u);
            var k = vec4<f32>(0.0);
            var v = vec4<f32>(0.0);
            if (key < p.t) {
                let at = key * 3u * d4 + d4 + head + (n & 15u);
                k = qkv[at];
                v = qkv[at + d4];
            }
            keys[n] = k;
            values[n] = v;
        }
        workgroupBarrier();

        let count = min(KEYS, p.t - first);
        var score: array<f32, 32>;
        var tile_top = top;
        for (var j = 0u; j < count; j = j + 1u) {
            let k = j * QUADS;
            var s = dot(q0, keys[k]);
            s = s + dot(q1, keys[k + 1u]);
            s = s + dot(q2, keys[k + 2u]);
            s = s + dot(q3, keys[k + 3u]);
            s = s + dot(q4, keys[k + 4u]);
            s = s + dot(q5, keys[k + 5u]);
            s = s + dot(q6, keys[k + 6u]);
            s = s + dot(q7, keys[k + 7u]);
            s = s + dot(q8, keys[k + 8u]);
            s = s + dot(q9, keys[k + 9u]);
            s = s + dot(q10, keys[k + 10u]);
            s = s + dot(q11, keys[k + 11u]);
            s = s + dot(q12, keys[k + 12u]);
            s = s + dot(q13, keys[k + 13u]);
            s = s + dot(q14, keys[k + 14u]);
            s = s + dot(q15, keys[k + 15u]);
            s = s + select(0.0, p.count_log, first + j >= p.counted && first + j < p.counted_end);
            score[j] = s;
            tile_top = max(tile_top, s);
        }
        let fade = exp(top - tile_top);
        top = tile_top;
        sum = sum * fade;
        o0 = o0 * fade;
        o1 = o1 * fade;
        o2 = o2 * fade;
        o3 = o3 * fade;
        o4 = o4 * fade;
        o5 = o5 * fade;
        o6 = o6 * fade;
        o7 = o7 * fade;
        o8 = o8 * fade;
        o9 = o9 * fade;
        o10 = o10 * fade;
        o11 = o11 * fade;
        o12 = o12 * fade;
        o13 = o13 * fade;
        o14 = o14 * fade;
        o15 = o15 * fade;
        for (var j = 0u; j < count; j = j + 1u) {
            let weight = exp(score[j] - top);
            sum = sum + weight;
            let w = vec4<f32>(weight);
            let v = j * QUADS;
            o0 = fma(w, values[v + 0u], o0);
            o1 = fma(w, values[v + 1u], o1);
            o2 = fma(w, values[v + 2u], o2);
            o3 = fma(w, values[v + 3u], o3);
            o4 = fma(w, values[v + 4u], o4);
            o5 = fma(w, values[v + 5u], o5);
            o6 = fma(w, values[v + 6u], o6);
            o7 = fma(w, values[v + 7u], o7);
            o8 = fma(w, values[v + 8u], o8);
            o9 = fma(w, values[v + 9u], o9);
            o10 = fma(w, values[v + 10u], o10);
            o11 = fma(w, values[v + 11u], o11);
            o12 = fma(w, values[v + 12u], o12);
            o13 = fma(w, values[v + 13u], o13);
            o14 = fma(w, values[v + 14u], o14);
            o15 = fma(w, values[v + 15u], o15);
        }
        workgroupBarrier();
    }

    if (live) {
        let scale = 1.0 / sum;
        let to = query * d4 + head;
        out[to + 0u] = o0 * scale;
        out[to + 1u] = o1 * scale;
        out[to + 2u] = o2 * scale;
        out[to + 3u] = o3 * scale;
        out[to + 4u] = o4 * scale;
        out[to + 5u] = o5 * scale;
        out[to + 6u] = o6 * scale;
        out[to + 7u] = o7 * scale;
        out[to + 8u] = o8 * scale;
        out[to + 9u] = o9 * scale;
        out[to + 10u] = o10 * scale;
        out[to + 11u] = o11 * scale;
        out[to + 12u] = o12 * scale;
        out[to + 13u] = o13 * scale;
        out[to + 14u] = o14 * scale;
        out[to + 15u] = o15 * scale;
    }
}
