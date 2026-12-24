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
    let q$ = qkv[start + $u] * p.scale;  //for 0..16
    var o$ = vec4<f32>(0.0);  //for 0..16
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
            s = s + dot(q$, keys[k + $u]);  //for 1..16
            s = s + select(0.0, p.count_log, first + j >= p.counted && first + j < p.counted_end);
            score[j] = s;
            tile_top = max(tile_top, s);
        }
        let fade = exp(top - tile_top);
        top = tile_top;
        sum = sum * fade;
        o$ = o$ * fade;  //for 0..16
        for (var j = 0u; j < count; j = j + 1u) {
            let weight = exp(score[j] - top);
            sum = sum + weight;
            let w = vec4<f32>(weight);
            let v = j * QUADS;
            o$ = fma(w, values[v + $u], o$);  //for 0..16
        }
        workgroupBarrier();
    }

    if (live) {
        let scale = 1.0 / sum;
        let to = query * d4 + head;
        out[to + $u] = o$ * scale;  //for 0..16
    }
}
