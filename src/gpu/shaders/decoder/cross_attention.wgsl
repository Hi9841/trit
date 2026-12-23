// Cross-attention of one decoder step: head wid.x of row wid.y over the window.
//   binding 0  storage read        q      [ROWS, d]
//   binding 1  storage read        cross  [positions, 2 * d] as f16, 8 in each vec4<u32>
//   binding 2  storage read_write  out    [ROWS, d]
//   binding 3  uniform             { d, heads, positions, pad }, and the keys that stand for
//                                  several positions (`parts/silence.rs`)
// Dispatch: (heads, rows, 1). Head size 64, at most 1536 positions.
// Workgroup memory: 14.3 KB.

struct Params { d: u32, heads: u32, positions: u32, _pad: u32, counted: u32, counted_end: u32, count_log: f32, _pad1: u32 }

@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> cross: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> query: array<vec4<f32>, 16>;
var<workgroup> scores: array<f32, 1536>;
var<workgroup> sums: array<vec4<f32>, 512>;

fn low(v: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)); }
fn high(v: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(v.z), unpack2x16float(v.w)); }

@compute @workgroup_size(256)
fn cross_attention(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let h = wid.x;
    let b = wid.y;
    let eights = p.d >> 3u;
    if (lane < 16u) { query[lane] = q[b * (p.d >> 2u) + h * 16u + lane] * 0.125; }
    workgroupBarrier();
    var top = -1e30;
    for (var j = lane; j < p.positions; j = j + 256u) {
        let k = j * 2u * eights + h * 8u;
        var s = 0.0;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let v = cross[k + i];
            s = s + dot(query[2u * i], low(v)) + dot(query[2u * i + 1u], high(v));
        }
        s = s + select(0.0, p.count_log, j >= p.counted && j < p.counted_end);
        scores[j] = s;
        top = max(top, s);
    }
    sums[lane].x = top;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) { sums[lane].x = max(sums[lane].x, sums[lane + stride].x); }
        workgroupBarrier();
    }
    top = sums[0].x;
    workgroupBarrier();
    var sum = 0.0;
    for (var j = lane; j < p.positions; j = j + 256u) {
        let e = exp(scores[j] - top);
        scores[j] = e;
        sum = sum + e;
    }
    sums[lane].x = sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) { sums[lane].x = sums[lane].x + sums[lane + stride].x; }
        workgroupBarrier();
    }
    sum = sums[0].x;
    workgroupBarrier();
    let eight = lane & 7u;
    let part = lane >> 3u;
    var lo = vec4<f32>(0.0);
    var hi = vec4<f32>(0.0);
    for (var j = part; j < p.positions; j = j + 32u) {
        let v = cross[j * 2u * eights + eights + h * 8u + eight];
        lo = lo + scores[j] * low(v);
        hi = hi + scores[j] * high(v);
    }
    sums[2u * lane] = lo;
    sums[2u * lane + 1u] = hi;
    workgroupBarrier();
    if (lane < 16u) {
        var v = vec4<f32>(0.0);
        for (var i = 0u; i < 32u; i = i + 1u) { v = v + sums[i * 16u + lane]; }
        out[b * (p.d >> 2u) + h * 16u + lane] = v / sum;
    }
}
