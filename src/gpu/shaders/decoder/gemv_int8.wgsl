// y[b] = x[b] * W^T + bias for up to ROWS rows b (the beams of one decoder step).
// A step reads all weights for a few rows, so a tile for many rows would idle.
// 16 output rows and 16 parts of k run side by side, then a sum over the parts.
//
// Group 0:
//   binding 0  storage read        x       [ROWS, k]
//   binding 1  storage read        codes   [n, k] int8, 16 in each vec4<u32>
//   binding 2  storage read        scales  [n, k >> shift]
//   binding 3  storage read_write  y       [ROWS, n]
//   binding 4  storage read        bias    [n]
//   binding 5  uniform             Params; flags: FLAG_BIAS, shift << 2, FLAG_ADD
//
// Dispatch: (ceil(n / 16), 1, 1). Always writes ROWS rows.

const ROWS: u32 = 5u;
const PARTS: u32 = 16u;
const FLAG_ADD: u32 = 256u;

struct Params { m: u32, n: u32, k: u32, flags: u32 }

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> codes: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> parts: array<f32, 1280>;

fn unpack(word: u32) -> vec4<f32> {
    let s = bitcast<i32>(word);
    return vec4<f32>(
        f32(extractBits(s, 0u, 8u)), f32(extractBits(s, 8u, 8u)),
        f32(extractBits(s, 16u, 8u)), f32(extractBits(s, 24u, 8u)),
    );
}

@compute @workgroup_size(256)
fn gemv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let r = lane >> 4u;
    let part = lane & 15u;
    let row = wid.x * 16u + r;
    let words = p.k >> 4u;
    let shift = (p.flags >> 2u) & 15u;
    let groups = p.k >> shift;
    var acc = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    if (row < p.n) {
        for (var w = part; w < words; w = w + PARTS) {
            let word = codes[row * words + w];
            let scale = scales[row * groups + ((w << 4u) >> shift)];
            let a = unpack(word.x) * scale;
            let b = unpack(word.y) * scale;
            let c = unpack(word.z) * scale;
            let d = unpack(word.w) * scale;
            for (var i = 0u; i < ROWS; i = i + 1u) {
                let at = 4u * (i * words + w);
                acc[i] = acc[i] + dot(a, x[at]) + dot(b, x[at + 1u]) + dot(c, x[at + 2u]) + dot(d, x[at + 3u]);
            }
        }
    }
    for (var i = 0u; i < ROWS; i = i + 1u) {
        parts[(i * 16u + r) * 16u + part] = acc[i];
    }
    workgroupBarrier();
    if (part < ROWS && row < p.n) {
        var sum = 0.0;
        for (var i = 0u; i < PARTS; i = i + 1u) {
            sum = sum + parts[(part * 16u + r) * 16u + i];
        }
        if ((p.flags & FLAG_BIAS) != 0u) { sum = sum + bias[row]; }
        let at = part * p.n + row;
        if ((p.flags & FLAG_ADD) != 0u) { sum = sum + y[at]; }
        y[at] = sum;
    }
}
