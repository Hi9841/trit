// y[b] = x[b] * W^T + bias for up to ROWS rows b (the beams of one decoder step).
// 8 output rows x 32 lanes/row (one warp per row, 256 threads/workgroup).
// Tiles k in chunks of CHUNK = 512 floats (128 vec4<f32> per row, 10 KB for 5 rows)
// loaded cooperatively into workgroup memory so every row shares one coalesced
// read of each weight vec4<u32> without saturating the L1 global load path.
//
// Group 0:
//   binding 0  storage read        x       [ROWS, k]
//   binding 1  storage read        codes   [n, k] int8, 16 in each vec4<u32>
//   binding 2  storage read        scales  [n, k >> shift]
//   binding 3  storage read_write  y       [ROWS, n]
//   binding 4  storage read        bias    [n]
//   binding 5  uniform             Params; flags: FLAG_BIAS, shift << 2, FLAG_ADD
//
// Dispatch: (ceil(n / 8), 1, 1). Always writes ROWS rows.

const ROWS: u32 = 5u;
const PARTS: u32 = 32u;
const OUT_ROWS: u32 = 8u;
const CHUNK_VEC4: u32 = 128u;
const FLAG_ADD: u32 = 256u;

struct Params { m: u32, n: u32, k: u32, flags: u32 }

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> codes: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> xs: array<vec4<f32>, 640>;
var<workgroup> parts: array<f32, 1280>;

@compute @workgroup_size(256)
fn gemv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let r = lane >> 5u;
    let part = lane & 31u;
    let row = wid.x * OUT_ROWS + r;
    let words = p.k >> 4u;
    let k4 = p.k >> 2u;
    let shift = (p.flags >> 2u) & 15u;
    let groups = p.k >> shift;
    let wbase = row * words;
    let sbase = row * groups;
    let off = 4u * part;
    var acc$ = 0.0;  //for 0..5

    for (var w0 = 0u; w0 < words; w0 = w0 + PARTS) {
        let c0 = w0 * 4u;
        let valid = min(CHUNK_VEC4, k4 - c0);
        if (lane < valid) {
            xs[$u * CHUNK_VEC4 + lane] = x[$u * k4 + c0 + lane];  //for 0..5
        }
        // Only load the second half of CHUNK_VEC4 when needed (no branch mismatch).
        workgroupBarrier();
        let w = w0 + part;
        if (row < p.n && w < words) {
            let word = codes[wbase + w];
            let scale = scales[sbase + ((w << 4u) >> shift)];
            let a = vec4<f32>(unpack4xI8(word.x));
            let b = vec4<f32>(unpack4xI8(word.y));
            let c = vec4<f32>(unpack4xI8(word.z));
            let d = vec4<f32>(unpack4xI8(word.w));
            let s$ = dot(a, xs[$u * CHUNK_VEC4 + off]) + dot(b, xs[$u * CHUNK_VEC4 + off + 1u]) + dot(c, xs[$u * CHUNK_VEC4 + off + 2u]) + dot(d, xs[$u * CHUNK_VEC4 + off + 3u]);  //for 0..5
            acc$ = fma(s$, scale, acc$);  //for 0..5
        }
        workgroupBarrier();
    }

    let pbase = r * PARTS + part;
    parts[($u * OUT_ROWS) * PARTS + pbase] = acc$;  //for 0..5
    workgroupBarrier();

    if (part < ROWS && row < p.n) {
        let base = (part * OUT_ROWS + r) * PARTS;
        var sum = 0.0;
        for (var i = 0u; i < PARTS; i = i + 1u) {
            sum = sum + parts[base + i];
        }
        if ((p.flags & FLAG_BIAS) != 0u) { sum = sum + bias[row]; }
        let at = part * p.n + row;
        if ((p.flags & FLAG_ADD) != 0u) { sum = sum + y[at]; }
        y[at] = sum;
    }
}
