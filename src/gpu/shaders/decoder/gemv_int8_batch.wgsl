// Batched y[0..m, 0..n] = x[0..m, 0..k] * W^T + bias (+ y if FLAG_ADD)
// for arbitrary row counts m > 5 (multi-window decoder batches).
// 16 output rows x 16 lanes/row (256 threads), 8 input rows per workgroup y-slice.
// Workgroup memory: 8 * 64 * 16 + 4 * 16 * 16 * 4 = 8,192 + 4,096 = 12,288 bytes (< 16 KB).
// Dispatch: (ceil(n / 16), ceil(m / 8), 1).

const TM: u32 = 8u;
const PARTS: u32 = 16u;
const OUT_ROWS: u32 = 16u;
const CHUNK_VEC4: u32 = 64u;
const FLAG_ADD: u32 = 256u;

struct Params { m: u32, n: u32, k: u32, flags: u32 }

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> codes: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> xs: array<vec4<f32>, 512>;
var<workgroup> parts: array<f32, 1024>;

@compute @workgroup_size(256)
fn gemv_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let r = lane >> 4u;
    let part = lane & 15u;
    let row = wid.x * OUT_ROWS + r;
    let m0 = wid.y * TM;
    let words = p.k >> 4u;
    let k4 = p.k >> 2u;
    let shift = (p.flags >> 2u) & 15u;
    let groups = p.k >> shift;
    let wbase = row * words;
    let sbase = row * groups;
    let off = 4u * part;
    var acc$ = 0.0;  //for 0..8

    for (var w0 = 0u; w0 < words; w0 = w0 + PARTS) {
        let c0 = w0 * 4u;
        let valid = min(CHUNK_VEC4, k4 - c0);
        for (var i = lane; i < TM * valid; i = i + 256u) {
            let mr = i / valid;
            let mc = i % valid;
            let gm = m0 + mr;
            if (gm < p.m) {
                xs[mr * CHUNK_VEC4 + mc] = x[gm * k4 + c0 + mc];
            } else {
                xs[mr * CHUNK_VEC4 + mc] = vec4<f32>(0.0);
            }
        }
        workgroupBarrier();
        let w = w0 + part;
        if (row < p.n && w < words) {
            let word = codes[wbase + w];
            let scale = scales[sbase + ((w << 4u) >> shift)];
            let a = vec4<f32>(unpack4xI8(word.x));
            let b = vec4<f32>(unpack4xI8(word.y));
            let c = vec4<f32>(unpack4xI8(word.z));
            let d = vec4<f32>(unpack4xI8(word.w));
            let s$ = dot(a, xs[$u * CHUNK_VEC4 + off]) + dot(b, xs[$u * CHUNK_VEC4 + off + 1u]) + dot(c, xs[$u * CHUNK_VEC4 + off + 2u]) + dot(d, xs[$u * CHUNK_VEC4 + off + 3u]);  //for 0..8
            acc$ = fma(s$, scale, acc$);  //for 0..8
        }
        workgroupBarrier();
    }

    var bval = 0.0;
    if ((p.flags & FLAG_BIAS) != 0u && row < p.n) { bval = bias[row]; }
    let do_add = (p.flags & FLAG_ADD) != 0u;

    // Reduce in two halves of 4 rows to stay under 16 KB workgroup memory.
    let pbase = r * PARTS + part;
    parts[(0u * OUT_ROWS) * PARTS + pbase] = acc0;
    parts[(1u * OUT_ROWS) * PARTS + pbase] = acc1;
    parts[(2u * OUT_ROWS) * PARTS + pbase] = acc2;
    parts[(3u * OUT_ROWS) * PARTS + pbase] = acc3;
    workgroupBarrier();
    if (part < 4u && row < p.n && m0 + part < p.m) {
        let base = (part * OUT_ROWS + r) * PARTS;
        var sum = bval;
        for (var i = 0u; i < PARTS; i = i + 1u) { sum = sum + parts[base + i]; }
        let at = (m0 + part) * p.n + row;
        if (do_add) { sum = sum + y[at]; }
        y[at] = sum;
    }
    workgroupBarrier();
    parts[(0u * OUT_ROWS) * PARTS + pbase] = acc4;
    parts[(1u * OUT_ROWS) * PARTS + pbase] = acc5;
    parts[(2u * OUT_ROWS) * PARTS + pbase] = acc6;
    parts[(3u * OUT_ROWS) * PARTS + pbase] = acc7;
    workgroupBarrier();
    if (part < 4u && row < p.n && m0 + 4u + part < p.m) {
        let base = (part * OUT_ROWS + r) * PARTS;
        var sum = bval;
        for (var i = 0u; i < PARTS; i = i + 1u) { sum = sum + parts[base + i]; }
        let at = (m0 + 4u + part) * p.n + row;
        if (do_add) { sum = sum + y[at]; }
        y[at] = sum;
    }
}
