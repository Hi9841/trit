// Each workgroup computes a square of 32 or 64 outputs per side.
// Eight rows of lanes each cover two columns per lane. This gives four
// lanes per tile row, so both tile sizes load a full 64-value step in
// one pass. Adjacent lanes write adjacent columns in each half.
// Edge lanes duplicate the last valid row or column. Store discards
// their results. Ops::takes requires whole 64-value steps.
// See verification/Int8Gpu.lean for the indexing and packed dot products.

struct Params { m: u32, n: u32, k: u32, flags: u32 }

@group(0) @binding(0) var<storage, read> xq: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> codes: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

const ROWS: u32 = TILE_SIDEu;
const COLS: u32 = ROWS / 2u;

// A fifth vec4 separates consecutive 64-byte rows in shared memory.
var<workgroup> tx: array<vec4<u32>, 5u * ROWS>;
var<workgroup> tw: array<vec4<u32>, 5u * ROWS>;
var<workgroup> sx: array<f32, 2u * ROWS>;
var<workgroup> sw: array<f32, 2u * ROWS>;

fn dots(a: vec4<u32>, b: vec4<u32>, c: vec4<u32>, d: vec4<u32>) -> i32 {
    return dot4I8Packed(a.x, c.x) + dot4I8Packed(a.y, c.y) + dot4I8Packed(a.z, c.z) + dot4I8Packed(a.w, c.w)
        + dot4I8Packed(b.x, d.x) + dot4I8Packed(b.y, d.y) + dot4I8Packed(b.z, d.z) + dot4I8Packed(b.w, d.w);
}

// One group of 32 activations against two columns.
fn products(
    r: u32, g: u32, s: vec2<f32>,
    w0: vec4<u32>, v0: vec4<u32>, w1: vec4<u32>, v1: vec4<u32>,
) -> vec2<f32> {
    let x = tx[5u * r + 2u * g];
    let u = tx[5u * r + 2u * g + 1u];
    return sx[2u * r + g] * s * vec2<f32>(vec2<i32>(
        dots(x, u, w0, v0), dots(x, u, w1, v1)));
}

@compute @workgroup_size(COLS, 8)
fn gemm_int8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row0 = wid.y * ROWS;
    let col0 = wid.x * ROWS;
    let shift = (p.flags >> 2u) & 15u;
    let groups = p.k >> shift;
    let x_groups = p.k >> 5u;
    let line = lane >> 2u;
    let part = lane & 3u;
    let row = min(row0 + line, p.m - 1u);
    let column = min(col0 + line, p.n - 1u);
    let c = vec2<u32>(lid.x, lid.x + COLS);
    let r$ = lid.y + 8u * $u;  //for 0..PER_LANE
    var a$ = vec2<f32>(0.0);  //for 0..PER_LANE

    for (var k = 0u; k < p.k; k += 64u) {
        let offset = (k >> 4u) + part;
        tx[5u * line + part] = xq[row * (p.k >> 4u) + offset];
        tw[5u * line + part] = codes[column * (p.k >> 4u) + offset];
        if (lane < 2u * ROWS) {
            let half = lane >> 1u;
            let side = lane & 1u;
            let xr = min(row0 + half, p.m - 1u);
            let wc = min(col0 + half, p.n - 1u);
            sx[lane] = xs[xr * x_groups + (k >> 5u) + side];
            sw[lane] = scales[wc * groups + ((k + 32u * side) >> shift)];
        }
        workgroupBarrier();
        // Written out: with a loop over `g` the sums are in memory.
        {
            let w$ = tw[5u * c[$] + 0u];  //for 0..2
            let v$ = tw[5u * c[$] + 1u];  //for 0..2
            let s = vec2<f32>(sw[2u * c.x], sw[2u * c.y]);
            a$ = a$ + products(r$, 0u, s, w0, v0, w1, v1);  //for 0..PER_LANE
        }
        {
            let w$ = tw[5u * c[$] + 2u];  //for 0..2
            let v$ = tw[5u * c[$] + 3u];  //for 0..2
            let s = vec2<f32>(sw[2u * c.x + 1u], sw[2u * c.y + 1u]);
            a$ = a$ + products(r$, 1u, s, w0, v0, w1, v1);  //for 0..PER_LANE
        }
        workgroupBarrier();
    }
    var b = vec2<f32>(0.0);
    let col = c + col0;
    if ((p.flags & FLAG_BIAS) != 0u) {
        if (col[$] < p.n) { b[$] = bias[col[$]]; }  //for 0..2
    }
    store(row0 + r$, col, a$ + b);  //for 0..PER_LANE
}

fn store(row: u32, col: vec2<u32>, sum: vec2<f32>) {
    if (row >= p.m) { return; }
    let at = row * p.n;
    let v = select(sum, max(sum, vec2<f32>(0.0)), (p.flags & FLAG_RELU) != 0u);
    if (col[$] < p.n) { y[at + col[$]] = v[$]; }  //for 0..2
}
