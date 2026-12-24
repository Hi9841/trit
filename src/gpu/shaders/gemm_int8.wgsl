// y = x * W^T + bias with int8 activations and int8 weights, a tile of
// 4 * SIDE rows and as many columns in a workgroup of SIDE * SIDE lanes. A lane
// has 4 x 4 of the outputs. `Ops::build` sets SIDE: 16, or 8 for a product that
// would give the GPU too few workgroups.
//
// `verification/Int8Gpu.lean` proves that a sum of 32 products is a whole number
// that an f32 holds, so it is the one of the CPU, and that all places are in
// bounds. A row takes 5 places of 16 bytes for its 4: rows that the lanes of a
// step read together are then in different banks.

struct Params { m: u32, n: u32, k: u32, flags: u32 }

@group(0) @binding(0) var<storage, read> xq: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> codes: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

const ROWS: u32 = 4u * SIDE;
/// Lines of 64 values that all lanes load together, a quarter of one each.
const LINES: u32 = SIDE * SIDE / 4u;
/// Each lane has one of the scales. The compiler does not find that out: with a
/// test of the lane, Parakeet took 1.2 times as long.
const ALL_LANES: bool = SIDE * SIDE == 2u * ROWS;

var<workgroup> tx: array<vec4<u32>, 5u * ROWS>;
var<workgroup> tw: array<vec4<u32>, 5u * ROWS>;
var<workgroup> sx: array<f32, 2u * ROWS>;
var<workgroup> sw: array<f32, 2u * ROWS>;

fn dots(a: vec4<u32>, b: vec4<u32>, c: vec4<u32>, d: vec4<u32>) -> i32 {
    return dot4I8Packed(a.x, c.x) + dot4I8Packed(a.y, c.y) + dot4I8Packed(a.z, c.z) + dot4I8Packed(a.w, c.w)
        + dot4I8Packed(b.x, d.x) + dot4I8Packed(b.y, d.y) + dot4I8Packed(b.z, d.z) + dot4I8Packed(b.w, d.w);
}

fn read_x(row: u32, part: u32, k: u32) -> vec4<u32> {
    if (row < p.m && k < p.k) { return xq[row * (p.k >> 4u) + (k >> 4u) + part]; }
    return vec4<u32>(0u);
}
fn read_w(col: u32, part: u32, k: u32) -> vec4<u32> {
    if (col < p.n && k < p.k) { return codes[col * (p.k >> 4u) + (k >> 4u) + part]; }
    return vec4<u32>(0u);
}
fn read_sx(row: u32, group: u32, k: u32, groups: u32) -> f32 {
    if (row < p.m && k < p.k) { return xs[row * groups + group]; }
    return 0.0;
}
fn read_sw(col: u32, group: u32, k: u32, groups: u32) -> f32 {
    if (col < p.n && k < p.k) { return scales[col * groups + group]; }
    return 0.0;
}

/// Half `g` of 64 values of row `r` times those of four columns.
fn products(
    r: u32, g: u32, s: vec4<f32>,
    w0: vec4<u32>, v0: vec4<u32>, w1: vec4<u32>, v1: vec4<u32>,
    w2: vec4<u32>, v2: vec4<u32>, w3: vec4<u32>, v3: vec4<u32>,
) -> vec4<f32> {
    let x = tx[5u * r + 2u * g];
    let u = tx[5u * r + 2u * g + 1u];
    return sx[2u * r + g] * s * vec4<f32>(vec4<i32>(
        dots(x, u, w0, v0), dots(x, u, w1, v1), dots(x, u, w2, v2), dots(x, u, w3, v3)));
}

@compute @workgroup_size(SIDE, SIDE)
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
    let half = lane >> 1u;
    let side = lane & 1u;
    let r = vec4<u32>(0u, 1u, 2u, 3u) * SIDE + lid.y;
    let c = vec4<u32>(0u, 1u, 2u, 3u) * SIDE + lid.x;
    var a$ = vec4<f32>(0.0);  //for 0..4
    var vx = read_x(row0 + line, part, 0u);
    var vw = read_w(col0 + line, part, 0u);
    var ux = vec4<u32>(0u);
    var uw = vec4<u32>(0u);
    if (LINES < ROWS) {
        ux = read_x(row0 + LINES + line, part, 0u);
        uw = read_w(col0 + LINES + line, part, 0u);
    }
    var fx = 0.0;
    var fw = 0.0;
    if (ALL_LANES || lane < 2u * ROWS) {
        fx = read_sx(row0 + half, side, 0u, x_groups);
        fw = read_sw(col0 + half, (32u * side) >> shift, 0u, groups);
    }
    for (var k = 0u; k < p.k; k = k + 64u) {
        tx[5u * line + part] = vx;
        tw[5u * line + part] = vw;
        if (LINES < ROWS) {
            tx[5u * (LINES + line) + part] = ux;
            tw[5u * (LINES + line) + part] = uw;
        }
        if (ALL_LANES || lane < 2u * ROWS) {
            sx[lane] = fx;
            sw[lane] = fw;
        }
        workgroupBarrier();
        // The next values are on their way while the lanes multiply.
        let next = k + 64u;
        vx = read_x(row0 + line, part, next);
        vw = read_w(col0 + line, part, next);
        if (LINES < ROWS) {
            ux = read_x(row0 + LINES + line, part, next);
            uw = read_w(col0 + LINES + line, part, next);
        }
        if (ALL_LANES || lane < 2u * ROWS) {
            fx = read_sx(row0 + half, (next >> 5u) + side, next, x_groups);
            fw = read_sw(col0 + half, (next + 32u * side) >> shift, next, groups);
        }
        // Written out: with a loop over `g` the four sums are in memory.
        {
            let w$ = tw[5u * c[$] + 0u];  //for 0..4
            let v$ = tw[5u * c[$] + 1u];  //for 0..4
            let s = vec4<f32>(sw[2u * c.x], sw[2u * c.y], sw[2u * c.z], sw[2u * c.w]);
            a$ = a$ + products(r[$], 0u, s, w0, v0, w1, v1, w2, v2, w3, v3);  //for 0..4
        }
        {
            let w$ = tw[5u * c[$] + 2u];  //for 0..4
            let v$ = tw[5u * c[$] + 3u];  //for 0..4
            let s = vec4<f32>(sw[2u * c.x + 1u], sw[2u * c.y + 1u], sw[2u * c.z + 1u], sw[2u * c.w + 1u]);
            a$ = a$ + products(r[$], 1u, s, w0, v0, w1, v1, w2, v2, w3, v3);  //for 0..4
        }
        workgroupBarrier();
    }
    var b = vec4<f32>(0.0);
    let col = c + col0;
    if ((p.flags & FLAG_BIAS) != 0u) {
        if (col[$] < p.n) { b[$] = bias[col[$]]; }  //for 0..4
    }
    store(row0 + r[$], col, a$ + b);  //for 0..4
}

fn store(row: u32, col: vec4<u32>, sum: vec4<f32>) {
    if (row >= p.m) { return; }
    let at = row * p.n;
    let v = select(sum, max(sum, vec4<f32>(0.0)), (p.flags & FLAG_RELU) != 0u);
    if (col[$] < p.n) { y[at + col[$]] = v[$]; }  //for 0..4
}
