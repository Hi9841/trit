// y = x * W^T + bias with int8 activations and int8 weights.
//
// `dot4I8Packed` is one instruction for four products on the GPUs of the last
// years (Vulkan 1.3 has it on every device), and the int8 activations are a
// quarter of the bytes that the f32 product reads for each tile of columns.
// The f32 product (`tiled_vec4.wgsl`) was bound by these reads.
//
//   binding 0  storage read        xq      [m, k] int8, 16 in each vec4<u32>
//   binding 1  storage read        xs      [m, k >> shift]
//   binding 2  storage read        codes   [n, k] int8
//   binding 3  storage read        scales  [n, k >> shift]
//   binding 4  storage read_write  y       [m, n]
//   binding 5  storage read        bias    [n]
//   binding 6  uniform             Params; flags: FLAG_BIAS, FLAG_RELU, shift << 2
//
// Each invocation reads its part of the next 64 values before it adds up these,
// so the reads of storage run at the same time as the products.
//
// A workgroup gives 64 rows by 64 columns, 4 by 4 for each invocation, and
// reads 64 values of k at a time (two groups of 32, or half a group of 128).
// Dispatch: (ceil(n / 64), ceil(m / 64), 1). Workgroup memory: 9 KB.

struct Params { m: u32, n: u32, k: u32, flags: u32 }

@group(0) @binding(0) var<storage, read> xq: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> codes: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

var<workgroup> tx: array<vec4<u32>, 256>;
var<workgroup> tw: array<vec4<u32>, 256>;
var<workgroup> sx: array<f32, 128>;
var<workgroup> sw: array<f32, 128>;

// The products of 32 values.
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

@compute @workgroup_size(16, 16)
fn gemm_int8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row0 = wid.y * 64u;
    let col0 = wid.x * 64u;
    let words = p.k >> 4u;
    let shift = (p.flags >> 2u) & 15u;
    let groups = p.k >> shift;
    let line = lane >> 2u;
    let half = lane >> 1u;
    let r0 = lid.y + 0u;
    let c0 = lid.x + 0u;
    let r1 = lid.y + 16u;
    let c1 = lid.x + 16u;
    let r2 = lid.y + 32u;
    let c2 = lid.x + 32u;
    let r3 = lid.y + 48u;
    let c3 = lid.x + 48u;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    var vx: vec4<u32>;
    var vw: vec4<u32>;
    var fx: f32;
    var fw: f32;
    vx = read_x(row0 + line, lane & 3u, 0u);
    vw = read_w(col0 + line, lane & 3u, 0u);
    if (lane < 128u) {
        fx = read_sx(row0 + half, (32u * (lane & 1u)) >> shift, 0u, groups);
        fw = read_sw(col0 + half, (32u * (lane & 1u)) >> shift, 0u, groups);
    }
    for (var k = 0u; k < p.k; k = k + 64u) {
        tx[lane] = vx;
        tw[lane] = vw;
        if (lane < 128u) {
            sx[lane] = fx;
            sw[lane] = fw;
        }
        workgroupBarrier();
        let next = k + 64u;
        vx = read_x(row0 + line, lane & 3u, next);
        vw = read_w(col0 + line, lane & 3u, next);
        if (lane < 128u) {
            fx = read_sx(row0 + half, (next + 32u * (lane & 1u)) >> shift, next, groups);
            fw = read_sw(col0 + half, (next + 32u * (lane & 1u)) >> shift, next, groups);
        }
        // The two groups of 32, written out: 6 % less time than with a loop.
        {
            let x0 = tx[4u * r0];
            let u0 = tx[4u * r0 + 1u];
            let x1 = tx[4u * r1];
            let u1 = tx[4u * r1 + 1u];
            let x2 = tx[4u * r2];
            let u2 = tx[4u * r2 + 1u];
            let x3 = tx[4u * r3];
            let u3 = tx[4u * r3 + 1u];
            let w0 = tw[4u * c0];
            let v0 = tw[4u * c0 + 1u];
            let w1 = tw[4u * c1];
            let v1 = tw[4u * c1 + 1u];
            let w2 = tw[4u * c2];
            let v2 = tw[4u * c2 + 1u];
            let w3 = tw[4u * c3];
            let v3 = tw[4u * c3 + 1u];
            let s = vec4<f32>(sw[2u * c0], sw[2u * c1], sw[2u * c2], sw[2u * c3]);
            a0 = a0 + sx[2u * r0] * s * vec4<f32>(vec4<i32>(
                dots(x0, u0, w0, v0), dots(x0, u0, w1, v1), dots(x0, u0, w2, v2), dots(x0, u0, w3, v3)));
            a1 = a1 + sx[2u * r1] * s * vec4<f32>(vec4<i32>(
                dots(x1, u1, w0, v0), dots(x1, u1, w1, v1), dots(x1, u1, w2, v2), dots(x1, u1, w3, v3)));
            a2 = a2 + sx[2u * r2] * s * vec4<f32>(vec4<i32>(
                dots(x2, u2, w0, v0), dots(x2, u2, w1, v1), dots(x2, u2, w2, v2), dots(x2, u2, w3, v3)));
            a3 = a3 + sx[2u * r3] * s * vec4<f32>(vec4<i32>(
                dots(x3, u3, w0, v0), dots(x3, u3, w1, v1), dots(x3, u3, w2, v2), dots(x3, u3, w3, v3)));
        }
        {
            let x0 = tx[4u * r0 + 2u];
            let u0 = tx[4u * r0 + 3u];
            let x1 = tx[4u * r1 + 2u];
            let u1 = tx[4u * r1 + 3u];
            let x2 = tx[4u * r2 + 2u];
            let u2 = tx[4u * r2 + 3u];
            let x3 = tx[4u * r3 + 2u];
            let u3 = tx[4u * r3 + 3u];
            let w0 = tw[4u * c0 + 2u];
            let v0 = tw[4u * c0 + 3u];
            let w1 = tw[4u * c1 + 2u];
            let v1 = tw[4u * c1 + 3u];
            let w2 = tw[4u * c2 + 2u];
            let v2 = tw[4u * c2 + 3u];
            let w3 = tw[4u * c3 + 2u];
            let v3 = tw[4u * c3 + 3u];
            let s = vec4<f32>(sw[2u * c0 + 1u], sw[2u * c1 + 1u], sw[2u * c2 + 1u], sw[2u * c3 + 1u]);
            a0 = a0 + sx[2u * r0 + 1u] * s * vec4<f32>(vec4<i32>(
                dots(x0, u0, w0, v0), dots(x0, u0, w1, v1), dots(x0, u0, w2, v2), dots(x0, u0, w3, v3)));
            a1 = a1 + sx[2u * r1 + 1u] * s * vec4<f32>(vec4<i32>(
                dots(x1, u1, w0, v0), dots(x1, u1, w1, v1), dots(x1, u1, w2, v2), dots(x1, u1, w3, v3)));
            a2 = a2 + sx[2u * r2 + 1u] * s * vec4<f32>(vec4<i32>(
                dots(x2, u2, w0, v0), dots(x2, u2, w1, v1), dots(x2, u2, w2, v2), dots(x2, u2, w3, v3)));
            a3 = a3 + sx[2u * r3 + 1u] * s * vec4<f32>(vec4<i32>(
                dots(x3, u3, w0, v0), dots(x3, u3, w1, v1), dots(x3, u3, w2, v2), dots(x3, u3, w3, v3)));
        }
        workgroupBarrier();
    }
    var b = vec4<f32>(0.0);
    let col = vec4<u32>(c0, c1, c2, c3) + col0;
    if ((p.flags & FLAG_BIAS) != 0u) {
        if (col.x < p.n) { b.x = bias[col.x]; }
        if (col.y < p.n) { b.y = bias[col.y]; }
        if (col.z < p.n) { b.z = bias[col.z]; }
        if (col.w < p.n) { b.w = bias[col.w]; }
    }
    if (row0 + r0 < p.m) { store((row0 + r0) * p.n, col, a0 + b); }
    if (row0 + r1 < p.m) { store((row0 + r1) * p.n, col, a1 + b); }
    if (row0 + r2 < p.m) { store((row0 + r2) * p.n, col, a2 + b); }
    if (row0 + r3 < p.m) { store((row0 + r3) * p.n, col, a3 + b); }
}

fn store(at: u32, col: vec4<u32>, sum: vec4<f32>) {
    let v = select(sum, max(sum, vec4<f32>(0.0)), (p.flags & FLAG_RELU) != 0u);
    if (col.x < p.n) { y[at + col.x] = v.x; }
    if (col.y < p.n) { y[at + col.y] = v.y; }
    if (col.z < p.n) { y[at + col.z] = v.z; }
    if (col.w < p.n) { y[at + col.w] = v.w; }
}
