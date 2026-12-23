// y = x * W^T + bias with int8 activations and int8 weights, 32x32 tile.
// Stride-5 tx/tw padding (0 shared-memory bank conflicts) + row-by-row x loads (-24 live regs).
// 64 threads (8x8), 4x4 outputs/thread, BK = 64, 5.6 KB workgroup memory.

struct Params { m: u32, n: u32, k: u32, flags: u32 }

@group(0) @binding(0) var<storage, read> xq: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> codes: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

var<workgroup> tx: array<vec4<u32>, 160>;
var<workgroup> tw: array<vec4<u32>, 160>;
var<workgroup> sx: array<f32, 64>;
var<workgroup> sw: array<f32, 64>;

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

@compute @workgroup_size(8, 8)
fn gemm_int8_32(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row0 = wid.y * 32u;
    let col0 = wid.x * 32u;
    let shift = (p.flags >> 2u) & 15u;
    let groups = p.k >> shift;
    let x_groups = p.k >> 5u;
    let line0 = lane >> 2u;
    let line1 = line0 + 16u;
    let part = lane & 3u;
    let dst0 = 5u * line0 + part;
    let dst1 = 5u * line1 + part;
    let half = lane >> 1u;
    let sbit = lane & 1u;
    let r0 = lid.y + 0u;
    let c0 = lid.x + 0u;
    let r1 = lid.y + 8u;
    let c1 = lid.x + 8u;
    let r2 = lid.y + 16u;
    let c2 = lid.x + 16u;
    let r3 = lid.y + 24u;
    let c3 = lid.x + 24u;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);

    var vx0 = read_x(row0 + line0, part, 0u);
    var vx1 = read_x(row0 + line1, part, 0u);
    var vw0 = read_w(col0 + line0, part, 0u);
    var vw1 = read_w(col0 + line1, part, 0u);
    var fx = read_sx(row0 + half, sbit, 0u, x_groups);
    var fw = read_sw(col0 + half, (32u * sbit) >> shift, 0u, groups);

    for (var k = 0u; k < p.k; k = k + 64u) {
        tx[dst0] = vx0;
        tx[dst1] = vx1;
        tw[dst0] = vw0;
        tw[dst1] = vw1;
        sx[lane] = fx;
        sw[lane] = fw;
        workgroupBarrier();

        let next = k + 64u;
        vx0 = read_x(row0 + line0, part, next);
        vx1 = read_x(row0 + line1, part, next);
        vw0 = read_w(col0 + line0, part, next);
        vw1 = read_w(col0 + line1, part, next);
        fx = read_sx(row0 + half, (next >> 5u) + sbit, next, x_groups);
        fw = read_sw(col0 + half, (next + 32u * sbit) >> shift, next, groups);

        {
            let w0 = tw[5u * c0];
            let v0 = tw[5u * c0 + 1u];
            let w1 = tw[5u * c1];
            let v1 = tw[5u * c1 + 1u];
            let w2 = tw[5u * c2];
            let v2 = tw[5u * c2 + 1u];
            let w3 = tw[5u * c3];
            let v3 = tw[5u * c3 + 1u];
            let s = vec4<f32>(sw[2u * c0], sw[2u * c1], sw[2u * c2], sw[2u * c3]);
            {
                let x = tx[5u * r0];
                let u = tx[5u * r0 + 1u];
                a0 = a0 + sx[2u * r0] * s * vec4<f32>(vec4<i32>(
                    dots(x, u, w0, v0), dots(x, u, w1, v1), dots(x, u, w2, v2), dots(x, u, w3, v3)));
            }
            {
                let x = tx[5u * r1];
                let u = tx[5u * r1 + 1u];
                a1 = a1 + sx[2u * r1] * s * vec4<f32>(vec4<i32>(
                    dots(x, u, w0, v0), dots(x, u, w1, v1), dots(x, u, w2, v2), dots(x, u, w3, v3)));
            }
            {
                let x = tx[5u * r2];
                let u = tx[5u * r2 + 1u];
                a2 = a2 + sx[2u * r2] * s * vec4<f32>(vec4<i32>(
                    dots(x, u, w0, v0), dots(x, u, w1, v1), dots(x, u, w2, v2), dots(x, u, w3, v3)));
            }
            {
                let x = tx[5u * r3];
                let u = tx[5u * r3 + 1u];
                a3 = a3 + sx[2u * r3] * s * vec4<f32>(vec4<i32>(
                    dots(x, u, w0, v0), dots(x, u, w1, v1), dots(x, u, w2, v2), dots(x, u, w3, v3)));
            }
        }
        {
            let w0 = tw[5u * c0 + 2u];
            let v0 = tw[5u * c0 + 3u];
            let w1 = tw[5u * c1 + 2u];
            let v1 = tw[5u * c1 + 3u];
            let w2 = tw[5u * c2 + 2u];
            let v2 = tw[5u * c2 + 3u];
            let w3 = tw[5u * c3 + 2u];
            let v3 = tw[5u * c3 + 3u];
            let s = vec4<f32>(sw[2u * c0 + 1u], sw[2u * c1 + 1u], sw[2u * c2 + 1u], sw[2u * c3 + 1u]);
            {
                let x = tx[5u * r0 + 2u];
                let u = tx[5u * r0 + 3u];
                a0 = a0 + sx[2u * r0 + 1u] * s * vec4<f32>(vec4<i32>(
                    dots(x, u, w0, v0), dots(x, u, w1, v1), dots(x, u, w2, v2), dots(x, u, w3, v3)));
            }
            {
                let x = tx[5u * r1 + 2u];
                let u = tx[5u * r1 + 3u];
                a1 = a1 + sx[2u * r1 + 1u] * s * vec4<f32>(vec4<i32>(
                    dots(x, u, w0, v0), dots(x, u, w1, v1), dots(x, u, w2, v2), dots(x, u, w3, v3)));
            }
            {
                let x = tx[5u * r2 + 2u];
                let u = tx[5u * r2 + 3u];
                a2 = a2 + sx[2u * r2 + 1u] * s * vec4<f32>(vec4<i32>(
                    dots(x, u, w0, v0), dots(x, u, w1, v1), dots(x, u, w2, v2), dots(x, u, w3, v3)));
            }
            {
                let x = tx[5u * r3 + 2u];
                let u = tx[5u * r3 + 3u];
                a3 = a3 + sx[2u * r3 + 1u] * s * vec4<f32>(vec4<i32>(
                    dots(x, u, w0, v0), dots(x, u, w1, v1), dots(x, u, w2, v2), dots(x, u, w3, v3)));
            }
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
