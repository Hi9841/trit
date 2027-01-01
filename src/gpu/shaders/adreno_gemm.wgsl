// Adreno 750: a 32 by 32 tile with no shared memory or workgroup barriers.
// Each lane keeps two columns of weights and eight sums per column in registers.
// Edge lanes duplicate the last valid input. Only valid outputs are stored.
struct Params { m: u32, n: u32, k: u32, flags: u32 }

@group(0) @binding(0) var<storage, read> xq: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> codes: array<WEIGHT>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

fn dots(a: vec4<u32>, b: vec4<u32>, c: vec4<u32>, d: vec4<u32>) -> i32 {
    return dot4I8Packed(a.x, c.x) + dot4I8Packed(a.y, c.y) + dot4I8Packed(a.z, c.z) + dot4I8Packed(a.w, c.w)
        + dot4I8Packed(b.x, d.x) + dot4I8Packed(b.y, d.y) + dot4I8Packed(b.z, d.z) + dot4I8Packed(b.w, d.w);
}

@compute @workgroup_size(16, 4)
fn gemm_int8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.y * 32u + lid.y;
    let col = wid.x * 32u + lid.x;
    let shift = SHIFT;
    let groups = p.k >> shift;
    let stride = p.k >> 5u;
    let c$ = min(col + 16u * $u, p.n - 1u);  //for 0..2
    let r$ = min(row + 4u * $u, p.m - 1u);  //for 0..8
    var acc$ = vec2<f32>(0.0);  //for 0..8

    for (var k = 0u; k < stride; k += 1u) {
        let iw$ = 2u * (c$ * stride + k);  //for 0..2
        let w$ = weights(codes[iw$]);  //for 0..2
        let v$ = weights(codes[iw$ + 1u]);  //for 0..2
        let sw$ = scales[c$ * groups + ((k << 5u) >> shift)];  //for 0..2
        let sw = vec2<f32>(sw0, sw1);
        acc$ += product(r$ * stride + k, w0, v0, w1, v1, sw);  //for 0..8
    }

    var b = vec2<f32>(0.0);
    if ((p.flags & FLAG_BIAS) != 0u) {
        b = vec2<f32>(bias[c0], bias[c1]);
    }
    store(row + 4u * $u, col, acc$ + b);  //for 0..8
}

fn product(j: u32, w0: vec4<u32>, v0: vec4<u32>, w1: vec4<u32>, v1: vec4<u32>, sw: vec2<f32>) -> vec2<f32> {
    let a = xq[2u * j];
    let b = xq[2u * j + 1u];
    return xs[j] * sw * vec2<f32>(vec2<i32>(dots(a, b, w0, v0), dots(a, b, w1, v1)));
}

fn store(row: u32, col: u32, sum: vec2<f32>) {
    if (row >= p.m) { return; }
    let at = row * p.n + col;
    let v = select(sum, max(sum, vec2<f32>(0.0)), (p.flags & FLAG_RELU) != 0u);
    if (col < p.n) { y[at] = v.x; }
    if (col + 16u < p.n) { y[at + 16u] = v.y; }
}

fn weights(word: WEIGHT) -> vec4<u32> {
    READ_CODE
}
