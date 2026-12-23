//ENABLE//
// Fast vectorized 32x32 GEMM (8x8 = 64 threads, 4x4 outputs/thread, pure fma()).
// Doubles workgroup count over 32x64 for small/medium M*N with identical BM=32
// weight reuse and 25% less workgroup storage (6.9 KB f16 / 9.2 KB f32).
const BM: u32 = 32u;
const BN: u32 = 32u;
const BK: u32 = 32u;
const PAD: u32 = 9u;

struct Params { m: u32, n: u32, k: u32, flags: u32 }

//BINDINGS//

var<workgroup> xs: array<vec4<f32>, 288>;
var<workgroup> ws: array<//WS_TYPE//, 288>;

//HELPERS//

fn mad4(acc: f32, a: vec4<f32>, b: vec4<f32>) -> f32 {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, acc))));
}

fn finish(value: f32, b: f32, has_bias: bool, has_relu: bool) -> f32 {
    var v = select(value, value + b, has_bias);
    return select(v, max(v, 0.0), has_relu);
}

@compute @workgroup_size(8, 8, 1)
fn gemm(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) linear: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tx = lid.x; let ty = lid.y;
    let row_base = wid.y * BM; let col_base = wid.x * BN;
    let r0 = ty; let r1 = ty + 8u; let r2 = ty + 16u; let r3 = ty + 24u;
    let c0 = tx; let c1 = tx + 8u; let c2 = tx + 16u; let c3 = tx + 24u;
    let xr0 = r0 * PAD; let xr1 = r1 * PAD; let xr2 = r2 * PAD; let xr3 = r3 * PAD;
    let wc0 = c0 * PAD; let wc1 = c1 * PAD; let wc2 = c2 * PAD; let wc3 = c3 * PAD;
    var a00 = 0.0; var a01 = 0.0; var a02 = 0.0; var a03 = 0.0;
    var a10 = 0.0; var a11 = 0.0; var a12 = 0.0; var a13 = 0.0;
    var a20 = 0.0; var a21 = 0.0; var a22 = 0.0; var a23 = 0.0;
    var a30 = 0.0; var a31 = 0.0; var a32 = 0.0; var a33 = 0.0;

    let k4_stride = p.k >> 2u;
    let local = linear >> 3u;
    let k4 = linear & 7u;
    let at0 = local * PAD + k4;
    let at1 = (local + 8u) * PAD + k4;
    let at2 = (local + 16u) * PAD + k4;
    let at3 = (local + 24u) * PAD + k4;
    let g_x0 = row_base + local;
    let g_x1 = row_base + local + 8u;
    let g_x2 = row_base + local + 16u;
    let g_x3 = row_base + local + 24u;

    //SETUP//

    let tiles = (k4_stride + 7u) / 8u;
    for (var tile = 0u; tile < tiles; tile = tile + 1u) {
        let gk4 = tile * 8u + k4;
        //LOAD_TILE//
        workgroupBarrier();
        for (var step = 0u; step < 8u; step = step + 1u) {
            let x0 = xs[xr0 + step]; let x1 = xs[xr1 + step];
            let x2 = xs[xr2 + step]; let x3 = xs[xr3 + step];
            let w0 = //WS_READ//(ws[wc0 + step]);
            let w1 = //WS_READ//(ws[wc1 + step]);
            let w2 = //WS_READ//(ws[wc2 + step]);
            let w3 = //WS_READ//(ws[wc3 + step]);
            a00 = mad4(a00, x0, w0); a01 = mad4(a01, x0, w1); a02 = mad4(a02, x0, w2); a03 = mad4(a03, x0, w3);
            a10 = mad4(a10, x1, w0); a11 = mad4(a11, x1, w1); a12 = mad4(a12, x1, w2); a13 = mad4(a13, x1, w3);
            a20 = mad4(a20, x2, w0); a21 = mad4(a21, x2, w1); a22 = mad4(a22, x2, w2); a23 = mad4(a23, x2, w3);
            a30 = mad4(a30, x3, w0); a31 = mad4(a31, x3, w1); a32 = mad4(a32, x3, w2); a33 = mad4(a33, x3, w3);
        }
        workgroupBarrier();
    }

    let has_bias = (p.flags & FLAG_BIAS) != 0u;
    let has_relu = (p.flags & FLAG_RELU) != 0u;
    let g_c0 = col_base + c0; let g_c1 = col_base + c1;
    let g_c2 = col_base + c2; let g_c3 = col_base + c3;
    var b0 = 0.0; var b1 = 0.0; var b2 = 0.0; var b3 = 0.0;
    if (has_bias) {
        if (g_c0 < p.n) { b0 = bias[g_c0]; }
        if (g_c1 < p.n) { b1 = bias[g_c1]; }
        if (g_c2 < p.n) { b2 = bias[g_c2]; }
        if (g_c3 < p.n) { b3 = bias[g_c3]; }
    }
    var rs = array<u32, 4>(row_base + r0, row_base + r1, row_base + r2, row_base + r3);
    var a0 = array<vec4<f32>, 4>(
        vec4<f32>(a00, a01, a02, a03),
        vec4<f32>(a10, a11, a12, a13),
        vec4<f32>(a20, a21, a22, a23),
        vec4<f32>(a30, a31, a32, a33),
    );
    for (var i = 0u; i < 4u; i = i + 1u) {
        if (rs[i] < p.m) {
            let base = rs[i] * p.n;
            let row_a = a0[i];
            if (g_c0 < p.n) { y[base + g_c0] = finish(row_a.x, b0, has_bias, has_relu); }
            if (g_c1 < p.n) { y[base + g_c1] = finish(row_a.y, b1, has_bias, has_relu); }
            if (g_c2 < p.n) { y[base + g_c2] = finish(row_a.z, b2, has_bias, has_relu); }
            if (g_c3 < p.n) { y[base + g_c3] = finish(row_a.w, b3, has_bias, has_relu); }
        }
    }
}
