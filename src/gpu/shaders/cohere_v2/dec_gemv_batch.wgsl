// Batched multi-window decoder GEMV for Cohere V2 (Q8_0 & F16, up to 12 windows).
// Reads every weight vec4<u32> ONCE across all active windows in the wave.
// 128 threads = 16 output rows/iter x 8 lanes/row (1 Q8_0 / 32-value group per lane).
// Tiles k in chunks of 8 groups (256 floats = 64 vec4<f32> = 1 KB per window).
// Workgroup storage: 12*64*16 + 128*4*2 + 12*4*2 + 16*8 + 8 = 13,544 bytes (< 16 KB).
// Dispatch: (ceil(n_out / (16 * iters)), 1, 1)

const MAX_W: u32 = 12u;
const STATE_STRIDE: u32 = 12u;
const CHUNK_VEC4: u32 = 64u;

struct Params {
    n_out: u32,
    k: u32,
    flags: u32,
    iters: u32,
    eps: f32,
    n_w: u32,
    num_groups: u32,
    pad0: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> norm_w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_data: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<storage, read> st: array<u32>;
@group(0) @binding(7) var<uniform> p: Params;

var<workgroup> xs: array<vec4<f32>, 768>;
var<workgroup> red: array<f32, 128>;
var<workgroup> red2: array<f32, 128>;
var<workgroup> inv_sh: array<f32, 12>;
var<workgroup> active_sh: array<u32, 12>;
var<workgroup> arg_v: array<f32, 16>;
var<workgroup> arg_i: array<u32, 16>;
var<workgroup> wg_any: u32;

fn whole(word: u32) -> vec4<f32> {
    return vec4<f32>(unpack4xI8(word));
}

fn q8_dot(w0: vec4<u32>, w1: vec4<u32>, sc: f32, xb: u32) -> f32 {
    var d = dot(whole(w0.x), xs[xb]);
    d = d + dot(whole(w0[$]), xs[xb + $u]);  //for 1..4
    d = d + dot(whole(w1[$]), xs[xb + 4u + $u]);  //for 0..4
    return sc * d;
}

fn f16_dot(w0: vec4<u32>, w1: vec4<u32>, w2: vec4<u32>, w3: vec4<u32>, xb: u32) -> f32 {
    var d = 0.0;
    d = add_half8(d, w0, xs[xb + 0u], xs[xb + 1u]);
    d = add_half8(d, w1, xs[xb + 2u], xs[xb + 3u]);
    d = add_half8(d, w2, xs[xb + 4u], xs[xb + 5u]);
    d = add_half8(d, w3, xs[xb + 6u], xs[xb + 7u]);
    return d;
}

@compute @workgroup_size(128, 1, 1)
fn dec_gemv_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (lid == 0u) {
        var any_active = 0u;
        let skip_prefill = (p.flags & 32u) != 0u;
        for (var w = 0u; w < MAX_W; w = w + 1u) {
            if (w < p.n_w) {
                let sbase = w * STATE_STRIDE;
                let done = st[sbase + 1u] != 0u;
                let skip = skip_prefill && (st[sbase] + 1u < st[sbase + 5u]);
                let act = select(1u, 0u, done || skip);
                active_sh[w] = act;
                any_active = any_active | act;
            } else {
                active_sh[w] = 0u;
            }
        }
        wg_any = any_active;
    }
    if (workgroupUniformLoad(&wg_any) == 0u) {
        return;
    }

    let k = p.k;
    let k4 = k >> 2u;
    let groups = k >> 5u;
    let do_norm = (p.flags & 1u) != 0u;
    let has_bias = (p.flags & 2u) != 0u;
    let epi = (p.flags >> 2u) & 3u;
    let is_q8 = (p.flags & 16u) != 0u;
    let is_gate = epi == 2u;
    let is_arg = epi == 3u;

    if (do_norm) {
        for (var w = 0u; w < p.n_w; w = w + 1u) {
            var ss: f32 = 0.0;
            if (active_sh[w] != 0u) {
                let xb = w * k4;
                for (var c = lid; c < k4; c = c + 128u) {
                    let v = x[xb + c];
                    ss = ss + dot(v, v);
                }
            }
            red[lid] = ss;
            workgroupBarrier();
            if (lid < $u) { red[lid] += red[lid + $u]; } workgroupBarrier();  //for 64 32 16 8 4 2
            if (lid == 0u) {
                inv_sh[w] = inverseSqrt((red[0] + red[1]) / f32(k) + p.eps);
            }
            workgroupBarrier();
        }
    }

    let row_local = lid >> 3u;
    let lane = lid & 7u;
    let x_lane_off = lane * 8u;
    let n_out = p.n_out;
    let nw = p.n_w;

    var best_v = array<f32, 12>(
        -3.40282347e+38, -3.40282347e+38, -3.40282347e+38, -3.40282347e+38,
        -3.40282347e+38, -3.40282347e+38, -3.40282347e+38, -3.40282347e+38,
        -3.40282347e+38, -3.40282347e+38, -3.40282347e+38, -3.40282347e+38,
    );
    var best_i = array<u32, 12>(
        NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE,
    );

    for (var it = 0u; it < p.iters; it = it + 1u) {
        let row = (wid.x * p.iters + it) * 16u + row_local;
        let row_ok = row < n_out;
        var b0 = 0.0;
        var b1 = 0.0;
        if (has_bias && row_ok) {
            b0 = bias[row];
            if (is_gate) { b1 = bias[row + n_out]; }
        }
        var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;
        var acc4 = 0.0; var acc5 = 0.0; var acc6 = 0.0; var acc7 = 0.0;
        var acc8 = 0.0; var acc9 = 0.0; var acc10 = 0.0; var acc11 = 0.0;
        var gac0 = 0.0; var gac1 = 0.0; var gac2 = 0.0; var gac3 = 0.0;
        var gac4 = 0.0; var gac5 = 0.0; var gac6 = 0.0; var gac7 = 0.0;
        var gac8 = 0.0; var gac9 = 0.0; var gac10 = 0.0; var gac11 = 0.0;

        for (var g0 = 0u; g0 < groups; g0 = g0 + 8u) {
            let c0 = g0 * 8u;
            let valid_c = min(CHUNK_VEC4, k4 - c0);
            for (var idx = lid; idx < nw * valid_c; idx = idx + 128u) {
                let w = idx / valid_c;
                let mc = idx % valid_c;
                if (active_sh[w] != 0u) {
                    var v = x[w * k4 + c0 + mc];
                    if (do_norm) { v = v * (inv_sh[w] * norm_w[c0 + mc]); }
                    xs[w * CHUNK_VEC4 + mc] = v;
                }
            }
            workgroupBarrier();

            let g = g0 + lane;
            if (row_ok && g < groups) {
                let at0 = row * groups + g;
                let at1 = (row + n_out) * groups + g;
                if (is_q8) {
                    let w0 = w_data[at0 * 2u];
                    let w1 = w_data[at0 * 2u + 1u];
                    let sc = scales[at0];
                    if (0u < nw && active_sh[0u] != 0u) { acc0 = acc0 + q8_dot(w0, w1, sc, 0u * CHUNK_VEC4 + x_lane_off); }
                    if (1u < nw && active_sh[1u] != 0u) { acc1 = acc1 + q8_dot(w0, w1, sc, 1u * CHUNK_VEC4 + x_lane_off); }
                    if (2u < nw && active_sh[2u] != 0u) { acc2 = acc2 + q8_dot(w0, w1, sc, 2u * CHUNK_VEC4 + x_lane_off); }
                    if (3u < nw && active_sh[3u] != 0u) { acc3 = acc3 + q8_dot(w0, w1, sc, 3u * CHUNK_VEC4 + x_lane_off); }
                    if (4u < nw && active_sh[4u] != 0u) { acc4 = acc4 + q8_dot(w0, w1, sc, 4u * CHUNK_VEC4 + x_lane_off); }
                    if (5u < nw && active_sh[5u] != 0u) { acc5 = acc5 + q8_dot(w0, w1, sc, 5u * CHUNK_VEC4 + x_lane_off); }
                    if (6u < nw && active_sh[6u] != 0u) { acc6 = acc6 + q8_dot(w0, w1, sc, 6u * CHUNK_VEC4 + x_lane_off); }
                    if (7u < nw && active_sh[7u] != 0u) { acc7 = acc7 + q8_dot(w0, w1, sc, 7u * CHUNK_VEC4 + x_lane_off); }
                    if (8u < nw && active_sh[8u] != 0u) { acc8 = acc8 + q8_dot(w0, w1, sc, 8u * CHUNK_VEC4 + x_lane_off); }
                    if (9u < nw && active_sh[9u] != 0u) { acc9 = acc9 + q8_dot(w0, w1, sc, 9u * CHUNK_VEC4 + x_lane_off); }
                    if (10u < nw && active_sh[10u] != 0u) { acc10 = acc10 + q8_dot(w0, w1, sc, 10u * CHUNK_VEC4 + x_lane_off); }
                    if (11u < nw && active_sh[11u] != 0u) { acc11 = acc11 + q8_dot(w0, w1, sc, 11u * CHUNK_VEC4 + x_lane_off); }
                    if (is_gate) {
                        let gw0 = w_data[at1 * 2u];
                        let gw1 = w_data[at1 * 2u + 1u];
                        let gsc = scales[at1];
                        if (0u < nw && active_sh[0u] != 0u) { gac0 = gac0 + q8_dot(gw0, gw1, gsc, 0u * CHUNK_VEC4 + x_lane_off); }
                        if (1u < nw && active_sh[1u] != 0u) { gac1 = gac1 + q8_dot(gw0, gw1, gsc, 1u * CHUNK_VEC4 + x_lane_off); }
                        if (2u < nw && active_sh[2u] != 0u) { gac2 = gac2 + q8_dot(gw0, gw1, gsc, 2u * CHUNK_VEC4 + x_lane_off); }
                        if (3u < nw && active_sh[3u] != 0u) { gac3 = gac3 + q8_dot(gw0, gw1, gsc, 3u * CHUNK_VEC4 + x_lane_off); }
                        if (4u < nw && active_sh[4u] != 0u) { gac4 = gac4 + q8_dot(gw0, gw1, gsc, 4u * CHUNK_VEC4 + x_lane_off); }
                        if (5u < nw && active_sh[5u] != 0u) { gac5 = gac5 + q8_dot(gw0, gw1, gsc, 5u * CHUNK_VEC4 + x_lane_off); }
                        if (6u < nw && active_sh[6u] != 0u) { gac6 = gac6 + q8_dot(gw0, gw1, gsc, 6u * CHUNK_VEC4 + x_lane_off); }
                        if (7u < nw && active_sh[7u] != 0u) { gac7 = gac7 + q8_dot(gw0, gw1, gsc, 7u * CHUNK_VEC4 + x_lane_off); }
                        if (8u < nw && active_sh[8u] != 0u) { gac8 = gac8 + q8_dot(gw0, gw1, gsc, 8u * CHUNK_VEC4 + x_lane_off); }
                        if (9u < nw && active_sh[9u] != 0u) { gac9 = gac9 + q8_dot(gw0, gw1, gsc, 9u * CHUNK_VEC4 + x_lane_off); }
                        if (10u < nw && active_sh[10u] != 0u) { gac10 = gac10 + q8_dot(gw0, gw1, gsc, 10u * CHUNK_VEC4 + x_lane_off); }
                        if (11u < nw && active_sh[11u] != 0u) { gac11 = gac11 + q8_dot(gw0, gw1, gsc, 11u * CHUNK_VEC4 + x_lane_off); }
                    }
                } else {
                    let h0 = w_data[at0 * 4u];
                    let h1 = w_data[at0 * 4u + 1u];
                    let h2 = w_data[at0 * 4u + 2u];
                    let h3 = w_data[at0 * 4u + 3u];
                    if (0u < nw && active_sh[0u] != 0u) { acc0 = acc0 + f16_dot(h0, h1, h2, h3, 0u * CHUNK_VEC4 + x_lane_off); }
                    if (1u < nw && active_sh[1u] != 0u) { acc1 = acc1 + f16_dot(h0, h1, h2, h3, 1u * CHUNK_VEC4 + x_lane_off); }
                    if (2u < nw && active_sh[2u] != 0u) { acc2 = acc2 + f16_dot(h0, h1, h2, h3, 2u * CHUNK_VEC4 + x_lane_off); }
                    if (3u < nw && active_sh[3u] != 0u) { acc3 = acc3 + f16_dot(h0, h1, h2, h3, 3u * CHUNK_VEC4 + x_lane_off); }
                    if (4u < nw && active_sh[4u] != 0u) { acc4 = acc4 + f16_dot(h0, h1, h2, h3, 4u * CHUNK_VEC4 + x_lane_off); }
                    if (5u < nw && active_sh[5u] != 0u) { acc5 = acc5 + f16_dot(h0, h1, h2, h3, 5u * CHUNK_VEC4 + x_lane_off); }
                    if (6u < nw && active_sh[6u] != 0u) { acc6 = acc6 + f16_dot(h0, h1, h2, h3, 6u * CHUNK_VEC4 + x_lane_off); }
                    if (7u < nw && active_sh[7u] != 0u) { acc7 = acc7 + f16_dot(h0, h1, h2, h3, 7u * CHUNK_VEC4 + x_lane_off); }
                    if (8u < nw && active_sh[8u] != 0u) { acc8 = acc8 + f16_dot(h0, h1, h2, h3, 8u * CHUNK_VEC4 + x_lane_off); }
                    if (9u < nw && active_sh[9u] != 0u) { acc9 = acc9 + f16_dot(h0, h1, h2, h3, 9u * CHUNK_VEC4 + x_lane_off); }
                    if (10u < nw && active_sh[10u] != 0u) { acc10 = acc10 + f16_dot(h0, h1, h2, h3, 10u * CHUNK_VEC4 + x_lane_off); }
                    if (11u < nw && active_sh[11u] != 0u) { acc11 = acc11 + f16_dot(h0, h1, h2, h3, 11u * CHUNK_VEC4 + x_lane_off); }
                    if (is_gate) {
                        let g0_h = w_data[at1 * 4u];
                        let g1_h = w_data[at1 * 4u + 1u];
                        let g2_h = w_data[at1 * 4u + 2u];
                        let g3_h = w_data[at1 * 4u + 3u];
                        if (0u < nw && active_sh[0u] != 0u) { gac0 = gac0 + f16_dot(g0_h, g1_h, g2_h, g3_h, 0u * CHUNK_VEC4 + x_lane_off); }
                        if (1u < nw && active_sh[1u] != 0u) { gac1 = gac1 + f16_dot(g0_h, g1_h, g2_h, g3_h, 1u * CHUNK_VEC4 + x_lane_off); }
                        if (2u < nw && active_sh[2u] != 0u) { gac2 = gac2 + f16_dot(g0_h, g1_h, g2_h, g3_h, 2u * CHUNK_VEC4 + x_lane_off); }
                        if (3u < nw && active_sh[3u] != 0u) { gac3 = gac3 + f16_dot(g0_h, g1_h, g2_h, g3_h, 3u * CHUNK_VEC4 + x_lane_off); }
                        if (4u < nw && active_sh[4u] != 0u) { gac4 = gac4 + f16_dot(g0_h, g1_h, g2_h, g3_h, 4u * CHUNK_VEC4 + x_lane_off); }
                        if (5u < nw && active_sh[5u] != 0u) { gac5 = gac5 + f16_dot(g0_h, g1_h, g2_h, g3_h, 5u * CHUNK_VEC4 + x_lane_off); }
                        if (6u < nw && active_sh[6u] != 0u) { gac6 = gac6 + f16_dot(g0_h, g1_h, g2_h, g3_h, 6u * CHUNK_VEC4 + x_lane_off); }
                        if (7u < nw && active_sh[7u] != 0u) { gac7 = gac7 + f16_dot(g0_h, g1_h, g2_h, g3_h, 7u * CHUNK_VEC4 + x_lane_off); }
                        if (8u < nw && active_sh[8u] != 0u) { gac8 = gac8 + f16_dot(g0_h, g1_h, g2_h, g3_h, 8u * CHUNK_VEC4 + x_lane_off); }
                        if (9u < nw && active_sh[9u] != 0u) { gac9 = gac9 + f16_dot(g0_h, g1_h, g2_h, g3_h, 9u * CHUNK_VEC4 + x_lane_off); }
                        if (10u < nw && active_sh[10u] != 0u) { gac10 = gac10 + f16_dot(g0_h, g1_h, g2_h, g3_h, 10u * CHUNK_VEC4 + x_lane_off); }
                        if (11u < nw && active_sh[11u] != 0u) { gac11 = gac11 + f16_dot(g0_h, g1_h, g2_h, g3_h, 11u * CHUNK_VEC4 + x_lane_off); }
                    }
                }
            }
            workgroupBarrier();
        }

        let accs = array<f32, 12>(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, acc8, acc9, acc10, acc11);
        let gacs = array<f32, 12>(gac0, gac1, gac2, gac3, gac4, gac5, gac6, gac7, gac8, gac9, gac10, gac11);
        for (var w = 0u; w < nw; w = w + 1u) {
            red[lid] = accs[w];
            if (is_gate) { red2[lid] = gacs[w]; }
            workgroupBarrier();
            if (lane < 4u) { red[lid] = red[lid] + red[lid + 4u]; if (is_gate) { red2[lid] = red2[lid] + red2[lid + 4u]; } }
            workgroupBarrier();
            if (lane < 2u) { red[lid] = red[lid] + red[lid + 2u]; if (is_gate) { red2[lid] = red2[lid] + red2[lid + 2u]; } }
            workgroupBarrier();
            if (lane == 0u && row_ok && active_sh[w] != 0u) {
                var v = red[row_local * 8u] + red[row_local * 8u + 1u] + b0;
                let dst = w * n_out + row;
                if (epi == 0u) {
                    out[dst] = v;
                } else if (epi == 1u) {
                    out[dst] = out[dst] + v;
                } else if (is_gate) {
                    let u = red2[row_local * 8u] + red2[row_local * 8u + 1u] + b1;
                    out[dst] = (v / (1.0 + exp(-v))) * u;
                } else {
                    if (better(v, row, best_v[w], best_i[w])) {
                        best_v[w] = v;
                        best_i[w] = row;
                    }
                }
            }
            workgroupBarrier();
        }
    }

    if (is_arg) {
        for (var w = 0u; w < nw; w = w + 1u) {
            if (lane == 0u) {
                arg_v[row_local] = best_v[w];
                arg_i[row_local] = best_i[w];
            }
            workgroupBarrier();
            if (lid == 0u && active_sh[w] != 0u) {
                var bv = arg_v[0];
                var bi = arg_i[0];
                for (var r = 1u; r < 16u; r = r + 1u) {
                    let rv = arg_v[r];
                    let ri = arg_i[r];
                    if (better(rv, ri, bv, bi)) {
                        bv = rv;
                        bi = ri;
                    }
                }
                let idx = (w * p.num_groups + wid.x) * 2u;
                out[idx] = bv;
                out[idx + 1u] = bitcast<f32>(bi);
            }
            workgroupBarrier();
        }
    }
}
