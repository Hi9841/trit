// Portable bandwidth-optimal single-token decoder GEMV for Cohere V2 (Q8_0 & F16).
// 128 threads = 4 rows/iter x 32 lanes/row, coalesced 128-bit vec4<u32> weight loads,
// shared activation cache (with optional fused RMSNorm), optional bias, and fused epilogues:
//   epi 0 = STORE, 1 = RESIDUAL (out += y), 2 = SWIGLU (silu(gate) * up), 3 = ARGMAX (partials)
// Flags: bit 0 = NORM, bit 1 = BIAS, bits 2..3 = EPI, bit 4 = IS_Q8, bit 5 = SKIP_PREFILL.
// Workgroup storage: 3072*4 + 128*4 + 128*4 + 16 + 16 = 13,344 bytes (< 16 KB).
// Dispatch: (ceil(n_out / (4 * iters)), 1, 1)

struct Params {
    n_out: u32,
    k: u32,
    flags: u32,
    iters: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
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
var<workgroup> arg_v: array<f32, 4>;
var<workgroup> arg_i: array<u32, 4>;
var<workgroup> wg_skip: u32;

fn unpack_i8(word: u32) -> vec4<f32> {
    let s = i32(word);
    return vec4<f32>(
        f32(extractBits(s, 0u, 8u)),
        f32(extractBits(s, 8u, 8u)),
        f32(extractBits(s, 16u, 8u)),
        f32(extractBits(s, 24u, 8u)),
    );
}

fn dot_q8_group(
    w0: vec4<u32>,
    w1: vec4<u32>,
    x0: vec4<f32>,
    x1: vec4<f32>,
    x2: vec4<f32>,
    x3: vec4<f32>,
    x4: vec4<f32>,
    x5: vec4<f32>,
    x6: vec4<f32>,
    x7: vec4<f32>,
) -> f32 {
    var d = dot(unpack_i8(w0.x), x0);
    d = d + dot(unpack_i8(w0.y), x1);
    d = d + dot(unpack_i8(w0.z), x2);
    d = d + dot(unpack_i8(w0.w), x3);
    d = d + dot(unpack_i8(w1.x), x4);
    d = d + dot(unpack_i8(w1.y), x5);
    d = d + dot(unpack_i8(w1.z), x6);
    d = d + dot(unpack_i8(w1.w), x7);
    return d;
}

fn unpack_f16_4(a: u32, b: u32) -> vec4<f32> {
    let p0 = unpack2x16float(a);
    let p1 = unpack2x16float(b);
    return vec4<f32>(p0.x, p0.y, p1.x, p1.y);
}

fn dot_f16_group(
    w0: vec4<u32>,
    w1: vec4<u32>,
    w2: vec4<u32>,
    w3: vec4<u32>,
    x0: vec4<f32>,
    x1: vec4<f32>,
    x2: vec4<f32>,
    x3: vec4<f32>,
    x4: vec4<f32>,
    x5: vec4<f32>,
    x6: vec4<f32>,
    x7: vec4<f32>,
) -> f32 {
    var d = dot(unpack_f16_4(w0.x, w0.y), x0);
    d = d + dot(unpack_f16_4(w0.z, w0.w), x1);
    d = d + dot(unpack_f16_4(w1.x, w1.y), x2);
    d = d + dot(unpack_f16_4(w1.z, w1.w), x3);
    d = d + dot(unpack_f16_4(w2.x, w2.y), x4);
    d = d + dot(unpack_f16_4(w2.z, w2.w), x5);
    d = d + dot(unpack_f16_4(w3.x, w3.y), x6);
    d = d + dot(unpack_f16_4(w3.z, w3.w), x7);
    return d;
}

@compute @workgroup_size(128, 1, 1)
fn dec_gemv(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (lid == 0u) {
        let skip_prefill = ((p.flags & 32u) != 0u) && (st[0] + 1u < st[5]);
        wg_skip = select(0u, 1u, st[1] != 0u || skip_prefill);
    }
    if (workgroupUniformLoad(&wg_skip) != 0u) {
        return;
    }

    let k = p.k;
    let do_norm = (p.flags & 1u) != 0u;
    let has_bias = (p.flags & 2u) != 0u;
    let epi = (p.flags >> 2u) & 3u;
    let is_q8 = (p.flags & 16u) != 0u;

    // 1. Load activations into shared memory as vec4<f32> (with optional fused RMSNorm).
    let k4 = k >> 2u;
    if (do_norm) {
        var ss: f32 = 0.0;
        for (var c = lid; c < k4; c = c + 128u) {
            let v = x[c];
            xs[c] = v;
            ss = ss + dot(v, v);
        }
        red[lid] = ss;
        workgroupBarrier();
        if (lid < 64u) { red[lid] = red[lid] + red[lid + 64u]; }
        workgroupBarrier();
        if (lid < 32u) { red[lid] = red[lid] + red[lid + 32u]; }
        workgroupBarrier();
        if (lid < 16u) { red[lid] = red[lid] + red[lid + 16u]; }
        workgroupBarrier();
        if (lid < 8u) { red[lid] = red[lid] + red[lid + 8u]; }
        workgroupBarrier();
        if (lid < 4u) { red[lid] = red[lid] + red[lid + 4u]; }
        workgroupBarrier();
        if (lid < 2u) { red[lid] = red[lid] + red[lid + 2u]; }
        workgroupBarrier();
        let inv = inverseSqrt((red[0] + red[1]) / f32(k) + p.eps);
        for (var c = lid; c < k4; c = c + 128u) {
            xs[c] = xs[c] * (inv * norm_w[c]);
        }
        workgroupBarrier();
    } else {
        for (var c = lid; c < k4; c = c + 128u) {
            xs[c] = x[c];
        }
        workgroupBarrier();
    }

    let row_local = lid >> 5u;
    let lane = lid & 31u;
    let groups = k >> 5u;
    var best_val: f32 = -3.40282347e+38;
    var best_id: u32 = 0xFFFFFFFFu;

    // 2. Compute `iters * 4` rows per workgroup (reusing `xs` across all rows).
    for (var it = 0u; it < p.iters; it = it + 1u) {
        let row = (wid.x * p.iters + it) * 4u + row_local;
        var acc: f32 = 0.0;
        var acc2: f32 = 0.0;
        if (row < p.n_out) {
            if (is_q8) {
                for (var g = lane; g < groups; g = g + 32u) {
                    let xb = g * 8u;
                    let x0 = xs[xb + 0u];
                    let x1 = xs[xb + 1u];
                    let x2 = xs[xb + 2u];
                    let x3 = xs[xb + 3u];
                    let x4 = xs[xb + 4u];
                    let x5 = xs[xb + 5u];
                    let x6 = xs[xb + 6u];
                    let x7 = xs[xb + 7u];
                    let gidx = row * groups + g;
                    let w0 = w_data[gidx * 2u];
                    let w1 = w_data[gidx * 2u + 1u];
                    let sc = scales[gidx];
                    acc = fma(sc, dot_q8_group(w0, w1, x0, x1, x2, x3, x4, x5, x6, x7), acc);
                    if (epi == 2u) {
                        let gidx2 = (row + p.n_out) * groups + g;
                        let u0 = w_data[gidx2 * 2u];
                        let u1 = w_data[gidx2 * 2u + 1u];
                        let sc2 = scales[gidx2];
                        acc2 = fma(sc2, dot_q8_group(u0, u1, x0, x1, x2, x3, x4, x5, x6, x7), acc2);
                    }
                }
            } else {
                for (var g = lane; g < groups; g = g + 32u) {
                    let xb = g * 8u;
                    let x0 = xs[xb + 0u];
                    let x1 = xs[xb + 1u];
                    let x2 = xs[xb + 2u];
                    let x3 = xs[xb + 3u];
                    let x4 = xs[xb + 4u];
                    let x5 = xs[xb + 5u];
                    let x6 = xs[xb + 6u];
                    let x7 = xs[xb + 7u];
                    let gidx = row * groups + g;
                    let w0 = w_data[gidx * 4u + 0u];
                    let w1 = w_data[gidx * 4u + 1u];
                    let w2 = w_data[gidx * 4u + 2u];
                    let w3 = w_data[gidx * 4u + 3u];
                    acc = acc + dot_f16_group(w0, w1, w2, w3, x0, x1, x2, x3, x4, x5, x6, x7);
                    if (epi == 2u) {
                        let gidx2 = (row + p.n_out) * groups + g;
                        let u0 = w_data[gidx2 * 4u + 0u];
                        let u1 = w_data[gidx2 * 4u + 1u];
                        let u2 = w_data[gidx2 * 4u + 2u];
                        let u3 = w_data[gidx2 * 4u + 3u];
                        acc2 = acc2 + dot_f16_group(u0, u1, u2, u3, x0, x1, x2, x3, x4, x5, x6, x7);
                    }
                }
            }
        }
        red[lid] = acc;
        if (epi == 2u) {
            red2[lid] = acc2;
        }
        workgroupBarrier();

        if (lane < 16u) { red[lid] = red[lid] + red[lid + 16u]; if (epi == 2u) { red2[lid] = red2[lid] + red2[lid + 16u]; } }
        workgroupBarrier();
        if (lane < 8u) { red[lid] = red[lid] + red[lid + 8u]; if (epi == 2u) { red2[lid] = red2[lid] + red2[lid + 8u]; } }
        workgroupBarrier();
        if (lane < 4u) { red[lid] = red[lid] + red[lid + 4u]; if (epi == 2u) { red2[lid] = red2[lid] + red2[lid + 4u]; } }
        workgroupBarrier();
        if (lane < 2u) { red[lid] = red[lid] + red[lid + 2u]; if (epi == 2u) { red2[lid] = red2[lid] + red2[lid + 2u]; } }
        workgroupBarrier();
        if (lane == 0u) { red[lid] = red[lid] + red[lid + 1u]; if (epi == 2u) { red2[lid] = red2[lid] + red2[lid + 1u]; } }
        workgroupBarrier();

        if (lane == 0u && row < p.n_out) {
            var v = red[row_local * 32u];
            if (has_bias) {
                v = v + bias[row];
            }
            if (epi == 0u) {
                out[row] = v;
            } else if (epi == 1u) {
                out[row] = out[row] + v;
            } else if (epi == 2u) {
                var u = red2[row_local * 32u];
                if (has_bias) {
                    u = u + bias[row + p.n_out];
                }
                out[row] = (v / (1.0 + exp(-v))) * u;
            } else {
                if (best_id == 0xFFFFFFFFu || v > best_val || (v == best_val && row < best_id)) {
                    best_val = v;
                    best_id = row;
                }
            }
        }
        workgroupBarrier();
    }

    if (epi == 3u) {
        if (lane == 0u) {
            arg_v[row_local] = best_val;
            arg_i[row_local] = best_id;
        }
        workgroupBarrier();
        if (lid == 0u) {
            var bv = arg_v[0];
            var bi = arg_i[0];
            for (var r = 1u; r < 4u; r = r + 1u) {
                let rv = arg_v[r];
                let ri = arg_i[r];
                if (ri != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || rv > bv || (rv == bv && ri < bi))) {
                    bv = rv;
                    bi = ri;
                }
            }
            out[wid.x * 2u] = bv;
            out[wid.x * 2u + 1u] = bitcast<f32>(bi);
        }
    }
}
