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

fn whole(word: u32) -> vec4<f32> {
    return vec4<f32>(unpack4xI8(word));
}

/// The row at group `at` of the weights, 32 of its values, times those of `xs`.
fn q8_group(sum: f32, at: u32, g: u32) -> f32 {
    let w0 = w_data[at * 2u];
    let w1 = w_data[at * 2u + 1u];
    var d = dot(whole(w0.x), xs[g * 8u]);
    d = d + dot(whole(w0[$]), xs[g * 8u + $u]);  //for 1..4
    d = d + dot(whole(w1[$]), xs[g * 8u + 4u + $u]);  //for 0..4
    return fma(scales[at], d, sum);
}

fn half_group(sum: f32, at: u32, g: u32) -> f32 {
    var d = 0.0;
    d = add_half8(d, w_data[at * 4u + $u], xs[g * 8u + 2u * $u], xs[g * 8u + 2u * $u + 1u]);  //for 0..4
    return sum + d;
}

@compute @workgroup_size(128, 1, 1)
fn dec_gemv(
    @builtin(num_workgroups) grid_size: vec3<u32>,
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
        if (lid < $u) { red[lid] += red[lid + $u]; } workgroupBarrier();  //for 64 32 16 8 4 2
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
    var best_id: u32 = NONE;

    // 2. Compute `iters * 4` rows per workgroup (reusing `xs` across all rows).
    for (var it = 0u; it < p.iters; it = it + 1u) {
        let row = (wid.x * p.iters + it) * 4u + row_local;
        var acc: f32 = 0.0;
        var acc2: f32 = 0.0;
        if (row < p.n_out) {
            let gate = epi == 2u;
            let first = row * groups;
            let second = (row + p.n_out) * groups;
            if (is_q8) {
                for (var g = lane; g < groups; g = g + 32u) {
                    acc = q8_group(acc, first + g, g);
                    if (gate) { acc2 = q8_group(acc2, second + g, g); }
                }
            } else {
                for (var g = lane; g < groups; g = g + 32u) {
                    acc = half_group(acc, first + g, g);
                    if (gate) { acc2 = half_group(acc2, second + g, g); }
                }
            }
        }
        red[lid] = acc;
        if (epi == 2u) {
            red2[lid] = acc2;
        }
        workgroupBarrier();

        if (lane < $u) { red[lid] += red[lid + $u]; if (epi == 2u) { red2[lid] += red2[lid + $u]; } } workgroupBarrier();  //for 16 8 4 2 1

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
                if (st[8] != 0u) { out[grid_size.x * 2u + row] = v; }
                if (better(v, row, best_val, best_id)) {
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
                if (better(rv, ri, bv, bi)) {
                    bv = rv;
                    bi = ri;
                }
            }
            out[wid.x * 2u] = bv;
            out[wid.x * 2u + 1u] = bitcast<f32>(bi);
        }
    }
}
