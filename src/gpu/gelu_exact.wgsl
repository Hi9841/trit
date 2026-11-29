// Exact IEEE-754 GELU matching `crate::cpu::activation::gelu` (`Op::Gelu`) bit for bit,
// including round-to-nearest-even division, explicit `fma` chains without unintended
// driver contraction, and subnormal rounding when GPU FTZ is active.

struct GeluParams {
    n: u32,
    stride: u32,
    zero: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@group(0) @binding(1) var<uniform> p: GeluParams;

fn keep(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ p.zero);
}

fn rcp_exact(d: f32) -> f32 {
    if (bitcast<u32>(d) >= 0x7f800000u) {
        return 0.0;
    }
    let q0 = keep(1.0 / d);
    let r0 = keep(fma(-d, q0, 1.0));
    let q1 = keep(fma(q0, r0, q0));
    let r1 = keep(fma(-d, q1, 1.0));
    return keep(fma(q1, r1, q1));
}

// Rounds a non-negative `x24 = 2^24 * real_val` to `2^24 * RN_subnormal(real_val)`
// when `real_val < 2^-126` (`x24 < 2^-102 = 0x0c800000`), avoiding GPU FTZ loss.
fn round_sub24(x24: f32) -> f32 {
    let min_norm24 = bitcast<f32>(0x0c800000u);
    if (x24 >= min_norm24) {
        return x24;
    }
    let adjusted = keep(x24 + min_norm24);
    return keep(adjusted - min_norm24);
}

fn pack_signed24(sign: u32, mag24: f32) -> u32 {
    let min_norm24 = bitcast<f32>(0x0c800000u);
    if (mag24 >= min_norm24) {
        let scaled = keep(mag24 * bitcast<f32>(0x33800000u));
        return sign | bitcast<u32>(scaled);
    }
    let adjusted = keep(mag24 + min_norm24);
    return sign | (bitcast<u32>(adjusted) & 0x007fffffu);
}

fn gelu_bits(bits: u32) -> u32 {
    let sign = bits & 0x80000000u;
    let abs_bits = bits & 0x7fffffffu;
    if (abs_bits == 0u) {
        return bits;
    }
    // NaN or +-Inf.
    if (abs_bits >= 0x7f800000u) {
        if (abs_bits > 0x7f800000u) {
            return bits | 0x00400000u;
        }
        if (sign == 0u) {
            return 0x7f800000u;
        }
        // -Inf: on CPU `0.5 * (-Inf) * 0.0` yields quiet NaN.
        return 0xffc00000u;
    }

    // Tiny inputs where |v| < 2^-100 (includes all subnormals and near-subnormals):
    // scale |v| up by 2^24 into normal range before any float op so FTZ never fires.
    var abs_v24 = 0.0;
    var abs_v = bitcast<f32>(abs_bits);
    let tiny = abs_bits < 0x0d800000u;
    if (tiny) {
        if (abs_bits < 0x00800000u) {
            // Subnormal: value = abs_bits * 2^-149 -> * 2^24 = abs_bits * 2^-125 (0x01000000).
            abs_v24 = keep(f32(abs_bits) * bitcast<f32>(0x01000000u));
        } else {
            abs_v24 = bitcast<f32>(abs_bits + (24u << 23u));
        }
        abs_v = 0.0;
    }

    let z = keep(abs_v * 0.7071067811865475244);
    let denom = keep(fma(z, 0.5, 1.0));
    let t = rcp_exact(denom);

    var poly = 0.0;
    poly = keep(fma(poly, t, 0.17087277));
    poly = keep(fma(poly, t, -0.82215223));
    poly = keep(fma(poly, t, 1.4885159));
    poly = keep(fma(poly, t, -1.135204));
    poly = keep(fma(poly, t, 0.27886807));
    poly = keep(fma(poly, t, -0.18628806));
    poly = keep(fma(poly, t, 0.09678418));
    poly = keep(fma(poly, t, 0.37409196));
    poly = keep(fma(poly, t, 1.0000237));
    poly = keep(fma(poly, t, -1.2655122));

    let arg = keep(fma(-z, z, poly));
    let clamped = min(max(arg, -87.3), 88.0);
    let scaled = keep(clamped * 1.4426950408889634);
    let n = keep(round(scaled));
    let n_int = i32(n);
    var r = keep(fma(-n, 0.6933594, clamped));
    r = keep(fma(-n, -2.1219444e-4, r));

    var ep = 0.0;
    ep = keep(fma(ep, r, 1.9875691e-4));
    ep = keep(fma(ep, r, 1.3981999e-3));
    ep = keep(fma(ep, r, 8.333452e-3));
    ep = keep(fma(ep, r, 4.1665796e-2));
    ep = keep(fma(ep, r, 0.16666665));
    ep = keep(fma(ep, r, 0.5));

    let rr = keep(r * r);
    let rp1 = keep(r + 1.0);
    let y = keep(fma(ep, rr, rp1));

    if (tiny) {
        let two_n = bitcast<f32>(u32(n_int + 127) << 23u);
        let e = keep(y * two_n);
        let tail = keep(t * e);
        let erfc = select(keep(2.0 - tail), tail, sign != 0u);
        let half_v24 = round_sub24(keep(0.5 * abs_v24));
        return pack_signed24(sign, keep(half_v24 * erfc));
    }

    if (sign == 0u) {
        let two_n = bitcast<f32>(u32(n_int + 127) << 23u);
        let e = keep(y * two_n);
        // If t * e < 2^-126 then tail <= 1.18e-38, and 2.0 - tail == 2.0 in f32 anyway.
        let tail = keep(t * e);
        let erfc = keep(2.0 - tail);
        let half_v = keep(0.5 * bitcast<f32>(bits));
        return bitcast<u32>(keep(half_v * erfc));
    }

    // Negative finite normal input: `tail = RN(t * e)` can be subnormal when v <= -12.0,
    // and `(0.5 * v) * tail` can multiply that subnormal back into normal f32 range.
    let two_n24 = bitcast<f32>(u32(n_int + 151) << 23u);
    let e24 = keep(y * two_n24);
    let min_norm24 = bitcast<f32>(0x0c800000u);
    let raw_tail24 = keep(t * e24);
    var tail24 = raw_tail24;
    if (raw_tail24 < min_norm24) {
        // Single-rounding IEEE-754 subnormal `RN_even(t * e)` via FMA at quantum 2^-125.
        tail24 = keep(keep(fma(t, e24, min_norm24)) - min_norm24);
    }
    let half_abs = keep(0.5 * abs_v);
    let prod24 = keep(half_abs * tail24);
    return pack_signed24(0x80000000u, prod24);
}

@compute @workgroup_size(256)
fn gelu_exact(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let group = wid.y * p.stride + wid.x;
    let i = group * 256u + lid.x;
    if (i < p.n) {
        data[i] = gelu_bits(data[i]);
    }
}
