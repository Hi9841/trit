//! Element-wise exp, SiLU, sigmoid, tanh, GELU, sin, max, and softmax sums on whole slices.
//! Uses Cephes `expf` (~2 ulp) and Numerical Recipes `erfcc` across AVX-512, AVX2, NEON, and scalar.

use super::fgemm::{level, Level};

pub(super) const LOG2E: f32 = std::f32::consts::LOG2_E;
pub(super) const LN2_HI: f32 = 0.693_359_4;
pub(super) const LN2_LO: f32 = -2.121_944_4e-4;
pub(super) const LOW: f32 = -87.3;
pub(super) const HIGH: f32 = 88.0;
pub(super) const ERFC: [f32; 10] = [
    0.170_872_77,
    -0.822_152_23,
    1.488_515_9,
    -1.135_204,
    0.278_868_07,
    -0.186_288_06,
    0.096_784_18,
    0.374_091_96,
    1.000_023_7,
    -1.265_512_2,
];
pub(super) const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
pub(super) const POLY: [f32; 6] = [
    1.987_569_1e-4,
    1.398_199_9e-3,
    8.333_452e-3,
    4.166_579_6e-2,
    0.166_666_65,
    0.5,
];

#[derive(Clone, Copy)]
pub(super) enum Op {
    Exp,
    Silu,
    Sigmoid,
    Tanh,
    Gelu,
}

pub fn exp(values: &mut [f32]) {
    apply(values, Op::Exp);
}
pub fn silu(values: &mut [f32]) {
    apply(values, Op::Silu);
}
pub fn sigmoid(values: &mut [f32]) {
    apply(values, Op::Sigmoid);
}
pub fn tanh(values: &mut [f32]) {
    apply(values, Op::Tanh);
}
pub fn gelu(values: &mut [f32]) {
    apply(values, Op::Gelu);
}
pub fn sin(values: &mut [f32]) {
    sin_slice(values);
}

multiversion! {
    fn sin_slice(values: &mut [f32]) {
        const FRAC_2_PI: f32 = std::f32::consts::FRAC_2_PI;
        const PI2_1: f32 = 1.570_312_5;
        const PI2_2: f32 = 4.837_513e-4;
        const PI2_3: f32 = 7.549_79e-8;
        let (chunks, tail) = values.as_chunks_mut::<16>();
        for chunk in chunks {
            if chunk
                .iter()
                .fold(false, |bad, &x| bad | !x.is_finite() | (x.abs() > 1.0e5))
            {
                chunk.iter_mut().for_each(|v| *v = v.sin());
                continue;
            }
            for v in chunk.iter_mut() {
                let x = *v;
                let n = (x * FRAC_2_PI).round_ties_even();
                let q = n as i32;
                let r = ((x - n * PI2_1) - n * PI2_2) - n * PI2_3;
                let r2 = r * r;
                let s = r + (r * r2) * (-1.666_665_5e-1 + r2 * (8.332_161e-3 + r2 * -1.951_529_6e-4));
                let c = 1.0 - 0.5 * r2 + (r2 * r2) * (4.166_664_6e-2 + r2 * (-1.388_731_6e-3 + r2 * 2.443_315_7e-5));
                let mag = if (q & 1) == 0 { s } else { c };
                *v = if (q & 2) == 0 { mag } else { -mag };
            }
        }
        tail.iter_mut().for_each(|v| *v = v.sin());
    }
}

pub fn max(values: &[f32]) -> f32 {
    match level() {
        // SAFETY: `level()` only selects an ISA supported by this CPU.
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => unsafe { avx512::max(values) },
        // SAFETY: `level()` only selects an ISA supported by this CPU.
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => unsafe { avx2::max(values) },
        // SAFETY: `level()` only selects an ISA supported by this CPU.
        #[cfg(target_arch = "aarch64")]
        Level::Neon => unsafe { neon::max(values) },
        _ => {
            let (chunks, tail) = values.as_chunks::<16>();
            let mut best = [f32::NEG_INFINITY; 16];
            for chunk in chunks {
                for (b, &v) in best.iter_mut().zip(chunk) {
                    if v > *b {
                        *b = v;
                    }
                }
            }
            best.iter()
                .chain(tail)
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
        }
    }
}

pub fn exp_sum(values: &[f32], shift: f32) -> f32 {
    match level() {
        // SAFETY: `level()` only selects an ISA supported by this CPU.
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => unsafe { avx512::exp_sum(values, shift) },
        // SAFETY: `level()` only selects an ISA supported by this CPU.
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => unsafe { avx2::exp_sum(values, shift) },
        // SAFETY: `level()` only selects an ISA supported by this CPU.
        #[cfg(target_arch = "aarch64")]
        Level::Neon => unsafe { neon::exp_sum(values, shift) },
        Level::Scalar => scalar_exp_sum(values, shift),
    }
}

fn reduce16(lanes: [f32; 16]) -> f32 {
    let half = std::array::from_fn::<f32, 8, _>(|i| lanes[i] + lanes[i + 8]);
    let q = std::array::from_fn::<f32, 4, _>(|i| half[i] + half[i + 4]);
    (q[0] + q[2]) + (q[1] + q[3])
}

fn scalar_exp_sum(values: &[f32], shift: f32) -> f32 {
    let mut lanes = [0.0f32; 16];
    let (chunks, tail) = values.as_chunks::<16>();
    for chunk in chunks {
        for (l, &v) in lanes.iter_mut().zip(chunk) {
            *l += exp_scalar(v - shift);
        }
    }
    for (l, &v) in lanes.iter_mut().zip(tail) {
        *l += exp_scalar(v - shift);
    }
    reduce16(lanes)
}

pub const SIDE: usize = 8;

pub fn exp_sums(rows: &mut [f32], width: usize, shifts: &[f32], sums: &mut [f32]) {
    assert!(rows.len() == shifts.len() * width && sums.len() == shifts.len());
    if width == 0 {
        return;
    }
    for ((group, shifts), sums) in rows
        .chunks_mut(SIDE * width)
        .zip(shifts.chunks(SIDE))
        .zip(sums.chunks_mut(SIDE))
    {
        match level() {
            // SAFETY: `level()` only selects an ISA supported by this CPU.
            #[cfg(target_arch = "x86_64")]
            Level::Avx512 => unsafe { avx512::exp_sums(group, width, shifts, sums) },
            _ => {
                for (row, &shift) in group.chunks_exact_mut(width).zip(shifts) {
                    row.iter_mut().for_each(|v| *v -= shift);
                    apply(row, Op::Exp);
                }
                add_columns(group, width, sums);
            }
        }
    }
}

fn add_columns(group: &[f32], width: usize, sums: &mut [f32]) {
    assert!(group.len() == sums.len() * width);
    if let Ok(kept) = <&mut [f32; SIDE]>::try_from(&mut *sums) {
        let mut sum = *kept;
        for column in 0..width {
            for (r, s) in sum.iter_mut().enumerate() {
                // SAFETY: `group.len() == SIDE * width`, `r < SIDE`, and `column < width`.
                *s += unsafe { *group.get_unchecked(r * width + column) };
            }
        }
        *kept = sum;
    } else {
        for column in 0..width {
            for (r, s) in sums.iter_mut().enumerate() {
                *s += group[r * width + column];
            }
        }
    }
}

fn apply(values: &mut [f32], op: Op) {
    match level() {
        // SAFETY: `level()` only selects an ISA supported by this CPU.
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => unsafe { avx512::apply(values, op) },
        // SAFETY: `level()` only selects an ISA supported by this CPU.
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => unsafe { avx2::apply(values, op) },
        // SAFETY: `level()` only selects an ISA supported by this CPU.
        #[cfg(target_arch = "aarch64")]
        Level::Neon => unsafe { neon::apply(values, op) },
        Level::Scalar => values.iter_mut().for_each(|v| *v = scalar(*v, op)),
    }
}

fn scalar(v: f32, op: Op) -> f32 {
    match op {
        Op::Exp => exp_scalar(v),
        Op::Silu => v / (1.0 + exp_scalar(-v)),
        Op::Sigmoid => 1.0 / (1.0 + exp_scalar(-v)),
        Op::Tanh => 2.0 / (1.0 + exp_scalar(-2.0 * v)) - 1.0,
        Op::Gelu => {
            let z = v.abs() * FRAC_1_SQRT_2;
            let t = 1.0 / (1.0 + 0.5 * z);
            let p = ERFC.iter().fold(0.0f32, |p, &c| p * t + c);
            let tail = t * exp_scalar(p - z * z);
            0.5 * v * if v >= 0.0 { 2.0 - tail } else { tail }
        }
    }
}

fn exp_scalar(x: f32) -> f32 {
    #[allow(clippy::manual_clamp)]
    let x = x.max(LOW).min(HIGH);
    let n = (x * LOG2E).round_ties_even();
    let r = x - n * LN2_HI - n * LN2_LO;
    let p = POLY.iter().fold(0.0f32, |p, &c| p * r + c);
    let two_n = f32::from_bits(((n as i32 + 127) as u32) << 23);
    (p * r * r + r + 1.0) * two_n
}

/// Generates step-interleaved `exp_k<const K: usize>` and `compute_k<const K: usize>`
/// for any SIMD vector backend (AVX-512, AVX2, NEON), expanding all intrinsics directly
/// inside the `#[target_feature]` function (no closures across target-feature boundaries).
macro_rules! define_simd_math {
    (
        $(#[$attr:meta])*
        vec = $V:ty, ivec = $IV:ty,
        zero = $zero:expr, izero = $izero:expr, splat = $splat:ident,
        add = $add:ident, sub = $sub:ident, mul = $mul:ident, div = $div:ident,
        fmadd($fa:ident, $fb:ident, $fc:ident) => $fmadd:expr,
        fnmadd($na:ident, $nb:ident, $nc:ident) => $fnmadd:expr,
        abs($av:ident) => $abs:expr,
        clamp($cx:ident, $clo:ident, $chi:ident) => $clamp:expr,
        round_to_i32 = $r2i:ident, i32_to_f32 = $i2f:ident,
        pow2($pni:ident) => $pow2:expr,
        select_ge_zero($sv:ident, $sz:ident, $spos:ident, $sneg:ident) => $sel_ge0:expr
    ) => {
        $(#[$attr])*
        #[inline]
        #[allow(clippy::needless_range_loop)]
        unsafe fn exp_k<const K: usize>(mut x: [$V; K]) -> [$V; K] {
            let low = $splat(LOW);
            let high = $splat(HIGH);
            let log2e = $splat(LOG2E);
            let ln2_hi = $splat(LN2_HI);
            let ln2_lo = $splat(LN2_LO);
            let one = $splat(1.0);
            let mut n_int = [$izero; K];
            let mut n = [$zero; K];
            let mut r = [$zero; K];
            for i in 0..K {
                let ($cx, $clo, $chi) = (x[i], low, high);
                x[i] = $clamp;
            }
            for i in 0..K { n_int[i] = $r2i($mul(x[i], log2e)); }
            for i in 0..K { n[i] = $i2f(n_int[i]); }
            for i in 0..K {
                let ($na, $nb, $nc) = (n[i], ln2_hi, x[i]);
                r[i] = $fnmadd;
            }
            for i in 0..K {
                let ($na, $nb, $nc) = (n[i], ln2_lo, r[i]);
                r[i] = $fnmadd;
            }
            let mut p = [$zero; K];
            for c in POLY {
                let cv = $splat(c);
                for i in 0..K {
                    let ($fa, $fb, $fc) = (p[i], r[i], cv);
                    p[i] = $fmadd;
                }
            }
            let mut y = [$zero; K];
            for i in 0..K {
                let ($fa, $fb, $fc) = (p[i], $mul(r[i], r[i]), $add(r[i], one));
                y[i] = $fmadd;
            }
            for i in 0..K {
                let $pni = n_int[i];
                y[i] = $mul(y[i], $pow2);
            }
            y
        }

        $(#[$attr])*
        #[inline]
        #[allow(clippy::needless_range_loop)]
        unsafe fn compute_k<const K: usize, const OP: u8>(v: [$V; K]) -> [$V; K] {
            let zero = $zero;
            let one = $splat(1.0);
            let mut out = [one; K];
            match OP {
                0 => return exp_k(v),
                1 | 2 => {
                    let mut neg = [zero; K];
                    for i in 0..K { neg[i] = $sub(zero, v[i]); }
                    let e = exp_k(neg);
                    for i in 0..K {
                        let num = if OP == 1 { v[i] } else { one };
                        out[i] = $div(num, $add(one, e[i]));
                    }
                }
                3 => {
                    let two = $splat(2.0);
                    let mut neg = [zero; K];
                    for i in 0..K { neg[i] = $sub(zero, $mul(two, v[i])); }
                    let e = exp_k(neg);
                    for i in 0..K { out[i] = $sub($div(two, $add(one, e[i])), one); }
                }
                _ => {
                    let half = $splat(0.5);
                    let two = $splat(2.0);
                    let inv_sqrt2 = $splat(FRAC_1_SQRT_2);
                    let mut z = [zero; K];
                    let mut t = [zero; K];
                    for i in 0..K {
                        let $av = v[i];
                        z[i] = $mul($abs, inv_sqrt2);
                    }
                    for i in 0..K {
                        let ($fa, $fb, $fc) = (z[i], half, one);
                        t[i] = $div(one, $fmadd);
                    }
                    let mut p = [zero; K];
                    for c in ERFC {
                        let cv = $splat(c);
                        for i in 0..K {
                            let ($fa, $fb, $fc) = (p[i], t[i], cv);
                            p[i] = $fmadd;
                        }
                    }
                    let mut arg = [zero; K];
                    for i in 0..K {
                        let ($na, $nb, $nc) = (z[i], z[i], p[i]);
                        arg[i] = $fnmadd;
                    }
                    let e = exp_k(arg);
                    for i in 0..K {
                        let tail = $mul(t[i], e[i]);
                        let ($sv, $sz, $spos, $sneg) = (v[i], zero, $sub(two, tail), tail);
                        let erfc = $sel_ge0;
                        out[i] = $mul($mul(half, v[i]), erfc);
                    }
                }
            }
            out
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::{Op, ERFC, FRAC_1_SQRT_2, HIGH, LN2_HI, LN2_LO, LOG2E, LOW, POLY, SIDE};
    use std::arch::x86_64::*;

    define_simd_math!(
        #[target_feature(enable = "avx512f")]
        vec = __m512,
        ivec = __m512i,
        zero = _mm512_setzero_ps(),
        izero = _mm512_setzero_si512(),
        splat = _mm512_set1_ps,
        add = _mm512_add_ps,
        sub = _mm512_sub_ps,
        mul = _mm512_mul_ps,
        div = _mm512_div_ps,
        fmadd(a, b, c) => _mm512_fmadd_ps(a, b, c),
        fnmadd(a, b, c) => _mm512_fnmadd_ps(a, b, c),
        abs(v) => _mm512_abs_ps(v),
        clamp(x, lo, hi) => _mm512_min_ps(_mm512_max_ps(x, lo), hi),
        round_to_i32 = _mm512_cvtps_epi32,
        i32_to_f32 = _mm512_cvtepi32_ps,
        pow2(ni) => _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(
            ni,
            _mm512_set1_epi32(127)
        ))),
        select_ge_zero(v, z, pos, neg) =>
            _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_GE_OQ>(v, z), neg, pos)
    );

    #[target_feature(enable = "avx512f")]
    unsafe fn apply_op<const OP: u8>(values: &mut [f32]) {
        let (chunks, tail) = values.as_chunks_mut::<16>();
        let (fours, rest) = chunks.as_chunks_mut::<4>();
        for four in fours {
            let o = compute_k::<4, OP>([
                _mm512_loadu_ps(four[0].as_ptr()),
                _mm512_loadu_ps(four[1].as_ptr()),
                _mm512_loadu_ps(four[2].as_ptr()),
                _mm512_loadu_ps(four[3].as_ptr()),
            ]);
            _mm512_storeu_ps(four[0].as_mut_ptr(), o[0]);
            _mm512_storeu_ps(four[1].as_mut_ptr(), o[1]);
            _mm512_storeu_ps(four[2].as_mut_ptr(), o[2]);
            _mm512_storeu_ps(four[3].as_mut_ptr(), o[3]);
        }
        for c in rest {
            _mm512_storeu_ps(
                c.as_mut_ptr(),
                compute_k::<1, OP>([_mm512_loadu_ps(c.as_ptr())])[0],
            );
        }
        if !tail.is_empty() {
            let mask: __mmask16 = ((1u32 << tail.len()) - 1) as u16;
            let v = _mm512_maskz_loadu_ps(mask, tail.as_ptr());
            _mm512_mask_storeu_ps(tail.as_mut_ptr(), mask, compute_k::<1, OP>([v])[0]);
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn apply(values: &mut [f32], op: Op) {
        match op {
            Op::Exp => apply_op::<0>(values),
            Op::Silu => apply_op::<1>(values),
            Op::Sigmoid => apply_op::<2>(values),
            Op::Tanh => apply_op::<3>(values),
            Op::Gelu => apply_op::<4>(values),
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn max(values: &[f32]) -> f32 {
        let (chunks, tail) = values.as_chunks::<16>();
        let (fours, rest) = chunks.as_chunks::<4>();
        let mut best = [_mm512_set1_ps(f32::NEG_INFINITY); 4];
        for four in fours {
            for (b, c) in best.iter_mut().zip(four) {
                *b = _mm512_max_ps(_mm512_loadu_ps(c.as_ptr()), *b);
            }
        }
        for c in rest {
            best[0] = _mm512_max_ps(_mm512_loadu_ps(c.as_ptr()), best[0]);
        }
        if !tail.is_empty() {
            let mask: __mmask16 = ((1u32 << tail.len()) - 1) as u16;
            best[0] = _mm512_max_ps(_mm512_mask_loadu_ps(best[0], mask, tail.as_ptr()), best[0]);
        }
        _mm512_reduce_max_ps(_mm512_max_ps(
            _mm512_max_ps(best[0], best[1]),
            _mm512_max_ps(best[2], best[3]),
        ))
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn exp_sum(values: &[f32], shift: f32) -> f32 {
        let shift = _mm512_set1_ps(shift);
        let mut sum = _mm512_setzero_ps();
        let (chunks, tail) = values.as_chunks::<16>();
        let (fours, rest) = chunks.as_chunks::<4>();
        for four in fours {
            let e = exp_k([
                _mm512_sub_ps(_mm512_loadu_ps(four[0].as_ptr()), shift),
                _mm512_sub_ps(_mm512_loadu_ps(four[1].as_ptr()), shift),
                _mm512_sub_ps(_mm512_loadu_ps(four[2].as_ptr()), shift),
                _mm512_sub_ps(_mm512_loadu_ps(four[3].as_ptr()), shift),
            ]);
            for v in e {
                sum = _mm512_add_ps(sum, v);
            }
        }
        for c in rest {
            sum = _mm512_add_ps(
                sum,
                exp_k([_mm512_sub_ps(_mm512_loadu_ps(c.as_ptr()), shift)])[0],
            );
        }
        if !tail.is_empty() {
            let mask: __mmask16 = ((1u32 << tail.len()) - 1) as u16;
            let v = _mm512_sub_ps(_mm512_maskz_loadu_ps(mask, tail.as_ptr()), shift);
            sum = _mm512_mask_add_ps(sum, mask, sum, exp_k([v])[0]);
        }
        _mm512_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn exp_sums(group: &mut [f32], width: usize, shifts: &[f32], sums: &mut [f32]) {
        let rows = shifts.len();
        assert!(rows <= SIDE && group.len() == rows * width && sums.len() == rows);
        let mut held = [0.0f32; SIDE];
        held[..rows].copy_from_slice(sums);
        let mut sum = _mm256_loadu_ps(held.as_ptr());
        let mut e = [_mm512_setzero_ps(); SIDE];
        let (steps, tail) = (width / 16, width % 16);
        let base = group.as_mut_ptr();
        if rows == SIDE {
            let sv = [
                _mm512_set1_ps(shifts[0]),
                _mm512_set1_ps(shifts[1]),
                _mm512_set1_ps(shifts[2]),
                _mm512_set1_ps(shifts[3]),
                _mm512_set1_ps(shifts[4]),
                _mm512_set1_ps(shifts[5]),
                _mm512_set1_ps(shifts[6]),
                _mm512_set1_ps(shifts[7]),
            ];
            for step in 0..steps {
                let off = step * 16;
                let e0 = exp_k([
                    _mm512_sub_ps(_mm512_loadu_ps(base.add(off)), sv[0]),
                    _mm512_sub_ps(_mm512_loadu_ps(base.add(width + off)), sv[1]),
                    _mm512_sub_ps(_mm512_loadu_ps(base.add(2 * width + off)), sv[2]),
                    _mm512_sub_ps(_mm512_loadu_ps(base.add(3 * width + off)), sv[3]),
                ]);
                let e1 = exp_k([
                    _mm512_sub_ps(_mm512_loadu_ps(base.add(4 * width + off)), sv[4]),
                    _mm512_sub_ps(_mm512_loadu_ps(base.add(5 * width + off)), sv[5]),
                    _mm512_sub_ps(_mm512_loadu_ps(base.add(6 * width + off)), sv[6]),
                    _mm512_sub_ps(_mm512_loadu_ps(base.add(7 * width + off)), sv[7]),
                ]);
                for r in 0..4 {
                    e[r] = e0[r];
                    e[r + 4] = e1[r];
                    _mm512_storeu_ps(base.add(r * width + off), e0[r]);
                    _mm512_storeu_ps(base.add((r + 4) * width + off), e1[r]);
                }
                for col in columns(&e) {
                    sum = _mm256_add_ps(sum, col);
                }
            }
            if tail > 0 {
                let mask: __mmask16 = ((1u32 << tail) - 1) as u16;
                let off = steps * 16;
                let e0 = exp_k([
                    _mm512_sub_ps(_mm512_maskz_loadu_ps(mask, base.add(off)), sv[0]),
                    _mm512_sub_ps(_mm512_maskz_loadu_ps(mask, base.add(width + off)), sv[1]),
                    _mm512_sub_ps(
                        _mm512_maskz_loadu_ps(mask, base.add(2 * width + off)),
                        sv[2],
                    ),
                    _mm512_sub_ps(
                        _mm512_maskz_loadu_ps(mask, base.add(3 * width + off)),
                        sv[3],
                    ),
                ]);
                let e1 = exp_k([
                    _mm512_sub_ps(
                        _mm512_maskz_loadu_ps(mask, base.add(4 * width + off)),
                        sv[4],
                    ),
                    _mm512_sub_ps(
                        _mm512_maskz_loadu_ps(mask, base.add(5 * width + off)),
                        sv[5],
                    ),
                    _mm512_sub_ps(
                        _mm512_maskz_loadu_ps(mask, base.add(6 * width + off)),
                        sv[6],
                    ),
                    _mm512_sub_ps(
                        _mm512_maskz_loadu_ps(mask, base.add(7 * width + off)),
                        sv[7],
                    ),
                ]);
                for r in 0..4 {
                    e[r] = e0[r];
                    e[r + 4] = e1[r];
                    _mm512_mask_storeu_ps(base.add(r * width + off), mask, e0[r]);
                    _mm512_mask_storeu_ps(base.add((r + 4) * width + off), mask, e1[r]);
                }
                for &col in &columns(&e)[..tail] {
                    sum = _mm256_add_ps(sum, col);
                }
            }
        } else {
            for step in 0..steps {
                for r in 0..rows {
                    let at = base.add(r * width + step * 16);
                    e[r] = exp_k([_mm512_sub_ps(
                        _mm512_loadu_ps(at),
                        _mm512_set1_ps(shifts[r]),
                    )])[0];
                    _mm512_storeu_ps(at, e[r]);
                }
                for col in columns(&e) {
                    sum = _mm256_add_ps(sum, col);
                }
            }
            if tail > 0 {
                let mask: __mmask16 = ((1u32 << tail) - 1) as u16;
                for r in 0..rows {
                    let at = base.add(r * width + steps * 16);
                    let v = _mm512_maskz_loadu_ps(mask, at);
                    e[r] = exp_k([_mm512_sub_ps(v, _mm512_set1_ps(shifts[r]))])[0];
                    _mm512_mask_storeu_ps(at, mask, e[r]);
                }
                for &col in &columns(&e)[..tail] {
                    sum = _mm256_add_ps(sum, col);
                }
            }
        }
        _mm256_storeu_ps(held.as_mut_ptr(), sum);
        sums.copy_from_slice(&held[..rows]);
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn columns(rows: &[__m512; SIDE]) -> [__m256; 16] {
        let mut two = [_mm512_setzero_ps(); 8];
        for p in 0..4 {
            two[2 * p] = _mm512_unpacklo_ps(rows[2 * p], rows[2 * p + 1]);
            two[2 * p + 1] = _mm512_unpackhi_ps(rows[2 * p], rows[2 * p + 1]);
        }
        let mut four = [_mm512_setzero_ps(); 8];
        for h in 0..2 {
            let t = &two[4 * h..];
            four[4 * h] = _mm512_shuffle_ps::<0x44>(t[0], t[2]);
            four[4 * h + 1] = _mm512_shuffle_ps::<0xEE>(t[0], t[2]);
            four[4 * h + 2] = _mm512_shuffle_ps::<0x44>(t[1], t[3]);
            four[4 * h + 3] = _mm512_shuffle_ps::<0xEE>(t[1], t[3]);
        }
        let first = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
        let second =
            _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);
        let mut cols = [_mm256_setzero_ps(); 16];
        for b in 0..4 {
            let lo = _mm512_permutex2var_ps(four[b], first, four[4 + b]);
            let hi = _mm512_permutex2var_ps(four[b], second, four[4 + b]);
            cols[b] = _mm512_castps512_ps256(lo);
            cols[4 + b] = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(lo)));
            cols[8 + b] = _mm512_castps512_ps256(hi);
            cols[12 + b] = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(hi)));
        }
        cols
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Op, ERFC, FRAC_1_SQRT_2, HIGH, LN2_HI, LN2_LO, LOG2E, LOW, POLY};
    use std::arch::x86_64::*;

    define_simd_math!(
        #[target_feature(enable = "avx2,fma")]
        vec = __m256,
        ivec = __m256i,
        zero = _mm256_setzero_ps(),
        izero = _mm256_setzero_si256(),
        splat = _mm256_set1_ps,
        add = _mm256_add_ps,
        sub = _mm256_sub_ps,
        mul = _mm256_mul_ps,
        div = _mm256_div_ps,
        fmadd(a, b, c) => _mm256_fmadd_ps(a, b, c),
        fnmadd(a, b, c) => _mm256_fnmadd_ps(a, b, c),
        abs(v) => _mm256_andnot_ps(_mm256_set1_ps(-0.0), v),
        clamp(x, lo, hi) => _mm256_min_ps(_mm256_max_ps(x, lo), hi),
        round_to_i32 = _mm256_cvtps_epi32,
        i32_to_f32 = _mm256_cvtepi32_ps,
        pow2(ni) => _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
            ni,
            _mm256_set1_epi32(127)
        ))),
        select_ge_zero(v, z, pos, neg) =>
            _mm256_blendv_ps(neg, pos, _mm256_cmp_ps::<_CMP_GE_OQ>(v, z))
    );

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn max(values: &[f32]) -> f32 {
        let (chunks, tail) = values.as_chunks::<8>();
        let (fours, rest) = chunks.as_chunks::<4>();
        let mut best = [_mm256_set1_ps(f32::NEG_INFINITY); 4];
        for four in fours {
            for (b, c) in best.iter_mut().zip(four) {
                *b = _mm256_max_ps(_mm256_loadu_ps(c.as_ptr()), *b);
            }
        }
        for c in rest {
            best[0] = _mm256_max_ps(_mm256_loadu_ps(c.as_ptr()), best[0]);
        }
        let m = _mm256_max_ps(
            _mm256_max_ps(best[0], best[1]),
            _mm256_max_ps(best[2], best[3]),
        );
        let m4 = _mm_max_ps(_mm256_extractf128_ps::<1>(m), _mm256_castps256_ps128(m));
        let m2 = _mm_max_ps(_mm_movehl_ps(m4, m4), m4);
        let out = _mm_cvtss_f32(_mm_max_ss(_mm_shuffle_ps::<1>(m2, m2), m2));
        tail.iter().copied().fold(out, f32::max)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn apply_op<const OP: u8>(values: &mut [f32]) {
        let (chunks, tail) = values.as_chunks_mut::<8>();
        let (pairs, rest) = chunks.as_chunks_mut::<2>();
        for pair in pairs {
            let out = compute_k::<2, OP>([
                _mm256_loadu_ps(pair[0].as_ptr()),
                _mm256_loadu_ps(pair[1].as_ptr()),
            ]);
            _mm256_storeu_ps(pair[0].as_mut_ptr(), out[0]);
            _mm256_storeu_ps(pair[1].as_mut_ptr(), out[1]);
        }
        for c in rest {
            _mm256_storeu_ps(
                c.as_mut_ptr(),
                compute_k::<1, OP>([_mm256_loadu_ps(c.as_ptr())])[0],
            );
        }
        if !tail.is_empty() {
            let mut padded = [0.0f32; 8];
            padded[..tail.len()].copy_from_slice(tail);
            _mm256_storeu_ps(
                padded.as_mut_ptr(),
                compute_k::<1, OP>([_mm256_loadu_ps(padded.as_ptr())])[0],
            );
            tail.copy_from_slice(&padded[..tail.len()]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn apply(values: &mut [f32], op: Op) {
        match op {
            Op::Exp => apply_op::<0>(values),
            Op::Silu => apply_op::<1>(values),
            Op::Sigmoid => apply_op::<2>(values),
            Op::Tanh => apply_op::<3>(values),
            Op::Gelu => apply_op::<4>(values),
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_sum(values: &[f32], shift: f32) -> f32 {
        let shift_v = _mm256_set1_ps(shift);
        let (mut lo, mut hi) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let (chunks, tail) = values.as_chunks::<16>();
        for c in chunks {
            let [ea, eb] = exp_k([
                _mm256_sub_ps(_mm256_loadu_ps(c.as_ptr()), shift_v),
                _mm256_sub_ps(_mm256_loadu_ps(c.as_ptr().add(8)), shift_v),
            ]);
            lo = _mm256_add_ps(lo, ea);
            hi = _mm256_add_ps(hi, eb);
        }
        let mut lanes = [0.0f32; 16];
        _mm256_storeu_ps(lanes.as_mut_ptr(), lo);
        _mm256_storeu_ps(lanes.as_mut_ptr().add(8), hi);
        if !tail.is_empty() {
            let mut padded = [0.0f32; 16];
            padded[..tail.len()].copy_from_slice(tail);
            let [a, b] = exp_k([
                _mm256_sub_ps(_mm256_loadu_ps(padded.as_ptr()), shift_v),
                _mm256_sub_ps(_mm256_loadu_ps(padded.as_ptr().add(8)), shift_v),
            ]);
            let mut e = [0.0f32; 16];
            _mm256_storeu_ps(e.as_mut_ptr(), a);
            _mm256_storeu_ps(e.as_mut_ptr().add(8), b);
            for i in 0..tail.len() {
                lanes[i] += e[i];
            }
        }
        super::reduce16(lanes)
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Op, ERFC, FRAC_1_SQRT_2, HIGH, LN2_HI, LN2_LO, LOG2E, LOW, POLY};
    use std::arch::aarch64::*;

    define_simd_math!(
        vec = float32x4_t,
        ivec = int32x4_t,
        zero = vdupq_n_f32(0.0),
        izero = vdupq_n_s32(0),
        splat = vdupq_n_f32,
        add = vaddq_f32,
        sub = vsubq_f32,
        mul = vmulq_f32,
        div = vdivq_f32,
        fmadd(a, b, c) => vfmaq_f32(c, a, b),
        fnmadd(a, b, c) => vfmsq_f32(c, a, b),
        abs(v) => vabsq_f32(v),
        clamp(x, lo, hi) => {
            let l = vbslq_f32(vcgeq_f32(x, lo), x, lo);
            vbslq_f32(vcleq_f32(l, hi), l, hi)
        },
        round_to_i32 = vcvtnq_s32_f32,
        i32_to_f32 = vcvtq_f32_s32,
        pow2(ni) => vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ni, vdupq_n_s32(127)))),
        select_ge_zero(v, z, pos, neg) => vbslq_f32(vcgeq_f32(v, z), pos, neg)
    );

    pub unsafe fn max(values: &[f32]) -> f32 {
        let (chunks, tail) = values.as_chunks::<4>();
        let (fours, rest) = chunks.as_chunks::<4>();
        let mut best = [vdupq_n_f32(f32::NEG_INFINITY); 4];
        let gt = |a, b| vbslq_f32(vcgtq_f32(a, b), a, b);
        for four in fours {
            for (b, c) in best.iter_mut().zip(four) {
                *b = gt(vld1q_f32(c.as_ptr()), *b);
            }
        }
        for c in rest {
            best[0] = gt(vld1q_f32(c.as_ptr()), best[0]);
        }
        let out = vmaxvq_f32(gt(gt(best[0], best[1]), gt(best[2], best[3])));
        tail.iter().copied().fold(out, f32::max)
    }

    unsafe fn apply_op<const OP: u8>(values: &mut [f32]) {
        let (quads, rest) = values.as_chunks_mut::<16>();
        for q in quads {
            let p = q.as_mut_ptr();
            let v = [
                vld1q_f32(p),
                vld1q_f32(p.add(4)),
                vld1q_f32(p.add(8)),
                vld1q_f32(p.add(12)),
            ];
            let o = compute_k::<4, OP>(v);
            for (i, v) in o.into_iter().enumerate() {
                vst1q_f32(p.add(4 * i), v);
            }
        }
        let (chunks, tail) = rest.as_chunks_mut::<4>();
        for c in chunks {
            vst1q_f32(
                c.as_mut_ptr(),
                compute_k::<1, OP>([vld1q_f32(c.as_ptr())])[0],
            );
        }
        if !tail.is_empty() {
            let mut padded = [0.0f32; 4];
            padded[..tail.len()].copy_from_slice(tail);
            vst1q_f32(
                padded.as_mut_ptr(),
                compute_k::<1, OP>([vld1q_f32(padded.as_ptr())])[0],
            );
            tail.copy_from_slice(&padded[..tail.len()]);
        }
    }

    pub unsafe fn apply(values: &mut [f32], op: Op) {
        match op {
            Op::Exp => apply_op::<0>(values),
            Op::Silu => apply_op::<1>(values),
            Op::Sigmoid => apply_op::<2>(values),
            Op::Tanh => apply_op::<3>(values),
            Op::Gelu => apply_op::<4>(values),
        }
    }

    pub unsafe fn exp_sum(values: &[f32], shift: f32) -> f32 {
        let shift_v = vdupq_n_f32(shift);
        let mut sum = [vdupq_n_f32(0.0); 4];
        let (chunks, tail) = values.as_chunks::<16>();
        for c in chunks {
            let p = c.as_ptr();
            let v = [
                vsubq_f32(vld1q_f32(p), shift_v),
                vsubq_f32(vld1q_f32(p.add(4)), shift_v),
                vsubq_f32(vld1q_f32(p.add(8)), shift_v),
                vsubq_f32(vld1q_f32(p.add(12)), shift_v),
            ];
            for (s, e) in sum.iter_mut().zip(exp_k(v)) {
                *s = vaddq_f32(*s, e);
            }
        }
        let mut lanes = [0.0f32; 16];
        for (i, s) in sum.iter().enumerate() {
            vst1q_f32(lanes.as_mut_ptr().add(4 * i), *s);
        }
        if !tail.is_empty() {
            let mut padded = [0.0f32; 16];
            padded[..tail.len()].copy_from_slice(tail);
            let p = padded.as_ptr();
            let v = [
                vsubq_f32(vld1q_f32(p), shift_v),
                vsubq_f32(vld1q_f32(p.add(4)), shift_v),
                vsubq_f32(vld1q_f32(p.add(8)), shift_v),
                vsubq_f32(vld1q_f32(p.add(12)), shift_v),
            ];
            let mut out = [0.0f32; 16];
            for (i, e) in exp_k(v).into_iter().enumerate() {
                vst1q_f32(out.as_mut_ptr().add(4 * i), e);
            }
            for i in 0..tail.len() {
                lanes[i] += out[i];
            }
        }
        super::reduce16(lanes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    #[test]
    fn elementwise_ops_match_scalar_and_handle_extremes() {
        let mut seed = 0x3141_5926_5358_9793u64;
        for &len in &[0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 63, 64, 65, 131] {
            let src: Vec<f32> = (0..len).map(|_| lcg(&mut seed) * 10.0).collect();
            for op in [Op::Exp, Op::Silu, Op::Sigmoid, Op::Tanh, Op::Gelu] {
                let mut got = src.clone();
                apply(&mut got, op);
                for (i, (&x, &g)) in src.iter().zip(&got).enumerate() {
                    let w = scalar(x, op);
                    let tol = 1e-6 + 1e-5 * w.abs();
                    assert!(
                        g.is_finite() && (g - w).abs() <= tol,
                        "len={len} at {i} x={x}: got={g} want={w}"
                    );
                }
            }
        }
        let specials = [
            -100.0,
            LOW,
            -1.0,
            -0.0,
            0.0,
            1.0,
            HIGH,
            100.0,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
            -50.0,
            50.0,
            -0.5,
            0.5,
            2.0,
            f32::NAN,
        ];
        let mut got = specials.to_vec();
        exp(&mut got);
        for (i, (&x, &g)) in specials.iter().zip(&got).enumerate() {
            let w = exp_scalar(x);
            let tol = 1e-6 + 1e-5 * w.abs();
            assert!(
                g.is_finite() && (g - w).abs() <= tol,
                "special exp at {i} x={x}: got={g} want={w}"
            );
        }
    }

    #[test]
    fn max_exp_sum_and_exp_sums_match_scalar() {
        assert_eq!(max(&[]), f32::NEG_INFINITY);
        assert_eq!(max(&[f32::NAN; 19]), f32::NEG_INFINITY);

        let mut sin_in: Vec<f32> = (-2000..=2000).map(|i| i as f32 * 0.137).collect();
        sin_in.extend([0.0, -0.0, 1e6, -1e6, f32::NAN, f32::INFINITY]);
        let mut sin_got = sin_in.clone();
        sin(&mut sin_got);
        for (&x, &g) in sin_in.iter().zip(&sin_got) {
            let w = x.sin();
            if w.is_nan() {
                assert!(g.is_nan(), "sin({x}) expected NaN, got {g}");
            } else {
                assert!((g - w).abs() <= 1e-6, "sin({x}): got={g} want={w}");
            }
        }

        let mut seed = 0x2718_2818_2845_9045u64;
        for &len in &[1usize, 7, 15, 16, 17, 33, 64, 65, 70, 131] {
            let mut v: Vec<f32> = (0..len).map(|_| lcg(&mut seed) * 12.0).collect();
            if len > 4 {
                v[len / 3] = f32::NAN;
                v[len - 1] = f32::NAN;
            }
            assert_eq!(max(&v), v.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let finite: Vec<f32> = (0..len).map(|_| lcg(&mut seed) * 6.0).collect();
            let got_sum = exp_sum(&finite, max(&finite));
            let want_sum = scalar_exp_sum(&finite, max(&finite));
            assert!((got_sum - want_sum).abs() <= 1e-5 * want_sum.abs() + 1e-6);
        }

        for &rows in &[1usize, 3, 7, 8, 9, 17] {
            for &width in &[0usize, 1, 7, 15, 16, 17, 33, 65] {
                let mut got_rows: Vec<f32> =
                    (0..rows * width).map(|_| lcg(&mut seed) * 5.0).collect();
                let mut want_rows = got_rows.clone();
                let shifts: Vec<f32> = (0..rows).map(|_| lcg(&mut seed) * 2.0).collect();
                let mut got_sums: Vec<f32> = (0..rows).map(|_| lcg(&mut seed).abs()).collect();
                let mut want_sums = got_sums.clone();
                exp_sums(&mut got_rows, width, &shifts, &mut got_sums);
                for r in 0..rows {
                    for v in &mut want_rows[r * width..(r + 1) * width] {
                        *v = exp_scalar(*v - shifts[r]);
                        want_sums[r] += *v;
                    }
                }
                for (&g, &w) in got_rows.iter().zip(&want_rows) {
                    assert!((g - w).abs() <= 1e-5 * w.abs() + 1e-6);
                }
                for (&g, &w) in got_sums.iter().zip(&want_sums) {
                    assert!((g - w).abs() <= 1e-4 * w.abs() + 1e-5);
                }
            }
        }
    }
}
