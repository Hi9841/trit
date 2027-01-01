//! Matrix-vector product with f16 weights, for the decoder. Each decoding
//! step reads every weight once, so the step is bound by memory traffic;
//! keeping the weights as stored (f16) halves it at no loss of precision.

use super::buf::Buf;
use super::fgemm::{level, Level, Weight};
use super::store::Store;
use super::team;

/// Below this total multiply-add count, run `matvec` inline.
const INLINE_WORK: usize = 131_072;
/// Above this total multiply-add count, give each thread two tasks to absorb
/// wake jitter while keeping task counts low.
const TWO_WAVE_WORK: usize = 1_000_000;

/// `src` as f16 values, rounded to the nearest: the bits of `f32_to_f16`.
pub fn narrow(src: &[f32], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len());
    let done = match level() {
        // SAFETY: every x86-64 level above scalar has F16C.
        #[cfg(target_arch = "x86_64")]
        level if level != Level::Scalar => unsafe { narrow_f16c(src, dst) },
        _ => 0,
    };
    for (d, s) in dst[done..].iter_mut().zip(&src[done..]) {
        *d = super::tensors::f32_to_f16(*s);
    }
}

/// `narrow` for whole vectors; gives the count of values it wrote.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn narrow_f16c(src: &[f32], dst: &mut [u16]) -> usize {
    use std::arch::x86_64::*;
    let (chunks, _) = src.as_chunks::<8>();
    for (chunk, out) in chunks.iter().zip(dst.as_chunks_mut::<8>().0) {
        let half = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(chunk.as_ptr()));
        _mm_storeu_si128(out.as_mut_ptr().cast(), half);
    }
    chunks.len() * 8
}

pub struct HalfDense {
    pub out_features: usize,
    pub in_features: usize,
    weight: Store<u16>,
    bias: Option<Vec<f32>>,
}

impl HalfDense {
    /// Maps a previously cached f16 layer directly from the active read cache.
    pub fn load_cached(
        tag: &str,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    ) -> Option<Self> {
        if bias.as_ref().is_some_and(|b| b.len() != out_features) {
            return None;
        }
        let weight = Store::<u16>::mapped(tag, out_features * in_features)?;
        Some(Self {
            out_features,
            in_features,
            weight,
            bias,
        })
    }

    /// `weight` is row-major `out x in` f16 bits.
    pub fn new_named(
        tag: Option<&str>,
        weight: Vec<u16>,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, String> {
        if weight.len() != out_features * in_features
            || bias.as_ref().is_some_and(|b| b.len() != out_features)
        {
            return Err(format!(
                "f16 layer {out_features}x{in_features} has {} weights",
                weight.len()
            ));
        }
        let weight = match tag {
            Some(tag) => Store::named(tag, weight),
            None => Store::weights(weight),
        };
        Ok(Self {
            out_features,
            in_features,
            weight,
            bias,
        })
    }

    /// Rows of `a` followed by rows of `b`, side by side: `[a | b]`, so one
    /// product covers `a * x + b * y` for the input `[x | y]`.
    pub fn side_by_side<T: Copy>(
        a: &[T],
        b: &[T],
        rows: usize,
        a_cols: usize,
        b_cols: usize,
    ) -> Vec<T> {
        let mut out = Vec::with_capacity(rows * (a_cols + b_cols));
        for r in 0..rows {
            out.extend_from_slice(&a[r * a_cols..(r + 1) * a_cols]);
            out.extend_from_slice(&b[r * b_cols..(r + 1) * b_cols]);
        }
        out
    }

    /// `rows` input vectors at once (`rows x in_features`), for the few
    /// decoder products that cover many frames: one pass over the weights.
    pub fn forward(&self, x: &[f32], rows: usize) -> Buf {
        super::fgemm::matmul_then(
            x,
            rows,
            self.in_features,
            &self.weight,
            self.out_features,
            self.bias.as_deref(),
            false,
        )
    }

    pub fn matvec(&self, x: &[f32]) -> Buf {
        matvec_slice(
            &self.weight,
            self.out_features,
            self.in_features,
            x,
            self.bias.as_deref(),
        )
    }
}

pub(super) fn matvec_tasks(n: usize, k: usize) -> (usize, usize) {
    let threads = team::threads().max(1);
    let work = n.saturating_mul(k);
    let row_groups = n.div_ceil(8);
    let tasks = if threads == 1 || work <= INLINE_WORK {
        1
    } else if team::is_heterogeneous() {
        // Finer chunks on mixed-capacity teams let fast cores steal from slow cores.
        (4 * threads).min(row_groups).min((work / 65_536).max(1))
    } else if work < TWO_WAVE_WORK {
        threads.min(row_groups)
    } else {
        (2 * threads).min(row_groups)
    };
    (row_groups, tasks)
}

/// Matrix-vector product `out = w * x + bias` for row-major weights `w`
/// (`n x k`: `u16` f16, `Bf16`, or `f32`). Uses 8-row FMA tiles (AVX-512, AVX2,
/// and NEON) and coarse thread tasks (`<= 2 * threads`), avoiding the hundreds
/// of tiny tasks and 3-column tiles that `fgemm::matmul_then` runs for
/// single-row decoder projections and token tables.
pub(super) fn matvec_slice<W: Weight>(
    weight: &[W],
    n: usize,
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
) -> Buf {
    assert_eq!(x.len(), k);
    assert!(weight.len() >= n * k && bias.is_none_or(|b| b.len() >= n));
    let _product = crate::prof::product(W::VECTOR_PRODUCT, n, k, 1);
    let mut out = Buf::scratch(n);
    if n == 0 {
        return out;
    }
    let level = level();
    let (row_groups, tasks) = matvec_tasks(n, k);
    let out_ptr = team::SendPtr::new(&mut out);
    team::for_each_again(tasks, |task| {
        let first = (task * row_groups / tasks) * 8;
        let end = (((task + 1) * row_groups / tasks) * 8).min(n);
        let count = end - first;
        // SAFETY: tasks cover disjoint row spans of `out`; `out` outlives `for_each`.
        let rows = unsafe { out_ptr.slice_mut(first, count) };
        let weights = &weight[first * k..end * k];
        let row_bias = bias.map(|b| &b[first..end]);
        match level {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the level was detected from the CPU.
            Level::Avx512 => unsafe { avx512_rows(weights, k, x, row_bias, rows) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the level was detected from the CPU.
            Level::Avx2 => unsafe { avx2_rows(weights, k, x, row_bias, rows) },
            #[cfg(target_arch = "aarch64")]
            Level::Neon => neon_rows(weights, k, x, row_bias, rows),
            Level::Scalar => scalar_rows(weights, k, x, row_bias, rows),
        }
    });
    out
}

/// Direct fused matrix-vector product `out = (values * scales) * x + bias`
/// for row-major Q8_0 token tables and narrow Q8 layers (`n x k`, 32 values per
/// group). Widens `i8` weights directly in SIMD registers, avoiding the f32
/// `PANEL` widening copy and re-read of `fgemm::matmul_widened`.
pub(super) fn q8_matvec(
    values: &[i8],
    scales: &[f32],
    groups: usize,
    n: usize,
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
) -> Buf {
    use super::int8::Q8_0_BLOCK;
    assert!(
        k.is_multiple_of(Q8_0_BLOCK)
            && groups == k / Q8_0_BLOCK
            && x.len() == k
            && values.len() >= n * k
            && scales.len() >= n * groups
            && bias.is_none_or(|b| b.len() >= n)
    );
    let _product = crate::prof::product(crate::prof::Product::Q8Vector, n, k, 1);
    let mut out = Buf::scratch(n);
    if n == 0 {
        return out;
    }
    let level = level();
    let (row_groups, tasks) = matvec_tasks(n, k);
    let out_ptr = team::SendPtr::new(&mut out);
    team::for_each_again(tasks, |task| {
        let first = (task * row_groups / tasks) * 8;
        let end = (((task + 1) * row_groups / tasks) * 8).min(n);
        let count = end - first;
        // SAFETY: tasks cover disjoint row spans of `out`; `out` outlives `for_each`.
        let rows = unsafe { out_ptr.slice_mut(first, count) };
        let vals = &values[first * k..end * k];
        let sc = &scales[first * groups..end * groups];
        let row_bias = bias.map(|b| &b[first..end]);
        match level {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the level was detected from the CPU.
            Level::Avx512 => unsafe { avx512_q8_rows(vals, sc, groups, k, x, row_bias, rows) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the level was detected from the CPU.
            Level::Avx2 => unsafe { avx2_q8_rows(vals, sc, groups, k, x, row_bias, rows) },
            #[cfg(target_arch = "aarch64")]
            Level::Neon => neon_q8_rows(vals, sc, groups, k, x, row_bias, rows),
            Level::Scalar => scalar_q8_rows(vals, sc, groups, k, x, row_bias, rows),
        }
    });
    out
}

/// Computes `out[..rows.len()]` for `weight[rows, ..] * x + bias` on the calling thread.
pub(super) fn matvec_rows_into<W: Weight>(
    weight: &[W],
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    rows: std::ops::Range<usize>,
    out: &mut [f32],
) {
    if rows.is_empty() {
        return;
    }
    let weights = &weight[rows.start * k..rows.end * k];
    let row_bias = bias.map(|b| &b[rows.start..rows.end]);
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the level was detected from the CPU.
        Level::Avx512 => unsafe { avx512_rows(weights, k, x, row_bias, out) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the level was detected from the CPU.
        Level::Avx2 => unsafe { avx2_rows(weights, k, x, row_bias, out) },
        #[cfg(target_arch = "aarch64")]
        Level::Neon => neon_rows(weights, k, x, row_bias, out),
        Level::Scalar => scalar_rows(weights, k, x, row_bias, out),
    }
}

fn tiled_argmax(
    n: usize,
    inv_scale: f32,
    project: impl Fn(std::ops::Range<usize>, &mut [f32]) + Sync,
) -> usize {
    super::fgemm::parallel_argmax(1, |worker, best| {
        let rows = worker.aligned_range(n, 8);
        let mut tile = [0.0; 64];
        for start in (rows.start..rows.end).step_by(tile.len()) {
            let end = (start + tile.len()).min(rows.end);
            let out = &mut tile[..end - start];
            project(start..end, out);
            best[0].scan(out, start, inv_scale);
        }
    })[0]
}

/// Fused parallel single-row `argmax` for f32/f16/bf16 weights (zero logits buffer).
pub(super) fn matvec_argmax<W: Weight>(
    weight: &[W],
    n: usize,
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    inv_scale: f32,
) -> usize {
    assert_eq!(x.len(), k);
    assert!(weight.len() >= n * k && bias.is_none_or(|b| b.len() >= n));
    let _product = crate::prof::product(W::VECTOR_PRODUCT, n, k, 1);
    tiled_argmax(n, inv_scale, |rows, out| {
        matvec_rows_into(weight, k, x, bias, rows, out)
    })
}

/// Computes `out[..rows.len()]` for row-major Q8_0 weights on the calling thread.
#[allow(clippy::too_many_arguments)]
pub(super) fn q8_matvec_rows_into(
    values: &[i8],
    scales: &[f32],
    groups: usize,
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    rows: std::ops::Range<usize>,
    out: &mut [f32],
) {
    if rows.is_empty() {
        return;
    }
    let vals = &values[rows.start * k..rows.end * k];
    let sc = &scales[rows.start * groups..rows.end * groups];
    let row_bias = bias.map(|b| &b[rows.start..rows.end]);
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the level was detected from the CPU.
        Level::Avx512 => unsafe { avx512_q8_rows(vals, sc, groups, k, x, row_bias, out) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the level was detected from the CPU.
        Level::Avx2 => unsafe { avx2_q8_rows(vals, sc, groups, k, x, row_bias, out) },
        #[cfg(target_arch = "aarch64")]
        Level::Neon => neon_q8_rows(vals, sc, groups, k, x, row_bias, out),
        Level::Scalar => scalar_q8_rows(vals, sc, groups, k, x, row_bias, out),
    }
}

/// Fused parallel single-row `argmax` for row-major Q8_0 weights (zero logits buffer).
#[allow(clippy::too_many_arguments)]
pub(super) fn q8_matvec_argmax(
    values: &[i8],
    scales: &[f32],
    groups: usize,
    n: usize,
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    inv_scale: f32,
) -> usize {
    use super::int8::Q8_0_BLOCK;
    assert!(
        k.is_multiple_of(Q8_0_BLOCK)
            && groups == k / Q8_0_BLOCK
            && x.len() == k
            && values.len() >= n * k
            && scales.len() >= n * groups
            && bias.is_none_or(|b| b.len() >= n)
    );
    let _product = crate::prof::product(crate::prof::Product::Q8Vector, n, k, 1);
    tiled_argmax(n, inv_scale, |rows, out| {
        q8_matvec_rows_into(values, scales, groups, k, x, bias, rows, out)
    })
}

fn scalar_q8_rows(
    values: &[i8],
    scales: &[f32],
    groups: usize,
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use super::int8::Q8_0_BLOCK;
    for r in 0..out.len() {
        let row = &values[r * k..(r + 1) * k];
        let sc = &scales[r * groups..(r + 1) * groups];
        let mut total = 0.0f32;
        for (g, &scale) in sc.iter().enumerate() {
            let off = g * Q8_0_BLOCK;
            let mut dot = 0.0f32;
            for (&w, &v) in row[off..off + Q8_0_BLOCK]
                .iter()
                .zip(&x[off..off + Q8_0_BLOCK])
            {
                dot += f32::from(w) * v;
            }
            total += dot * scale;
        }
        if let Some(bias) = bias {
            total += bias[r];
        }
        out[r] = total;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_q8_rows(
    values: &[i8],
    scales: &[f32],
    groups: usize,
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let mut first = 0;
    if !k.is_multiple_of(4096) {
        while first + 8 <= out.len() {
            avx512_q8_tile::<8>(
                &values[first * k..],
                &scales[first * groups..],
                groups,
                k,
                x,
                bias.map(|b| &b[first..]),
                &mut out[first..],
            );
            first += 8;
        }
    }
    while first + 4 <= out.len() {
        avx512_q8_tile::<4>(
            &values[first * k..],
            &scales[first * groups..],
            groups,
            k,
            x,
            bias.map(|b| &b[first..]),
            &mut out[first..],
        );
        first += 4;
    }
    while first < out.len() {
        avx512_q8_tile::<1>(
            &values[first * k..],
            &scales[first * groups..],
            groups,
            k,
            x,
            bias.map(|b| &b[first..]),
            &mut out[first..],
        );
        first += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop)]
unsafe fn avx512_q8_tile<const R: usize>(
    values: &[i8],
    scales: &[f32],
    groups: usize,
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    assert!(
        values.len() >= R * k
            && scales.len() >= R * groups
            && out.len() >= R
            && x.len() >= k
            && k == groups * 32
            && bias.is_none_or(|b| b.len() >= R)
    );
    let mut acc = [_mm512_setzero_ps(); R];
    for g in 0..groups {
        let off = g * 32;
        let x0 = _mm512_loadu_ps(x.as_ptr().add(off));
        let x1 = _mm512_loadu_ps(x.as_ptr().add(off + 16));
        for r in 0..R {
            let wp = values.as_ptr().add(r * k + off);
            let v0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(wp.cast())));
            let v1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(wp.add(16).cast())));
            let prod = _mm512_fmadd_ps(v1, x1, _mm512_mul_ps(v0, x0));
            let s = _mm512_set1_ps(*scales.as_ptr().add(r * groups + g));
            acc[r] = _mm512_fmadd_ps(prod, s, acc[r]);
        }
    }
    if R == 8 || R == 4 {
        for chunk in (0..R).step_by(4) {
            let mut sum = super::fgemm::avx512_hsum4(
                acc[chunk],
                acc[chunk + 1],
                acc[chunk + 2],
                acc[chunk + 3],
            );
            if let Some(bias) = bias {
                sum = _mm_add_ps(sum, _mm_loadu_ps(bias.as_ptr().add(chunk)));
            }
            _mm_storeu_ps(out.as_mut_ptr().add(chunk), sum);
        }
        return;
    }
    for r in 0..R {
        let mut total = _mm512_reduce_add_ps(acc[r]);
        if let Some(bias) = bias {
            total += bias[r];
        }
        out[r] = total;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_q8_rows(
    values: &[i8],
    scales: &[f32],
    groups: usize,
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let mut first = 0;
    while first + 4 <= out.len() {
        avx2_q8_tile::<4>(
            &values[first * k..],
            &scales[first * groups..],
            groups,
            k,
            x,
            bias.map(|b| &b[first..]),
            &mut out[first..],
        );
        first += 4;
    }
    while first < out.len() {
        avx2_q8_tile::<1>(
            &values[first * k..],
            &scales[first * groups..],
            groups,
            k,
            x,
            bias.map(|b| &b[first..]),
            &mut out[first..],
        );
        first += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop)]
unsafe fn avx2_q8_tile<const R: usize>(
    values: &[i8],
    scales: &[f32],
    groups: usize,
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    assert!(
        values.len() >= R * k
            && scales.len() >= R * groups
            && out.len() >= R
            && x.len() >= k
            && k == groups * 32
            && bias.is_none_or(|b| b.len() >= R)
    );
    let mut acc = [_mm256_setzero_ps(); R];
    for g in 0..groups {
        let off = g * 32;
        let x0 = _mm256_loadu_ps(x.as_ptr().add(off));
        let x1 = _mm256_loadu_ps(x.as_ptr().add(off + 8));
        let x2 = _mm256_loadu_ps(x.as_ptr().add(off + 16));
        let x3 = _mm256_loadu_ps(x.as_ptr().add(off + 24));
        for r in 0..R {
            let wp = values.as_ptr().add(r * k + off);
            let w01 = _mm_loadu_si128(wp.cast());
            let w23 = _mm_loadu_si128(wp.add(16).cast());
            let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w01));
            let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128::<8>(w01)));
            let v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w23));
            let v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128::<8>(w23)));
            let p0 = _mm256_fmadd_ps(v1, x1, _mm256_mul_ps(v0, x0));
            let p1 = _mm256_fmadd_ps(v3, x3, _mm256_mul_ps(v2, x2));
            let s = _mm256_broadcast_ss(&*scales.as_ptr().add(r * groups + g));
            acc[r] = _mm256_fmadd_ps(_mm256_add_ps(p0, p1), s, acc[r]);
        }
    }
    if R == 4 {
        let mut sum = super::fgemm::avx2_hsum4(acc[0], acc[1], acc[2], acc[3]);
        if let Some(bias) = bias {
            sum = _mm_add_ps(sum, _mm_loadu_ps(bias.as_ptr()));
        }
        _mm_storeu_ps(out.as_mut_ptr(), sum);
        return;
    }
    for r in 0..R {
        let mut total = super::fgemm::avx2_hsum(acc[r]);
        if let Some(bias) = bias {
            total += bias[r];
        }
        out[r] = total;
    }
}

#[cfg(target_arch = "aarch64")]
fn neon_q8_rows(
    values: &[i8],
    scales: &[f32],
    groups: usize,
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let mut first = 0;
    if !k.is_multiple_of(4096) {
        while first + 8 <= out.len() {
            neon_q8_tile::<8>(
                &values[first * k..],
                &scales[first * groups..],
                groups,
                k,
                x,
                bias.map(|b| &b[first..]),
                &mut out[first..],
            );
            first += 8;
        }
    }
    while first + 4 <= out.len() {
        neon_q8_tile::<4>(
            &values[first * k..],
            &scales[first * groups..],
            groups,
            k,
            x,
            bias.map(|b| &b[first..]),
            &mut out[first..],
        );
        first += 4;
    }
    while first < out.len() {
        neon_q8_tile::<1>(
            &values[first * k..],
            &scales[first * groups..],
            groups,
            k,
            x,
            bias.map(|b| &b[first..]),
            &mut out[first..],
        );
        first += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::needless_range_loop)]
fn neon_q8_tile<const R: usize>(
    values: &[i8],
    scales: &[f32],
    groups: usize,
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    assert!(
        values.len() >= R * k
            && scales.len() >= R * groups
            && out.len() >= R
            && x.len() >= k
            && k == groups * 32
            && bias.is_none_or(|b| b.len() >= R)
    );
    // SAFETY: assert above bounds every load and store.
    unsafe {
        let mut acc = [vdupq_n_f32(0.0); R];
        for g in 0..groups {
            let off = g * 32;
            let xv = [
                vld1q_f32(x.as_ptr().add(off)),
                vld1q_f32(x.as_ptr().add(off + 4)),
                vld1q_f32(x.as_ptr().add(off + 8)),
                vld1q_f32(x.as_ptr().add(off + 12)),
                vld1q_f32(x.as_ptr().add(off + 16)),
                vld1q_f32(x.as_ptr().add(off + 20)),
                vld1q_f32(x.as_ptr().add(off + 24)),
                vld1q_f32(x.as_ptr().add(off + 28)),
            ];
            for r in 0..R {
                let wp = values.as_ptr().add(r * k + off);
                let lo = vld1q_s8(wp);
                let hi = vld1q_s8(wp.add(16));
                let l0 = vmovl_s8(vget_low_s8(lo));
                let l1 = vmovl_high_s8(lo);
                let h0 = vmovl_s8(vget_low_s8(hi));
                let h1 = vmovl_high_s8(hi);
                let mut p0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))), xv[0]);
                let mut p1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(l0)), xv[1]);
                p0 = vfmaq_f32(p0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))), xv[2]);
                p1 = vfmaq_f32(p1, vcvtq_f32_s32(vmovl_high_s16(l1)), xv[3]);
                p0 = vfmaq_f32(p0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), xv[4]);
                p1 = vfmaq_f32(p1, vcvtq_f32_s32(vmovl_high_s16(h0)), xv[5]);
                p0 = vfmaq_f32(p0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))), xv[6]);
                p1 = vfmaq_f32(p1, vcvtq_f32_s32(vmovl_high_s16(h1)), xv[7]);
                acc[r] = vfmaq_n_f32(
                    acc[r],
                    vaddq_f32(p0, p1),
                    *scales.as_ptr().add(r * groups + g),
                );
            }
        }
        if R == 8 || R == 4 {
            for chunk in (0..R).step_by(4) {
                let mut sum = vpaddq_f32(
                    vpaddq_f32(acc[chunk], acc[chunk + 1]),
                    vpaddq_f32(acc[chunk + 2], acc[chunk + 3]),
                );
                if let Some(bias) = bias {
                    sum = vaddq_f32(sum, vld1q_f32(bias.as_ptr().add(chunk)));
                }
                vst1q_f32(out.as_mut_ptr().add(chunk), sum);
            }
            return;
        }
        for r in 0..R {
            let mut total = vaddvq_f32(acc[r]);
            if let Some(bias) = bias {
                total += bias[r];
            }
            out[r] = total;
        }
    }
}

fn scalar_rows<W: Weight>(
    weights: &[W],
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    for (r, (row, o)) in weights.chunks_exact(k).zip(out.iter_mut()).enumerate() {
        let mut total: f32 = row.iter().zip(x).map(|(w, v)| w.to_f32() * v).sum();
        if let Some(bias) = bias {
            total += bias[r];
        }
        *o = total;
    }
}

/// Rows per pass of the 256-bit and 128-bit SIMD paths. One row is one chain
/// of dependent FMAs, which waits on their latency; four chains overlap and
/// share the loads of `x`. Each row's sum keeps its order, so the values do
/// not change.
const ROWS_AT_ONCE: usize = 4;

/// Dispatches 8-row (halving `x` loads, skipped on 4 KB row aliases),
/// `ROWS_AT_ONCE`-row, and 1-row tiles across `out`.
macro_rules! tile_rows {
    ($tile:ident, $W:ty, $weights:expr, $k:expr, $x:expr, $bias:expr, $out:expr) => {{
        let mut first = 0;
        if !$k.is_multiple_of(<$W as Weight>::ALIAS_K) {
            while first + 8 <= $out.len() {
                let b = $bias.map(|b| &b[first..]);
                $tile::<$W, 8>(&$weights[first * $k..], $k, $x, b, &mut $out[first..]);
                first += 8;
            }
        }
        while first + ROWS_AT_ONCE <= $out.len() {
            let b = $bias.map(|b| &b[first..]);
            $tile::<$W, ROWS_AT_ONCE>(&$weights[first * $k..], $k, $x, b, &mut $out[first..]);
            first += ROWS_AT_ONCE;
        }
        while first < $out.len() {
            let b = $bias.map(|b| &b[first..]);
            $tile::<$W, 1>(&$weights[first * $k..], $k, $x, b, &mut $out[first..]);
            first += 1;
        }
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma,f16c")]
unsafe fn avx512_rows<W: Weight>(
    weights: &[W],
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    tile_rows!(avx512_tile, W, weights, k, x, bias, out);
}

/// `R` rows of `weights` from its start into `out[..R]`, adding `bias[..R]` if present.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma,f16c")]
#[allow(clippy::needless_range_loop)]
unsafe fn avx512_tile<W: Weight, const R: usize>(
    weights: &[W],
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    assert!(
        weights.len() >= R * k
            && out.len() >= R
            && x.len() >= k
            && bias.is_none_or(|b| b.len() >= R)
    );
    let mut acc = [_mm512_setzero_ps(); R];
    let mut i = 0;
    while i + 16 <= k {
        let xv = _mm512_loadu_ps(x.as_ptr().add(i));
        for r in 0..R {
            let w = W::load16(weights.as_ptr().add(r * k + i));
            acc[r] = _mm512_fmadd_ps(w, xv, acc[r]);
        }
        i += 16;
    }
    if i < k {
        let mask = (1u32 << (k - i)).wrapping_sub(1) as __mmask16;
        let xv = _mm512_maskz_loadu_ps(mask, x.as_ptr().add(i));
        for r in 0..R {
            let w = W::load16_masked(weights.as_ptr().add(r * k + i), mask);
            acc[r] = _mm512_fmadd_ps(w, xv, acc[r]);
        }
        i = k;
    }
    if i == k && (R == 8 || R == 4) {
        for chunk in (0..R).step_by(4) {
            let mut sum = super::fgemm::avx512_hsum4(
                acc[chunk],
                acc[chunk + 1],
                acc[chunk + 2],
                acc[chunk + 3],
            );
            if let Some(bias) = bias {
                sum = _mm_add_ps(sum, _mm_loadu_ps(bias.as_ptr().add(chunk)));
            }
            _mm_storeu_ps(out.as_mut_ptr().add(chunk), sum);
        }
        return;
    }
    for r in 0..R {
        let mut total = _mm512_reduce_add_ps(acc[r]);
        for j in i..k {
            total += weights[r * k + j].to_f32() * x[j];
        }
        if let Some(bias) = bias {
            total += bias[r];
        }
        out[r] = total;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn avx2_rows<W: Weight>(
    weights: &[W],
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    tile_rows!(avx2_tile, W, weights, k, x, bias, out);
}

/// `R` rows of `weights` from its start into `out[..R]`, adding `bias[..R]` if present.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::needless_range_loop)]
unsafe fn avx2_tile<W: Weight, const R: usize>(
    weights: &[W],
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    assert!(
        weights.len() >= R * k
            && out.len() >= R
            && x.len() >= k
            && bias.is_none_or(|b| b.len() >= R)
    );
    let mut acc = [_mm256_setzero_ps(); R];
    let mut i = 0;
    while i + 8 <= k {
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        for r in 0..R {
            let w = W::load8(weights.as_ptr().add(r * k + i));
            acc[r] = _mm256_fmadd_ps(w, xv, acc[r]);
        }
        i += 8;
    }
    if i == k && (R == 8 || R == 4) {
        for chunk in (0..R).step_by(4) {
            let mut sum = super::fgemm::avx2_hsum4(
                acc[chunk],
                acc[chunk + 1],
                acc[chunk + 2],
                acc[chunk + 3],
            );
            if let Some(bias) = bias {
                sum = _mm_add_ps(sum, _mm_loadu_ps(bias.as_ptr().add(chunk)));
            }
            _mm_storeu_ps(out.as_mut_ptr().add(chunk), sum);
        }
        return;
    }
    for r in 0..R {
        let mut total = super::fgemm::avx2_hsum(acc[r]);
        for j in i..k {
            total += weights[r * k + j].to_f32() * x[j];
        }
        if let Some(bias) = bias {
            total += bias[r];
        }
        out[r] = total;
    }
}

#[cfg(target_arch = "aarch64")]
fn neon_rows<W: Weight>(weights: &[W], k: usize, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
    tile_rows!(neon_tile, W, weights, k, x, bias, out);
}

/// Evaluate only the requested rows, retaining the ordinary NEON reduction order.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) fn matvec_selected(w: &[f32], x: &[f32], bias: Option<&[f32]>, ids: &[usize]) -> Buf {
    let k = x.len();
    let _product = crate::prof::product(f32::VECTOR_PRODUCT, ids.len(), k, 1);
    let mut out = Buf::scratch(ids.len());
    if ids.is_empty() {
        return out;
    }
    let (groups, tasks) = matvec_tasks(ids.len(), k);
    let chunk = groups.div_ceil(tasks) * 8;
    team::chunks_mut(&mut out, chunk, |task, part| {
        let rows = &ids[task * chunk..][..part.len()];
        for (src, dst) in rows.chunks(8).zip(part.chunks_mut(8)) {
            if let Ok(tile) = <[usize; 8]>::try_from(src) {
                let b = bias.map(|v| tile.map(|id| v[id]));
                neon_dot(
                    tile.map(|id| &w[id * k..][..k]),
                    x,
                    b.as_ref().map(|v| v.as_slice()),
                    dst,
                );
            } else {
                for (&id, to) in src.iter().zip(dst) {
                    neon_tile::<_, 1>(
                        &w[id * k..],
                        k,
                        x,
                        bias.map(|v| &v[id..]),
                        std::slice::from_mut(to),
                    );
                }
            }
        }
    });
    out
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn neon_tile<W: Weight, const R: usize>(
    weights: &[W],
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let rows = std::array::from_fn::<_, R, _>(|r| &weights[r * k..][..k]);
    neon_dot(rows, &x[..k], bias, out);
}

/// Two accumulators per row, loading 8 weights per step via `W::load8_neon`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn neon_dot<W: Weight, const R: usize>(
    rows: [&[W]; R],
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let k = x.len();
    assert!(
        rows.iter().all(|row| row.len() == k)
            && out.len() >= R
            && bias.is_none_or(|b| b.len() >= R)
    );
    // SAFETY: every weight row holds k elements, just like x. The bias and output cover R rows.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); 2]; R];
        let mut i = 0;
        while i + 8 <= k {
            let xv = [
                vld1q_f32(x.as_ptr().add(i)),
                vld1q_f32(x.as_ptr().add(i + 4)),
            ];
            for r in 0..R {
                let (w0, w1) = W::load8_neon(rows[r].as_ptr().add(i));
                acc[r][0] = vfmaq_f32(acc[r][0], w0, xv[0]);
                acc[r][1] = vfmaq_f32(acc[r][1], w1, xv[1]);
            }
            i += 8;
        }
        if i + 4 <= k {
            let xv = vld1q_f32(x.as_ptr().add(i));
            for r in 0..R {
                let w = W::load4(rows[r].as_ptr().add(i));
                acc[r][0] = vfmaq_f32(acc[r][0], w, xv);
            }
            i += 4;
        }
        if i == k && (R == 8 || R == 4) {
            for chunk in (0..R).step_by(4) {
                let s0 = vaddq_f32(acc[chunk][0], acc[chunk][1]);
                let s1 = vaddq_f32(acc[chunk + 1][0], acc[chunk + 1][1]);
                let s2 = vaddq_f32(acc[chunk + 2][0], acc[chunk + 2][1]);
                let s3 = vaddq_f32(acc[chunk + 3][0], acc[chunk + 3][1]);
                let mut sum = vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3));
                if let Some(bias) = bias {
                    sum = vaddq_f32(sum, vld1q_f32(bias.as_ptr().add(chunk)));
                }
                vst1q_f32(out.as_mut_ptr().add(chunk), sum);
            }
            return;
        }
        for r in 0..R {
            let mut total = vaddvq_f32(vaddq_f32(acc[r][0], acc[r][1]));
            for j in i..k {
                total += rows[r][j].to_f32() * x[j];
            }
            if let Some(bias) = bias {
                total += bias[r];
            }
            out[r] = total;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tensors::f32_to_f16;
    use super::*;

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        bits * 2.0 - 1.0
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn masked_joint_matches_dense_for_scattered_rows_and_duration_tail() {
        use crate::cpu::{gemm::Dense, store};

        let (n, k) = (1031, 512);
        let mut seed = 91;
        // Keep the last six entries (blank and five durations), and leave a
        // partial tile even when every other vocabulary row is masked.
        let banned: Vec<_> = (0..n - 6).step_by(2).collect();
        let x: Vec<_> = (0..k).map(|_| lcg(&mut seed)).collect();
        for bias in [None, Some((0..n).map(|_| lcg(&mut seed)).collect())] {
            let weights = (0..n * k).map(|_| lcg(&mut seed)).collect();
            let layer = store::in_turn(|| Dense::new(weights, bias, n, k).unwrap());
            assert!(layer.masked_matvec(&[]).is_none());
            assert!(layer.masked_matvec(&banned[..16]).is_none());
            assert!(layer.masked_matvec(&(0..n).collect::<Vec<_>>()).is_none());
            let selected = layer.masked_matvec(&banned);
            if level() != Level::Neon {
                assert!(selected.is_none());
                continue;
            }
            let score = selected.unwrap();
            for input in [&x, &vec![0.0; k]] {
                let mut expected = layer.forward(input, 1);
                for &id in &banned {
                    expected[id] = f32::NEG_INFINITY;
                }
                let got = score(input);
                assert_eq!(got.len(), n);
                for (a, b) in got.iter().zip(expected.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }

    #[test]
    fn half_dense_matvec_and_forward_cover_all_row_and_k_paths() {
        let mut seed = 0xdead_beef_cafe_1234u64;
        // Includes non-2048 k (8-row SIMD tiles), k = 2048 (4-row alias guard),
        // odd k tails, and every row remainder 0..=17 plus multi-task n = 131.
        for (n, k) in [
            (0usize, 16usize),
            (1, 1),
            (3, 7),
            (4, 8),
            (5, 15),
            (7, 16),
            (8, 17),
            (9, 32),
            (15, 33),
            (16, 64),
            (17, 640),
            (131, 640),
            (17, 2048),
        ] {
            let w_bits: Vec<u16> = (0..n * k).map(|_| f32_to_f16(lcg(&mut seed))).collect();
            let bias: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 0.5).collect();
            let x: Vec<f32> = (0..k).map(|_| lcg(&mut seed)).collect();
            let tol = (k as f32).sqrt() * 2e-5 + 1e-4;

            for use_bias in [false, true] {
                let b_opt = use_bias.then(|| bias.clone());
                let layer = crate::cpu::store::in_turn(|| {
                    HalfDense::new_named(None, w_bits.clone(), b_opt, n, k)
                })
                .expect("valid HalfDense");
                let got = layer.matvec(&x);
                let mut want = vec![0.0f32; n];
                scalar_rows(
                    &w_bits,
                    k,
                    &x,
                    use_bias.then_some(bias.as_slice()),
                    &mut want,
                );
                assert_eq!(got.len(), n);
                for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        g.is_finite() && (g - w).abs() <= tol,
                        "matvec n={n} k={k} bias={use_bias} at {i}: got={g} want={w}"
                    );
                }

                // Native Bf16 and F32 matvec_slice must match scalar_rows within tolerance.
                let bf_bits: Vec<crate::cpu::fgemm::Bf16> = (0..n * k)
                    .map(|_| crate::cpu::fgemm::Bf16((lcg(&mut seed).to_bits() >> 16) as u16))
                    .collect();
                let f32_vals: Vec<f32> = bf_bits.iter().map(|b| b.to_f32()).collect();
                let mut want_bf = vec![0.0f32; n];
                scalar_rows(
                    &bf_bits,
                    k,
                    &x,
                    use_bias.then_some(bias.as_slice()),
                    &mut want_bf,
                );
                let got_bf = matvec_slice(&bf_bits, n, k, &x, use_bias.then_some(bias.as_slice()));
                let got_f32 =
                    matvec_slice(&f32_vals, n, k, &x, use_bias.then_some(bias.as_slice()));
                for (i, ((&gb, &gf), &w)) in
                    got_bf.iter().zip(got_f32.iter()).zip(&want_bf).enumerate()
                {
                    assert!(
                        gb.is_finite() && (gb - w).abs() <= tol && (gf - w).abs() <= tol,
                        "bf16/f32 matvec n={n} k={k} bias={use_bias} at {i}: bf={gb} f32={gf} want={w}"
                    );
                }

                // Multi-row forward must match row-by-row matvec.
                if n > 0 && k <= 64 {
                    let rows = 5;
                    let batch_x: Vec<f32> = (0..rows * k).map(|_| lcg(&mut seed)).collect();
                    let batch_got = layer.forward(&batch_x, rows);
                    for r in 0..rows {
                        let single = layer.matvec(&batch_x[r * k..(r + 1) * k]);
                        for (c, (&bg, &sg)) in batch_got[r * n..(r + 1) * n]
                            .iter()
                            .zip(single.iter())
                            .enumerate()
                        {
                            assert!(
                                (bg - sg).abs() <= tol,
                                "forward n={n} k={k} r={r} c={c}: got={bg} want={sg}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn q8_matvec_matches_scalar_across_shapes_and_biases() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        for (n, k) in [
            (0usize, 32usize),
            (1, 32),
            (3, 32),
            (4, 64),
            (5, 64),
            (7, 96),
            (8, 128),
            (9, 128),
            (15, 256),
            (16, 1024),
            (17, 1024),
            (131, 1024),
            (17, 4096),
        ] {
            let groups = k / 32;
            let values: Vec<i8> = (0..n * k)
                .map(|_| (lcg(&mut seed) * 127.0).round() as i8)
                .collect();
            let scales: Vec<f32> = (0..n * groups)
                .map(|_| lcg(&mut seed).abs() * 0.05)
                .collect();
            let bias: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 0.5).collect();
            let x: Vec<f32> = (0..k).map(|_| lcg(&mut seed)).collect();
            let tol = (k as f32).sqrt() * 2e-4 + 1e-4;
            for use_bias in [false, true] {
                let b = use_bias.then_some(bias.as_slice());
                let got = q8_matvec(&values, &scales, groups, n, k, &x, b);
                let mut want = vec![0.0f32; n];
                scalar_q8_rows(&values, &scales, groups, k, &x, b, &mut want);
                assert_eq!(got.len(), n);
                for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        g.is_finite() && (g - w).abs() <= tol,
                        "q8_matvec n={n} k={k} bias={use_bias} at {i}: got={g} want={w}"
                    );
                }
            }
        }
    }
}
