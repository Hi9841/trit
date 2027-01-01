//! Int8 weights with one scale per row and group of inputs: 128-value
//! groups quantized at load from f32 or f16 (`Precision::Int8`), or ggml's
//! Q8_0 blocks of 32 with f16 scales, taken as stored (`Precision::Q8_0`).
//! Activations go through the same i8 quantizer as the ternary layers
//! (`kernels::Quantized`), in groups of the same size, so a product is
//! i8 x i8 dot products in i32, one f32 scale pair per group. Q8_0 rounds
//! the activation scales to f16, as ggml's `vec_dot_q8_0_q8_0` reads them.
//!
//! VNNI (AVX-512, or 256-bit AVX-VNNI on Intel client CPUs without
//! AVX-512): `vpdpbusd` multiplies unsigned by signed bytes, so each weight
//! byte is stored flipped, as `w + 128`, and `128 * sum(x)` per group (the
//! quantizer computes the sums) comes off again. AVX2: unsigned `|x|` times
//! `w ^ sign_mask(x)` via `vpmaddubsw`, plus `sum_{x < 0} |x|` per group.
//! Since `x_abs * (w ^ 0xFF) = (-x) * (-w - 1) = w * x - |x|`, the bias
//! depends only on `x`, pair sums lie in `[-32768, 32512]` (zero saturation
//! across all of `[-128, 127]^2`, including `-128`), and `vpxor` avoids
//! `vpsignb` port contention. Arm: `sdot` with the dot product
//! feature, widening multiplies on plain NEON; both take signed bytes.

use super::buf::Buf;
#[cfg(target_arch = "aarch64")]
use super::kernels::neon;
use super::kernels::{Isa, QuantRef, QuantSpec, Quantized, GROUP};
use super::store::Store;
use super::team;

pub(super) use super::kernels::OutPtr;

/// The product kernel. The activation quantizer follows `Isa`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Path {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// 8 outputs per block with 256-bit `vpdpbusd` (VEX form, AVX-VNNI).
    #[cfg(target_arch = "x86_64")]
    Vnni256Vex,
    /// 8 outputs per block with 256-bit `vpdpbusd` (EVEX form, AVX-512 VNNI + VL).
    #[cfg(target_arch = "x86_64")]
    Vnni256Evex,
    #[cfg(target_arch = "x86_64")]
    Vnni512,
    /// 8 outputs per block, widening multiplies (every arm64 CPU).
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// 8 outputs per block with `sdot` (Armv8.2 dot product, every Apple M chip).
    #[cfg(target_arch = "aarch64")]
    NeonDot,
    /// 8 outputs per block with `smmla` (Armv8.6 int8 matrix multiply: Apple
    /// M2 and later, recent Arm cores): 2 x 2 dot products of 8 bytes per
    /// instruction, twice the products of `sdot`. `TRIT_ISA=dotprod` forces
    /// `NeonDot` on such a CPU.
    #[cfg(target_arch = "aarch64")]
    NeonMmla,
}

impl Path {
    fn rows(self) -> usize {
        match self {
            Self::Scalar => 1,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 | Self::Vnni256Vex | Self::Vnni256Evex => 8,
            #[cfg(target_arch = "x86_64")]
            Self::Vnni512 => 16,
            #[cfg(target_arch = "aarch64")]
            Self::Neon | Self::NeonDot | Self::NeonMmla => 8,
        }
    }

    /// The index of weight (`row`, `kk`) of a layer `k` wide in the packed
    /// bytes. Scalar: row-major. `NeonMmla`: `[n / 8][k / 8][8][8]`, so one
    /// 16-byte load holds 8 inputs of two rows. Other SIMD paths:
    /// `[n / rows][k / 4][rows][4]`, so one load holds four inputs of
    /// `rows` outputs.
    fn at(self, k: usize, row: usize, kk: usize) -> usize {
        let rows = self.rows();
        let (block, r) = (row / rows, row % rows);
        match self {
            Self::Scalar => row * k + kk,
            #[cfg(target_arch = "aarch64")]
            Self::NeonMmla => ((block * (k / 8) + kk / 8) * rows + r) * 8 + kk % 8,
            _ => ((block * (k / 4) + kk / 4) * rows + r) * 4 + kk % 4,
        }
    }

    fn flipped(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        return matches!(self, Self::Vnni256Vex | Self::Vnni256Evex | Self::Vnni512);
        #[cfg(not(target_arch = "x86_64"))]
        false
    }
}

/// Defines `2 blocks (2 * ROWS outputs) x F frames` VNNI kernels (AVX-512 512-bit,
/// AVX-VNNI 256-bit VEX, and AVX-512-VL 256-bit EVEX) with L1d K-blocking and a
/// 2-chain single-frame fast path, keeping identical register allocation and zero spills.
#[cfg(target_arch = "x86_64")]
macro_rules! define_vnni {
    (
        $task:ident, $tile_k:ident, $tile:ident, $m1:ident,
        feature = $feature:literal,
        fvec = $FV:ident, ivec = $IV:ident,
        rows = $ROWS:literal, max_f = $MAX_F:literal,
        k_bytes = $K_BYTES:literal, min_k = $MIN_K:literal, strip = $STRIP:literal,
        tails = [$($tail:literal),+],
        zero_ps = $zero_ps:ident, zero_si = $zero_si:ident,
        set1_ps = $set1_ps:ident, set1_epi32 = $set1_epi32:ident,
        loadu_ps = $loadu_ps:ident, storeu_ps = $storeu_ps:ident,
        loadu_si = $loadu_si:ident, add_ps = $add_ps:ident, mul_ps = $mul_ps:ident,
        fmadd_ps = $fmadd_ps:ident, cvtepi32_ps = $cvtepi32_ps:ident,
        add_epi32 = $add_epi32:ident, dpbusd = $dpbusd:path
    ) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feature)]
        unsafe fn $task(
            &self,
            q: QuantRef<'_>,
            task: usize,
            frames: std::ops::Range<usize>,
            bias: Option<&[f32]>,
            out: OutPtr,
        ) {
            use std::arch::x86_64::$FV;
            let groups = self.k / self.group;
            let k_groups = ($K_BYTES / self.group).max(1);
            if self.k >= $MIN_K && groups > k_groups && frames.end - frames.start > $MAX_F {
                let mut buf = std::mem::MaybeUninit::<[[$FV; $STRIP]; 2]>::uninit();
                let base0 = buf.as_mut_ptr().cast::<$FV>();
                let base1 = base0.add($STRIP);
                macro_rules! run_strip {
                    ($first:literal, $last:literal, $ss:expr, $sl:expr, $g0:expr, $g1:expr) => {{
                        let mut off = 0;
                        while off + $MAX_F <= $sl {
                            self.$tile_k::<$MAX_F, $first, $last>(
                                q, task, $ss + off, $g0..$g1, base0.add(off), base1.add(off), bias, out,
                            );
                            off += $MAX_F;
                        }
                        match $sl - off {
                            1 => self.$tile_k::<1, $first, $last>(
                                q, task, $ss + off, $g0..$g1, base0.add(off), base1.add(off), bias, out,
                            ),
                            $($tail => self.$tile_k::<$tail, $first, $last>(
                                q, task, $ss + off, $g0..$g1, base0.add(off), base1.add(off), bias, out,
                            ),)+
                            _ => {}
                        }
                    }};
                }
                // Use the full `$STRIP` (96 on AVX-512) when the entire slice fits in one
                // strip (eliminating a second weight reload for m = 49..96 clips), and
                // cap at 48 for large encoders (e.g. Whisper m = 1500) to keep L1d hot.
                let strip_cap = if frames.end - frames.start <= $STRIP {
                    $STRIP
                } else {
                    48usize.min($STRIP)
                };
                let mut strip_start = frames.start;
                while strip_start < frames.end {
                    let strip_len = (frames.end - strip_start).min(strip_cap);
                    let mut g0 = 0;
                    while g0 < groups {
                        let g1 = (g0 + k_groups).min(groups);
                        match (g0 == 0, g1 == groups) {
                            (true, false) => run_strip!(true, false, strip_start, strip_len, g0, g1),
                            (false, false) => run_strip!(false, false, strip_start, strip_len, g0, g1),
                            (false, true) => run_strip!(false, true, strip_start, strip_len, g0, g1),
                            (true, true) => run_strip!(true, true, strip_start, strip_len, g0, g1),
                        }
                        g0 = g1;
                    }
                    strip_start += strip_len;
                }
                return;
            }
            let mut frame = frames.start;
            while frame + $MAX_F <= frames.end {
                self.$tile::<$MAX_F>(q, task, frame, bias, out);
                frame += $MAX_F;
            }
            match frames.end - frame {
                1 => self.$m1(q, task, frame, bias, out),
                $($tail => self.$tile::<$tail>(q, task, frame, bias, out),)+
                _ => {}
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feature)]
        unsafe fn $m1(
            &self,
            q: QuantRef<'_>,
            task: usize,
            frame: usize,
            bias: Option<&[f32]>,
            out: OutPtr,
        ) {
            use std::arch::x86_64::*;
            const W_STRIDE: usize = $ROWS * 4;
            let (k, k4s, groups) = (self.k, self.k / 4, self.k / self.group);
            let quads = self.group / 4;
            debug_assert!(quads.is_multiple_of(2));
            let blocks = [2 * task, 2 * task + 1];
            let w0_base = self.weights.as_ptr().add(blocks[0] * k4s * W_STRIDE);
            let w1_base = self.weights.as_ptr().add(blocks[1] * k4s * W_STRIDE);
            let s0_base = self.scales.as_ptr().add(blocks[0] * groups * $ROWS);
            let s1_base = self.scales.as_ptr().add(blocks[1] * groups * $ROWS);
            let x_row = q.values.as_ptr().add(frame * k);
            let x_scales = q.scales.as_ptr().add(frame * groups);
            let x_sums = q.sums.as_ptr().add(frame * groups);
            let (mut acc0, mut acc1) = ($zero_ps(), $zero_ps());
            for g in 0..groups {
                let neg_bias = $set1_epi32((-128i32).wrapping_mul(*x_sums.add(g)));
                let (mut d0a, mut d0b) = (neg_bias, $zero_si());
                let (mut d1a, mut d1b) = (neg_bias, $zero_si());
                let mut k4 = g * quads;
                let k4_end = k4 + quads;
                while k4 + 2 <= k4_end {
                    let w0a = $loadu_si(w0_base.add(k4 * W_STRIDE).cast());
                    let w1a = $loadu_si(w1_base.add(k4 * W_STRIDE).cast());
                    let xa = $set1_epi32(std::ptr::read_unaligned(x_row.add(k4 * 4).cast::<i32>()));
                    d0a = $dpbusd(d0a, w0a, xa);
                    d1a = $dpbusd(d1a, w1a, xa);
                    let w0b = $loadu_si(w0_base.add((k4 + 1) * W_STRIDE).cast());
                    let w1b = $loadu_si(w1_base.add((k4 + 1) * W_STRIDE).cast());
                    let xb = $set1_epi32(std::ptr::read_unaligned(x_row.add((k4 + 1) * 4).cast::<i32>()));
                    d0b = $dpbusd(d0b, w0b, xb);
                    d1b = $dpbusd(d1b, w1b, xb);
                    k4 += 2;
                }
                let xscale = $set1_ps(*x_scales.add(g));
                let ws0 = $loadu_ps(s0_base.add(g * $ROWS));
                let ws1 = $loadu_ps(s1_base.add(g * $ROWS));
                acc0 = $fmadd_ps($cvtepi32_ps($add_epi32(d0a, d0b)), $mul_ps(ws0, xscale), acc0);
                acc1 = $fmadd_ps($cvtepi32_ps($add_epi32(d1a, d1b)), $mul_ps(ws1, xscale), acc1);
            }
            if let Some(bias) = bias {
                acc0 = $add_ps(acc0, $loadu_ps(bias.as_ptr().add(blocks[0] * $ROWS)));
                acc1 = $add_ps(acc1, $loadu_ps(bias.as_ptr().add(blocks[1] * $ROWS)));
            }
            $storeu_ps(out.at(frame, blocks[0] * $ROWS), acc0);
            $storeu_ps(out.at(frame, blocks[1] * $ROWS), acc1);
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feature)]
        #[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
        unsafe fn $tile_k<const F: usize, const FIRST: bool, const LAST: bool>(
            &self,
            q: QuantRef<'_>,
            task: usize,
            frame0: usize,
            g_range: std::ops::Range<usize>,
            buf0: *mut std::arch::x86_64::$FV,
            buf1: *mut std::arch::x86_64::$FV,
            bias: Option<&[f32]>,
            out: OutPtr,
        ) {
            use std::arch::x86_64::*;
            const W_STRIDE: usize = $ROWS * 4;
            let (k, k4s, groups) = (self.k, self.k / 4, self.k / self.group);
            let quads = self.group / 4;
            let blocks = [2 * task, 2 * task + 1];
            let w0_base = self.weights.as_ptr().add(blocks[0] * k4s * W_STRIDE);
            let w1_base = self.weights.as_ptr().add(blocks[1] * k4s * W_STRIDE);
            let s0_base = self.scales.as_ptr().add(blocks[0] * groups * $ROWS);
            let s1_base = self.scales.as_ptr().add(blocks[1] * groups * $ROWS);
            let x_base = q.values.as_ptr().add(frame0 * k);
            let x_scales = q.scales.as_ptr().add(frame0 * groups);
            let x_sums = q.sums.as_ptr().add(frame0 * groups);
            let mut acc = [[$zero_ps(); F]; 2];
            if !FIRST {
                for f in 0..F {
                    acc[0][f] = *buf0.add(f);
                    acc[1][f] = *buf1.add(f);
                }
            }
            for g in g_range {
                let mut dots = [[$zero_si(); F]; 2];
                for f in 0..F {
                    let neg_bias = $set1_epi32((-128i32).wrapping_mul(*x_sums.add(f * groups + g)));
                    dots[0][f] = neg_bias;
                    dots[1][f] = neg_bias;
                }
                for k4 in g * quads..(g + 1) * quads {
                    let w0 = $loadu_si(w0_base.add(k4 * W_STRIDE).cast());
                    let w1 = $loadu_si(w1_base.add(k4 * W_STRIDE).cast());
                    let off = k4 * 4;
                    for f in 0..F {
                        let x = $set1_epi32(std::ptr::read_unaligned(x_base.add(f * k + off).cast::<i32>()));
                        dots[0][f] = $dpbusd(dots[0][f], w0, x);
                        dots[1][f] = $dpbusd(dots[1][f], w1, x);
                    }
                }
                let ws0 = $loadu_ps(s0_base.add(g * $ROWS));
                let ws1 = $loadu_ps(s1_base.add(g * $ROWS));
                for f in 0..F {
                    let xscale = $set1_ps(*x_scales.add(f * groups + g));
                    acc[0][f] = $fmadd_ps($cvtepi32_ps(dots[0][f]), $mul_ps(ws0, xscale), acc[0][f]);
                    acc[1][f] = $fmadd_ps($cvtepi32_ps(dots[1][f]), $mul_ps(ws1, xscale), acc[1][f]);
                }
            }
            if LAST {
                for (b, block) in blocks.iter().enumerate() {
                    if let Some(bias) = bias {
                        let shift = $loadu_ps(bias.as_ptr().add(block * $ROWS));
                        for sum in acc[b].iter_mut() {
                            *sum = $add_ps(*sum, shift);
                        }
                    }
                    for f in 0..F {
                        $storeu_ps(out.at(frame0 + f, block * $ROWS), acc[b][f]);
                    }
                }
            } else {
                for f in 0..F {
                    *buf0.add(f) = acc[0][f];
                    *buf1.add(f) = acc[1][f];
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feature)]
        unsafe fn $tile<const F: usize>(
            &self,
            q: QuantRef<'_>,
            task: usize,
            frame0: usize,
            bias: Option<&[f32]>,
            out: OutPtr,
        ) {
            self.$tile_k::<F, true, true>(
                q, task, frame0, 0..self.k / self.group, std::ptr::null_mut(), std::ptr::null_mut(), bias, out,
            );
        }
    };
}

pub fn path_name() -> &'static str {
    match super::isa::isa_choice().int8 {
        Path::Scalar => "scalar",
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 => "avx2",
        #[cfg(target_arch = "x86_64")]
        Path::Vnni256Vex | Path::Vnni256Evex => "vnni256",
        #[cfg(target_arch = "x86_64")]
        Path::Vnni512 => "vnni512",
        #[cfg(target_arch = "aarch64")]
        Path::Neon => "neon",
        #[cfg(target_arch = "aarch64")]
        Path::NeonDot => "neon-dotprod",
        #[cfg(target_arch = "aarch64")]
        Path::NeonMmla => "neon-i8mm",
    }
}

pub struct Int8 {
    isa: Isa,
    path: Path,
    pub n: usize,
    pub k: usize,
    /// Inputs per scale: `GROUP`, or `Q8_0_BLOCK` for ggml Q8_0 weights.
    group: usize,
    /// Round each activation scale to f16 (Q8_0).
    half_scales: bool,
    /// Packed for the path (`Path::at`).
    weights: Store<i8>,
    /// `[n / rows][k / group][rows]`.
    scales: Store<f32>,
}

/// Values per block of ggml's Q8_0.
pub const Q8_0_BLOCK: usize = 32;

pub(crate) fn group_scale(max: f32) -> f32 {
    if max > 0.0 {
        max / 127.0
    } else {
        1.0
    }
}

multiversion! {
    /// Vectorized `dst[i] = w0 * dst[i] + w1 * src[i]` matching `residual_normalize_row`
    /// rounding order bit-for-bit across AVX-512, AVX2, NEON, and scalar.
    pub(super) fn add_residual_weighted_row(dst: &mut [f32], src: &[f32], scales: (f32, f32)) {
        let (w0, w1) = scales;
        match (w0 == 1.0, w1 == 1.0) {
            (true, true) => {
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d += s;
                }
            }
            (true, false) => {
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d += w1 * s;
                }
            }
            (false, true) => {
                for (d, &s) in dst.iter_mut().zip(src) {
                    let scaled = *d * w0;
                    *d = scaled + s;
                }
            }
            (false, false) => {
                for (d, &s) in dst.iter_mut().zip(src) {
                    let scaled = *d * w0;
                    *d = scaled + w1 * s;
                }
            }
        }
    }
}

pub(crate) fn quantize_code(value: f32, scale: f32) -> i8 {
    (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8
}

/// `group_scale` of the group's largest magnitude, and `quantize_code` of
/// each value into `codes`, four lanes at a time: the same values for
/// finite inputs (the maximum does not depend on the order, `frintn` rounds
/// half to even). A row with a NaN or an infinity takes the scalar path: there
/// the order of the maximum matters.
#[cfg(target_arch = "aarch64")]
fn quantize_group_neon(span: &[f32], codes: &mut [i8; GROUP]) -> f32 {
    use std::arch::aarch64::*;
    assert_eq!(span.len(), GROUP);
    // SAFETY: NEON is part of every arm64 CPU; `span` and `codes` hold
    // GROUP values, read and written 16 at a time.
    unsafe {
        let p = span.as_ptr();
        let mut most = [vdupq_n_f32(0.0); 4];
        for i in 0..GROUP / 16 {
            for (j, most) in most.iter_mut().enumerate() {
                *most = vmaxnmq_f32(*most, vabsq_f32(vld1q_f32(p.add(16 * i + 4 * j))));
            }
        }
        let most = vmaxnmq_f32(vmaxnmq_f32(most[0], most[1]), vmaxnmq_f32(most[2], most[3]));
        let scale = group_scale(vmaxnmvq_f32(most));
        let divisor = vdupq_n_f32(scale);
        let (low, high) = (vdupq_n_f32(-127.0), vdupq_n_f32(127.0));
        for i in 0..GROUP / 16 {
            let mut q = [vdupq_n_s32(0); 4];
            for (j, q) in q.iter_mut().enumerate() {
                let v = vrndnq_f32(vdivq_f32(vld1q_f32(p.add(16 * i + 4 * j)), divisor));
                *q = vcvtq_s32_f32(vminq_f32(vmaxq_f32(v, low), high));
            }
            let first = vcombine_s16(vmovn_s32(q[0]), vmovn_s32(q[1]));
            let second = vcombine_s16(vmovn_s32(q[2]), vmovn_s32(q[3]));
            vst1q_s8(
                codes.as_mut_ptr().add(16 * i),
                vcombine_s8(vmovn_s16(first), vmovn_s16(second)),
            );
        }
        scale
    }
}

impl Int8 {
    /// Whether a `n x k` layer fits the kernels: whole groups and whole tiles.
    pub fn fits(n: usize, k: usize) -> bool {
        Self::fits_group(n, k, GROUP)
    }

    pub fn fits_group(n: usize, k: usize, group: usize) -> bool {
        k.is_multiple_of(group) && n.is_multiple_of(32)
    }

    /// Maps a previously cached int8 layer directly from the active read cache
    /// without reading or quantizing the source weights.
    pub fn load_cached(
        tag: &str,
        n: usize,
        k: usize,
        group: usize,
        half_scales: bool,
    ) -> Option<Self> {
        let choice = super::isa::isa_choice();
        let (isa, path) = (choice.ternary, choice.int8);
        let groups = k / group;
        let weights = Store::<i8>::mapped(&format!("{tag}:w"), n * k)?;
        let scales = Store::<f32>::mapped(&format!("{tag}:s"), n * groups)?;
        Some(Self {
            isa,
            path,
            n,
            k,
            group,
            half_scales,
            weights,
            scales,
        })
    }

    /// ggml Q8_0 weights as stored: row-major `n x k` codes and one scale
    /// per block of `Q8_0_BLOCK` (the f16 scale widened to f32). The codes
    /// are packed for this CPU's kernel, not changed.
    pub fn from_q8_0(n: usize, k: usize, codes: &[i8], block_scales: &[f32]) -> Self {
        Self::from_q8_0_named(None, n, k, codes, block_scales)
    }

    /// Packs row-major group-32 `i8` codes and `f32` scales into the active CPU
    /// SIMD tile layout, zero-padding rows up to a multiple of `32` so arbitrary
    /// vocab tables (`51864`, `51865`, `151936`) run through the `int8` GEMM kernels.
    pub(crate) fn from_q8_padded(
        n: usize,
        k: usize,
        codes: &[i8],
        block_scales: &[f32],
    ) -> Option<Self> {
        let choice = super::isa::isa_choice();
        let (isa, path) = (choice.ternary, choice.int8);
        if path == Path::Scalar || n == 0 || !k.is_multiple_of(Q8_0_BLOCK) {
            return None;
        }
        let rows = path.rows();
        let pad_align = rows.max(32);
        let padded_n = n.checked_next_multiple_of(pad_align)?;
        if k == 0 || !k.is_multiple_of(Q8_0_BLOCK) || !padded_n.is_multiple_of(32) {
            return None;
        }
        let groups = k / Q8_0_BLOCK;
        let flipped = path.flipped();
        let mut weights = vec![if flipped { i8::MIN } else { 0i8 }; padded_n * k];
        let mut scales = vec![0.0f32; padded_n * groups];
        let (all_w, all_s) = (
            team::SendPtr::new(&mut weights),
            team::SendPtr::new(&mut scales),
        );
        team::for_each(padded_n / rows, |block| {
            for r in 0..rows {
                let row = block * rows + r;
                if row >= n {
                    break;
                }
                let src_s = &block_scales[row * groups..(row + 1) * groups];
                for (g, &sc) in src_s.iter().enumerate() {
                    // SAFETY: each block is owned by one task; `scales` outlives the step.
                    unsafe {
                        *all_s
                            .slice_mut((block * groups + g) * rows + r, 1)
                            .as_mut_ptr() = sc
                    };
                }
                let src_c = &codes[row * k..(row + 1) * k];
                for (kk, &c) in src_c.iter().enumerate() {
                    let code = if flipped { c ^ i8::MIN } else { c };
                    let at = path.at(k, row, kk);
                    // SAFETY: `path.at` is injective and stays inside `block`.
                    unsafe { *all_w.slice_mut(at, 1).as_mut_ptr() = code };
                }
            }
        });
        Some(Self {
            isa,
            path,
            n: padded_n,
            k,
            group: Q8_0_BLOCK,
            half_scales: false,
            // First use can overlap another model's load. Its cache must not see this table.
            weights: Store::owned(weights),
            scales: Store::owned(scales),
        })
    }

    pub fn from_q8_0_named(
        tag: Option<&str>,
        n: usize,
        k: usize,
        codes: &[i8],
        block_scales: &[f32],
    ) -> Self {
        let choice = super::isa::isa_choice();
        Self::pack_codes(
            (choice.ternary, choice.int8),
            tag,
            n,
            k,
            Q8_0_BLOCK,
            true,
            codes,
            block_scales,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_codes(
        (isa, path): (Isa, Path),
        tag: Option<&str>,
        n: usize,
        k: usize,
        group: usize,
        half_scales: bool,
        codes: &[i8],
        block_scales: &[f32],
    ) -> Self {
        let rows = path.rows();
        let groups = k / group;
        debug_assert!(n.is_multiple_of(rows) && k.is_multiple_of(group));
        let mut weights = vec![0i8; n * k];
        let mut scales = vec![0.0f32; n * groups];
        for row in 0..n {
            let (block, r) = (row / rows, row % rows);
            for g in 0..groups {
                scales[(block * groups + g) * rows + r] = block_scales[row * groups + g];
            }
            for kk in 0..k {
                let code = codes[row * k + kk];
                let code = if path.flipped() { code ^ i8::MIN } else { code };
                weights[path.at(k, row, kk)] = code;
            }
        }
        let (weights, scales) = match tag {
            Some(tag) => (
                Store::named(&format!("{tag}:w"), weights),
                Store::named(&format!("{tag}:s"), scales),
            ),
            None => (Store::weights(weights), Store::weights(scales)),
        };
        Self {
            isa,
            path,
            n,
            k,
            group,
            half_scales,
            weights,
            scales,
        }
    }

    /// Quantizes row-major `n x k` weights; `row(r, out)` writes row `r` as f32.
    pub fn quantize(n: usize, k: usize, row: impl Fn(usize, &mut [f32]) + Sync) -> Self {
        Self::quantize_named(None, n, k, row)
    }

    #[cfg(test)]
    fn from_codes_with_path(
        isa_path: (Isa, Path),
        n: usize,
        k: usize,
        group: usize,
        half_scales: bool,
        codes: &[i8],
        block_scales: &[f32],
    ) -> Self {
        assert!(n.is_multiple_of(isa_path.1.rows()) && k.is_multiple_of(group));
        Self::pack_codes(
            isa_path,
            None,
            n,
            k,
            group,
            half_scales,
            codes,
            block_scales,
        )
    }

    pub fn quantize_named(
        tag: Option<&str>,
        n: usize,
        k: usize,
        row: impl Fn(usize, &mut [f32]) + Sync,
    ) -> Self {
        let choice = super::isa::isa_choice();
        let (isa, path) = (choice.ternary, choice.int8);
        let rows = path.rows();
        let groups = k / GROUP;
        let mut weights = vec![0i8; n * k];
        let mut scales = vec![0.0f32; n * groups];
        let (all_w, all_s) = (
            team::SendPtr::new(&mut weights),
            team::SendPtr::new(&mut scales),
        );
        team::for_each(n / rows, |block| {
            let mut values = vec![0.0f32; k];
            for r in 0..rows {
                let out_row = block * rows + r;
                row(out_row, &mut values);
                #[cfg(target_arch = "aarch64")]
                {
                    // A row with a NaN or an infinity takes the scalar path below.
                    if values.iter().all(|v| v.is_finite()) {
                        let mut codes = [0i8; GROUP];
                        for g in 0..groups {
                            let span = &values[g * GROUP..(g + 1) * GROUP];
                            let scale = quantize_group_neon(span, &mut codes);
                            // SAFETY: each block belongs to one task; the buffers outlive the step.
                            unsafe {
                                *all_s
                                    .slice_mut((block * groups + g) * rows + r, 1)
                                    .as_mut_ptr() = scale
                            };
                            // Every arm64 layout keeps 4 inputs of a row together.
                            for (i, four) in codes.as_chunks::<4>().0.iter().enumerate() {
                                let at = path.at(k, out_row, g * GROUP + 4 * i);
                                // SAFETY: as above.
                                unsafe { all_w.slice_mut(at, 4) }.copy_from_slice(four);
                            }
                        }
                        continue;
                    }
                }
                for g in 0..groups {
                    let span = &values[g * GROUP..(g + 1) * GROUP];
                    let max = span.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let scale = group_scale(max);
                    // SAFETY: each block belongs to one task; the buffers outlive the step.
                    unsafe {
                        *all_s
                            .slice_mut((block * groups + g) * rows + r, 1)
                            .as_mut_ptr() = scale
                    };
                    for (i, v) in span.iter().enumerate() {
                        let code = quantize_code(*v, scale);
                        // VNNI reads the byte as unsigned `w + 128`.
                        let code = if path.flipped() { code ^ i8::MIN } else { code };
                        let kk = g * GROUP + i;
                        let at = path.at(k, out_row, kk);
                        // SAFETY: as above.
                        unsafe { *all_w.slice_mut(at, 1).as_mut_ptr() = code };
                    }
                }
            }
        });
        let (weights, scales) = match tag {
            Some(tag) => (
                Store::named(&format!("{tag}:w"), weights),
                Store::named(&format!("{tag}:s"), scales),
            ),
            None => (Store::weights(weights), Store::weights(scales)),
        };
        Self {
            isa,
            path,
            n,
            k,
            group: GROUP,
            half_scales: false,
            weights,
            scales,
        }
    }

    #[cfg(any(feature = "gpu", test))]
    pub(crate) fn group(&self) -> usize {
        self.group
    }

    /// The weights and scales as they lie in memory, for a GPU kernel that
    /// reads the CPU's layout, and log2 of the inputs of one row that lie next
    /// to each other (0: the whole row). `None` for the layouts of x86-64.
    #[cfg(all(feature = "gpu", target_vendor = "apple"))]
    pub(crate) fn packed(&self) -> Option<(&[i8], &[f32], u32)> {
        let run_shift = match self.path {
            Path::Scalar => 0,
            #[cfg(target_arch = "aarch64")]
            Path::Neon | Path::NeonDot => 2,
            #[cfg(target_arch = "aarch64")]
            Path::NeonMmla => 3,
            #[cfg(target_arch = "x86_64")]
            _ => return None,
        };
        Some((&self.weights, &self.scales, run_shift))
    }

    /// Unpacks the packed weights into row-major `[n][k / 4]` little-endian
    /// `u32` words (four signed `i8` values per word) and row-major
    /// `[n][k / group]` `f32` scales, undoing the CPU path's tiling and VNNI
    /// sign flip.
    #[cfg(any(feature = "gpu", test))]
    pub(crate) fn unpack_row_major_i8(&self) -> (Vec<u32>, Vec<f32>) {
        let (n, k, group) = (self.n, self.k, self.group);
        debug_assert!(k.is_multiple_of(4) && k.is_multiple_of(group));
        let k4 = k / 4;
        let groups = k / group;
        let rows = self.path.rows();
        debug_assert!(n.is_multiple_of(rows));
        let flip_mask = if self.path.flipped() {
            0x8080_8080u32
        } else {
            0u32
        };
        let mut words = vec![0u32; n * k4];
        let mut scales = vec![0.0f32; n * groups];
        for block in 0..n / rows {
            for r in 0..rows {
                let row = block * rows + r;
                let dst_scales = &mut scales[row * groups..(row + 1) * groups];
                for g in 0..groups {
                    dst_scales[g] = self.scales[(block * groups + g) * rows + r];
                }
                let dst_words = &mut words[row * k4..(row + 1) * k4];
                for (q, dst) in dst_words.iter_mut().enumerate() {
                    // Every `Path` stores 4 consecutive inputs `q * 4..q * 4 + 4`
                    // contiguously starting at `self.path.at(k, row, q * 4)`.
                    let at = self.path.at(k, row, q * 4);
                    let bytes = [
                        self.weights[at] as u8,
                        self.weights[at + 1] as u8,
                        self.weights[at + 2] as u8,
                        self.weights[at + 3] as u8,
                    ];
                    *dst = u32::from_le_bytes(bytes) ^ flip_mask;
                }
            }
        }
        (words, scales)
    }

    /// The weights as f32, one scale per group. The VNNI byte flip is undone.
    #[cfg(any(feature = "gpu", test))]
    pub(crate) fn dequant_f32(&self) -> Vec<f32> {
        let (n, k, group) = (self.n, self.k, self.group);
        let groups = k / group;
        let rows = self.path.rows();
        let flipped = self.path.flipped();
        let mut out = vec![0.0f32; n * k];
        for block in 0..n / rows {
            for r in 0..rows {
                let row = block * rows + r;
                for g in 0..groups {
                    let scale = self.scales[(block * groups + g) * rows + r];
                    for i in 0..group {
                        let kk = g * group + i;
                        let mut code = self.weights[self.path.at(k, row, kk)];
                        if flipped {
                            code ^= i8::MIN;
                        }
                        out[row * k + kk] = f32::from(code) * scale;
                    }
                }
            }
        }
        out
    }

    pub(crate) fn quant_spec(&self) -> Option<QuantSpec> {
        matches!(self.group, GROUP | Q8_0_BLOCK).then_some(QuantSpec {
            isa: self.isa,
            group: self.group,
            half_scales: self.half_scales,
        })
    }

    pub(crate) fn forward_biased_quantized(
        &self,
        q: &Quantized,
        frames: usize,
        bias: Option<&[f32]>,
    ) -> Buf {
        let _span = crate::prof::span(crate::prof::Stage::Int8);
        let _product = crate::prof::product(crate::prof::Product::Int8, self.n, self.k, frames);
        assert!(bias.is_none_or(|bias| bias.len() == self.n));
        assert_eq!(q.m, frames);
        self.forward_q(q, bias)
    }

    /// `x` is `m x k` f32; returns `m x n`.
    pub fn forward(&self, x: &[f32], m: usize) -> Buf {
        self.forward_biased(x, m, None)
    }

    /// `forward` with `bias` (`n` values) added to every output row. The
    /// tile adds it to a sum before it stores the sum, so each output is
    /// written once: a pass over the output to add the bias moved up to
    /// 9 MB through memory again (a Whisper encoder layer has 1,500 rows)
    /// and took 7 % of a Whisper tiny clip.
    pub fn forward_biased(&self, x: &[f32], m: usize, bias: Option<&[f32]>) -> Buf {
        let _span = crate::prof::span(crate::prof::Stage::Int8);
        let _product = crate::prof::product(crate::prof::Product::Int8, self.n, self.k, m);
        assert!(bias.is_none_or(|bias| bias.len() == self.n));
        let q = Quantized::grouped(self.isa, x, m, self.k, self.group, self.half_scales);
        self.forward_q(&q, bias)
    }

    /// The fewest rows in a piece of a phase (`team::Pieces`). These weights
    /// come from memory, so a short piece waits for them again: the encoder
    /// of Parakeet TDT v3 took 9 % less time with 96, 7 % with 48 or 144, and
    /// 5 % more with 12.
    pub(crate) const CUT_ROWS: usize = 96;

    pub(crate) fn unit_rows(&self) -> usize {
        match self.path {
            Path::Scalar => 1,
            #[cfg(target_arch = "x86_64")]
            Path::Avx2 | Path::Vnni256Vex | Path::Vnni256Evex | Path::Vnni512 => {
                2 * self.path.rows()
            }
            #[cfg(target_arch = "aarch64")]
            Path::Neon | Path::NeonDot | Path::NeonMmla => self.path.rows(),
        }
    }

    pub(crate) fn units(&self) -> usize {
        self.n / self.unit_rows()
    }

    /// Runs `units` over `frames` into `out` on the calling thread (zero task dispatch).
    ///
    /// # Safety
    /// Every `(frame, col)` written by `units` over `frames` must lie inside `out`
    /// and be owned exclusively by the calling thread.
    pub(crate) unsafe fn run_units_into(
        &self,
        q: QuantRef<'_>,
        units: std::ops::Range<usize>,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        if units.is_empty() || frames.is_empty() {
            return;
        }
        let m = q.m;
        let groups = self.k / self.group;
        assert!(
            q.values.len() >= m * self.k
                && q.scales.len() >= m * groups
                && q.sums.len() >= m * groups
                && frames.end <= m
                && units.end <= self.units()
                && bias.is_none_or(|b| b.len() == self.n)
        );
        let _product = crate::prof::product(
            crate::prof::Product::Int8,
            units.len() * self.unit_rows(),
            self.k,
            frames.len(),
        );
        match self.path {
            Path::Scalar => {
                for row in units {
                    self.scalar_row(q, row, frames.clone(), bias, out);
                }
            }
            #[cfg(target_arch = "x86_64")]
            Path::Vnni512 => {
                for unit in units {
                    self.vnni_task(q, unit, frames.clone(), bias, out);
                }
            }
            #[cfg(target_arch = "x86_64")]
            Path::Vnni256Vex => {
                for unit in units {
                    self.vnni256_vex(q, unit, frames.clone(), bias, out);
                }
            }
            #[cfg(target_arch = "x86_64")]
            Path::Vnni256Evex => {
                for unit in units {
                    self.vnni256_evex(q, unit, frames.clone(), bias, out);
                }
            }
            #[cfg(target_arch = "x86_64")]
            Path::Avx2 => {
                // SAFETY: `isa_choice` confirmed AVX2 + FMA.
                unsafe { self.avx2_task(q, units, frames, bias, out) };
            }
            #[cfg(target_arch = "aarch64")]
            Path::Neon => {
                for block in units {
                    self.neon_task::<neon::Smull>(q, block, frames.clone(), bias, out);
                }
            }
            #[cfg(target_arch = "aarch64")]
            Path::NeonDot => {
                for block in units {
                    self.sdot_task(q, block, frames.clone(), bias, out);
                }
            }
            #[cfg(target_arch = "aarch64")]
            Path::NeonMmla => {
                // `mmla_task` indexes frame pairs from 0; build paired view for `q`
                // and guard boundary stores to `frames` so unaligned slices never write OOB.
                let x = paired(q, self.k, groups);
                let p0 = frames.start / 2;
                let p1 = frames.end.div_ceil(2);
                let bounds = (frames.start, frames.end);
                for block in units {
                    self.mmla_task(x.view(), bounds, block, p0..p1, bias, out);
                }
            }
        }
    }

    /// Writes `units` across all frames `0..q.m` into row-major `out` (`stride = self.n`).
    ///
    /// # Safety
    /// `out` must point to at least `q.m * out_stride` writable floats and no
    /// other thread may write columns `units.start * unit_rows .. units.end * unit_rows`.
    pub(crate) unsafe fn forward_q_units(
        &self,
        q: QuantRef<'_>,
        units: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: *mut f32,
        out_stride: usize,
    ) {
        self.run_units_into(q, units, 0..q.m, bias, OutPtr::full(out, out_stride));
    }

    /// Computes ONE unit (`unit_rows` columns) for `frames` into a tiny private
    /// tile buffer `tile_out` (`frames.len() * unit_rows`).
    pub(crate) fn forward_q_unit_tile(
        &self,
        q: QuantRef<'_>,
        unit: usize,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        tile_out: &mut [f32],
    ) {
        let u = self.unit_rows();
        assert!(tile_out.len() >= frames.len() * u);
        let col0 = unit * u;
        // SAFETY: `tile_out` is private and sized `frames.len() * u`.
        unsafe {
            self.run_units_into(
                q,
                unit..unit + 1,
                frames.clone(),
                bias,
                OutPtr::tile(tile_out.as_mut_ptr(), u, frames.start, col0),
            );
        }
    }

    /// Writes `units` across `frames` into a tiled destination starting at `(frame_base, col_base)`
    /// with row stride `out_stride`.
    ///
    /// # Safety
    /// Every `(frame - frame_base, col - col_base)` written must lie inside `out` and belong
    /// exclusively to the calling thread.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn forward_q_units_tiled(
        &self,
        q: QuantRef<'_>,
        units: std::ops::Range<usize>,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: *mut f32,
        out_stride: usize,
        frame_base: usize,
        col_base: usize,
    ) {
        self.run_units_into(
            q,
            units,
            frames,
            bias,
            OutPtr::tile(out, out_stride, frame_base, col_base),
        );
    }

    /// Computes `units` over all `q.m` frames into a tiny L1d scratch tile and
    /// immediately adds `res_scale * y` into `x[frame, col]` (preserving exact
    /// `x + res_scale * dot` rounding while eliminating the intermediate buffer).
    ///
    /// # Safety
    /// `x` must point to at least `q.m * x_stride` floats and no other thread
    /// may access columns `units.start * unit_rows .. units.end * unit_rows`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn forward_q_units_residual(
        &self,
        q: QuantRef<'_>,
        units: std::ops::Range<usize>,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        res_scale: f32,
        x: *mut f32,
        x_stride: usize,
    ) {
        self.forward_q_units_residual_weighted(
            q,
            units,
            frames,
            bias,
            (1.0, res_scale),
            x,
            x_stride,
        );
    }

    /// Generalized `forward_q_units_residual` computing `x = w0 * x + w1 * y`
    /// with exact `residual_normalize_row` rounding order.
    ///
    /// # Safety
    /// `x` must point to at least `q.m * x_stride` floats and no other thread
    /// may access columns `units.start * unit_rows .. units.end * unit_rows`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn forward_q_units_residual_weighted(
        &self,
        q: QuantRef<'_>,
        units: std::ops::Range<usize>,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        scales: (f32, f32),
        x: *mut f32,
        x_stride: usize,
    ) {
        super::kernels::residual_tiles(
            frames,
            self.unit_rows(),
            units,
            scales,
            x,
            x_stride,
            |unit, frames, out| self.run_units_into(q, unit, frames, bias, out),
        );
    }

    /// Parallel fused `argmax` over all rows of `x` (`m x k`), clamped to
    /// `vocab_limit` columns, without allocating an `m x n` logits buffer.
    pub(crate) fn forward_argmax_all(
        &self,
        x: &[f32],
        m: usize,
        bias: Option<&[f32]>,
        vocab_limit: usize,
        inv_scale: f32,
    ) -> Vec<usize> {
        let _span = crate::prof::span(crate::prof::Stage::Int8);
        let _product = crate::prof::product(crate::prof::Product::Int8, self.n, self.k, m);
        assert!(bias.is_none_or(|b| b.len() == self.n));
        if m == 0 || vocab_limit == 0 {
            return vec![0; m];
        }
        let q = Quantized::grouped(self.isa, x, m, self.k, self.group, self.half_scales);
        let total_units = vocab_limit.div_ceil(self.unit_rows()).min(self.units());
        super::fgemm::parallel_argmax(m, |worker, best| {
            let units = worker.range(total_units);
            let q = q.as_ref();
            let u = self.unit_rows();
            const MAX_STRIP: usize = 24;
            let mut tile = [0.0; MAX_STRIP * 32];
            for unit in units {
                let col0 = unit * u;
                let valid = (vocab_limit - col0).min(u);
                for f0 in (0..m).step_by(MAX_STRIP) {
                    let f1 = (f0 + MAX_STRIP).min(m);
                    // SAFETY: each unit produces at most 32 columns in this private tile.
                    unsafe {
                        self.run_units_into(
                            q,
                            unit..unit + 1,
                            f0..f1,
                            bias,
                            OutPtr::tile(tile.as_mut_ptr(), u, f0, col0),
                        );
                    }
                    for (b, row) in best[f0..f1].iter_mut().zip(tile.chunks_exact(u)) {
                        b.scan(&row[..valid], col0, inv_scale);
                    }
                }
            }
        })
    }

    fn forward_q(&self, q: &Quantized, bias: Option<&[f32]>) -> Buf {
        let q = q.as_ref();
        let m = q.m;
        let groups = self.k / self.group;
        assert!(
            q.values.len() >= m * self.k
                && q.scales.len() >= m * groups
                && q.sums.len() >= m * groups
        );
        let mut out = Buf::scratch(m * self.n);
        let ptr = OutPtr::full(out.as_mut_ptr(), self.n);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let rows = self.path.rows();
        // The multiply-adds of one block of `rows` outputs over the frames.
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let block_work = m.saturating_mul(self.k).saturating_mul(rows);
        let inline = INLINE_WORK;
        match self.path {
            Path::Scalar => grouped_with(self.n, m * self.k, inline, |row| {
                self.scalar_row(q, row, 0..m, bias, ptr)
            }),
            #[cfg(target_arch = "x86_64")]
            Path::Vnni512 => dispatch_2d_with(
                self.n / (2 * rows),
                2 * block_work,
                m,
                6,
                inline,
                |unit, f| {
                    // SAFETY: `isa_choice` confirmed AVX-512 VNNI; each (unit, f) writes disjoint outputs.
                    unsafe { self.vnni_task(q, unit, f, bias, ptr) }
                },
            ),
            #[cfg(target_arch = "x86_64")]
            Path::Vnni256Vex => dispatch_2d_with(
                self.n / (2 * rows),
                2 * block_work,
                m,
                4,
                inline,
                |unit, f| {
                    // SAFETY: `isa_choice` confirmed AVX2 + FMA + AVX-VNNI.
                    unsafe { self.vnni256_vex(q, unit, f, bias, ptr) }
                },
            ),
            #[cfg(target_arch = "x86_64")]
            Path::Vnni256Evex => dispatch_2d_with(
                self.n / (2 * rows),
                2 * block_work,
                m,
                6,
                inline,
                |unit, f| {
                    // SAFETY: `isa_choice` confirmed AVX2 + FMA + AVX-512F/BW/VL/VNNI.
                    unsafe { self.vnni256_evex(q, unit, f, bias, ptr) }
                },
            ),
            #[cfg(target_arch = "x86_64")]
            Path::Avx2 => dispatch_2d_with(
                self.n / (2 * rows),
                2 * block_work,
                m,
                if self.group <= 32 { 3 } else { 4 },
                inline,
                |unit, f| {
                    // SAFETY: `isa_choice` confirmed AVX2 + FMA; each (unit, f) writes disjoint outputs.
                    unsafe { self.avx2_task(q, unit..unit + 1, f, bias, ptr) }
                },
            ),
            #[cfg(target_arch = "aarch64")]
            Path::Neon => {
                let tile = if self.group >= 128 { 8 } else { 4 };
                dispatch_2d_with(self.n / rows, block_work, m, tile, inline, |block, f| {
                    // SAFETY: NEON is part of every arm64 CPU.
                    unsafe { self.neon_task::<neon::Smull>(q, block, f, bias, ptr) }
                });
            }
            #[cfg(target_arch = "aarch64")]
            Path::NeonDot => {
                let tile = if self.group >= 128 { 8 } else { 4 };
                dispatch_2d_with(self.n / rows, block_work, m, tile, inline, |block, f| {
                    // SAFETY: `isa_choice` confirmed the arm64 dotprod feature.
                    unsafe { self.sdot_task(q, block, f, bias, ptr) }
                });
            }
            #[cfg(target_arch = "aarch64")]
            Path::NeonMmla => {
                let x = paired(q, self.k, self.k / self.group);
                // A tile reads whole frame pairs: an odd last frame costs a pair.
                let work = x.pairs * 2 * self.k * rows;
                let tile = if self.group >= 128 { 4 } else { 2 };
                dispatch_2d_with(
                    self.n / rows,
                    work,
                    x.pairs,
                    tile,
                    inline,
                    |block, pairs| {
                        // SAFETY: `isa_choice` confirmed arm64 i8mm; each (block, pairs) writes disjoint outputs.
                        unsafe { self.mmla_task(x.view(), (0, m), block, pairs, bias, ptr) }
                    },
                );
            }
        }
        out
    }

    fn scalar_row(
        &self,
        q: QuantRef<'_>,
        row: usize,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        let (k, group) = (self.k, self.group);
        let groups = k / group;
        let shift = bias.map(|b| b[row]);
        let w_row = &self.weights[row * k..(row + 1) * k];
        let w_scales = &self.scales[row * groups..(row + 1) * groups];
        for frame in frames {
            let x_row = &q.values[frame * k..(frame + 1) * k];
            let x_scales = &q.scales[frame * groups..(frame + 1) * groups];
            let mut total = 0.0f32;
            for g in 0..groups {
                let mut dot = 0i32;
                let ws = &w_row[g * group..][..group];
                let xs = &x_row[g * group..][..group];
                for (&w, &x) in ws.iter().zip(xs) {
                    dot += i32::from(w) * i32::from(x);
                }
                total += dot as f32 * w_scales[g] * x_scales[g];
            }
            if let Some(shift) = shift {
                total += shift;
            }
            // SAFETY: each output element belongs to one task.
            unsafe { *out.at(frame, row) = total };
        }
    }

    #[cfg(target_arch = "x86_64")]
    define_vnni!(
        vnni_task,
        vnni_tile_k,
        vnni_tile,
        vnni_tile_m1,
        feature = "avx512f,avx512bw,avx512vnni",
        fvec = __m512,
        ivec = __m512i,
        rows = 16,
        max_f = 6,
        k_bytes = 512,
        min_k = 1024,
        strip = 96,
        tails = [2, 3, 4, 5],
        zero_ps = _mm512_setzero_ps,
        zero_si = _mm512_setzero_si512,
        set1_ps = _mm512_set1_ps,
        set1_epi32 = _mm512_set1_epi32,
        loadu_ps = _mm512_loadu_ps,
        storeu_ps = _mm512_storeu_ps,
        loadu_si = _mm512_loadu_si512,
        add_ps = _mm512_add_ps,
        mul_ps = _mm512_mul_ps,
        fmadd_ps = _mm512_fmadd_ps,
        cvtepi32_ps = _mm512_cvtepi32_ps,
        add_epi32 = _mm512_add_epi32,
        dpbusd = std::arch::x86_64::_mm512_dpbusd_epi32
    );

    #[cfg(target_arch = "x86_64")]
    define_vnni!(
        vnni256_vex,
        vnni256_tile_vex_k,
        vnni256_tile_vex,
        vnni256_tile_vex_m1,
        feature = "avx2,fma,avxvnni",
        fvec = __m256,
        ivec = __m256i,
        rows = 8,
        max_f = 4,
        k_bytes = 1024,
        min_k = 2048,
        strip = 32,
        tails = [2, 3],
        zero_ps = _mm256_setzero_ps,
        zero_si = _mm256_setzero_si256,
        set1_ps = _mm256_set1_ps,
        set1_epi32 = _mm256_set1_epi32,
        loadu_ps = _mm256_loadu_ps,
        storeu_ps = _mm256_storeu_ps,
        loadu_si = _mm256_loadu_si256,
        add_ps = _mm256_add_ps,
        mul_ps = _mm256_mul_ps,
        fmadd_ps = _mm256_fmadd_ps,
        cvtepi32_ps = _mm256_cvtepi32_ps,
        add_epi32 = _mm256_add_epi32,
        dpbusd = std::arch::x86_64::_mm256_dpbusd_avx_epi32
    );

    #[cfg(target_arch = "x86_64")]
    define_vnni!(
        vnni256_evex,
        vnni256_tile_evex_k,
        vnni256_tile_evex,
        vnni256_tile_evex_m1,
        feature = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni",
        fvec = __m256,
        ivec = __m256i,
        rows = 8,
        max_f = 6,
        k_bytes = 1024,
        min_k = 2048,
        strip = 36,
        tails = [2, 3, 4, 5],
        zero_ps = _mm256_setzero_ps,
        zero_si = _mm256_setzero_si256,
        set1_ps = _mm256_set1_ps,
        set1_epi32 = _mm256_set1_epi32,
        loadu_ps = _mm256_loadu_ps,
        storeu_ps = _mm256_storeu_ps,
        loadu_si = _mm256_loadu_si256,
        add_ps = _mm256_add_ps,
        mul_ps = _mm256_mul_ps,
        fmadd_ps = _mm256_fmadd_ps,
        cvtepi32_ps = _mm256_cvtepi32_ps,
        add_epi32 = _mm256_add_epi32,
        dpbusd = std::arch::x86_64::_mm256_dpbusd_epi32
    );

    /// Runs `units` over `frames` using `vpmaddubsw(|x|, w ^ sign_mask(x))` + `x_neg_sum`.
    /// Uses `F = 3` for `group <= 32` (Q8_0) so `acc[2][3] + dots[2][3]` stay in 16 YMMs
    /// without spilling, `F = 4` for `group >= 128`, and single-pass `F = 5` for beam=5.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn avx2_task(
        &self,
        q: QuantRef<'_>,
        units: std::ops::Range<usize>,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        use std::arch::x86_64::__m256;
        if units.is_empty() || frames.is_empty() {
            return;
        }
        const K_BYTES: usize = 1024;
        const MIN_K: usize = 2048;
        const MAX_STRIP: usize = 32;
        let groups = self.k / self.group;
        let k_groups = (K_BYTES / self.group).max(1);
        let len = frames.end - frames.start;
        let small_g = self.group <= 32;
        let max_f = if small_g { 3 } else { 4 };
        let use_k_blocking = self.k >= MIN_K && groups > k_groups && len > 5;
        let strip_cap = if !use_k_blocking {
            len
        } else if small_g {
            24
        } else {
            MAX_STRIP
        };

        let dispatch = |prep: &Avx2Prep, ss: usize, sl: usize| {
            let mut buf = std::mem::MaybeUninit::<[[__m256; MAX_STRIP]; 2]>::uninit();
            let base0 = buf.as_mut_ptr().cast::<__m256>();
            let base1 = base0.add(MAX_STRIP);
            macro_rules! run_f {
                ($f:literal, $first:literal, $last:literal, $u:expr, $off:expr, $gr:expr) => {{
                    let (b0, b1) = if $first && $last {
                        (std::ptr::null_mut(), std::ptr::null_mut())
                    } else {
                        (base0.add($off), base1.add($off))
                    };
                    self.avx2_tile_k::<$f, $first, $last>(
                        prep,
                        q.scales.as_ptr(),
                        $u,
                        ss + $off,
                        $off,
                        $gr,
                        b0,
                        b1,
                        bias,
                        out,
                    )
                }};
            }
            macro_rules! run_span {
                ($first:literal, $last:literal, $u:expr, $gr:expr) => {{
                    let mut off = 0;
                    if max_f == 3 {
                        while off + 3 <= sl {
                            run_f!(3, $first, $last, $u, off, $gr);
                            off += 3;
                        }
                    } else {
                        while off + 4 <= sl {
                            run_f!(4, $first, $last, $u, off, $gr);
                            off += 4;
                        }
                    }
                    match sl - off {
                        1 if $first && $last => {
                            self.avx2_tile_m1(prep, q.scales.as_ptr(), $u, ss + off, off, bias, out)
                        }
                        1 => run_f!(1, $first, $last, $u, off, $gr),
                        2 => run_f!(2, $first, $last, $u, off, $gr),
                        3 => run_f!(3, $first, $last, $u, off, $gr),
                        _ => {}
                    }
                }};
            }
            for u in units.clone() {
                if len == 5 {
                    run_f!(5, true, true, u, 0, 0..groups);
                } else if use_k_blocking {
                    let mut g0 = 0;
                    while g0 < groups {
                        let g1 = (g0 + k_groups).min(groups);
                        match (g0 == 0, g1 == groups) {
                            (true, false) => run_span!(true, false, u, g0..g1),
                            (false, false) => run_span!(false, false, u, g0..g1),
                            (false, true) => run_span!(false, true, u, g0..g1),
                            (true, true) => run_span!(true, true, u, g0..g1),
                        }
                        g0 = g1;
                    }
                } else {
                    run_span!(true, true, u, 0..groups);
                }
            }
        };

        AVX2_PREP.with(|cell| {
            let mut prep = cell.borrow_mut();
            let mut ss = frames.start;
            while ss < frames.end {
                let sl = (frames.end - ss).min(strip_cap);
                prep.fill(q, ss, sl, self.k, self.group);
                dispatch(&prep, ss, sl);
                ss += sl;
            }
        });
    }

    /// 2-chain single-frame AVX2 fast path (16 outputs x 1 frame) for greedy decode / S1-mini.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn avx2_tile_m1(
        &self,
        prep: &Avx2Prep,
        x_scales: *const f32,
        task: usize,
        frame: usize,
        local_frame: usize,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        use std::arch::x86_64::*;
        let (k4s, groups) = (self.k / 4, self.k / self.group);
        let quads = self.group / 4;
        debug_assert!(quads.is_multiple_of(2));
        let blocks = [2 * task, 2 * task + 1];
        let w0_base = self.weights.as_ptr().add(blocks[0] * k4s * 32);
        let w1_base = self.weights.as_ptr().add(blocks[1] * k4s * 32);
        let s0_base = self.scales.as_ptr().add(blocks[0] * groups * 8);
        let s1_base = self.scales.as_ptr().add(blocks[1] * groups * 8);
        let xa_base = prep.pairs.as_ptr().add(local_frame * prep.stride);
        let x_neg = prep.neg_sum.as_ptr().add(local_frame * groups);
        let x_scales = x_scales.add(frame * groups);
        let ones = _mm256_set1_epi16(1);
        let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for g in 0..groups {
            let neg_bias = _mm256_set1_epi32(*x_neg.add(g));
            let (mut d0a, mut d0b) = (neg_bias, _mm256_setzero_si256());
            let (mut d1a, mut d1b) = (neg_bias, _mm256_setzero_si256());
            let mut k4 = g * quads;
            let k4_end = k4 + quads;
            while k4 + 2 <= k4_end {
                let pa = xa_base.add(k4 * 8);
                let w0a = _mm256_loadu_si256(w0_base.add(k4 * 32).cast());
                let w1a = _mm256_loadu_si256(w1_base.add(k4 * 32).cast());
                let aa = _mm256_set1_epi32(std::ptr::read_unaligned(pa.cast()));
                let sa = _mm256_set1_epi32(std::ptr::read_unaligned(pa.add(4).cast()));
                let p0a = _mm256_maddubs_epi16(aa, _mm256_xor_si256(w0a, sa));
                let p1a = _mm256_maddubs_epi16(aa, _mm256_xor_si256(w1a, sa));
                d0a = _mm256_add_epi32(d0a, _mm256_madd_epi16(p0a, ones));
                d1a = _mm256_add_epi32(d1a, _mm256_madd_epi16(p1a, ones));

                let pb = xa_base.add((k4 + 1) * 8);
                let w0b = _mm256_loadu_si256(w0_base.add((k4 + 1) * 32).cast());
                let w1b = _mm256_loadu_si256(w1_base.add((k4 + 1) * 32).cast());
                let ab = _mm256_set1_epi32(std::ptr::read_unaligned(pb.cast()));
                let sb = _mm256_set1_epi32(std::ptr::read_unaligned(pb.add(4).cast()));
                let p0b = _mm256_maddubs_epi16(ab, _mm256_xor_si256(w0b, sb));
                let p1b = _mm256_maddubs_epi16(ab, _mm256_xor_si256(w1b, sb));
                d0b = _mm256_add_epi32(d0b, _mm256_madd_epi16(p0b, ones));
                d1b = _mm256_add_epi32(d1b, _mm256_madd_epi16(p1b, ones));
                k4 += 2;
            }
            let xscale = _mm256_set1_ps(*x_scales.add(g));
            let ws0 = _mm256_loadu_ps(s0_base.add(g * 8));
            let ws1 = _mm256_loadu_ps(s1_base.add(g * 8));
            acc0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_add_epi32(d0a, d0b)),
                _mm256_mul_ps(ws0, xscale),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_add_epi32(d1a, d1b)),
                _mm256_mul_ps(ws1, xscale),
                acc1,
            );
        }
        if let Some(bias) = bias {
            acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(bias.as_ptr().add(blocks[0] * 8)));
            acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(bias.as_ptr().add(blocks[1] * 8)));
        }
        _mm256_storeu_ps(out.at(frame, blocks[0] * 8), acc0);
        _mm256_storeu_ps(out.at(frame, blocks[1] * 8), acc1);
    }

    /// 16 outputs (two 8-row blocks) by F frames (`<= 5`) over `g_range`: uses
    /// `vpmaddubsw(|x|, w ^ sign_mask(x))` plus the per-group `x_neg_sum` bias
    /// (zero saturation over all of `[-128, 127]^2`).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
    unsafe fn avx2_tile_k<const F: usize, const FIRST: bool, const LAST: bool>(
        &self,
        prep: &Avx2Prep,
        x_scales: *const f32,
        task: usize,
        frame0: usize,
        local_frame0: usize,
        g_range: std::ops::Range<usize>,
        buf0: *mut std::arch::x86_64::__m256,
        buf1: *mut std::arch::x86_64::__m256,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        use std::arch::x86_64::*;
        let (k4s, groups) = (self.k / 4, self.k / self.group);
        let quads = self.group / 4;
        let blocks = [2 * task, 2 * task + 1];
        let w0_base = self.weights.as_ptr().add(blocks[0] * k4s * 32);
        let w1_base = self.weights.as_ptr().add(blocks[1] * k4s * 32);
        let s0_base = self.scales.as_ptr().add(blocks[0] * groups * 8);
        let s1_base = self.scales.as_ptr().add(blocks[1] * groups * 8);
        let x_base = prep.pairs.as_ptr().add(local_frame0 * prep.stride);
        let x_neg = prep.neg_sum.as_ptr().add(local_frame0 * groups);
        let x_scales = x_scales.add(frame0 * groups);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [[_mm256_setzero_ps(); F]; 2];
        if !FIRST {
            for f in 0..F {
                acc[0][f] = *buf0.add(f);
                acc[1][f] = *buf1.add(f);
            }
        }
        for g in g_range {
            let mut dots = [[_mm256_setzero_si256(); F]; 2];
            for f in 0..F {
                let neg_bias = _mm256_set1_epi32(*x_neg.add(f * groups + g));
                dots[0][f] = neg_bias;
                dots[1][f] = neg_bias;
            }
            for k4 in g * quads..(g + 1) * quads {
                let w0 = _mm256_loadu_si256(w0_base.add(k4 * 32).cast());
                let w1 = _mm256_loadu_si256(w1_base.add(k4 * 32).cast());
                let off = k4 * 8;
                for f in 0..F {
                    let p = x_base.add(f * prep.stride + off);
                    let a = _mm256_set1_epi32(std::ptr::read_unaligned(p.cast::<i32>()));
                    let s = _mm256_set1_epi32(std::ptr::read_unaligned(p.add(4).cast::<i32>()));
                    let p0 = _mm256_maddubs_epi16(a, _mm256_xor_si256(w0, s));
                    let p1 = _mm256_maddubs_epi16(a, _mm256_xor_si256(w1, s));
                    dots[0][f] = _mm256_add_epi32(dots[0][f], _mm256_madd_epi16(p0, ones));
                    dots[1][f] = _mm256_add_epi32(dots[1][f], _mm256_madd_epi16(p1, ones));
                }
            }
            let wscale0 = _mm256_loadu_ps(s0_base.add(g * 8));
            let wscale1 = _mm256_loadu_ps(s1_base.add(g * 8));
            for f in 0..F {
                let xscale = _mm256_set1_ps(*x_scales.add(f * groups + g));
                let scale0 = _mm256_mul_ps(wscale0, xscale);
                let scale1 = _mm256_mul_ps(wscale1, xscale);
                acc[0][f] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots[0][f]), scale0, acc[0][f]);
                acc[1][f] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots[1][f]), scale1, acc[1][f]);
            }
        }
        if LAST {
            for (b, block) in blocks.iter().enumerate() {
                if let Some(bias) = bias {
                    let shift = _mm256_loadu_ps(bias.as_ptr().add(block * 8));
                    for sum in acc[b].iter_mut() {
                        *sum = _mm256_add_ps(*sum, shift);
                    }
                }
                for f in 0..F {
                    _mm256_storeu_ps(out.at(frame0 + f, block * 8), acc[b][f]);
                }
            }
        } else {
            for f in 0..F {
                *buf0.add(f) = acc[0][f];
                *buf1.add(f) = acc[1][f];
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "dotprod")]
    unsafe fn sdot_task(
        &self,
        q: QuantRef<'_>,
        block: usize,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        self.neon_task::<neon::Sdot>(q, block, frames, bias, out);
    }

    /// One 8-output block over `frames`: 8 frames per tile when `group >= 128`
    /// (`16 dots + 8 x + 2 w = 26 <= 32` NEON registers, halving weight loads),
    /// or 4 frames per tile for short Q8_0 (`group = 32`) groups so `acc` stays in registers.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon_task<D: neon::Dot>(
        &self,
        q: QuantRef<'_>,
        block: usize,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        let mut frame = frames.start;
        if self.group >= 128 {
            while frame + 8 <= frames.end {
                self.neon_tile::<8, D>(q, block, frame, bias, out);
                frame += 8;
            }
            match frames.end - frame {
                1 => self.neon_tile::<1, D>(q, block, frame, bias, out),
                2 => self.neon_tile::<2, D>(q, block, frame, bias, out),
                3 => self.neon_tile::<3, D>(q, block, frame, bias, out),
                4 => self.neon_tile::<4, D>(q, block, frame, bias, out),
                5 => self.neon_tile::<5, D>(q, block, frame, bias, out),
                6 => self.neon_tile::<6, D>(q, block, frame, bias, out),
                7 => self.neon_tile::<7, D>(q, block, frame, bias, out),
                _ => {}
            }
            return;
        }
        while frame + 4 <= frames.end {
            self.neon_tile::<4, D>(q, block, frame, bias, out);
            frame += 4;
        }
        match frames.end - frame {
            1 => self.neon_tile::<1, D>(q, block, frame, bias, out),
            2 => self.neon_tile::<2, D>(q, block, frame, bias, out),
            3 => self.neon_tile::<3, D>(q, block, frame, bias, out),
            _ => {}
        }
    }

    /// 8 outputs (two 4-row halves) by F frames. One 16-byte load of a frame
    /// holds the inputs of four k4 steps; step `s` reads lane `s`. The f32
    /// steps are those of the AVX2 path, so both give the same values.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    unsafe fn neon_tile<const F: usize, D: neon::Dot>(
        &self,
        q: QuantRef<'_>,
        block: usize,
        frame0: usize,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        use std::arch::aarch64::*;
        /// Step `S` of a k16 span: both halves of the block, every frame.
        #[inline(always)]
        unsafe fn step<const S: i32, const F: usize, D: neon::Dot>(
            dots: &mut [[int32x4_t; 2]; F],
            w: *const i8,
            x: &[int8x16_t; F],
        ) {
            let w = [
                vld1q_s8(w.add(S as usize * 32)),
                vld1q_s8(w.add(S as usize * 32 + 16)),
            ];
            for f in 0..F {
                dots[f][0] = D::dot::<S>(dots[f][0], w[0], x[f]);
                dots[f][1] = D::dot::<S>(dots[f][1], w[1], x[f]);
            }
        }
        let (k, k4s, groups) = (self.k, self.k / 4, self.k / self.group);
        let spans = self.group / 16;
        let mut acc = [[vdupq_n_f32(0.0); 2]; F];
        for g in 0..groups {
            let mut dots = [[vdupq_n_s32(0); 2]; F];
            for k16 in g * spans..(g + 1) * spans {
                let mut x = [vdupq_n_s8(0); F];
                for f in 0..F {
                    x[f] = vld1q_s8(q.values.as_ptr().add((frame0 + f) * k + k16 * 16));
                }
                let w = self.weights.as_ptr().add((block * k4s + k16 * 4) * 32);
                step::<0, F, D>(&mut dots, w, &x);
                step::<1, F, D>(&mut dots, w, &x);
                step::<2, F, D>(&mut dots, w, &x);
                step::<3, F, D>(&mut dots, w, &x);
            }
            let scales = self.scales.as_ptr().add((block * groups + g) * 8);
            let wscale = [vld1q_f32(scales), vld1q_f32(scales.add(4))];
            for f in 0..F {
                let xscale = q.scales[(frame0 + f) * groups + g];
                for half in 0..2 {
                    let scale = vmulq_n_f32(wscale[half], xscale);
                    acc[f][half] = vfmaq_f32(acc[f][half], vcvtq_f32_s32(dots[f][half]), scale);
                }
            }
        }
        if let Some(bias) = bias {
            let b = bias.as_ptr().add(block * 8);
            let shift = [vld1q_f32(b), vld1q_f32(b.add(4))];
            for sum in acc.iter_mut() {
                sum[0] = vaddq_f32(sum[0], shift[0]);
                sum[1] = vaddq_f32(sum[1], shift[1]);
            }
        }
        for f in 0..F {
            let dst = out.at(frame0 + f, block * 8);
            vst1q_f32(dst, acc[f][0]);
            vst1q_f32(dst.add(4), acc[f][1]);
        }
    }

    /// Use the pairs written directly by the preceding FastConformer phase.
    ///
    /// # Safety
    /// As for `run_units_into`. Inputs are packed for every pair, including
    /// an unused second row when the last pair is incomplete.
    #[cfg(target_arch = "aarch64")]
    pub(crate) unsafe fn run_pairs_into(
        &self,
        x: PairView<'_>,
        units: std::ops::Range<usize>,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        if units.is_empty() || frames.is_empty() {
            return;
        }
        let end = frames.end.div_ceil(2);
        assert!(
            self.path == Path::NeonMmla
                && self.group == Q8_0_BLOCK
                && x.values.len() >= end * 2 * self.k
                && x.scales.len() >= end * 4 * (self.k / self.group)
                && units.end <= self.units()
                && bias.is_none_or(|b| b.len() == self.n)
        );
        let _product = crate::prof::product(
            crate::prof::Product::Int8,
            units.len() * self.unit_rows(),
            self.k,
            frames.len(),
        );
        for block in units {
            self.mmla_task(
                x,
                (frames.start, frames.end),
                block,
                frames.start / 2..end,
                bias,
                out,
            );
        }
    }

    /// One 8-output block over `pairs`: 4 pairs (8 frames) per tile when `group >= 128`
    /// (`16 dots + 4 w + 1 x = 21 <= 32` NEON registers, halving weight loads on Apple M2-M5),
    /// or 2 pairs (4 frames) for short Q8_0 (`group = 32`) groups so `acc` stays in registers.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "i8mm")]
    unsafe fn mmla_task(
        &self,
        x: PairView<'_>,
        frame_bounds: (usize, usize),
        block: usize,
        pairs: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        let mut pair = pairs.start;
        if self.group >= 128 {
            while pair + 4 <= pairs.end {
                self.mmla_tile::<4>(x, frame_bounds, block, pair, bias, out);
                pair += 4;
            }
            match pairs.end - pair {
                1 => self.mmla_tile::<1>(x, frame_bounds, block, pair, bias, out),
                2 => self.mmla_tile::<2>(x, frame_bounds, block, pair, bias, out),
                3 => self.mmla_tile::<3>(x, frame_bounds, block, pair, bias, out),
                _ => {}
            }
            return;
        }
        while pair + 2 <= pairs.end {
            self.mmla_tile::<2>(x, frame_bounds, block, pair, bias, out);
            pair += 2;
        }
        if pair < pairs.end {
            self.mmla_tile::<1>(x, frame_bounds, block, pair, bias, out);
        }
    }

    /// 8 outputs (four row pairs) by `P` frame pairs from `pair0`. `smmla`
    /// takes 8 inputs of two frames and 8 of two rows, and adds the four dot
    /// products, `[f0 r0, f0 r1, f1 r0, f1 r1]`. Frames outside `frame_bounds`
    /// are never stored, making arbitrary unaligned slices memory-safe.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    unsafe fn mmla_tile<const P: usize>(
        &self,
        x: PairView<'_>,
        (f_start, f_end): (usize, usize),
        block: usize,
        pair0: usize,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        use std::arch::aarch64::*;
        let (k, k8s, groups) = (self.k, self.k / 8, self.k / self.group);
        let spans = self.group / 16;
        let codes = x.values.as_ptr().add(pair0 * 2 * k);
        let weights = self.weights.as_ptr().add(block * k8s * 64);
        let mut acc = [[vdupq_n_f32(0.0); 4]; P];
        for g in 0..groups {
            let mut dots = [[vdupq_n_s32(0); 4]; P];
            for k16 in g * spans..(g + 1) * spans {
                for half in 0..2 {
                    let w = weights.add((k16 * 2 + half) * 64);
                    let w = [
                        vld1q_s8(w),
                        vld1q_s8(w.add(16)),
                        vld1q_s8(w.add(32)),
                        vld1q_s8(w.add(48)),
                    ];
                    for p in 0..P {
                        let pair = vld1q_s8(codes.add(p * 2 * k + k16 * 32 + half * 16));
                        for r in 0..4 {
                            dots[p][r] = smmla(dots[p][r], pair, w[r]);
                        }
                    }
                }
            }
            let scales = self.scales.as_ptr().add((block * groups + g) * 8);
            let mut xs = [vdupq_n_f32(0.0); P];
            for p in 0..P {
                xs[p] = vld1q_f32(x.scales.as_ptr().add(((pair0 + p) * groups + g) * 4));
            }
            for r in 0..4 {
                // [w 2r, w 2r+1] twice.
                let ws = vreinterpretq_f32_u64(vdupq_n_u64(std::ptr::read_unaligned(
                    scales.add(2 * r).cast::<u64>(),
                )));
                for p in 0..P {
                    let scale = vmulq_f32(ws, xs[p]);
                    acc[p][r] = vfmaq_f32(acc[p][r], vcvtq_f32_s32(dots[p][r]), scale);
                }
            }
        }
        if let Some(bias) = bias {
            let b = bias.as_ptr().add(block * 8);
            for r in 0..4 {
                let shift = vreinterpretq_f32_u64(vdupq_n_u64(std::ptr::read_unaligned(
                    b.add(2 * r).cast::<u64>(),
                )));
                for p in 0..P {
                    acc[p][r] = vaddq_f32(acc[p][r], shift);
                }
            }
        }
        for p in 0..P {
            let first = 2 * (pair0 + p);
            for r in 0..4 {
                let column = block * 8 + 2 * r;
                if first >= f_start && first < f_end {
                    vst1_f32(out.at(first, column), vget_low_f32(acc[p][r]));
                }
                if first + 1 >= f_start && first + 1 < f_end {
                    vst1_f32(out.at(first + 1, column), vget_high_f32(acc[p][r]));
                }
            }
        }
    }
}

/// The quantized frames in pairs for `smmla`: for pair `p` and inputs
/// `8j..8j+8`, 16 bytes at `(p * k / 8 + j) * 16`, the codes of frame 2p
/// and then those of frame 2p + 1 (zeros past the last frame). Scales as
/// `[pair][group]` of `[x0, x0, x1, x1]`, the order of `smmla`'s results.
#[cfg(target_arch = "aarch64")]
pub(super) struct Paired {
    pub(super) pairs: usize,
    pub(super) values: Vec<i8>,
    pub(super) scales: Vec<f32>,
}

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub(crate) struct PairView<'a> {
    pub(super) values: &'a [i8],
    pub(super) scales: &'a [f32],
}

#[cfg(target_arch = "aarch64")]
impl Paired {
    fn view(&self) -> PairView<'_> {
        PairView {
            values: &self.values,
            scales: &self.scales,
        }
    }
}

#[cfg(target_arch = "aarch64")]
type PairedBufs = (Vec<i8>, Vec<f32>);

#[cfg(target_arch = "aarch64")]
thread_local! {
    static PAIRED: std::cell::RefCell<PairedBufs> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

#[cfg(target_arch = "aarch64")]
impl Drop for Paired {
    fn drop(&mut self) {
        let bufs = (
            std::mem::take(&mut self.values),
            std::mem::take(&mut self.scales),
        );
        PAIRED.with(|cell| *cell.borrow_mut() = bufs);
    }
}

/// Thread-local split of quantized activations for AVX2 `x_abs + (w ^ x_sgn)`:
/// stores `|x|` as `u8`, `0xFF/0x00` sign masks, and per-group `sum_{x < 0} |x|`.
#[cfg(target_arch = "x86_64")]
#[derive(Default)]
struct Avx2Prep {
    pairs: Vec<u8>,
    neg_sum: Vec<i32>,
    stride: usize,
}

#[cfg(target_arch = "x86_64")]
impl Avx2Prep {
    #[target_feature(enable = "avx2")]
    unsafe fn fill(
        &mut self,
        q: QuantRef<'_>,
        frame0: usize,
        frames: usize,
        k: usize,
        group: usize,
    ) {
        use std::arch::x86_64::*;
        let groups = k / group;
        // Pad power-of-two row strides by one cache line to avoid L1d set aliasing.
        let stride = if k.is_multiple_of(1024) {
            2 * k + 64
        } else {
            2 * k
        };
        let pairs_len = frames * stride;
        let groups_len = frames * groups;
        if self.pairs.len() < pairs_len {
            self.pairs.resize(pairs_len, 0);
        }
        if self.neg_sum.len() < groups_len {
            self.neg_sum.resize(groups_len, 0);
        }
        self.stride = stride;
        let zero = _mm256_setzero_si256();
        let src = q.values.as_ptr().add(frame0 * k);
        let dst_p = self.pairs.as_mut_ptr();
        let dst_n = self.neg_sum.as_mut_ptr();
        let chunks = group / 32;
        for f in 0..frames {
            for g in 0..groups {
                let mut acc = zero;
                for c in 0..chunks {
                    let elem = g * group + c * 32;
                    let v = _mm256_loadu_si256(src.add(f * k + elem).cast());
                    let a = _mm256_abs_epi8(v);
                    let s = _mm256_cmpgt_epi8(zero, v);
                    let u0 = _mm256_unpacklo_epi32(a, s);
                    let u1 = _mm256_unpackhi_epi32(a, s);
                    let out = dst_p.add(f * stride + elem * 2);
                    _mm256_storeu_si256(out.cast(), _mm256_permute2x128_si256::<0x20>(u0, u1));
                    _mm256_storeu_si256(
                        out.add(32).cast(),
                        _mm256_permute2x128_si256::<0x31>(u0, u1),
                    );
                    acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_and_si256(a, s), zero));
                }
                let lo = _mm256_castsi256_si128(acc);
                let hi = _mm256_extracti128_si256::<1>(acc);
                let pair = _mm_add_epi64(lo, hi);
                let sum = _mm_cvtsi128_si64(pair) + _mm_cvtsi128_si64(_mm_bsrli_si128::<8>(pair));
                *dst_n.add(f * groups + g) = sum as i32;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    static AVX2_PREP: std::cell::RefCell<Avx2Prep> = std::cell::RefCell::new(Avx2Prep::default());
}

pub(crate) fn release_scratch() {
    #[cfg(target_arch = "aarch64")]
    crate::cpu::buf::discard(&PAIRED);
    #[cfg(target_arch = "x86_64")]
    crate::cpu::buf::discard(&AVX2_PREP);
}

/// Below this total multiply-add count, run inline on the calling thread
/// rather than paying cross-thread synchronization overhead.
pub(super) const INLINE_WORK: usize = 250_000;
/// Least work per task on small/medium decoder steps.
const MIN_DECODER_TASK_WORK: usize = 180_000;
/// Least work of a large product task, in multiply-adds of whole tiles. Keeps
/// task claims cheap on slower or arm64 cores while giving every thread plenty
/// of chunks on large encoders.
const MIN_TASK_WORK: usize = 800_000;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Splits an int8/ternary product over `(unit, frame_span)` when column units
/// alone do not balance across the active team (or on heterogeneous CPUs that
/// need finer chunks for fast cores to steal dynamically); otherwise delegates
/// to `grouped_with`.
pub(super) fn dispatch_2d(
    units: usize,
    work_per_unit: usize,
    extent: usize,
    tile: usize,
    run: impl Fn(usize, std::ops::Range<usize>) + Sync,
) {
    dispatch_2d_with(units, work_per_unit, extent, tile, INLINE_WORK, run);
}

pub(super) fn dispatch_2d_with(
    units: usize,
    work_per_unit: usize,
    extent: usize,
    tile: usize,
    inline_threshold: usize,
    run: impl Fn(usize, std::ops::Range<usize>) + Sync,
) {
    if units == 0 || extent == 0 {
        return;
    }
    let threads = team::threads().max(1);
    let hetero = team::is_heterogeneous();
    let total = units.saturating_mul(work_per_unit);
    let spans = if threads <= 1 || total <= inline_threshold {
        1
    } else if hetero {
        let target = 4 * threads;
        if units < target && extent >= 8 * tile {
            target.div_ceil(units).min(extent / (4 * tile)).max(1)
        } else {
            1
        }
    } else {
        let min_spans = threads / gcd(units, threads);
        if min_spans > 1 && units < 6 * threads && extent >= min_spans * (4 * tile) {
            if units * min_spans < 2 * threads && extent >= min_spans * (8 * tile) {
                min_spans * 2
            } else {
                min_spans
            }
        } else {
            1
        }
    };
    if spans > 1 {
        let tile_groups = extent.div_ceil(tile);
        team::for_each(units * spans, |task| {
            let (unit, span) = (task / spans, task % spans);
            let start = (span * tile_groups / spans) * tile;
            let end = (((span + 1) * tile_groups / spans) * tile).min(extent);
            if start < end {
                run(unit, start..end);
            }
        });
    } else {
        grouped_with(units, work_per_unit, inline_threshold, |unit| {
            run(unit, 0..extent)
        });
    }
}

/// Runs `run` for each of `units` units of `work` multiply-adds, running tiny
/// products inline and spreading larger products across threads (with finer
/// chunks on heterogeneous teams so fast cores steal work from slower cores).
pub(super) fn grouped_with(
    units: usize,
    work: usize,
    inline_threshold: usize,
    run: impl Fn(usize) + Sync,
) {
    if units == 0 {
        return;
    }
    let threads = team::threads().max(1);
    let hetero = team::is_heterogeneous();
    let total = units.saturating_mul(work);
    let tasks = if threads == 1 || total <= inline_threshold {
        1
    } else if total < 8_000_000 {
        let cap = if hetero { 4 * threads } else { threads };
        total
            .div_ceil(MIN_DECODER_TASK_WORK)
            .min(cap)
            .clamp(1, units)
    } else {
        let waves = if hetero { 4 } else { 2 };
        let per_task = MIN_TASK_WORK
            .div_ceil(work.max(1))
            .clamp(1, (units / (waves * threads)).max(1));
        units.div_ceil(per_task).clamp(1, units)
    };
    team::for_each(tasks, |task| {
        let start = task * units / tasks;
        let end = (task + 1) * units / tasks;
        for unit in start..end {
            run(unit);
        }
    });
}

/// Frame pairs that one task of `paired` writes.
#[cfg(target_arch = "aarch64")]
const PAIRS_PER_TASK: usize = 4;

#[cfg(target_arch = "aarch64")]
pub(super) fn paired(q: QuantRef<'_>, k: usize, groups: usize) -> Paired {
    use std::arch::aarch64::*;
    let (m, pairs) = (q.m, q.m.div_ceil(2));
    // Reuse this thread's buffers: fresh ones would fault in new pages.
    let (mut values, mut scales) = PAIRED.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    if values.len() < pairs * 2 * k {
        values.resize(pairs * 2 * k, 0);
    }
    if scales.len() < pairs * groups * 4 {
        scales.resize(pairs * groups * 4, 0.0);
    }
    let (all_values, all_scales) = (
        team::SendPtr::new(&mut values),
        team::SendPtr::new(&mut scales),
    );
    team::for_each(pairs.div_ceil(PAIRS_PER_TASK), |task| {
        for p in task * PAIRS_PER_TASK..((task + 1) * PAIRS_PER_TASK).min(pairs) {
            let (f0, f1) = (2 * p, 2 * p + 1);
            // SAFETY: each pair belongs to one task; the buffers outlive the step.
            let (dst, scales) = unsafe {
                (
                    all_values.slice_mut(p * 2 * k, 2 * k),
                    all_scales.slice_mut(p * groups * 4, groups * 4),
                )
            };
            let a = &q.values[f0 * k..(f0 + 1) * k];
            let b = (f1 < m).then(|| &q.values[f1 * k..(f1 + 1) * k]);
            for j in 0..k / 16 {
                // SAFETY: NEON is part of every arm64 CPU; `a` and `b` hold k
                // bytes and `dst` 2k, so 16 bytes at 16j and 32 at 32j fit.
                unsafe {
                    let x0 = vreinterpretq_s64_s8(vld1q_s8(a.as_ptr().add(16 * j)));
                    let x1 = match b {
                        Some(b) => vreinterpretq_s64_s8(vld1q_s8(b.as_ptr().add(16 * j))),
                        None => vdupq_n_s64(0),
                    };
                    let at = dst.as_mut_ptr().add(32 * j);
                    vst1q_s8(at, vreinterpretq_s8_s64(vzip1q_s64(x0, x1)));
                    vst1q_s8(at.add(16), vreinterpretq_s8_s64(vzip2q_s64(x0, x1)));
                }
            }
            for g in 0..groups {
                let x0 = q.scales[f0 * groups + g];
                let x1 = if f1 < m {
                    q.scales[f1 * groups + g]
                } else {
                    0.0
                };
                scales[4 * g..4 * g + 4].copy_from_slice(&[x0, x0, x1, x1]);
            }
        }
    });
    Paired {
        pairs,
        values,
        scales,
    }
}

/// `acc + a * b^T` for 2 x 8 byte matrices `a` and `b` (Armv8.6 `smmla`).
/// Inline assembly: the intrinsic is not stable yet. Callers run with the
/// `i8mm` feature on.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn smmla(
    acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    let mut acc = acc;
    std::arch::asm!(
        "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::store;

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn direct_q8_pairs_match_row_packing_and_write_only_the_requested_tile() {
        if Isa::detect() != Isa::NeonMmla {
            return;
        }
        let (n, k) = (24, 128);
        let mut seed = 1234;
        let weights: Vec<_> = (0..n * k).map(|_| (lcg(&mut seed) * 127.0) as i8).collect();
        let scales: Vec<_> = (0..n * (k / 32)).map(|_| lcg(&mut seed).abs()).collect();
        let bias: Vec<_> = (0..n).map(|_| lcg(&mut seed)).collect();
        let layer = store::in_turn(|| Int8::from_q8_0(n, k, &weights, &scales));
        let spec = layer.quant_spec().unwrap();
        assert!(spec.paired_q8());
        for m in [1, 2, 5, 24, 25, 97] {
            let x: Vec<_> = (0..m * k)
                .map(|i| lcg(&mut seed) * (1 + i / 32) as f32)
                .collect();
            let q = Quantized::grouped(spec.isa, &x, m, k, spec.group, spec.half_scales);
            let expected = paired(q.as_ref(), k, k / spec.group);
            let mut buf = Quantized::projection_workspace(m, k, [spec].into_iter());
            let slab = buf.slab();
            for (r, row) in x.chunks_exact(k).enumerate().rev() {
                let width = if r % 2 == 0 { 32 } else { 64 };
                for (g, part) in row.chunks_exact(width).enumerate() {
                    // SAFETY: each row is partitioned into disjoint whole groups.
                    unsafe { slab.put_paired(spec, part, r, k, g * width) };
                }
            }
            // SAFETY: all writes are complete and the workspace holds the padded pair.
            let input = unsafe { slab.paired(m, k) };
            assert_eq!(input.values, &expected.values[..input.values.len()]);
            assert_eq!(input.scales, &expected.scales[..input.scales.len()]);
            let frames = usize::from(m > 1)..m;
            let mut want = vec![0.0; m * n];
            let mut got = vec![0.0; m * n];
            // SAFETY: each output owns all m by n elements, including the
            // untouched columns and the row before an odd frame start.
            unsafe {
                layer.run_units_into(
                    q.as_ref(),
                    1..3,
                    frames.clone(),
                    Some(&bias),
                    OutPtr::full(want.as_mut_ptr(), n),
                );
                layer.run_pairs_into(
                    input,
                    1..3,
                    frames.clone(),
                    Some(&bias),
                    OutPtr::full(got.as_mut_ptr(), n),
                );
            }
            assert_eq!(got, want);
            for (i, row) in got.chunks_exact(n).enumerate() {
                let untouched = if frames.contains(&i) { 8 } else { n };
                assert!(row[..untouched].iter().all(|&v| v == 0.0));
            }
        }
    }

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        bits * 2.0 - 1.0
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_int8(
        x: &[f32],
        m: usize,
        k: usize,
        n: usize,
        group: usize,
        half_scales: bool,
        w_codes: &[i8],
        w_scales: &[f32],
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        let q = Quantized::grouped(Isa::Scalar, x, m, k, group, half_scales);
        let groups = k / group;
        let mut out = vec![0.0f32; m * n];
        for frame in 0..m {
            for row in 0..n {
                let mut total = 0.0f64;
                for g in 0..groups {
                    let mut dot = 0i32;
                    for i in 0..group {
                        let kk = g * group + i;
                        dot +=
                            i32::from(w_codes[row * k + kk]) * i32::from(q.values[frame * k + kk]);
                    }
                    total += f64::from(dot)
                        * f64::from(w_scales[row * groups + g])
                        * f64::from(q.scales[frame * groups + g]);
                }
                let mut v = total as f32;
                if let Some(b) = bias {
                    v += b[row];
                }
                out[frame * n + row] = v;
            }
        }
        out
    }

    #[test]
    fn int8_and_q8_0_match_reference_across_k_blocks_and_strips() {
        let mut seed = 0x7777_8888_9999_aaaau64;
        // k = 1024 and 2048 with m = 49 cross K_BYTES blocking and STRIP boundaries
        // (STRIP = 48 on AVX-512 VNNI, STRIP = 32 on AVX-VNNI/AVX2) plus m = 1 fast paths.
        for (n, k) in [(32usize, 128usize), (64, 1024), (32, 2048)] {
            let weights_f32: Vec<f32> = (0..n * k).map(|_| lcg(&mut seed)).collect();
            let bias: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 0.5).collect();

            // 1. Int8::quantize (128-value groups).
            let groups128 = k / GROUP;
            let mut w_codes = vec![0i8; n * k];
            let mut w_scales = vec![0.0f32; n * groups128];
            for row in 0..n {
                for g in 0..groups128 {
                    let span = &weights_f32[row * k + g * GROUP..][..GROUP];
                    let max = span.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let scale = group_scale(max);
                    w_scales[row * groups128 + g] = scale;
                    for (i, &v) in span.iter().enumerate() {
                        w_codes[row * k + g * GROUP + i] = quantize_code(v, scale);
                    }
                }
            }
            let layer128 = store::in_turn(|| {
                Int8::quantize(n, k, |r, dst| {
                    dst.copy_from_slice(&weights_f32[r * k..(r + 1) * k]);
                })
            });

            // 2. Int8::from_q8_0 (32-value groups, f16 activation scales).
            let groups32 = k / Q8_0_BLOCK;
            let q_codes: Vec<i8> = (0..n * k)
                .map(|_| (lcg(&mut seed) * 127.0).round().clamp(-127.0, 127.0) as i8)
                .collect();
            let q_scales: Vec<f32> = (0..n * groups32)
                .map(|_| lcg(&mut seed).abs() * 0.05 + 1e-3)
                .collect();
            let layer32 = store::in_turn(|| Int8::from_q8_0(n, k, &q_codes, &q_scales));

            for &m in &[1usize, 2, 3, 4, 5, 6, 7, 11, 33, 49] {
                let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed) * 2.0).collect();
                let tol = (k as f32).sqrt() * 2e-4 + 1e-3;
                for use_bias in [false, true] {
                    let b_opt = use_bias.then_some(bias.as_slice());

                    let got128 = layer128.forward_biased(&x, m, b_opt);
                    let want128 = ref_int8(&x, m, k, n, GROUP, false, &w_codes, &w_scales, b_opt);
                    for (i, (&g, &w)) in got128.iter().zip(&want128).enumerate() {
                        assert!(
                            g.is_finite() && (g - w).abs() <= tol,
                            "int8 n={n} k={k} m={m} bias={use_bias} at {i}: got={g} want={w}"
                        );
                    }

                    let got32 = layer32.forward_biased(&x, m, b_opt);
                    let want32 =
                        ref_int8(&x, m, k, n, Q8_0_BLOCK, true, &q_codes, &q_scales, b_opt);
                    assert_eq!(got32.len(), want32.len());
                    for (i, (&g, &w)) in got32.iter().zip(&want32).enumerate() {
                        assert!(
                            g.is_finite() && (g - w).abs() <= tol,
                            "q8_0 n={n} k={k} m={m} bias={use_bias} at {i}: got={g} want={w}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn verification_int8_dot_matches_integer_oracle() {
        const ROWS: usize = 32;
        const FRAMES: usize = 7;
        let verified = std::env::var_os("TRIT_VERIFY_INT8_EXPECTED").map(|path| {
            let text = std::fs::read_to_string(path).unwrap();
            let values: Vec<i64> = text.lines().map(|line| line.parse().unwrap()).collect();
            assert_eq!(values.len(), 4 * FRAMES * ROWS);
            values
        });

        let sample_w = |row: usize, col: usize| -> i8 {
            let v: i32 = if row == 0 {
                127
            } else if row == 1 {
                -127
            } else if row == 2 {
                0
            } else if row == 3 {
                if col.is_multiple_of(2) {
                    127
                } else {
                    -127
                }
            } else if col.is_multiple_of(32) {
                127
            } else {
                ((17 * col + 29 * row) % 255) as i32 - 127
            };
            v as i8
        };
        let sample_x = |frame: usize, col: usize| -> i8 {
            let v: i32 = if frame == 0 {
                127
            } else if frame == 1 {
                -127
            } else if frame == 2 {
                0
            } else if frame == 3 {
                if col.is_multiple_of(2) {
                    127
                } else {
                    -127
                }
            } else if col.is_multiple_of(32) {
                127
            } else {
                ((19 * col + 31 * frame) % 255) as i32 - 127
            };
            v as i8
        };

        let choice = super::super::isa::isa_choice();
        let mut paths = vec![(Isa::Scalar, Path::Scalar), (choice.ternary, choice.int8)];
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            let vnni512 = is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni");
            let vnni256_vex = avx2 && is_x86_feature_detected!("avxvnni");
            let vnni256_evex = avx2 && vnni512 && is_x86_feature_detected!("avx512vl");
            if avx2 {
                paths.push((Isa::Avx2, Path::Avx2));
            }
            if vnni256_vex {
                paths.push((Isa::AvxVnniVex, Path::Vnni256Vex));
            }
            if vnni256_evex {
                paths.push((Isa::AvxVnniEvex, Path::Vnni256Evex));
            }
            if vnni512 {
                paths.push((Isa::Avx512Vnni, Path::Vnni512));
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            paths.push((Isa::Neon, Path::Neon));
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                paths.push((Isa::NeonDot, Path::NeonDot));
            }
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                paths.push((Isa::NeonMmla, Path::NeonMmla));
            }
        }

        let cases = [
            (Q8_0_BLOCK, 32usize, true),
            (Q8_0_BLOCK, 64usize, true),
            (GROUP, 128usize, false),
            (GROUP, 256usize, false),
        ];

        for (case_idx, &(group, width, half_scales)) in cases.iter().enumerate() {
            let groups = width / group;
            let mut w_codes = vec![0i8; ROWS * width];
            for row in 0..ROWS {
                for col in 0..width {
                    w_codes[row * width + col] = sample_w(row, col);
                }
            }
            let unit_scales = vec![1.0f32; ROWS * groups];
            let input: Vec<f32> = (0..FRAMES * width)
                .map(|idx| f32::from(sample_x(idx / width, idx % width)))
                .collect();

            let layers: Vec<Int8> = store::in_turn(|| {
                let mut layers: Vec<Int8> = paths
                    .iter()
                    .map(|&(isa, path)| {
                        Int8::from_codes_with_path(
                            (isa, path),
                            ROWS,
                            width,
                            group,
                            half_scales,
                            &w_codes,
                            &unit_scales,
                        )
                    })
                    .collect();
                if group == Q8_0_BLOCK {
                    layers.push(Int8::from_q8_0(ROWS, width, &w_codes, &unit_scales));
                } else {
                    layers.push(Int8::quantize(ROWS, width, |row, dst| {
                        for (col, slot) in dst.iter_mut().enumerate() {
                            *slot = f32::from(w_codes[row * width + col]);
                        }
                    }));
                }
                layers
            });

            for layer in &layers {
                for m in [1usize, FRAMES] {
                    let got = layer.forward(&input[..m * width], m);
                    for frame in 0..m {
                        for row in 0..ROWS {
                            let want: i64 = (0..width)
                                .map(|col| {
                                    i64::from(sample_w(row, col)) * i64::from(sample_x(frame, col))
                                })
                                .sum();
                            if m == FRAMES {
                                if let Some(values) = &verified {
                                    assert_eq!(
                                        want,
                                        values[(case_idx * FRAMES + frame) * ROWS + row],
                                        "lean vector mismatch group={group} width={width} frame={frame} row={row}"
                                    );
                                }
                            }
                            assert_eq!(
                                got[frame * ROWS + row],
                                want as f32,
                                "group={group} width={width} m={m} frame={frame} row={row}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Metal reads the weights where the CPU has them, in the layout of each arm64
    /// kernel, and gives the bits that it gives for weights row after row.
    #[cfg(all(feature = "gpu", target_vendor = "apple", target_arch = "aarch64"))]
    #[test]
    fn metal_reads_the_layout_of_every_kernel() {
        use crate::gpu::metal::{Epi, GemmParams, Layer, MetalGpu};
        let Ok(gpu) = MetalGpu::get() else {
            return;
        };
        let _guard = crate::gpu::test_lock();
        let mut seed = 0x5eed_0f1e_2d3c_4b5au64;
        let paths = [
            (Isa::Scalar, Path::Scalar),
            (Isa::Neon, Path::Neon),
            (Isa::NeonDot, Path::NeonDot),
            (Isa::NeonMmla, Path::NeonMmla),
        ];
        for (group, n, k) in [(Q8_0_BLOCK, 64, 96), (GROUP, 192, 256)] {
            let codes: Vec<i8> = (0..n * k)
                .map(|_| (lcg(&mut seed) * 127.0).round() as i8)
                .collect();
            let scales: Vec<f32> = (0..n * k / group)
                .map(|_| lcg(&mut seed).abs() * 0.01 + 1e-4)
                .collect();
            let rows = Layer::int8_bytes(n, k, group, &codes, &scales, None).unwrap();
            // Both sides of each tile of `pick_tile_m3`, and a paired product.
            for (m, epi) in [
                (5, Epi::Float),
                (70, Epi::Float),
                (260, Epi::Float),
                (40, Epi::Glu),
                (70, Epi::Glu),
            ] {
                let x: Vec<u16> = (0..m * k)
                    .map(|_| crate::cpu::tensors::f32_to_f16(lcg(&mut seed)))
                    .collect();
                let x = gpu.upload_pod(&x, false).unwrap();
                let outputs = if epi.paired() { n / 2 } else { n };
                let run = |layer: &Layer| -> Vec<u32> {
                    let out = gpu.alloc_shared(m * outputs * 4, false).unwrap();
                    let params = GemmParams {
                        m: m as i32,
                        n: outputs as i32,
                        k: k as i32,
                        valid_rows: m as i32,
                        scale: 1.0,
                        pad: [0; 3],
                    };
                    let cb = gpu.command_buffer().unwrap();
                    let enc = MetalGpu::compute_encoder(&cb).unwrap();
                    let weights = layer.weights();
                    gpu.encode_mat(
                        &enc,
                        weights,
                        None,
                        (&x, 0),
                        None,
                        (&out, 0),
                        params,
                        epi,
                        false,
                    )
                    .unwrap();
                    enc.finish();
                    MetalGpu::commit(cb).wait().unwrap();
                    let mut bits = vec![0; m * outputs];
                    out.read_pod(0, &mut bits);
                    bits
                };
                let want = run(&rows);
                assert!(want.iter().any(|&bits| bits != 0));
                for path in paths {
                    let layer =
                        Int8::from_codes_with_path(path, n, k, group, false, &codes, &scales);
                    let (codes, scales, run_shift) = layer.packed().unwrap();
                    let packed =
                        Layer::int8_packed(n, k, group, run_shift, codes, scales, None).unwrap();
                    let same = run(&packed) == want;
                    assert!(same, "run {run_shift}, group {group}, {m}x{n}x{k}, {epi:?}");
                }
            }
        }
    }

    #[test]
    fn avx2_xor_handles_minus_128_codes_exactly() {
        const ROWS: usize = 32;
        const MAX_M: usize = 37;
        let choice = super::super::isa::isa_choice();
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut paths = vec![(Isa::Scalar, Path::Scalar), (choice.ternary, choice.int8)];
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                paths.push((Isa::Avx2, Path::Avx2));
            }
        }
        // k = 1024 checks the +64-byte padded row stride; k = 2048 with m = 37
        // crosses both K-blocking and the second strip of Avx2Prep (cap 24 / 32).
        for k in [128usize, 1024usize, 2048usize] {
            let mut w_codes = vec![0i8; ROWS * k];
            for r in 0..ROWS {
                for c in 0..k {
                    w_codes[r * k + c] = match (r % 4, c % 4) {
                        (0, _) => -128,
                        (1, 0 | 1) => -128,
                        (1, _) => 127,
                        (2, _) => 127,
                        _ => ((r * 37 + c * 53) % 256) as u8 as i8,
                    };
                }
            }
            let x_codes: Vec<i8> = (0..MAX_M * k)
                .map(|i| {
                    let row = i / k;
                    match (row % 5, i % 4) {
                        (0, _) if row < 5 => -128,
                        (1, 0 | 1) if row < 5 => -128,
                        (1, _) if row < 5 => 127,
                        (2, _) if row < 5 => 127,
                        (3, _) if row < 5 => 0,
                        _ => ((row * 97 + i * 29 + 17) % 256) as u8 as i8,
                    }
                })
                .collect();
            for &(group, half_scales) in &[(Q8_0_BLOCK, true), (GROUP, false)] {
                let groups = k / group;
                let scales = vec![1.0f32; ROWS * groups];
                let x_scales = vec![1.0f32; MAX_M * groups];
                let x_sums: Vec<i32> = (0..MAX_M * groups)
                    .map(|idx| {
                        x_codes[idx * group..(idx + 1) * group]
                            .iter()
                            .map(|&v| i32::from(v))
                            .sum()
                    })
                    .collect();
                for &(isa, path) in &paths {
                    let layer = store::in_turn(|| {
                        Int8::from_codes_with_path(
                            (isa, path),
                            ROWS,
                            k,
                            group,
                            half_scales,
                            &w_codes,
                            &scales,
                        )
                    });
                    let ms: &[usize] = if k == 2048 {
                        &[1, 5, 37]
                    } else {
                        &[1, 2, 3, 4, 5]
                    };
                    for &m in ms {
                        let q = QuantRef {
                            m,
                            values: &x_codes[..m * k],
                            scales: &x_scales[..m * groups],
                            sums: &x_sums[..m * groups],
                        };
                        let mut out = vec![0.0f32; m * ROWS];
                        // SAFETY: `out` holds `m * ROWS` floats, `q` holds `m` frames,
                        // and `path` was detected as supported by this CPU.
                        unsafe {
                            layer.run_units_into(
                                q,
                                0..layer.units(),
                                0..m,
                                None,
                                OutPtr::full(out.as_mut_ptr(), ROWS),
                            );
                        }
                        for f in 0..m {
                            for r in 0..ROWS {
                                let want: i64 = (0..k)
                                    .map(|c| {
                                        i64::from(w_codes[r * k + c])
                                            * i64::from(x_codes[f * k + c])
                                    })
                                    .sum();
                                assert_eq!(
                                    out[f * ROWS + r],
                                    want as f32,
                                    "k={k} group={group} m={m} f={f} r={r}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn unpack_row_major_i8_matches_dequant_f32_bits() {
        let mut seed = 0xa1b2_c3d4_e5f6_0718u64;
        let choice = super::super::isa::isa_choice();
        let mut paths = vec![(Isa::Scalar, Path::Scalar), (choice.ternary, choice.int8)];
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            let vnni512 = is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni");
            let vnni256_vex = avx2 && is_x86_feature_detected!("avxvnni");
            let vnni256_evex = avx2 && vnni512 && is_x86_feature_detected!("avx512vl");
            if avx2 {
                paths.push((Isa::Avx2, Path::Avx2));
            }
            if vnni256_vex {
                paths.push((Isa::AvxVnniVex, Path::Vnni256Vex));
            }
            if vnni256_evex {
                paths.push((Isa::AvxVnniEvex, Path::Vnni256Evex));
            }
            if vnni512 {
                paths.push((Isa::Avx512Vnni, Path::Vnni512));
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            paths.push((Isa::Neon, Path::Neon));
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                paths.push((Isa::NeonDot, Path::NeonDot));
            }
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                paths.push((Isa::NeonMmla, Path::NeonMmla));
            }
        }

        for &(group, half_scales, n, k) in &[
            (Q8_0_BLOCK, true, 32usize, 32usize),
            (Q8_0_BLOCK, true, 64usize, 128usize),
            (GROUP, false, 32usize, 128usize),
            (GROUP, false, 64usize, 256usize),
        ] {
            let groups = k / group;
            let codes: Vec<i8> = (0..n * k)
                .map(|idx| {
                    if idx == 0 {
                        -128
                    } else if idx == 1 {
                        127
                    } else if idx == 2 {
                        -1
                    } else {
                        ((lcg(&mut seed) * 127.0).round() as i32).clamp(-128, 127) as i8
                    }
                })
                .collect();
            let scales: Vec<f32> = (0..n * groups)
                .map(|_| lcg(&mut seed).abs() * 0.25 + 1e-4)
                .collect();

            for &(isa, path) in &paths {
                let layer = store::in_turn(|| {
                    Int8::from_codes_with_path(
                        (isa, path),
                        n,
                        k,
                        group,
                        half_scales,
                        &codes,
                        &scales,
                    )
                });
                let want = layer.dequant_f32();
                let (words, unpacked_scales) = layer.unpack_row_major_i8();
                assert_eq!(layer.group(), group);
                assert_eq!(words.len(), n * (k / 4));
                assert_eq!(unpacked_scales.len(), n * groups);
                let k4 = k / 4;
                for row in 0..n {
                    for q in 0..k4 {
                        let word = words[row * k4 + q];
                        for lane in 0..4 {
                            let kk = q * 4 + lane;
                            let code = ((word >> (lane * 8)) & 0xff) as u8 as i8;
                            let scale = unpacked_scales[row * groups + kk / group];
                            let got = f32::from(code) * scale;
                            assert_eq!(
                                got.to_bits(),
                                want[row * k + kk].to_bits(),
                                "bit mismatch group={group} n={n} k={k} row={row} kk={kk}"
                            );
                        }
                    }
                }
            }
        }
    }
}
