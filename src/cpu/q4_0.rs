//! Native GGML `Q4_0` weights and CPU kernels: 32 4-bit weights per block
//! (unsigned nibble `u in 0..=15` representing `w = u - 8 in -8..=7`) with one
//! `f16` scale (`18` bytes per 32 values, `0.5625` bytes/weight).
//!
//! Keeping `Q4_0` packed instead of expanding to `f32` and re-quantizing to
//! `Q8_0` at load cuts weight memory and decoder bandwidth roughly in half,
//! avoids load-time expansion buffers, and matches ggml's `vec_dot_q4_0_q8_0`
//! directly without double quantization.
//!
//! Packing preserves each raw GGML nibble byte verbatim: element `j in 0..16`
//! is in the low nibble and `j + 16` is in the high nibble. Every SIMD path
//! copies four consecutive bytes (`u32`) per row straight from the block into
//! `[n / rows][k / 32][4][rows][4]`, keeping `f16` scales in
//! `[n / rows][k / 32][rows]`.
//!
//! Integer safety on AVX2: `u in [0, 15]` is already unsigned, so
//! `_mm256_maddubs_epi16(u, x)` needs no `vpabsb`/`vpsignb` sign trick. Each
//! pair sum lies in `[-3840, 3810]`, so summing all 8 quad steps of a 32-value
//! group in `i16` stays inside `[-30720, 30480]`, strictly within
//! `[-32768, 32767]` with zero saturation or wrap, requiring one `vpmaddwd`
//! per 32 inputs.

use super::buf::Buf;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use super::fgemm::Weight;
use super::fgemm::{self, level, Level};
use super::half::matvec_tasks;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use super::int8::dispatch_2d_with;
use super::int8::{self, grouped_with, OutPtr, Path};
#[cfg(target_arch = "aarch64")]
use super::kernels::neon;
use super::kernels::{Isa, Quantized};
use super::store::Store;
use super::team;
use super::tensors::f16_to_f32;

/// Values per GGML `Q4_0` block.
pub const Q4_0_BLOCK: usize = 32;
/// Bytes per GGML `Q4_0` block: 2-byte little-endian `f16` scale + 16 nibble bytes.
pub const Q4_0_BYTES: usize = 18;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Q4Path {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Vnni256Vex,
    #[cfg(target_arch = "x86_64")]
    Vnni256Evex,
    #[cfg(target_arch = "x86_64")]
    Vnni512,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "aarch64")]
    NeonDot,
    #[cfg(target_arch = "aarch64")]
    NeonMmla,
}

impl Q4Path {
    fn detect() -> (Isa, Self) {
        let choice = super::isa::isa_choice();
        let path = match choice.int8 {
            Path::Scalar => Self::Scalar,
            #[cfg(target_arch = "x86_64")]
            Path::Vnni512 => Self::Vnni512,
            #[cfg(target_arch = "x86_64")]
            Path::Vnni256Evex if is_x86_feature_detected!("f16c") => Self::Vnni256Evex,
            #[cfg(target_arch = "x86_64")]
            Path::Vnni256Vex if is_x86_feature_detected!("f16c") => Self::Vnni256Vex,
            #[cfg(target_arch = "x86_64")]
            Path::Avx2 if is_x86_feature_detected!("f16c") => Self::Avx2,
            #[cfg(target_arch = "x86_64")]
            _ => Self::Scalar,
            #[cfg(target_arch = "aarch64")]
            Path::NeonMmla if std::arch::is_aarch64_feature_detected!("i8mm") => Self::NeonMmla,
            #[cfg(target_arch = "aarch64")]
            Path::NeonDot | Path::NeonMmla
                if std::arch::is_aarch64_feature_detected!("dotprod") =>
            {
                Self::NeonDot
            }
            #[cfg(target_arch = "aarch64")]
            Path::Neon | Path::NeonDot | Path::NeonMmla => Self::Neon,
        };
        (choice.ternary, path)
    }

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

    fn int8_path(self) -> Path {
        match self {
            Self::Scalar => Path::Scalar,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => Path::Avx2,
            #[cfg(target_arch = "x86_64")]
            Self::Vnni256Vex => Path::Vnni256Vex,
            #[cfg(target_arch = "x86_64")]
            Self::Vnni256Evex => Path::Vnni256Evex,
            #[cfg(target_arch = "x86_64")]
            Self::Vnni512 => Path::Vnni512,
            #[cfg(target_arch = "aarch64")]
            Self::Neon => Path::Neon,
            #[cfg(target_arch = "aarch64")]
            Self::NeonDot => Path::NeonDot,
            #[cfg(target_arch = "aarch64")]
            Self::NeonMmla => Path::NeonMmla,
        }
    }

    fn is_mmla(self) -> bool {
        #[cfg(target_arch = "aarch64")]
        return self == Self::NeonMmla;
        #[cfg(not(target_arch = "aarch64"))]
        false
    }

    fn qh_offset(self, src_base: usize, rows: usize, qh: usize, r: usize) -> usize {
        if self.is_mmla() {
            let (sub, off) = (qh / 2, (qh % 2) * 4);
            src_base + ((sub * 4 + r / 2) * 2 + r % 2) * 8 + off
        } else {
            src_base + (qh * rows + r) * 4
        }
    }
}

/// Packed `Q4_0` dense layer run with `Q8_0`-quantized activations (`group = 32`,
/// `f16` activation scales).
#[derive(Debug)]
pub struct Q4_0 {
    isa: Isa,
    path: Q4Path,
    pub n: usize,
    pub k: usize,
    /// `[n / rows][k / 32][4][rows][4]` raw nibble bytes (`n * k / 2` bytes).
    weights: Store<u8>,
    /// `[n / rows][k / 32][rows]` little-endian `f16` scale bits.
    scales: Store<u16>,
}

/// 2-block x F-frame VNNI kernels (AVX-512 512-bit and AVX-512-VL 256-bit EVEX,
/// 32 vector registers) with L1d K-blocking and a 2-chain `m = 1` fast path.
#[cfg(target_arch = "x86_64")]
macro_rules! define_q4_vnni_2b {
    (
        $task:ident, $tile_k:ident, $tile:ident, $m1:ident,
        feature = $feature:literal,
        fvec = $FV:ident,
        rows = $ROWS:literal, max_f = $MAX_F:literal,
        k_groups = $K_GROUPS:literal, min_k = $MIN_K:literal, strip = $STRIP:literal,
        zero_ps = $zero_ps:ident, zero_si = $zero_si:ident,
        set1_ps = $set1_ps:ident, set1_epi8 = $set1_epi8:ident, set1_epi32 = $set1_epi32:ident,
        loadu_ps = $loadu_ps:ident, storeu_ps = $storeu_ps:ident,
        loadu_si = $loadu_si:ident, and_si = $and_si:ident, srli_epi16 = $srli_epi16:ident,
        add_ps = $add_ps:ident, mul_ps = $mul_ps:ident, fmadd_ps = $fmadd_ps:ident,
        cvtepi32_ps = $cvtepi32_ps:ident, add_epi32 = $add_epi32:ident,
        dpbusd = $dpbusd:path, load_scales = $load_scales:path
    ) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feature)]
        unsafe fn $task(
            &self,
            q: &Quantized,
            task: usize,
            frames: std::ops::Range<usize>,
            bias: Option<&[f32]>,
            out: OutPtr,
        ) {
            use std::arch::x86_64::$FV;
            let groups = self.k / Q4_0_BLOCK;
            if self.k >= $MIN_K && groups > $K_GROUPS && frames.end - frames.start > $MAX_F {
                let mut buf = std::mem::MaybeUninit::<[[$FV; $STRIP]; 2]>::uninit();
                let base0 = buf.as_mut_ptr().cast::<$FV>();
                let base1 = base0.add($STRIP);
                macro_rules! run_strip {
                    ($first:literal, $last:literal, $ss:expr, $sl:expr, $g0:expr, $g1:expr) => {{
                        let mut off = 0;
                        while off + $MAX_F <= $sl {
                            self.$tile_k::<$MAX_F, $first, $last>(
                                q,
                                task,
                                $ss + off,
                                $g0..$g1,
                                base0.add(off),
                                base1.add(off),
                                bias,
                                out,
                            );
                            off += $MAX_F;
                        }
                        match $sl - off {
                            1 => self.$tile_k::<1, $first, $last>(
                                q,
                                task,
                                $ss + off,
                                $g0..$g1,
                                base0.add(off),
                                base1.add(off),
                                bias,
                                out,
                            ),
                            2 => self.$tile_k::<2, $first, $last>(
                                q,
                                task,
                                $ss + off,
                                $g0..$g1,
                                base0.add(off),
                                base1.add(off),
                                bias,
                                out,
                            ),
                            3 => self.$tile_k::<3, $first, $last>(
                                q,
                                task,
                                $ss + off,
                                $g0..$g1,
                                base0.add(off),
                                base1.add(off),
                                bias,
                                out,
                            ),
                            4 => self.$tile_k::<4, $first, $last>(
                                q,
                                task,
                                $ss + off,
                                $g0..$g1,
                                base0.add(off),
                                base1.add(off),
                                bias,
                                out,
                            ),
                            5 => self.$tile_k::<5, $first, $last>(
                                q,
                                task,
                                $ss + off,
                                $g0..$g1,
                                base0.add(off),
                                base1.add(off),
                                bias,
                                out,
                            ),
                            _ => {}
                        }
                    }};
                }
                let mut strip_start = frames.start;
                while strip_start < frames.end {
                    let strip_len = (frames.end - strip_start).min($STRIP);
                    let mut g0 = 0;
                    while g0 < groups {
                        let g1 = (g0 + $K_GROUPS).min(groups);
                        match (g0 == 0, g1 == groups) {
                            (true, false) => {
                                run_strip!(true, false, strip_start, strip_len, g0, g1)
                            }
                            (false, false) => {
                                run_strip!(false, false, strip_start, strip_len, g0, g1)
                            }
                            (false, true) => {
                                run_strip!(false, true, strip_start, strip_len, g0, g1)
                            }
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
                2 => self.$tile::<2>(q, task, frame, bias, out),
                3 => self.$tile::<3>(q, task, frame, bias, out),
                4 => self.$tile::<4>(q, task, frame, bias, out),
                5 => self.$tile::<5>(q, task, frame, bias, out),
                _ => {}
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feature)]
        unsafe fn $m1(
            &self,
            q: &Quantized,
            task: usize,
            frame: usize,
            bias: Option<&[f32]>,
            out: OutPtr,
        ) {
            use std::arch::x86_64::*;
            const QH_BYTES: usize = $ROWS * 4;
            const GRP_BYTES: usize = 4 * QH_BYTES;
            let (k, groups) = (self.k, self.k / Q4_0_BLOCK);
            let blocks = [2 * task, 2 * task + 1];
            let w0_base = self.weights.as_ptr().add(blocks[0] * groups * GRP_BYTES);
            let w1_base = self.weights.as_ptr().add(blocks[1] * groups * GRP_BYTES);
            let s0_base = self.scales.as_ptr().add(blocks[0] * groups * $ROWS);
            let s1_base = self.scales.as_ptr().add(blocks[1] * groups * $ROWS);
            let x_row = q.values.as_ptr().add(frame * k);
            let x_scales = q.scales.as_ptr().add(frame * groups);
            let x_sums = q.sums.as_ptr().add(frame * groups);
            let mask = $set1_epi8(0x0F);
            let (mut acc0, mut acc1) = ($zero_ps(), $zero_ps());
            for g in 0..groups {
                let neg_bias = $set1_epi32((-8i32).wrapping_mul(*x_sums.add(g)));
                let (mut d0a, mut d0b) = (neg_bias, $zero_si());
                let (mut d1a, mut d1b) = (neg_bias, $zero_si());
                let wg0 = w0_base.add(g * GRP_BYTES);
                let wg1 = w1_base.add(g * GRP_BYTES);
                let xg = x_row.add(g * Q4_0_BLOCK);
                for qh in 0..4 {
                    let p0 = $loadu_si(wg0.add(qh * QH_BYTES).cast());
                    let p1 = $loadu_si(wg1.add(qh * QH_BYTES).cast());
                    let xlo = $set1_epi32(std::ptr::read_unaligned(xg.add(qh * 4).cast::<i32>()));
                    let xhi =
                        $set1_epi32(std::ptr::read_unaligned(xg.add(16 + qh * 4).cast::<i32>()));
                    d0a = $dpbusd(d0a, $and_si(p0, mask), xlo);
                    d1a = $dpbusd(d1a, $and_si(p1, mask), xlo);
                    d0b = $dpbusd(d0b, $and_si($srli_epi16::<4>(p0), mask), xhi);
                    d1b = $dpbusd(d1b, $and_si($srli_epi16::<4>(p1), mask), xhi);
                }
                let xscale = $set1_ps(*x_scales.add(g));
                let ws0 = $load_scales(s0_base.add(g * $ROWS));
                let ws1 = $load_scales(s1_base.add(g * $ROWS));
                acc0 = $fmadd_ps(
                    $cvtepi32_ps($add_epi32(d0a, d0b)),
                    $mul_ps(ws0, xscale),
                    acc0,
                );
                acc1 = $fmadd_ps(
                    $cvtepi32_ps($add_epi32(d1a, d1b)),
                    $mul_ps(ws1, xscale),
                    acc1,
                );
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
            q: &Quantized,
            task: usize,
            frame0: usize,
            g_range: std::ops::Range<usize>,
            buf0: *mut std::arch::x86_64::$FV,
            buf1: *mut std::arch::x86_64::$FV,
            bias: Option<&[f32]>,
            out: OutPtr,
        ) {
            use std::arch::x86_64::*;
            const QH_BYTES: usize = $ROWS * 4;
            const GRP_BYTES: usize = 4 * QH_BYTES;
            let (k, groups) = (self.k, self.k / Q4_0_BLOCK);
            let blocks = [2 * task, 2 * task + 1];
            let w0_base = self.weights.as_ptr().add(blocks[0] * groups * GRP_BYTES);
            let w1_base = self.weights.as_ptr().add(blocks[1] * groups * GRP_BYTES);
            let s0_base = self.scales.as_ptr().add(blocks[0] * groups * $ROWS);
            let s1_base = self.scales.as_ptr().add(blocks[1] * groups * $ROWS);
            let x_base = q.values.as_ptr().add(frame0 * k);
            let x_scales = q.scales.as_ptr().add(frame0 * groups);
            let x_sums = q.sums.as_ptr().add(frame0 * groups);
            let mask = $set1_epi8(0x0F);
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
                    let nb = $set1_epi32((-8i32).wrapping_mul(*x_sums.add(f * groups + g)));
                    dots[0][f] = nb;
                    dots[1][f] = nb;
                }
                let wg0 = w0_base.add(g * GRP_BYTES);
                let wg1 = w1_base.add(g * GRP_BYTES);
                let goff = g * Q4_0_BLOCK;
                for qh in 0..4 {
                    let p0 = $loadu_si(wg0.add(qh * QH_BYTES).cast());
                    let p1 = $loadu_si(wg1.add(qh * QH_BYTES).cast());
                    let lo0 = $and_si(p0, mask);
                    let lo1 = $and_si(p1, mask);
                    let off_lo = goff + qh * 4;
                    for f in 0..F {
                        let x = $set1_epi32(std::ptr::read_unaligned(
                            x_base.add(f * k + off_lo).cast::<i32>(),
                        ));
                        dots[0][f] = $dpbusd(dots[0][f], lo0, x);
                        dots[1][f] = $dpbusd(dots[1][f], lo1, x);
                    }
                    let hi0 = $and_si($srli_epi16::<4>(p0), mask);
                    let hi1 = $and_si($srli_epi16::<4>(p1), mask);
                    let off_hi = off_lo + 16;
                    for f in 0..F {
                        let x = $set1_epi32(std::ptr::read_unaligned(
                            x_base.add(f * k + off_hi).cast::<i32>(),
                        ));
                        dots[0][f] = $dpbusd(dots[0][f], hi0, x);
                        dots[1][f] = $dpbusd(dots[1][f], hi1, x);
                    }
                }
                let ws0 = $load_scales(s0_base.add(g * $ROWS));
                let ws1 = $load_scales(s1_base.add(g * $ROWS));
                for f in 0..F {
                    let xscale = $set1_ps(*x_scales.add(f * groups + g));
                    acc[0][f] =
                        $fmadd_ps($cvtepi32_ps(dots[0][f]), $mul_ps(ws0, xscale), acc[0][f]);
                    acc[1][f] =
                        $fmadd_ps($cvtepi32_ps(dots[1][f]), $mul_ps(ws1, xscale), acc[1][f]);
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
            q: &Quantized,
            task: usize,
            frame0: usize,
            bias: Option<&[f32]>,
            out: OutPtr,
        ) {
            self.$tile_k::<F, true, true>(
                q,
                task,
                frame0,
                0..self.k / Q4_0_BLOCK,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                bias,
                out,
            );
        }
    };
}

impl Q4_0 {
    pub fn fits(n: usize, k: usize) -> bool {
        n.is_multiple_of(32) && k.is_multiple_of(Q4_0_BLOCK)
    }

    pub fn load_cached(tag: &str, n: usize, k: usize) -> Option<Self> {
        if !Self::fits(n, k) {
            return None;
        }
        let (isa, path) = Q4Path::detect();
        let groups = k / Q4_0_BLOCK;
        let w_len = n.checked_mul(k / 2)?;
        let s_len = n.checked_mul(groups)?;
        let weights = Store::<u8>::mapped(&format!("{tag}:w"), w_len)?;
        let scales = Store::<u16>::mapped(&format!("{tag}:s"), s_len)?;
        Some(Self {
            isa,
            path,
            n,
            k,
            weights,
            scales,
        })
    }

    /// Streams raw GGML `Q4_0` blocks via `visit` directly into packed weight
    /// and `f16` scale buffers without allocating an intermediate `f32` or `i8`
    /// tensor copy.
    pub fn from_stream(
        tag: Option<&str>,
        n: usize,
        k: usize,
        visit: impl FnOnce(&mut dyn FnMut(usize, &[u8; Q4_0_BYTES])) -> Result<(), String>,
    ) -> Result<Self, String> {
        let (isa, path) = Q4Path::detect();
        Self::from_stream_with((isa, path), tag, n, k, visit)
    }

    fn from_stream_with(
        (isa, path): (Isa, Q4Path),
        tag: Option<&str>,
        n: usize,
        k: usize,
        visit: impl FnOnce(&mut dyn FnMut(usize, &[u8; Q4_0_BYTES])) -> Result<(), String>,
    ) -> Result<Self, String> {
        let rows = path.rows();
        if !Self::fits(n, k) {
            return Err(format!(
                "Q4_0 layer {n}x{k}: unsupported shape for path {path:?}"
            ));
        }
        let groups = k / Q4_0_BLOCK;
        let w_len = n
            .checked_mul(k / 2)
            .ok_or_else(|| format!("Q4_0 layer {n}x{k}: weight size overflow"))?;
        let total_blocks = n
            .checked_mul(groups)
            .ok_or_else(|| format!("Q4_0 layer {n}x{k}: block count overflow"))?;
        let mut weights = vec![0u8; w_len];
        let mut scales = vec![0u16; total_blocks];
        let mut seen = 0usize;
        let is_mmla = path.is_mmla();
        let mut pack = |blk_idx: usize, raw: &[u8; Q4_0_BYTES]| {
            debug_assert!(blk_idx < total_blocks);
            let row = blk_idx / groups;
            let g = blk_idx % groups;
            let (block, r) = (row / rows, row % rows);
            scales[(block * groups + g) * rows + r] = u16::from_le_bytes([raw[0], raw[1]]);
            let dst_base = (block * groups + g) * 4 * rows * 4;
            if is_mmla {
                // `[n / 8][k / 32][2 sub][4 row-pairs][2 rows][8 bytes]`: one 16-byte
                // load gives 8 inputs of two rows for `smmla`.
                let (rp, rr) = (r / 2, r % 2);
                for sub in 0..2 {
                    let dst = dst_base + ((sub * 4 + rp) * 2 + rr) * 8;
                    let src = 2 + sub * 8;
                    weights[dst..dst + 8].copy_from_slice(&raw[src..src + 8]);
                }
            } else {
                for qh in 0..4 {
                    let dst = dst_base + (qh * rows + r) * 4;
                    let src = 2 + qh * 4;
                    weights[dst..dst + 4].copy_from_slice(&raw[src..src + 4]);
                }
            }
            seen += 1;
        };
        visit(&mut pack)?;
        if seen != total_blocks {
            return Err(format!(
                "Q4_0 layer {n}x{k}: read {seen} blocks, expected {total_blocks}"
            ));
        }
        let (weights, scales) = match tag {
            Some(tag) => (
                Store::named(&format!("{tag}:w"), weights),
                Store::named(&format!("{tag}:s"), scales),
            ),
            None => (Store::weights(weights), Store::weights(scales)),
        };
        Ok(Self {
            isa,
            path,
            n,
            k,
            weights,
            scales,
        })
    }

    #[cfg(any(feature = "gpu", test))]
    pub(crate) fn unpack_row_major_i8(&self) -> (Vec<u32>, Vec<f32>) {
        let (n, k) = (self.n, self.k);
        let groups = k / Q4_0_BLOCK;
        let k4 = k / 4;
        let rows = self.path.rows();
        let mut words = vec![0u32; n * k4];
        let mut scales = vec![0.0f32; n * groups];
        for block in 0..n / rows {
            for r in 0..rows {
                let row = block * rows + r;
                let ds = &mut scales[row * groups..(row + 1) * groups];
                let dw = &mut words[row * k4..(row + 1) * k4];
                for g in 0..groups {
                    ds[g] = f16_to_f32(self.scales[(block * groups + g) * rows + r]);
                    let src_base = (block * groups + g) * 4 * rows * 4;
                    for qh in 0..4 {
                        let at = self.path.qh_offset(src_base, rows, qh, r);
                        let mut lo = [0u8; 4];
                        let mut hi = [0u8; 4];
                        for b in 0..4 {
                            let byte = self.weights[at + b];
                            lo[b] = ((byte & 0x0F) as i8 - 8) as u8;
                            hi[b] = ((byte >> 4) as i8 - 8) as u8;
                        }
                        dw[g * 8 + qh] = u32::from_le_bytes(lo);
                        dw[g * 8 + 4 + qh] = u32::from_le_bytes(hi);
                    }
                }
            }
        }
        (words, scales)
    }

    /// Widens one packed output row into `out[..self.k]` with no heap allocation.
    pub fn widen_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.n && out.len() == self.k);
        let rows = self.path.rows();
        let groups = self.k / Q4_0_BLOCK;
        let (block, r) = (row / rows, row % rows);
        for g in 0..groups {
            let d = f16_to_f32(self.scales[(block * groups + g) * rows + r]);
            let src_base = (block * groups + g) * 4 * rows * 4;
            for qh in 0..4 {
                let at = self.path.qh_offset(src_base, rows, qh, r);
                for b in 0..4 {
                    let byte = self.weights[at + b];
                    let j = qh * 4 + b;
                    out[g * Q4_0_BLOCK + j] = f32::from(i16::from(byte & 0x0F) - 8) * d;
                    out[g * Q4_0_BLOCK + 16 + j] = f32::from(i16::from(byte >> 4) - 8) * d;
                }
            }
        }
    }

    #[cfg(any(feature = "gpu", test))]
    pub(crate) fn dequant_f32(&self) -> Vec<f32> {
        let (words, scales) = self.unpack_row_major_i8();
        let groups = self.k / Q4_0_BLOCK;
        let mut out = vec![0.0f32; self.n * self.k];
        for r in 0..self.n {
            for g in 0..groups {
                let s = scales[r * groups + g];
                for q in 0..8 {
                    let bytes = words[r * (self.k / 4) + g * 8 + q].to_le_bytes();
                    for b in 0..4 {
                        out[r * self.k + g * Q4_0_BLOCK + q * 4 + b] =
                            f32::from(bytes[b] as i8) * s;
                    }
                }
            }
        }
        out
    }

    pub fn forward_biased(&self, x: &[f32], m: usize, bias: Option<&[f32]>) -> Buf {
        let _span = crate::prof::span(crate::prof::Stage::Int8);
        let _product = crate::prof::product(crate::prof::Product::Q4_0, self.n, self.k, m);
        assert!(x.len() >= m.saturating_mul(self.k) && bias.is_none_or(|b| b.len() == self.n));
        let out_len = m.checked_mul(self.n).expect("Q4_0 output size overflow");
        let mut out = Buf::scratch(out_len);
        if m == 0 || self.n == 0 {
            return out;
        }
        let q = Quantized::grouped(self.isa, x, m, self.k, Q4_0_BLOCK, true);
        let ptr = OutPtr::full(out.as_mut_ptr(), self.n);
        let rows = self.path.rows();
        let row_work = q.m.saturating_mul(self.k);
        let block_work = row_work.saturating_mul(rows);
        let inline = int8::inline_work(self.path.int8_path());
        match self.path {
            Q4Path::Scalar => grouped_with(self.n, row_work, inline, |row| {
                self.scalar_row(&q, row, bias, ptr)
            }),
            #[cfg(target_arch = "x86_64")]
            Q4Path::Vnni512 => dispatch_2d_with(
                self.n / (2 * rows),
                block_work.saturating_mul(2),
                q.m,
                6,
                inline,
                |unit, f| {
                    // SAFETY: `Q4Path::detect` verified AVX-512F/BW/VNNI; tasks write disjoint outputs.
                    unsafe { self.vnni512_task(&q, unit, f, bias, ptr) }
                },
            ),
            #[cfg(target_arch = "x86_64")]
            Q4Path::Vnni256Evex => dispatch_2d_with(
                self.n / (2 * rows),
                block_work.saturating_mul(2),
                q.m,
                6,
                inline,
                |unit, f| {
                    // SAFETY: `Q4Path::detect` verified AVX-512F/BW/VL/VNNI + F16C.
                    unsafe { self.vnni256_evex_task(&q, unit, f, bias, ptr) }
                },
            ),
            #[cfg(target_arch = "x86_64")]
            Q4Path::Vnni256Vex => {
                dispatch_2d_with(self.n / rows, block_work, q.m, 5, inline, |block, f| {
                    // SAFETY: `Q4Path::detect` verified AVX2 + FMA + F16C + AVX-VNNI.
                    unsafe { self.vnni256_vex_task(&q, block, f, bias, ptr) }
                })
            }
            #[cfg(target_arch = "x86_64")]
            Q4Path::Avx2 => {
                dispatch_2d_with(self.n / rows, block_work, q.m, 5, inline, |block, f| {
                    // SAFETY: `Q4Path::detect` verified AVX2 + FMA + F16C.
                    unsafe { self.avx2_task(&q, block, f, bias, ptr) }
                })
            }
            #[cfg(target_arch = "aarch64")]
            Q4Path::NeonMmla if q.m == 1 => dispatch_2d_with(
                self.n / (2 * rows),
                block_work.saturating_mul(2),
                1,
                1,
                inline,
                |unit, _| {
                    // SAFETY: `Q4Path::detect` verified aarch64 i8mm; `self.n` is a multiple of 32.
                    unsafe { self.neon_mmla_m1(&q, unit, bias, ptr) }
                },
            ),
            #[cfg(target_arch = "aarch64")]
            Q4Path::NeonMmla => {
                let paired = int8::paired(q.as_ref(), self.k, self.k / Q4_0_BLOCK);
                // A tile reads whole frame pairs: an odd last frame costs a pair.
                let work = paired
                    .pairs
                    .saturating_mul(2)
                    .saturating_mul(self.k)
                    .saturating_mul(rows);
                dispatch_2d_with(
                    self.n / rows,
                    work,
                    paired.pairs,
                    2,
                    inline,
                    |block, pairs| {
                        // SAFETY: `Q4Path::detect` verified aarch64 i8mm; each (block, pairs) writes disjoint outputs.
                        unsafe { self.neon_mmla_task(&paired, &q, block, pairs, bias, ptr) }
                    },
                );
            }
            #[cfg(target_arch = "aarch64")]
            Q4Path::NeonDot if q.m == 1 => dispatch_2d_with(
                self.n / (2 * rows),
                block_work.saturating_mul(2),
                1,
                1,
                inline,
                |unit, _| {
                    // SAFETY: `Q4Path::detect` verified aarch64 dotprod; `self.n` is a multiple of 32.
                    unsafe { self.neon_sdot_m1(&q, unit, bias, ptr) }
                },
            ),
            #[cfg(target_arch = "aarch64")]
            Q4Path::NeonDot => {
                dispatch_2d_with(self.n / rows, block_work, q.m, 4, inline, |block, f| {
                    // SAFETY: `Q4Path::detect` verified aarch64 dotprod.
                    unsafe { self.neon_sdot_task(&q, block, f, bias, ptr) }
                })
            }
            #[cfg(target_arch = "aarch64")]
            Q4Path::Neon if q.m == 1 => dispatch_2d_with(
                self.n / (2 * rows),
                block_work.saturating_mul(2),
                1,
                1,
                inline,
                |unit, _| {
                    // SAFETY: NEON is mandatory on aarch64; `self.n` is a multiple of 32.
                    unsafe { self.neon_m1::<neon::Smull>(&q, unit, bias, ptr) }
                },
            ),
            #[cfg(target_arch = "aarch64")]
            Q4Path::Neon => {
                dispatch_2d_with(self.n / rows, block_work, q.m, 4, inline, |block, f| {
                    // SAFETY: NEON is mandatory on aarch64.
                    unsafe { self.neon_task::<neon::Smull>(&q, block, f, bias, ptr) }
                })
            }
        }
        out
    }

    fn scalar_row(&self, q: &Quantized, row: usize, bias: Option<&[f32]>, out: OutPtr) {
        let (k, groups) = (self.k, self.k / Q4_0_BLOCK);
        let w_row = &self.weights[row * (k / 2)..(row + 1) * (k / 2)];
        let s_row = &self.scales[row * groups..(row + 1) * groups];
        let b = bias.map_or(0.0, |b| b[row]);
        for f in 0..q.m {
            let x_row = &q.values[f * k..(f + 1) * k];
            let xs_row = &q.scales[f * groups..(f + 1) * groups];
            let mut acc = 0.0f32;
            for g in 0..groups {
                let qs = &w_row[g * 16..g * 16 + 16];
                let xg = &x_row[g * Q4_0_BLOCK..g * Q4_0_BLOCK + Q4_0_BLOCK];
                let mut dot = 0i32;
                for j in 0..16 {
                    let byte = qs[j];
                    let lo = i32::from(byte & 0x0F) - 8;
                    let hi = i32::from(byte >> 4) - 8;
                    dot += lo * i32::from(xg[j]) + hi * i32::from(xg[j + 16]);
                }
                acc = (dot as f32).mul_add(f16_to_f32(s_row[g]) * xs_row[g], acc);
            }
            // SAFETY: each row belongs to one task; `out` outlives `grouped_with`.
            unsafe { *out.at(f, row) = acc + b };
        }
    }

    #[cfg(target_arch = "x86_64")]
    define_q4_vnni_2b!(
        vnni512_task,
        vnni512_tile_k,
        vnni512_tile,
        vnni512_m1,
        feature = "avx512f,avx512bw,avx512vnni",
        fvec = __m512,
        rows = 16,
        max_f = 6,
        k_groups = 32,
        min_k = 2048,
        strip = 36,
        zero_ps = _mm512_setzero_ps,
        zero_si = _mm512_setzero_si512,
        set1_ps = _mm512_set1_ps,
        set1_epi8 = _mm512_set1_epi8,
        set1_epi32 = _mm512_set1_epi32,
        loadu_ps = _mm512_loadu_ps,
        storeu_ps = _mm512_storeu_ps,
        loadu_si = _mm512_loadu_si512,
        and_si = _mm512_and_si512,
        srli_epi16 = _mm512_srli_epi16,
        add_ps = _mm512_add_ps,
        mul_ps = _mm512_mul_ps,
        fmadd_ps = _mm512_fmadd_ps,
        cvtepi32_ps = _mm512_cvtepi32_ps,
        add_epi32 = _mm512_add_epi32,
        dpbusd = std::arch::x86_64::_mm512_dpbusd_epi32,
        load_scales = u16::load16
    );

    #[cfg(target_arch = "x86_64")]
    define_q4_vnni_2b!(
        vnni256_evex_task,
        vnni256_evex_tile_k,
        vnni256_evex_tile,
        vnni256_evex_m1,
        feature = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni",
        fvec = __m256,
        rows = 8,
        max_f = 6,
        k_groups = 64,
        min_k = 3072,
        strip = 36,
        zero_ps = _mm256_setzero_ps,
        zero_si = _mm256_setzero_si256,
        set1_ps = _mm256_set1_ps,
        set1_epi8 = _mm256_set1_epi8,
        set1_epi32 = _mm256_set1_epi32,
        loadu_ps = _mm256_loadu_ps,
        storeu_ps = _mm256_storeu_ps,
        loadu_si = _mm256_loadu_si256,
        and_si = _mm256_and_si256,
        srli_epi16 = _mm256_srli_epi16,
        add_ps = _mm256_add_ps,
        mul_ps = _mm256_mul_ps,
        fmadd_ps = _mm256_fmadd_ps,
        cvtepi32_ps = _mm256_cvtepi32_ps,
        add_epi32 = _mm256_add_epi32,
        dpbusd = std::arch::x86_64::_mm256_dpbusd_epi32,
        load_scales = u16::load8
    );

    /// 16-YMM Intel AVX-VNNI (VEX): 1 block (8 outputs) x up to 5 frames keeps
    /// all accumulators in registers (`5 acc + 5 dots + 1 mask + 1 p + 1 w + 1 x = 14 <= 16`).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    unsafe fn vnni256_vex_task(
        &self,
        q: &Quantized,
        block: usize,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        let mut frame = frames.start;
        while frame + 5 <= frames.end {
            self.vnni256_vex_tile::<5>(q, block, frame, bias, out);
            frame += 5;
        }
        match frames.end - frame {
            1 => self.vnni256_vex_tile::<1>(q, block, frame, bias, out),
            2 => self.vnni256_vex_tile::<2>(q, block, frame, bias, out),
            3 => self.vnni256_vex_tile::<3>(q, block, frame, bias, out),
            4 => self.vnni256_vex_tile::<4>(q, block, frame, bias, out),
            _ => {}
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    #[allow(clippy::needless_range_loop)]
    unsafe fn vnni256_vex_tile<const F: usize>(
        &self,
        q: &Quantized,
        block: usize,
        frame0: usize,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        use std::arch::x86_64::*;
        let (k, groups) = (self.k, self.k / Q4_0_BLOCK);
        let w_base = self.weights.as_ptr().add(block * groups * 128);
        let s_base = self.scales.as_ptr().add(block * groups * 8);
        let x_base = q.values.as_ptr().add(frame0 * k);
        let x_scales = q.scales.as_ptr().add(frame0 * groups);
        let x_sums = q.sums.as_ptr().add(frame0 * groups);
        let mask = _mm256_set1_epi8(0x0F);
        let mut acc = [_mm256_setzero_ps(); F];
        for g in 0..groups {
            let mut dots = [_mm256_setzero_si256(); F];
            for f in 0..F {
                dots[f] = _mm256_set1_epi32((-8i32).wrapping_mul(*x_sums.add(f * groups + g)));
            }
            let wg = w_base.add(g * 128);
            let goff = g * Q4_0_BLOCK;
            for qh in 0..4 {
                let p = _mm256_loadu_si256(wg.add(qh * 32).cast());
                let lo = _mm256_and_si256(p, mask);
                let off_lo = goff + qh * 4;
                for f in 0..F {
                    let x = _mm256_set1_epi32(std::ptr::read_unaligned(
                        x_base.add(f * k + off_lo).cast::<i32>(),
                    ));
                    dots[f] = _mm256_dpbusd_avx_epi32(dots[f], lo, x);
                }
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(p), mask);
                let off_hi = off_lo + 16;
                for f in 0..F {
                    let x = _mm256_set1_epi32(std::ptr::read_unaligned(
                        x_base.add(f * k + off_hi).cast::<i32>(),
                    ));
                    dots[f] = _mm256_dpbusd_avx_epi32(dots[f], hi, x);
                }
            }
            let ws = <u16 as Weight>::load8(s_base.add(g * 8));
            for f in 0..F {
                let xs = _mm256_set1_ps(*x_scales.add(f * groups + g));
                acc[f] =
                    _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots[f]), _mm256_mul_ps(ws, xs), acc[f]);
            }
        }
        if let Some(bias) = bias {
            let shift = _mm256_loadu_ps(bias.as_ptr().add(block * 8));
            for sum in acc.iter_mut() {
                *sum = _mm256_add_ps(*sum, shift);
            }
        }
        for f in 0..F {
            _mm256_storeu_ps(out.at(frame0 + f, block * 8), acc[f]);
        }
    }

    /// Plain AVX2 (no VNNI): 1 block (8 outputs) x up to 5 frames using direct
    /// unsigned-nibble `vpmaddubsw` accumulated in `i16` across all 8 quads of
    /// a 32-value group (max magnitude `30,720 < 32,768`), zero sign-tricks,
    /// one `vpmaddwd` per 32 inputs, zero vector spills (`15 <= 16` YMMs).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn avx2_task(
        &self,
        q: &Quantized,
        block: usize,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        let mut frame = frames.start;
        while frame + 5 <= frames.end {
            self.avx2_tile::<5>(q, block, frame, bias, out);
            frame += 5;
        }
        match frames.end - frame {
            1 => self.avx2_m1(q, block, frame, bias, out),
            2 => self.avx2_tile::<2>(q, block, frame, bias, out),
            3 => self.avx2_tile::<3>(q, block, frame, bias, out),
            4 => self.avx2_tile::<4>(q, block, frame, bias, out),
            _ => {}
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn avx2_m1(
        &self,
        q: &Quantized,
        block: usize,
        frame: usize,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        use std::arch::x86_64::*;
        let (k, groups) = (self.k, self.k / Q4_0_BLOCK);
        let w_base = self.weights.as_ptr().add(block * groups * 128);
        let s_base = self.scales.as_ptr().add(block * groups * 8);
        let x_row = q.values.as_ptr().add(frame * k);
        let x_scales = q.scales.as_ptr().add(frame * groups);
        let x_sums = q.sums.as_ptr().add(frame * groups);
        let mask = _mm256_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        for g in 0..groups {
            let (mut d_lo, mut d_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            let wg = w_base.add(g * 128);
            let xg = x_row.add(g * Q4_0_BLOCK);
            for qh in 0..4 {
                let p = _mm256_loadu_si256(wg.add(qh * 32).cast());
                let xlo = _mm256_set1_epi32(std::ptr::read_unaligned(xg.add(qh * 4).cast::<i32>()));
                let xhi =
                    _mm256_set1_epi32(std::ptr::read_unaligned(xg.add(16 + qh * 4).cast::<i32>()));
                d_lo = _mm256_add_epi16(d_lo, _mm256_maddubs_epi16(_mm256_and_si256(p, mask), xlo));
                d_hi = _mm256_add_epi16(
                    d_hi,
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(p), mask), xhi),
                );
            }
            let d32 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_add_epi16(d_lo, d_hi), ones),
                _mm256_set1_epi32((-8i32).wrapping_mul(*x_sums.add(g))),
            );
            let ws = <u16 as Weight>::load8(s_base.add(g * 8));
            let xs = _mm256_set1_ps(*x_scales.add(g));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_mul_ps(ws, xs), acc);
        }
        if let Some(bias) = bias {
            acc = _mm256_add_ps(acc, _mm256_loadu_ps(bias.as_ptr().add(block * 8)));
        }
        _mm256_storeu_ps(out.at(frame, block * 8), acc);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::needless_range_loop)]
    unsafe fn avx2_tile<const F: usize>(
        &self,
        q: &Quantized,
        block: usize,
        frame0: usize,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        use std::arch::x86_64::*;
        let (k, groups) = (self.k, self.k / Q4_0_BLOCK);
        let w_base = self.weights.as_ptr().add(block * groups * 128);
        let s_base = self.scales.as_ptr().add(block * groups * 8);
        let x_base = q.values.as_ptr().add(frame0 * k);
        let x_scales = q.scales.as_ptr().add(frame0 * groups);
        let x_sums = q.sums.as_ptr().add(frame0 * groups);
        let mask = _mm256_set1_epi8(0x0F);
        let mut acc = [_mm256_setzero_ps(); F];
        for g in 0..groups {
            let mut d16 = [_mm256_setzero_si256(); F];
            let wg = w_base.add(g * 128);
            let goff = g * Q4_0_BLOCK;
            for qh in 0..4 {
                let p = _mm256_loadu_si256(wg.add(qh * 32).cast());
                let lo = _mm256_and_si256(p, mask);
                let off_lo = goff + qh * 4;
                for f in 0..F {
                    let x = _mm256_set1_epi32(std::ptr::read_unaligned(
                        x_base.add(f * k + off_lo).cast::<i32>(),
                    ));
                    d16[f] = _mm256_add_epi16(d16[f], _mm256_maddubs_epi16(lo, x));
                }
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(p), mask);
                let off_hi = off_lo + 16;
                for f in 0..F {
                    let x = _mm256_set1_epi32(std::ptr::read_unaligned(
                        x_base.add(f * k + off_hi).cast::<i32>(),
                    ));
                    d16[f] = _mm256_add_epi16(d16[f], _mm256_maddubs_epi16(hi, x));
                }
            }
            let ones = _mm256_set1_epi16(1);
            let ws = <u16 as Weight>::load8(s_base.add(g * 8));
            for f in 0..F {
                let nb = _mm256_set1_epi32((-8i32).wrapping_mul(*x_sums.add(f * groups + g)));
                let d32 = _mm256_add_epi32(_mm256_madd_epi16(d16[f], ones), nb);
                let xs = _mm256_set1_ps(*x_scales.add(f * groups + g));
                acc[f] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_mul_ps(ws, xs), acc[f]);
            }
        }
        if let Some(bias) = bias {
            let shift = _mm256_loadu_ps(bias.as_ptr().add(block * 8));
            for sum in acc.iter_mut() {
                *sum = _mm256_add_ps(*sum, shift);
            }
        }
        for f in 0..F {
            _mm256_storeu_ps(out.at(frame0 + f, block * 8), acc[f]);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "dotprod")]
    unsafe fn neon_sdot_m1(&self, q: &Quantized, unit: usize, bias: Option<&[f32]>, out: OutPtr) {
        self.neon_m1::<neon::Sdot>(q, unit, bias, out);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    unsafe fn neon_m1<D: neon::Dot>(
        &self,
        q: &Quantized,
        unit: usize,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        use std::arch::aarch64::*;
        #[inline(always)]
        unsafe fn accum_block<D: neon::Dot>(
            wg: *const u8,
            xlo: int8x16_t,
            xhi: int8x16_t,
            mask: uint8x16_t,
            mut d: [int32x4_t; 2],
        ) -> [int32x4_t; 2] {
            macro_rules! step {
                ($s:literal) => {{
                    let p0 = vld1q_u8(wg.add($s * 32));
                    let p1 = vld1q_u8(wg.add($s * 32 + 16));
                    let lo0 = vreinterpretq_s8_u8(vandq_u8(p0, mask));
                    let lo1 = vreinterpretq_s8_u8(vandq_u8(p1, mask));
                    d[0] = D::dot::<$s>(d[0], lo0, xlo);
                    d[1] = D::dot::<$s>(d[1], lo1, xlo);
                    let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(p0));
                    let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(p1));
                    d[0] = D::dot::<$s>(d[0], hi0, xhi);
                    d[1] = D::dot::<$s>(d[1], hi1, xhi);
                }};
            }
            step!(0);
            step!(1);
            step!(2);
            step!(3);
            d
        }
        let groups = self.k / Q4_0_BLOCK;
        let blocks = [2 * unit, 2 * unit + 1];
        let w0_base = self.weights.as_ptr().add(blocks[0] * groups * 128);
        let w1_base = self.weights.as_ptr().add(blocks[1] * groups * 128);
        let s0_base = self.scales.as_ptr().add(blocks[0] * groups * 8);
        let s1_base = self.scales.as_ptr().add(blocks[1] * groups * 8);
        let mask = vdupq_n_u8(0x0F);
        let mut acc0 = [vdupq_n_f32(0.0); 2];
        let mut acc1 = [vdupq_n_f32(0.0); 2];
        for g in 0..groups {
            let xp = q.values.as_ptr().add(g * Q4_0_BLOCK);
            let xlo = vld1q_s8(xp);
            let xhi = vld1q_s8(xp.add(16));
            let init = vdupq_n_s32((-8i32).wrapping_mul(q.sums[g]));
            let d0 = accum_block::<D>(w0_base.add(g * 128), xlo, xhi, mask, [init, init]);
            let d1 = accum_block::<D>(w1_base.add(g * 128), xlo, xhi, mask, [init, init]);
            let xscale = q.scales[g];
            let (w0s0, w0s1) = <u16 as Weight>::load8_neon(s0_base.add(g * 8));
            let (w1s0, w1s1) = <u16 as Weight>::load8_neon(s1_base.add(g * 8));
            acc0[0] = vfmaq_f32(acc0[0], vcvtq_f32_s32(d0[0]), vmulq_n_f32(w0s0, xscale));
            acc0[1] = vfmaq_f32(acc0[1], vcvtq_f32_s32(d0[1]), vmulq_n_f32(w0s1, xscale));
            acc1[0] = vfmaq_f32(acc1[0], vcvtq_f32_s32(d1[0]), vmulq_n_f32(w1s0, xscale));
            acc1[1] = vfmaq_f32(acc1[1], vcvtq_f32_s32(d1[1]), vmulq_n_f32(w1s1, xscale));
        }
        if let Some(bias) = bias {
            let b0 = bias.as_ptr().add(blocks[0] * 8);
            let b1 = bias.as_ptr().add(blocks[1] * 8);
            acc0[0] = vaddq_f32(acc0[0], vld1q_f32(b0));
            acc0[1] = vaddq_f32(acc0[1], vld1q_f32(b0.add(4)));
            acc1[0] = vaddq_f32(acc1[0], vld1q_f32(b1));
            acc1[1] = vaddq_f32(acc1[1], vld1q_f32(b1.add(4)));
        }
        let out0 = out.at(0, blocks[0] * 8);
        let out1 = out.at(0, blocks[1] * 8);
        vst1q_f32(out0, acc0[0]);
        vst1q_f32(out0.add(4), acc0[1]);
        vst1q_f32(out1, acc1[0]);
        vst1q_f32(out1.add(4), acc1[1]);
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "dotprod")]
    unsafe fn neon_sdot_task(
        &self,
        q: &Quantized,
        block: usize,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        self.neon_task::<neon::Sdot>(q, block, frames, bias, out);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon_task<D: neon::Dot>(
        &self,
        q: &Quantized,
        block: usize,
        frames: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        let mut frame = frames.start;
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

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    unsafe fn neon_tile<const F: usize, D: neon::Dot>(
        &self,
        q: &Quantized,
        block: usize,
        frame0: usize,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        use std::arch::aarch64::*;
        #[inline(always)]
        unsafe fn step<const S: i32, const F: usize, D: neon::Dot>(
            dots: &mut [[int32x4_t; 2]; F],
            wg: *const u8,
            xlo: &[int8x16_t; F],
            xhi: &[int8x16_t; F],
            mask: uint8x16_t,
        ) {
            let p0 = vld1q_u8(wg.add(S as usize * 32));
            let p1 = vld1q_u8(wg.add(S as usize * 32 + 16));
            let lo0 = vreinterpretq_s8_u8(vandq_u8(p0, mask));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(p1, mask));
            for f in 0..F {
                dots[f][0] = D::dot::<S>(dots[f][0], lo0, xlo[f]);
                dots[f][1] = D::dot::<S>(dots[f][1], lo1, xlo[f]);
            }
            let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(p0));
            let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(p1));
            for f in 0..F {
                dots[f][0] = D::dot::<S>(dots[f][0], hi0, xhi[f]);
                dots[f][1] = D::dot::<S>(dots[f][1], hi1, xhi[f]);
            }
        }
        let (k, groups) = (self.k, self.k / Q4_0_BLOCK);
        let mask = vdupq_n_u8(0x0F);
        let mut acc = [[vdupq_n_f32(0.0); 2]; F];
        for g in 0..groups {
            let mut dots = [[vdupq_n_s32(0); 2]; F];
            let mut xlo = [vdupq_n_s8(0); F];
            let mut xhi = [vdupq_n_s8(0); F];
            for f in 0..F {
                let nb = vdupq_n_s32((-8i32).wrapping_mul(q.sums[(frame0 + f) * groups + g]));
                dots[f] = [nb, nb];
                let xp = q.values.as_ptr().add((frame0 + f) * k + g * Q4_0_BLOCK);
                xlo[f] = vld1q_s8(xp);
                xhi[f] = vld1q_s8(xp.add(16));
            }
            let wg = self.weights.as_ptr().add((block * groups + g) * 128);
            step::<0, F, D>(&mut dots, wg, &xlo, &xhi, mask);
            step::<1, F, D>(&mut dots, wg, &xlo, &xhi, mask);
            step::<2, F, D>(&mut dots, wg, &xlo, &xhi, mask);
            step::<3, F, D>(&mut dots, wg, &xlo, &xhi, mask);
            let (ws0, ws1) =
                <u16 as Weight>::load8_neon(self.scales.as_ptr().add((block * groups + g) * 8));
            let wscale = [ws0, ws1];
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

    /// 2-chain single-frame Armv8.6 `smmla` path (16 outputs x 1 frame): avoids
    /// `int8::paired` by zero-pairing `x` in registers (`21 <= 32` V-regs).
    /// Unsigned nibbles `u in 0..=15` fit in signed `i8`, so `smmla` runs directly
    /// with `-8 * x_sum` pre-bias and zero `vsubq_s8`.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "i8mm")]
    #[allow(clippy::needless_range_loop)]
    unsafe fn neon_mmla_m1(&self, q: &Quantized, unit: usize, bias: Option<&[f32]>, out: OutPtr) {
        use std::arch::aarch64::*;
        let groups = self.k / Q4_0_BLOCK;
        let blocks = [2 * unit, 2 * unit + 1];
        let w0_base = self.weights.as_ptr().add(blocks[0] * groups * 128);
        let w1_base = self.weights.as_ptr().add(blocks[1] * groups * 128);
        let s0_base = self.scales.as_ptr().add(blocks[0] * groups * 8);
        let s1_base = self.scales.as_ptr().add(blocks[1] * groups * 8);
        let mask = vdupq_n_u8(0x0F);
        let zero = vdupq_n_s64(0);
        let mut acc0 = [vdupq_n_f32(0.0); 2];
        let mut acc1 = [vdupq_n_f32(0.0); 2];
        for g in 0..groups {
            let xp = q.values.as_ptr().add(g * Q4_0_BLOCK);
            let x_lo = vreinterpretq_s64_s8(vld1q_s8(xp));
            let x_hi = vreinterpretq_s64_s8(vld1q_s8(xp.add(16)));
            let x_sub = [
                (
                    vreinterpretq_s8_s64(vzip1q_s64(x_lo, zero)),
                    vreinterpretq_s8_s64(vzip1q_s64(x_hi, zero)),
                ),
                (
                    vreinterpretq_s8_s64(vzip2q_s64(x_lo, zero)),
                    vreinterpretq_s8_s64(vzip2q_s64(x_hi, zero)),
                ),
            ];
            let init = vcombine_s32(vdup_n_s32((-8i32).wrapping_mul(q.sums[g])), vdup_n_s32(0));
            let mut d0 = [init; 4];
            let mut d1 = [init; 4];
            let wg0 = w0_base.add(g * 128);
            let wg1 = w1_base.add(g * 128);
            for sub in 0..2 {
                let (xl, xh) = x_sub[sub];
                for rp in 0..4 {
                    let off = (sub * 4 + rp) * 16;
                    let p0 = vld1q_u8(wg0.add(off));
                    let p1 = vld1q_u8(wg1.add(off));
                    let lo0 = vreinterpretq_s8_u8(vandq_u8(p0, mask));
                    let lo1 = vreinterpretq_s8_u8(vandq_u8(p1, mask));
                    d0[rp] = int8::smmla(d0[rp], xl, lo0);
                    d1[rp] = int8::smmla(d1[rp], xl, lo1);
                    let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(p0));
                    let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(p1));
                    d0[rp] = int8::smmla(d0[rp], xh, hi0);
                    d1[rp] = int8::smmla(d1[rp], xh, hi1);
                }
            }
            let d0_03 = vcombine_s32(vget_low_s32(d0[0]), vget_low_s32(d0[1]));
            let d0_47 = vcombine_s32(vget_low_s32(d0[2]), vget_low_s32(d0[3]));
            let d1_03 = vcombine_s32(vget_low_s32(d1[0]), vget_low_s32(d1[1]));
            let d1_47 = vcombine_s32(vget_low_s32(d1[2]), vget_low_s32(d1[3]));
            let xscale = q.scales[g];
            let (w0s0, w0s1) = <u16 as Weight>::load8_neon(s0_base.add(g * 8));
            let (w1s0, w1s1) = <u16 as Weight>::load8_neon(s1_base.add(g * 8));
            acc0[0] = vfmaq_f32(acc0[0], vcvtq_f32_s32(d0_03), vmulq_n_f32(w0s0, xscale));
            acc0[1] = vfmaq_f32(acc0[1], vcvtq_f32_s32(d0_47), vmulq_n_f32(w0s1, xscale));
            acc1[0] = vfmaq_f32(acc1[0], vcvtq_f32_s32(d1_03), vmulq_n_f32(w1s0, xscale));
            acc1[1] = vfmaq_f32(acc1[1], vcvtq_f32_s32(d1_47), vmulq_n_f32(w1s1, xscale));
        }
        if let Some(bias) = bias {
            let b0 = bias.as_ptr().add(blocks[0] * 8);
            let b1 = bias.as_ptr().add(blocks[1] * 8);
            acc0[0] = vaddq_f32(acc0[0], vld1q_f32(b0));
            acc0[1] = vaddq_f32(acc0[1], vld1q_f32(b0.add(4)));
            acc1[0] = vaddq_f32(acc1[0], vld1q_f32(b1));
            acc1[1] = vaddq_f32(acc1[1], vld1q_f32(b1.add(4)));
        }
        let out0 = out.at(0, blocks[0] * 8);
        let out1 = out.at(0, blocks[1] * 8);
        vst1q_f32(out0, acc0[0]);
        vst1q_f32(out0.add(4), acc0[1]);
        vst1q_f32(out1, acc1[0]);
        vst1q_f32(out1.add(4), acc1[1]);
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "i8mm")]
    unsafe fn neon_mmla_task(
        &self,
        x: &int8::Paired,
        q: &Quantized,
        block: usize,
        pairs: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        let mut pair = pairs.start;
        while pair < pairs.end {
            let rem = pairs.end - pair;
            if rem == 3 {
                self.neon_mmla_tile::<3>(x, q, block, pair, bias, out);
                break;
            }
            if rem >= 2 {
                self.neon_mmla_tile::<2>(x, q, block, pair, bias, out);
                pair += 2;
            } else {
                self.neon_mmla_tile::<1>(x, q, block, pair, bias, out);
                pair += 1;
            }
        }
    }

    /// 8 outputs (4 row pairs) by `P` frame pairs using `smmla` directly on
    /// unsigned nibbles `0..=15` (`23 <= 32` V-regs for `P = 2`, `30 <= 32` for `P = 3`).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    unsafe fn neon_mmla_tile<const P: usize>(
        &self,
        x: &int8::Paired,
        q: &Quantized,
        block: usize,
        pair0: usize,
        bias: Option<&[f32]>,
        out: OutPtr,
    ) {
        use std::arch::aarch64::*;
        let (k, groups) = (self.k, self.k / Q4_0_BLOCK);
        let codes = x.values.as_ptr().add(pair0 * 2 * k);
        let weights = self.weights.as_ptr().add(block * groups * 128);
        let mask = vdupq_n_u8(0x0F);
        let mut acc = [[vdupq_n_f32(0.0); 4]; P];
        for g in 0..groups {
            let mut dots = [[vdupq_n_s32(0); 4]; P];
            for p in 0..P {
                let f0 = 2 * (pair0 + p);
                let f1 = f0 + 1;
                let s0 = (-8i32).wrapping_mul(q.sums[f0 * groups + g]);
                let s1 = if f1 < q.m {
                    (-8i32).wrapping_mul(q.sums[f1 * groups + g])
                } else {
                    0
                };
                let neg_sums = vcombine_s32(vdup_n_s32(s0), vdup_n_s32(s1));
                for rp in 0..4 {
                    dots[p][rp] = neg_sums;
                }
            }
            let wg = weights.add(g * 128);
            let xg = codes.add(g * 64);
            for sub in 0..2 {
                if P <= 2 {
                    let mut xlo = [vdupq_n_s8(0); P];
                    let mut xhi = [vdupq_n_s8(0); P];
                    for p in 0..P {
                        xlo[p] = vld1q_s8(xg.add(p * 2 * k + sub * 16));
                        xhi[p] = vld1q_s8(xg.add(p * 2 * k + 32 + sub * 16));
                    }
                    for rp in 0..4 {
                        let raw = vld1q_u8(wg.add((sub * 4 + rp) * 16));
                        let lo = vreinterpretq_s8_u8(vandq_u8(raw, mask));
                        for p in 0..P {
                            dots[p][rp] = int8::smmla(dots[p][rp], xlo[p], lo);
                        }
                        let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw));
                        for p in 0..P {
                            dots[p][rp] = int8::smmla(dots[p][rp], xhi[p], hi);
                        }
                    }
                } else {
                    let mut xlo = [vdupq_n_s8(0); P];
                    for p in 0..P {
                        xlo[p] = vld1q_s8(xg.add(p * 2 * k + sub * 16));
                    }
                    for rp in 0..4 {
                        let raw = vld1q_u8(wg.add((sub * 4 + rp) * 16));
                        let lo = vreinterpretq_s8_u8(vandq_u8(raw, mask));
                        for p in 0..P {
                            dots[p][rp] = int8::smmla(dots[p][rp], xlo[p], lo);
                        }
                    }
                    let mut xhi = [vdupq_n_s8(0); P];
                    for p in 0..P {
                        xhi[p] = vld1q_s8(xg.add(p * 2 * k + 32 + sub * 16));
                    }
                    for rp in 0..4 {
                        let raw = vld1q_u8(wg.add((sub * 4 + rp) * 16));
                        let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw));
                        for p in 0..P {
                            dots[p][rp] = int8::smmla(dots[p][rp], xhi[p], hi);
                        }
                    }
                }
            }
            let (w03, w47) =
                <u16 as Weight>::load8_neon(self.scales.as_ptr().add((block * groups + g) * 8));
            for p in 0..P {
                let xs = vld1q_f32(x.scales.as_ptr().add(((pair0 + p) * groups + g) * 4));
                for rp in 0..4 {
                    let ws = match rp {
                        0 => vcombine_f32(vget_low_f32(w03), vget_low_f32(w03)),
                        1 => vcombine_f32(vget_high_f32(w03), vget_high_f32(w03)),
                        2 => vcombine_f32(vget_low_f32(w47), vget_low_f32(w47)),
                        _ => vcombine_f32(vget_high_f32(w47), vget_high_f32(w47)),
                    };
                    let scale = vmulq_f32(ws, xs);
                    acc[p][rp] = vfmaq_f32(acc[p][rp], vcvtq_f32_s32(dots[p][rp]), scale);
                }
            }
        }
        if let Some(bias) = bias {
            let b = bias.as_ptr().add(block * 8);
            let (b03, b47) = (vld1q_f32(b), vld1q_f32(b.add(4)));
            let shift = [
                vcombine_f32(vget_low_f32(b03), vget_low_f32(b03)),
                vcombine_f32(vget_high_f32(b03), vget_high_f32(b03)),
                vcombine_f32(vget_low_f32(b47), vget_low_f32(b47)),
                vcombine_f32(vget_high_f32(b47), vget_high_f32(b47)),
            ];
            for p in 0..P {
                for rp in 0..4 {
                    acc[p][rp] = vaddq_f32(acc[p][rp], shift[rp]);
                }
            }
        }
        for p in 0..P {
            let first = 2 * (pair0 + p);
            for rp in 0..4 {
                let column = block * 8 + 2 * rp;
                vst1_f32(out.at(first, column), vget_low_f32(acc[p][rp]));
                if first + 1 < q.m {
                    vst1_f32(out.at(first + 1, column), vget_high_f32(acc[p][rp]));
                }
            }
        }
    }
}

/// Row-major `Q4_0` table (embeddings, tied output heads, and narrow `Q4_0`
/// layers whose row count is not a multiple of 32). Runs with `f32` activations
/// directly from packed 4-bit nibbles.
#[derive(Debug)]
pub struct Q4Table {
    /// `[n][k / 32][16]` raw nibble bytes (`n * k / 2` bytes).
    qs: Store<u8>,
    /// `[n][k / 32]` little-endian `f16` scale bits.
    scales: Store<u16>,
    groups: usize,
}

impl Q4Table {
    pub fn load_cached(tag: &str, rows: usize, cols: usize) -> Option<Self> {
        if !cols.is_multiple_of(Q4_0_BLOCK) {
            return None;
        }
        let groups = cols / Q4_0_BLOCK;
        let q_len = rows.checked_mul(cols / 2)?;
        let s_len = rows.checked_mul(groups)?;
        Some(Self {
            qs: Store::<u8>::mapped(&format!("{tag}:q"), q_len)?,
            scales: Store::<u16>::mapped(&format!("{tag}:s"), s_len)?,
            groups,
        })
    }

    pub fn from_stream(
        tag: Option<&str>,
        rows: usize,
        cols: usize,
        visit: impl FnOnce(&mut dyn FnMut(usize, &[u8; Q4_0_BYTES])) -> Result<(), String>,
    ) -> Result<Self, String> {
        if !cols.is_multiple_of(Q4_0_BLOCK) {
            return Err(format!(
                "Q4_0 table {rows}x{cols}: cols must be a multiple of {Q4_0_BLOCK}"
            ));
        }
        let groups = cols / Q4_0_BLOCK;
        let total = rows
            .checked_mul(groups)
            .ok_or_else(|| format!("Q4_0 table {rows}x{cols}: block count overflow"))?;
        let q_len = rows
            .checked_mul(cols / 2)
            .ok_or_else(|| format!("Q4_0 table {rows}x{cols}: byte size overflow"))?;
        let mut qs = vec![0u8; q_len];
        let mut scales = vec![0u16; total];
        let mut seen = 0usize;
        let mut pack = |blk_idx: usize, raw: &[u8; Q4_0_BYTES]| {
            debug_assert!(blk_idx < total);
            scales[blk_idx] = u16::from_le_bytes([raw[0], raw[1]]);
            qs[blk_idx * 16..blk_idx * 16 + 16].copy_from_slice(&raw[2..18]);
            seen += 1;
        };
        visit(&mut pack)?;
        if seen != total {
            return Err(format!(
                "Q4_0 table {rows}x{cols}: read {seen} blocks, expected {total}"
            ));
        }
        let (qs, scales) = match tag {
            Some(tag) => (
                Store::named(&format!("{tag}:q"), qs),
                Store::named(&format!("{tag}:s"), scales),
            ),
            None => (Store::weights(qs), Store::weights(scales)),
        };
        Ok(Self { qs, scales, groups })
    }

    pub fn widen_row(&self, row: usize, out: &mut [f32]) {
        let qs = &self.qs[row * self.groups * 16..(row + 1) * self.groups * 16];
        let sc = &self.scales[row * self.groups..(row + 1) * self.groups];
        for (g, (&bits, y)) in sc
            .iter()
            .zip(out.as_chunks_mut::<Q4_0_BLOCK>().0.iter_mut())
            .enumerate()
        {
            let d = f16_to_f32(bits);
            let q = &qs[g * 16..g * 16 + 16];
            for j in 0..16 {
                y[j] = f32::from(i16::from(q[j] & 0x0F) - 8) * d;
                y[j + 16] = f32::from(i16::from(q[j] >> 4) - 8) * d;
            }
        }
    }

    #[cfg(any(feature = "gpu", test))]
    pub fn to_f32(&self, rows: usize, cols: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * cols];
        for (r, dst) in out.chunks_exact_mut(cols).enumerate() {
            self.widen_row(r, dst);
        }
        out
    }

    pub fn matmul_then(
        &self,
        x: &[f32],
        m: usize,
        k: usize,
        n: usize,
        bias: Option<&[f32]>,
        relu: bool,
    ) -> Buf {
        if m == 1 && !relu {
            return q4_matvec(&self.qs, &self.scales, self.groups, n, k, &x[..k], bias);
        }
        fgemm::matmul_widened(x, m, k, n, bias, relu, |cols, panel| {
            for (j, row) in cols.enumerate() {
                self.widen_row(row, &mut panel[j * k..(j + 1) * k]);
            }
        })
    }
}

fn q4_matvec(
    qs: &[u8],
    scales: &[u16],
    groups: usize,
    n: usize,
    k: usize,
    x: &[f32],
    bias: Option<&[f32]>,
) -> Buf {
    let row_bytes = groups
        .checked_mul(16)
        .expect("q4_matvec row bytes overflow");
    assert!(
        k == groups.saturating_mul(Q4_0_BLOCK)
            && x.len() == k
            && qs.len() >= n.saturating_mul(row_bytes)
            && scales.len() >= n.saturating_mul(groups)
            && bias.is_none_or(|b| b.len() >= n)
    );
    let _product = crate::prof::product(crate::prof::Product::Q4Vector, n, k, 1);
    let mut out = Buf::scratch(n);
    if n == 0 {
        return out;
    }
    let lvl = level();
    let (row_groups, tasks) = matvec_tasks(n, k);
    let out_ptr = team::SendPtr::new(&mut out);
    team::for_each(tasks, |task| {
        let first = (task * row_groups / tasks) * 8;
        let end = (((task + 1) * row_groups / tasks) * 8).min(n);
        // SAFETY: tasks cover disjoint output rows; `out` outlives `for_each`.
        let rows = unsafe { out_ptr.slice_mut(first, end - first) };
        let q = &qs[first * row_bytes..end * row_bytes];
        let s = &scales[first * groups..end * groups];
        let rb = bias.map(|b| &b[first..end]);
        match lvl {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `level()` confirmed AVX-512F + BW + VL + F16C.
            Level::Avx512 => unsafe { avx512_q4_rows(q, s, groups, x, rb, rows) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `level()` confirmed AVX2 + FMA + F16C.
            Level::Avx2 => unsafe { avx2_q4_rows(q, s, groups, x, rb, rows) },
            #[cfg(target_arch = "aarch64")]
            Level::Neon => neon_q4_rows(q, s, groups, x, rb, rows),
            Level::Scalar => scalar_q4_rows(q, s, groups, x, rb, rows),
        }
    });
    out
}

fn scalar_q4_rows(
    qs: &[u8],
    scales: &[u16],
    groups: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let rb = groups * 16;
    for (r, out_r) in out.iter_mut().enumerate() {
        let row = &qs[r * rb..(r + 1) * rb];
        let sc = &scales[r * groups..(r + 1) * groups];
        let mut total = 0.0f32;
        for (g, &bits) in sc.iter().enumerate() {
            let q = &row[g * 16..g * 16 + 16];
            let xg = &x[g * Q4_0_BLOCK..g * Q4_0_BLOCK + Q4_0_BLOCK];
            let mut dot = 0.0f32;
            for j in 0..16 {
                dot += f32::from(i16::from(q[j] & 0x0F) - 8) * xg[j];
                dot += f32::from(i16::from(q[j] >> 4) - 8) * xg[j + 16];
            }
            total += dot * f16_to_f32(bits);
        }
        if let Some(bias) = bias {
            total += bias[r];
        }
        *out_r = total;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma,f16c")]
unsafe fn avx512_q4_rows(
    qs: &[u8],
    scales: &[u16],
    groups: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let rb = groups * 16;
    let mut first = 0;
    if !rb.is_multiple_of(4096) {
        while first + 8 <= out.len() {
            avx512_q4_tile::<8>(
                &qs[first * rb..],
                &scales[first * groups..],
                groups,
                x,
                bias.map(|b| &b[first..]),
                &mut out[first..],
            );
            first += 8;
        }
    }
    while first + 4 <= out.len() {
        avx512_q4_tile::<4>(
            &qs[first * rb..],
            &scales[first * groups..],
            groups,
            x,
            bias.map(|b| &b[first..]),
            &mut out[first..],
        );
        first += 4;
    }
    while first < out.len() {
        avx512_q4_tile::<1>(
            &qs[first * rb..],
            &scales[first * groups..],
            groups,
            x,
            bias.map(|b| &b[first..]),
            &mut out[first..],
        );
        first += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma,f16c")]
#[allow(clippy::needless_range_loop)]
unsafe fn avx512_q4_tile<const R: usize>(
    qs: &[u8],
    scales: &[u16],
    groups: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let rb = groups * 16;
    let mask = _mm_set1_epi8(0x0F);
    let eight = _mm512_set1_epi32(8);
    let mut acc = [_mm512_setzero_ps(); R];
    for g in 0..groups {
        let off = g * Q4_0_BLOCK;
        let x0 = _mm512_loadu_ps(x.as_ptr().add(off));
        let x1 = _mm512_loadu_ps(x.as_ptr().add(off + 16));
        for r in 0..R {
            let p = _mm_loadu_si128(qs.as_ptr().add(r * rb + g * 16).cast());
            let lo = _mm512_cvtepi32_ps(_mm512_sub_epi32(
                _mm512_cvtepu8_epi32(_mm_and_si128(p, mask)),
                eight,
            ));
            let hi = _mm512_cvtepi32_ps(_mm512_sub_epi32(
                _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(p), mask)),
                eight,
            ));
            let prod = _mm512_fmadd_ps(hi, x1, _mm512_mul_ps(lo, x0));
            let s_bits = *scales.as_ptr().add(r * groups + g);
            let s_f32 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(s_bits))));
            acc[r] = _mm512_fmadd_ps(prod, _mm512_set1_ps(s_f32), acc[r]);
        }
    }
    if R == 8 || R == 4 {
        for chunk in (0..R).step_by(4) {
            let mut sum =
                fgemm::avx512_hsum4(acc[chunk], acc[chunk + 1], acc[chunk + 2], acc[chunk + 3]);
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
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn avx2_q4_rows(
    qs: &[u8],
    scales: &[u16],
    groups: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let rb = groups * 16;
    let mut first = 0;
    while first + 4 <= out.len() {
        avx2_q4_tile::<4>(
            &qs[first * rb..],
            &scales[first * groups..],
            groups,
            x,
            bias.map(|b| &b[first..]),
            &mut out[first..],
        );
        first += 4;
    }
    while first < out.len() {
        avx2_q4_tile::<1>(
            &qs[first * rb..],
            &scales[first * groups..],
            groups,
            x,
            bias.map(|b| &b[first..]),
            &mut out[first..],
        );
        first += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::needless_range_loop)]
unsafe fn avx2_q4_tile<const R: usize>(
    qs: &[u8],
    scales: &[u16],
    groups: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let rb = groups * 16;
    let mask = _mm_set1_epi8(0x0F);
    let eight = _mm256_set1_epi32(8);
    let mut acc = [_mm256_setzero_ps(); R];
    for g in 0..groups {
        let off = g * Q4_0_BLOCK;
        let x0 = _mm256_loadu_ps(x.as_ptr().add(off));
        let x1 = _mm256_loadu_ps(x.as_ptr().add(off + 8));
        let x2 = _mm256_loadu_ps(x.as_ptr().add(off + 16));
        let x3 = _mm256_loadu_ps(x.as_ptr().add(off + 24));
        for r in 0..R {
            let p = _mm_loadu_si128(qs.as_ptr().add(r * rb + g * 16).cast());
            let lo = _mm_and_si128(p, mask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(p), mask);
            let v0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), eight));
            let v1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                _mm256_cvtepu8_epi32(_mm_bsrli_si128::<8>(lo)),
                eight,
            ));
            let v2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), eight));
            let v3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                _mm256_cvtepu8_epi32(_mm_bsrli_si128::<8>(hi)),
                eight,
            ));
            let p0 = _mm256_fmadd_ps(v1, x1, _mm256_mul_ps(v0, x0));
            let p1 = _mm256_fmadd_ps(v3, x3, _mm256_mul_ps(v2, x2));
            let s_bits = *scales.as_ptr().add(r * groups + g);
            let s_f32 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(s_bits))));
            acc[r] = _mm256_fmadd_ps(_mm256_add_ps(p0, p1), _mm256_set1_ps(s_f32), acc[r]);
        }
    }
    if R == 4 {
        let mut sum = fgemm::avx2_hsum4(acc[0], acc[1], acc[2], acc[3]);
        if let Some(bias) = bias {
            sum = _mm_add_ps(sum, _mm_loadu_ps(bias.as_ptr()));
        }
        _mm_storeu_ps(out.as_mut_ptr(), sum);
        return;
    }
    for r in 0..R {
        let mut total = fgemm::avx2_hsum(acc[r]);
        if let Some(bias) = bias {
            total += bias[r];
        }
        out[r] = total;
    }
}

#[cfg(target_arch = "aarch64")]
fn neon_q4_rows(
    qs: &[u8],
    scales: &[u16],
    groups: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let rb = groups * 16;
    let mut first = 0;
    while first + 4 <= out.len() {
        neon_q4_tile::<4>(
            &qs[first * rb..],
            &scales[first * groups..],
            groups,
            x,
            bias.map(|b| &b[first..]),
            &mut out[first..],
        );
        first += 4;
    }
    while first < out.len() {
        neon_q4_tile::<1>(
            &qs[first * rb..],
            &scales[first * groups..],
            groups,
            x,
            bias.map(|b| &b[first..]),
            &mut out[first..],
        );
        first += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::needless_range_loop)]
fn neon_q4_tile<const R: usize>(
    qs: &[u8],
    scales: &[u16],
    groups: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    unsafe fn step_group<const LANE: i32, const R: usize>(
        qs_g: *const u8,
        rb: usize,
        xg: *const f32,
        scales_v: &[float32x4_t; R],
        mask: uint8x16_t,
        eight: int8x16_t,
        acc: &mut [float32x4_t; R],
    ) {
        let xv = [
            vld1q_f32(xg),
            vld1q_f32(xg.add(4)),
            vld1q_f32(xg.add(8)),
            vld1q_f32(xg.add(12)),
            vld1q_f32(xg.add(16)),
            vld1q_f32(xg.add(20)),
            vld1q_f32(xg.add(24)),
            vld1q_f32(xg.add(28)),
        ];
        for r in 0..R {
            let p = vld1q_u8(qs_g.add(r * rb));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p, mask)), eight);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p)), eight);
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
            acc[r] = vfmaq_laneq_f32::<LANE>(acc[r], vaddq_f32(p0, p1), scales_v[r]);
        }
    }
    let rb = groups * 16;
    // SAFETY: caller asserted slice lengths cover `R` rows and `groups * 32` inputs.
    unsafe {
        let mask = vdupq_n_u8(0x0F);
        let eight = vdupq_n_s8(8);
        let mut acc = [vdupq_n_f32(0.0); R];
        let mut g = 0;
        while g + 4 <= groups {
            let mut scales_v = [vdupq_n_f32(0.0); R];
            for r in 0..R {
                scales_v[r] = <u16 as Weight>::load4(scales.as_ptr().add(r * groups + g));
            }
            let x_ptr = x.as_ptr().add(g * Q4_0_BLOCK);
            let q_ptr = qs.as_ptr().add(g * 16);
            step_group::<0, R>(q_ptr, rb, x_ptr, &scales_v, mask, eight, &mut acc);
            step_group::<1, R>(
                q_ptr.add(16),
                rb,
                x_ptr.add(Q4_0_BLOCK),
                &scales_v,
                mask,
                eight,
                &mut acc,
            );
            step_group::<2, R>(
                q_ptr.add(32),
                rb,
                x_ptr.add(2 * Q4_0_BLOCK),
                &scales_v,
                mask,
                eight,
                &mut acc,
            );
            step_group::<3, R>(
                q_ptr.add(48),
                rb,
                x_ptr.add(3 * Q4_0_BLOCK),
                &scales_v,
                mask,
                eight,
                &mut acc,
            );
            g += 4;
        }
        if g < groups {
            let tail = groups - g;
            let mut scales_v = [vdupq_n_f32(0.0); R];
            for r in 0..R {
                let mut tmp = [0u16; 4];
                for dg in 0..tail {
                    tmp[dg] = *scales.as_ptr().add(r * groups + g + dg);
                }
                scales_v[r] = <u16 as Weight>::load4(tmp.as_ptr());
            }
            let x_ptr = x.as_ptr().add(g * Q4_0_BLOCK);
            let q_ptr = qs.as_ptr().add(g * 16);
            step_group::<0, R>(q_ptr, rb, x_ptr, &scales_v, mask, eight, &mut acc);
            if tail > 1 {
                step_group::<1, R>(
                    q_ptr.add(16),
                    rb,
                    x_ptr.add(Q4_0_BLOCK),
                    &scales_v,
                    mask,
                    eight,
                    &mut acc,
                );
            }
            if tail > 2 {
                step_group::<2, R>(
                    q_ptr.add(32),
                    rb,
                    x_ptr.add(2 * Q4_0_BLOCK),
                    &scales_v,
                    mask,
                    eight,
                    &mut acc,
                );
            }
        }
        if R == 4 {
            let mut sum = vpaddq_f32(vpaddq_f32(acc[0], acc[1]), vpaddq_f32(acc[2], acc[3]));
            if let Some(bias) = bias {
                sum = vaddq_f32(sum, vld1q_f32(bias.as_ptr()));
            }
            vst1q_f32(out.as_mut_ptr(), sum);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::ggml_quants::BlockType;
    use crate::cpu::tensors::f32_to_f16;

    fn make_raw(n: usize, k: usize, seed: u32) -> Vec<u8> {
        let blocks = n * (k / Q4_0_BLOCK);
        let mut raw = vec![0u8; blocks * Q4_0_BYTES];
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            s
        };
        for b in 0..blocks {
            let scale = ((next() % 200) as f32 - 100.0) * 0.0025;
            let bits = f32_to_f16(scale).to_le_bytes();
            let dst = &mut raw[b * Q4_0_BYTES..(b + 1) * Q4_0_BYTES];
            dst[0..2].copy_from_slice(&bits);
            for byte in &mut dst[2..18] {
                // Include extreme nibbles (0 = -8, 15 = +7) to stress AVX2 i16 bounds.
                *byte = match b % 7 {
                    0 => 0x00,
                    1 => 0xFF,
                    2 => 0xF0,
                    _ => (next() >> 24) as u8,
                };
            }
        }
        raw
    }

    #[allow(clippy::type_complexity)]
    fn feed_raw(
        raw: &[u8],
    ) -> impl FnOnce(&mut dyn FnMut(usize, &[u8; Q4_0_BYTES])) -> Result<(), String> + '_ {
        move |cb| {
            for (i, blk) in raw.as_chunks::<Q4_0_BYTES>().0.iter().enumerate() {
                cb(i, blk);
            }
            Ok(())
        }
    }

    fn detected_paths() -> Vec<(Isa, Q4Path)> {
        let mut paths = vec![(Isa::Scalar, Q4Path::Scalar)];
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
            {
                paths.push((Isa::Avx2, Q4Path::Avx2));
                if is_x86_feature_detected!("avxvnni") {
                    paths.push((Isa::AvxVnniVex, Q4Path::Vnni256Vex));
                }
                if is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512vnni")
                {
                    paths.push((Isa::Avx512Vnni, Q4Path::Vnni512));
                    if is_x86_feature_detected!("avx512vl") {
                        paths.push((Isa::AvxVnniEvex, Q4Path::Vnni256Evex));
                    }
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            paths.push((Isa::Neon, Q4Path::Neon));
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                paths.push((Isa::NeonDot, Q4Path::NeonDot));
            }
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                paths.push((Isa::NeonMmla, Q4Path::NeonMmla));
            }
        }
        paths
    }

    #[test]
    fn q4_0_matches_scalar_and_ggml_expand_across_all_paths() {
        let paths = detected_paths();

        // Cover small, K-blocked (k=2048, 3072), m=1,2,3,4,5,6,7,40 (multi-strip).
        for &(n, k, ms) in &[
            (32usize, 32usize, &[1usize, 2, 3, 4, 5, 6, 7][..]),
            (64, 2048, &[1, 5, 6, 40][..]),
            (32, 3072, &[1, 6, 40][..]),
        ] {
            let raw = make_raw(n, k, (n * 31 + k) as u32);
            let want_f32 = BlockType::Q4_0.expand(&raw);
            let scalar =
                Q4_0::from_stream_with((Isa::Scalar, Q4Path::Scalar), None, n, k, feed_raw(&raw))
                    .expect("scalar q4_0");
            assert_eq!(scalar.dequant_f32(), want_f32);
            let mut row_buf = vec![0.0f32; k];
            for r in 0..n {
                scalar.widen_row(r, &mut row_buf);
                assert_eq!(&row_buf, &want_f32[r * k..(r + 1) * k]);
            }

            let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 11.0) * 0.03).collect();
            for &m in ms {
                let x: Vec<f32> = (0..m * k)
                    .map(|i| match i % 19 {
                        0 => 127.0,
                        1 => -127.0,
                        _ => ((i * 37 % 201) as f32 - 100.0) * 0.05,
                    })
                    .collect();
                let want = scalar.forward_biased(&x, m, Some(&bias));
                for &ip in &paths {
                    let layer =
                        Q4_0::from_stream_with(ip, None, n, k, feed_raw(&raw)).expect("q4_0");
                    assert_eq!(
                        layer.dequant_f32(),
                        want_f32,
                        "dequant mismatch for {:?}",
                        ip.1
                    );
                    let got = layer.forward_biased(&x, m, Some(&bias));
                    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            w.to_bits(),
                            "path={:?} shape={n}x{k} m={m} idx={idx}: got {g} want {w}",
                            ip.1
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn q4_table_matvec_and_row_match_scalar() {
        for &(rows, cols) in &[
            (1usize, 32usize),
            (4, 96),
            (8, 160),
            (13, 64),
            (37, 1024),
            (131, 96),
        ] {
            let raw = make_raw(rows, cols, (rows * 17 + cols) as u32);
            let want_f32 = BlockType::Q4_0.expand(&raw);
            let table = Q4Table::from_stream(None, rows, cols, feed_raw(&raw)).expect("q4 table");
            assert_eq!(table.to_f32(rows, cols), want_f32);
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i * 13 % 97) as f32 - 48.0) * 0.02)
                .collect();
            let bias: Vec<f32> = (0..rows).map(|i| i as f32 * 0.01 - 0.1).collect();
            let got = table.matmul_then(&x, 1, cols, rows, Some(&bias), false);
            let mut want = vec![0.0f32; rows];
            scalar_q4_rows(
                &table.qs,
                &table.scales,
                table.groups,
                &x,
                Some(&bias),
                &mut want,
            );
            for (r, (&g, &w)) in got.iter().zip(&want).enumerate() {
                let err = (g - w).abs();
                let tol = 1e-4 * w.abs().max(1.0);
                assert!(
                    err <= tol,
                    "{rows}x{cols} row {r}: got {g} want {w} (err {err})"
                );
            }
            // Multi-row widened path.
            let x2: Vec<f32> = x.iter().chain(&x).copied().collect();
            let got2 = table.matmul_then(&x2, 2, cols, rows, Some(&bias), true);
            for r in 0..rows {
                let expected = want[r].max(0.0);
                assert!((got2[r] - expected).abs() <= 1e-4 * expected.max(1.0));
                assert!((got2[rows + r] - expected).abs() <= 1e-4 * expected.max(1.0));
            }
        }
    }

    #[test]
    fn q4_0_and_q4_table_reject_bad_shapes_and_counts() {
        assert!(!Q4_0::fits(16, 32));
        assert!(!Q4_0::fits(32, 33));
        assert!(Q4_0::fits(32, 32));
        assert!(Q4_0::load_cached("unused", 16, 32).is_none());
        assert!(Q4Table::load_cached("unused", 8, 33).is_none());
        assert!(Q4_0::from_stream(None, 32, 33, |_| Ok(())).is_err());
        assert!(Q4_0::from_stream(None, 16, 32, |_| Ok(())).is_err());
        assert!(
            Q4_0::from_stream_with((Isa::Scalar, Q4Path::Scalar), None, 16, 32, |_| Ok(()))
                .is_err()
        );
        assert!(Q4_0::from_stream(None, 32, 32, |_| Ok(())).is_err());
        assert!(Q4Table::from_stream(None, 4, 33, |_| Ok(())).is_err());
        assert!(Q4Table::from_stream(None, 4, 32, |_| Ok(())).is_err());
    }

    #[test]
    fn q4_0_matches_scalar_across_non_trivial_shapes() {
        let paths = detected_paths();
        for &n in &[32usize, 64, 96] {
            for &k in &[32usize, 64, 128, 256] {
                let raw = make_raw(n, k, (n * 97 + k * 13) as u32);
                let want_f32 = BlockType::Q4_0.expand(&raw);
                let scalar = Q4_0::from_stream_with(
                    (Isa::Scalar, Q4Path::Scalar),
                    None,
                    n,
                    k,
                    feed_raw(&raw),
                )
                .expect("scalar q4_0");
                let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 19.0) * 0.025).collect();
                let layers: Vec<(Q4Path, Q4_0)> = paths
                    .iter()
                    .map(|&ip| {
                        let layer =
                            Q4_0::from_stream_with(ip, None, n, k, feed_raw(&raw)).expect("q4_0");
                        assert_eq!(layer.dequant_f32(), want_f32, "dequant {:?}", ip.1);
                        let mut widened = vec![0.0f32; k];
                        for r in 0..n {
                            layer.widen_row(r, &mut widened);
                            assert_eq!(
                                &widened,
                                &want_f32[r * k..(r + 1) * k],
                                "widen_row {:?} r={r}",
                                ip.1
                            );
                        }
                        (ip.1, layer)
                    })
                    .collect();

                for &m in &[1usize, 2, 3, 4, 5, 6, 7, 13, 33] {
                    let x: Vec<f32> = (0..m * k)
                        .map(|i| (((i * 41 + m * 7) % 203) as f32 - 101.0) * 0.04)
                        .collect();
                    for b in [None, Some(bias.as_slice())] {
                        let want = scalar.forward_biased(&x, m, b);
                        for &(path, ref layer) in &layers {
                            let got = layer.forward_biased(&x, m, b);
                            assert_eq!(got.len(), want.len());
                            for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                                let diff = (g - w).abs();
                                assert!(
                                    diff <= 1e-4 && g.to_bits() == w.to_bits(),
                                    "path={path:?} shape={n}x{k} m={m} bias={} idx={idx}: got={g} want={w} diff={diff}",
                                    b.is_some()
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
