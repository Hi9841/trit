//! f32 matrix product `out = x * w^T` for row-major `x` (m x k) and `w`
//! (n x k). Both operands are read along k, so every output is a dot
//! product. Register tiles keep 4 x 3 dot products in flight (AVX-512 and
//! AVX2) and reduce each one once at the end. Two limits pick the shape:
//! a tile reads R + C rows at once, and rows of a power-of-two length
//! (1024, 4096) fall into one set of the 8-way L1 cache, so 8 rows or more
//! evict each other (4 x 4 and 6 x 4 were slower); and AVX2 has 16
//! registers, which 4 x 3 fills exactly (12 sums, 3 weight rows, 1 input
//! row) where 3 x 4 needed 17. A value's sum does not depend on the tile. `w` holds f32
//! or f16 values (`Weight`); f16 rows widen to f32 as they load, so a model
//! stored in f16 keeps half the memory and reads half the bytes.

use super::buf::Buf;
use super::team;

const ROW_BLOCK: usize = 64;
/// Least multiply-adds per column task when splitting a single row block
/// across worker threads.
const MIN_COL_WORK: usize = 32_768;

/// Column register-tile width and column panel size for `(level, k, alias_k)`.
/// AVX-512 widens from 3 to 4 columns whenever `k` is not a multiple of
/// `W::ALIAS_K` (no 4 KB L1d 8-way set conflict: 512 for f32, 2048 for f16),
/// cutting input loads by 25 % and filling all four lanes of `hsum4` with a
/// single 16-byte vector store.
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
fn tile_layout<W: Weight>(level: Level, k: usize) -> (usize, usize) {
    match level {
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 if !k.is_multiple_of(W::ALIAS_K) => (4, 64),
        #[cfg(target_arch = "aarch64")]
        Level::Neon => (4, 64),
        _ => (3, 66),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Level {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    /// Every arm64 CPU.
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl Level {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Level::Scalar => "scalar",
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => "avx2",
            #[cfg(target_arch = "x86_64")]
            Level::Avx512 => "avx512",
            #[cfg(target_arch = "aarch64")]
            Level::Neon => "neon",
        }
    }

    /// Whether the tiles of this level widen f16 weights as they load them,
    /// for a block of any height. The other levels widen a 64-column panel
    /// to f32 once for a block of more than 4 rows.
    fn widens_in_tile(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        return self == Level::Avx512;
        #[cfg(target_arch = "aarch64")]
        return self == Level::Neon;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        false
    }
}

/// The widest float path this CPU runs. `TRIT_ISA=scalar|avx2` forces a slower one;
/// on arm64, `TRIT_ISA=scalar` forces the scalar path.
pub(crate) fn level() -> Level {
    super::isa::isa_choice().float_level
}

/// A weight element: f32, f16 bits (`u16`), or native `Bf16` bits. The loads
/// are `inline(always)` so they compile with the target features of the kernel
/// that calls them.
pub trait Weight: Copy + Send + Sync + 'static {
    /// True for 16-bit weights (`u16` f16, `Bf16`): a block of many rows widens
    /// its weight panel to f32 once on AVX2, instead of once per register tile.
    const WIDEN: bool;
    /// Row stride (in elements) that triggers L1d 8-way set conflicts on
    /// 4-column AVX-512 tiles and 8-row matvec tiles: 512 for f32 (2 KB),
    /// 2048 for f16/bf16 (4 KB).
    const ALIAS_K: usize;
    /// The name of this weight type in the profile's table of products.
    const PRODUCT: crate::prof::Product;
    /// The name of single-row `matvec_slice` for this weight type.
    const VECTOR_PRODUCT: crate::prof::Product;
    fn to_f32(self) -> f32;
    /// `dst = src` as f32; the caller sizes `dst` like `src`.
    fn widen(src: &[Self], dst: &mut [f32]);
    #[cfg(target_arch = "x86_64")]
    unsafe fn load16(p: *const Self) -> std::arch::x86_64::__m512;
    /// Masked load of the lanes selected by `mask`, zeroing the rest.
    #[cfg(target_arch = "x86_64")]
    unsafe fn load16_masked(
        p: *const Self,
        mask: std::arch::x86_64::__mmask16,
    ) -> std::arch::x86_64::__m512;
    #[cfg(target_arch = "x86_64")]
    unsafe fn load8(p: *const Self) -> std::arch::x86_64::__m256;
    #[cfg(target_arch = "aarch64")]
    unsafe fn load4(p: *const Self) -> std::arch::aarch64::float32x4_t;
    #[cfg(target_arch = "aarch64")]
    unsafe fn load8_neon(
        p: *const Self,
    ) -> (
        std::arch::aarch64::float32x4_t,
        std::arch::aarch64::float32x4_t,
    );
}

impl Weight for f32 {
    const WIDEN: bool = false;
    const ALIAS_K: usize = 512;
    const PRODUCT: crate::prof::Product = crate::prof::Product::F32;
    const VECTOR_PRODUCT: crate::prof::Product = crate::prof::Product::F32Vector;
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
    fn widen(src: &[Self], dst: &mut [f32]) {
        dst.copy_from_slice(src);
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load16(p: *const Self) -> std::arch::x86_64::__m512 {
        std::arch::x86_64::_mm512_loadu_ps(p)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load16_masked(
        p: *const Self,
        mask: std::arch::x86_64::__mmask16,
    ) -> std::arch::x86_64::__m512 {
        std::arch::x86_64::_mm512_maskz_loadu_ps(mask, p)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load8(p: *const Self) -> std::arch::x86_64::__m256 {
        std::arch::x86_64::_mm256_loadu_ps(p)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load4(p: *const Self) -> std::arch::aarch64::float32x4_t {
        std::arch::aarch64::vld1q_f32(p)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load8_neon(
        p: *const Self,
    ) -> (
        std::arch::aarch64::float32x4_t,
        std::arch::aarch64::float32x4_t,
    ) {
        (
            std::arch::aarch64::vld1q_f32(p),
            std::arch::aarch64::vld1q_f32(p.add(4)),
        )
    }
}

/// f16 bits. The CPUs of the AVX2 and AVX-512 paths have F16C (see `level`).
impl Weight for u16 {
    const WIDEN: bool = true;
    const ALIAS_K: usize = 2048;
    const PRODUCT: crate::prof::Product = crate::prof::Product::F16;
    const VECTOR_PRODUCT: crate::prof::Product = crate::prof::Product::F16Vector;
    #[inline(always)]
    fn to_f32(self) -> f32 {
        super::tensors::f16_to_f32(self)
    }
    fn widen(src: &[Self], dst: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if level() != Level::Scalar {
            // SAFETY: the AVX2 and AVX-512 levels imply F16C (see `level`).
            unsafe { widen_f16c(src, dst) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if level() == Level::Neon {
            let (chunks, tail) = src.as_chunks::<8>();
            for (i, chunk) in chunks.iter().enumerate() {
                // SAFETY: `dst` is sized like `src`, so 8 values fit at `i * 8`.
                unsafe {
                    let (lo, hi) = f16x8(chunk.as_ptr());
                    let p = dst.as_mut_ptr().add(i * 8);
                    std::arch::aarch64::vst1q_f32(p, lo);
                    std::arch::aarch64::vst1q_f32(p.add(4), hi);
                }
            }
            let done = chunks.len() * 8;
            for (d, s) in dst[done..].iter_mut().zip(tail) {
                *d = s.to_f32();
            }
            return;
        }
        for (d, s) in dst.iter_mut().zip(src) {
            *d = s.to_f32();
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load16(p: *const Self) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        _mm512_cvtph_ps(_mm256_loadu_si256(p.cast()))
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load16_masked(
        p: *const Self,
        mask: std::arch::x86_64::__mmask16,
    ) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, p.cast()))
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load8(p: *const Self) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        _mm256_cvtph_ps(_mm_loadu_si128(p.cast()))
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load4(p: *const Self) -> std::arch::aarch64::float32x4_t {
        f16x4(p)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load8_neon(
        p: *const Self,
    ) -> (
        std::arch::aarch64::float32x4_t,
        std::arch::aarch64::float32x4_t,
    ) {
        f16x8(p)
    }
}

/// Brain-float16 (`bfloat16`) bits: widens to exact `f32` via a 16-bit left
/// shift with half the memory and memory bandwidth of `f32` and zero rounding.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bf16(pub u16);

impl super::store::Plain for Bf16 {}

impl Weight for Bf16 {
    const WIDEN: bool = true;
    const ALIAS_K: usize = 2048;
    const PRODUCT: crate::prof::Product = crate::prof::Product::Bf16;
    const VECTOR_PRODUCT: crate::prof::Product = crate::prof::Product::Bf16Vector;
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from_bits(u32::from(self.0) << 16)
    }
    fn widen(src: &[Self], dst: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if level() != Level::Scalar {
            // SAFETY: AVX2 was detected by `level()`.
            unsafe { widen_bf16_avx2(src, dst) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if level() == Level::Neon {
            let (chunks, tail) = src.as_chunks::<8>();
            for (i, chunk) in chunks.iter().enumerate() {
                // SAFETY: `dst` is sized like `src`, so 8 values fit at `i * 8`.
                unsafe {
                    let (lo, hi) = Self::load8_neon(chunk.as_ptr());
                    let p = dst.as_mut_ptr().add(i * 8);
                    std::arch::aarch64::vst1q_f32(p, lo);
                    std::arch::aarch64::vst1q_f32(p.add(4), hi);
                }
            }
            let done = chunks.len() * 8;
            for (d, s) in dst[done..].iter_mut().zip(tail) {
                *d = s.to_f32();
            }
            return;
        }
        for (d, s) in dst.iter_mut().zip(src) {
            *d = s.to_f32();
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load16(p: *const Self) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(p.cast()),
        )))
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load16_masked(
        p: *const Self,
        mask: std::arch::x86_64::__mmask16,
    ) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm256_maskz_loadu_epi16(mask, p.cast()),
        )))
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load8(p: *const Self) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(p.cast()),
        )))
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load4(p: *const Self) -> std::arch::aarch64::float32x4_t {
        use std::arch::aarch64::*;
        vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vld1_u16(p.cast()))))
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load8_neon(
        p: *const Self,
    ) -> (
        std::arch::aarch64::float32x4_t,
        std::arch::aarch64::float32x4_t,
    ) {
        use std::arch::aarch64::*;
        let h = vld1q_u16(p.cast());
        (
            vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(h)))),
            vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(h))),
        )
    }
}

/// 4 f16 values from `p` as f32, with `fcvtl` (every arm64 CPU has it).
/// Inline assembly: Rust's f16 vector types are not stable yet.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn f16x4(p: *const u16) -> std::arch::aarch64::float32x4_t {
    let half = std::arch::aarch64::vld1_u16(p);
    let wide: std::arch::aarch64::float32x4_t;
    std::arch::asm!(
        "fcvtl {wide:v}.4s, {half:v}.4h",
        wide = lateout(vreg) wide,
        half = in(vreg) half,
        options(pure, nomem, nostack, preserves_flags),
    );
    wide
}

/// 8 f16 values from `p` as two f32x4 vectors with one 128-bit load and
/// `fcvtl` + `fcvtl2` (every arm64 CPU has both).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn f16x8(
    p: *const u16,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    let half = std::arch::aarch64::vld1q_u16(p);
    let lo: std::arch::aarch64::float32x4_t;
    let hi: std::arch::aarch64::float32x4_t;
    std::arch::asm!(
        "fcvtl {lo:v}.4s, {half:v}.4h",
        "fcvtl2 {hi:v}.4s, {half:v}.8h",
        // `fcvtl2` reads `half` after `fcvtl` writes `lo`, so `lo` cannot share `half`'s register.
        lo = lateout(vreg) lo,
        hi = lateout(vreg) hi,
        half = in(vreg) half,
        options(pure, nomem, nostack, preserves_flags),
    );
    (lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn widen_f16c(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let (chunks, tail) = src.as_chunks::<8>();
    for (i, chunk) in chunks.iter().enumerate() {
        let wide = _mm256_cvtph_ps(_mm_loadu_si128(chunk.as_ptr().cast()));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i * 8), wide);
    }
    let done = chunks.len() * 8;
    for (d, s) in dst[done..].iter_mut().zip(tail) {
        *d = s.to_f32();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn widen_bf16_avx2(src: &[Bf16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let (chunks, tail) = src.as_chunks::<8>();
    for (i, chunk) in chunks.iter().enumerate() {
        let wide = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(chunk.as_ptr().cast()),
        )));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i * 8), wide);
    }
    let done = chunks.len() * 8;
    for (d, s) in dst[done..].iter_mut().zip(tail) {
        *d = s.to_f32();
    }
}

thread_local! {
    /// One f32 weight panel per worker, reused across blocks.
    static PANEL: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[derive(Clone, Copy)]
struct OutPtr(*mut f32);

impl OutPtr {
    /// The pointer; a method, so closures capture the `Send` wrapper.
    fn get(self) -> *mut f32 {
        self.0
    }
}
// SAFETY: tasks write disjoint output blocks; the buffer outlives the parallel scope.
unsafe impl Send for OutPtr {}
// SAFETY: as for `Send`: tasks write disjoint output blocks.
unsafe impl Sync for OutPtr {}

/// `out[i][j] = sum_k x[i][k] * w[j][k]`, parallel over tile-aligned blocks.
pub fn matmul<W: Weight>(x: &[f32], m: usize, k: usize, w: &[W], n: usize) -> Buf {
    matmul_then(x, m, k, w, n, None, false)
}

/// `matmul` with an optional per-column `bias` and ReLU folded into each tile
/// store, so output rows are written once.
pub fn matmul_then<W: Weight>(
    x: &[f32],
    m: usize,
    k: usize,
    w: &[W],
    n: usize,
    bias: Option<&[f32]>,
    relu: bool,
) -> Buf {
    let _span = crate::prof::span(crate::prof::Stage::Float);
    let _product = crate::prof::product(W::PRODUCT, n, k, m);
    assert!(x.len() >= m * k && w.len() >= n * k && bias.is_none_or(|b| b.len() >= n));
    if m == 0 || n == 0 {
        return Buf::scratch(0);
    }
    let mut out = Buf::scratch(m * n);
    let level = level();
    #[cfg(target_arch = "x86_64")]
    if level == Level::Avx2 && W::WIDEN && m == 5 {
        let (_, col_blocks) = block_counts(m, n, k, 2, 66);
        let ptr = OutPtr(out.as_mut_ptr());
        team::for_each(col_blocks, |task| {
            let (_, cols) = block_span(task, 1, col_blocks, m, n, 2);
            // SAFETY: AVX2 was detected and each task owns its output columns.
            unsafe { avx2::five_rows(x, k, w, n, cols, bias, relu, ptr.get()) };
        });
        return out;
    }
    let (tile_c, col_block) = tile_layout::<W>(level, k);
    let (row_blocks, col_blocks) = block_counts(m, n, k, tile_c, col_block);
    let ptr = OutPtr(out.as_mut_ptr());
    team::for_each(row_blocks * col_blocks, |task| {
        let (rows, cols) = block_span(task, row_blocks, col_blocks, m, n, tile_c);
        // Only split into L2-sized `col_block` panels when a task spans multiple
        // row tiles (`rows.len() > 8`) or needs a widened AVX2 `PANEL`; for small
        // `m` (e.g. 5-beam decode), one `block()` call streams linearly through L2/L3.
        let use_panels = cols.len() > col_block
            && (rows.len() > 8 || (W::WIDEN && rows.len() > 4 && !level.widens_in_tile()));
        if !use_panels {
            // SAFETY: the block is inside all buffers and belongs to this task only;
            // the level was detected from the CPU.
            unsafe { block(level, x, k, w, n, rows, cols, bias, relu, ptr) };
            return;
        }
        let mut p_start = cols.start;
        while p_start < cols.end {
            let p_end = (p_start + col_block).min(cols.end);
            let panel_cols = p_start..p_end;
            // On the AVX-512 level the tile widens f16 weights itself: the
            // conversion does not wait for the multiply-add (Zen 4), and the
            // f32 copy of the panel cost 35 % of a 5-row product.
            if W::WIDEN && rows.len() > 4 && !level.widens_in_tile() {
                PANEL.with(|panel| {
                    let mut panel = panel.borrow_mut();
                    panel.resize(panel_cols.len() * k, 0.0);
                    W::widen(&w[panel_cols.start * k..panel_cols.end * k], &mut panel);
                    let shifted = OutPtr(ptr.0.wrapping_add(panel_cols.start));
                    let block_bias = bias.map(|b| &b[panel_cols.start..panel_cols.end]);
                    // SAFETY: as below; the panel holds this block's columns from 0,
                    // so the output pointer moves to the block's first column.
                    unsafe {
                        block(
                            level,
                            x,
                            k,
                            &panel[..],
                            n,
                            rows.clone(),
                            0..panel_cols.len(),
                            block_bias,
                            relu,
                            shifted,
                        )
                    };
                });
            } else {
                // SAFETY: the block is inside all buffers and belongs to this task only;
                // the level was detected from the CPU.
                unsafe { block(level, x, k, w, n, rows.clone(), panel_cols, bias, relu, ptr) };
            }
            p_start = p_end;
        }
    });
    out
}

/// Computes `out[0..m, cols]` in-place on the calling thread (for persistent
/// worker sessions), iterating L2-sized column panels so multi-row tiles reuse
/// each weight panel in cache.
///
/// # Safety
/// `out` must point to at least `m * n` writable floats and no other thread
/// may access columns `cols` concurrently.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_cols_into<W: Weight>(
    x: &[f32],
    m: usize,
    k: usize,
    w: &[W],
    n: usize,
    cols: std::ops::Range<usize>,
    bias: Option<&[f32]>,
    relu: bool,
    out: *mut f32,
) {
    if m == 0 || cols.is_empty() {
        return;
    }
    let level = level();
    let (_, col_block) = tile_layout::<W>(level, k);
    let ptr = OutPtr(out);
    let mut r0 = 0;
    while r0 < m {
        let r1 = (r0 + ROW_BLOCK).min(m);
        let mut p_start = cols.start;
        while p_start < cols.end {
            let p_end = (p_start + col_block).min(cols.end);
            let panel_cols = p_start..p_end;
            if W::WIDEN && (r1 - r0) > 4 && !level.widens_in_tile() {
                PANEL.with(|panel| {
                    let mut panel = panel.borrow_mut();
                    panel.resize(panel_cols.len() * k, 0.0);
                    W::widen(&w[panel_cols.start * k..panel_cols.end * k], &mut panel);
                    let shifted = OutPtr(ptr.0.wrapping_add(panel_cols.start));
                    let block_bias = bias.map(|b| &b[panel_cols.start..panel_cols.end]);
                    block(
                        level,
                        x,
                        k,
                        &panel[..],
                        n,
                        r0..r1,
                        0..panel_cols.len(),
                        block_bias,
                        relu,
                        shifted,
                    );
                });
            } else {
                block(level, x, k, w, n, r0..r1, panel_cols, bias, relu, ptr);
            }
            p_start = p_end;
        }
        r0 = r1;
    }
}

/// Computes per-row `(best_val, best_id)` over `cols` for `x (m x k) * w^T`
/// scaled by `inv_scale`, materializing only one L2-sized column panel at a
/// time (never allocating a full `m x n` logits matrix). Matches
/// `layers::argmax` tie-breaking and NaN rules bit-for-bit across partitions
/// (`global_col_base` shifts column ids so only global column 0 seeds a NaN).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_argmax_cols<W: Weight>(
    x: &[f32],
    m: usize,
    k: usize,
    w: &[W],
    cols: std::ops::Range<usize>,
    global_col_base: usize,
    bias: Option<&[f32]>,
    inv_scale: f32,
    best_val: &mut [f32],
    best_id: &mut [usize],
) {
    if m == 0 || cols.is_empty() {
        return;
    }
    let level = level();
    let (_, col_block) = tile_layout::<W>(level, k);
    let scale = inv_scale != 1.0;
    const STACK_TILE: usize = 24 * 66;
    let mut stack_buf = [0.0f32; STACK_TILE];
    let mut heap_buf = Vec::new();
    let tile_buf: &mut [f32] = if m * col_block <= STACK_TILE {
        &mut stack_buf[..m * col_block]
    } else {
        heap_buf.resize(m * col_block, 0.0);
        &mut heap_buf
    };
    let mut p_start = cols.start;
    while p_start < cols.end {
        let p_end = (p_start + col_block).min(cols.end);
        let p_len = p_end - p_start;
        let out_ptr = OutPtr(tile_buf.as_mut_ptr());
        let block_bias = bias.map(|b| &b[p_start..p_end]);
        let mut r0 = 0;
        while r0 < m {
            let r1 = (r0 + ROW_BLOCK).min(m);
            if W::WIDEN && (r1 - r0) > 4 && !level.widens_in_tile() {
                PANEL.with(|panel| {
                    let mut panel = panel.borrow_mut();
                    panel.resize(p_len * k, 0.0);
                    W::widen(&w[p_start * k..p_end * k], &mut panel);
                    // SAFETY: `tile_buf` has `m * p_len` elements and is private to this thread.
                    unsafe {
                        block(
                            level,
                            x,
                            k,
                            &panel[..],
                            p_len,
                            r0..r1,
                            0..p_len,
                            block_bias,
                            false,
                            out_ptr,
                        )
                    };
                });
            } else {
                // SAFETY: `tile_buf` has `m * p_len` elements; `w` slice covers `p_start..p_end`.
                unsafe {
                    block(
                        level,
                        x,
                        k,
                        &w[p_start * k..p_end * k],
                        p_len,
                        r0..r1,
                        0..p_len,
                        block_bias,
                        false,
                        out_ptr,
                    )
                };
            }
            r0 = r1;
        }
        let col0 = global_col_base + p_start;
        for r in 0..m {
            let row = &tile_buf[r * p_len..(r + 1) * p_len];
            let mut bv = best_val[r];
            let mut bi = best_id[r];
            for (j, &raw) in row.iter().enumerate() {
                let v = if scale { raw * inv_scale } else { raw };
                let col = col0 + j;
                if col == 0 {
                    bv = v;
                    bi = 0;
                } else if bi == usize::MAX {
                    if !v.is_nan() {
                        bv = v;
                        bi = col;
                    }
                } else if v > bv {
                    bv = v;
                    bi = col;
                }
            }
            best_val[r] = bv;
            best_id[r] = bi;
        }
        p_start = p_end;
    }
}

/// Fused parallel `argmax_j((x * w^T + bias)[r, j] * inv_scale)` for every row
/// `r in 0..m`, without allocating or writing an `m x n` logits matrix.
pub(crate) fn matmul_argmax_all<W: Weight>(
    x: &[f32],
    m: usize,
    k: usize,
    w: &[W],
    n: usize,
    bias: Option<&[f32]>,
    inv_scale: f32,
) -> Vec<usize> {
    let _span = crate::prof::span(crate::prof::Stage::Float);
    let _product = crate::prof::product(W::PRODUCT, n, k, m);
    assert!(x.len() >= m * k && w.len() >= n * k && bias.is_none_or(|b| b.len() >= n));
    if m == 0 || n == 0 {
        return vec![0; m];
    }
    let level = level();
    let (tile_c, _) = tile_layout::<W>(level, k);
    let threads = team::max_threads();
    let mut partials: Vec<Option<(Vec<f32>, Vec<usize>)>> = (0..threads).map(|_| None).collect();
    let partials_ptr = team::SendPtr::new(&mut partials);
    team::persistent_run(|worker| {
        let cols = worker.aligned_range(n, tile_c);
        if cols.is_empty() {
            return;
        }
        let mut bv = vec![f32::NEG_INFINITY; m];
        let mut bi = vec![usize::MAX; m];
        matmul_argmax_cols(x, m, k, w, cols, 0, bias, inv_scale, &mut bv, &mut bi);
        // SAFETY: each rank writes its own unique slot in `partials`.
        unsafe { partials_ptr.slice_mut(worker.rank(), 1)[0] = Some((bv, bi)) };
    });
    merge_argmax_rows(partials, m)
}

/// Merges per-worker `(best_val, best_id)` vectors (in ascending column order)
/// using `usize::MAX` as the sentinel for rows with no non-NaN candidate in a
/// non-zero partition, matching `layers::argmax` bit-for-bit on all IEEE-754 inputs.
pub(crate) fn merge_argmax_rows(
    partials: Vec<Option<(Vec<f32>, Vec<usize>)>>,
    m: usize,
) -> Vec<usize> {
    let mut best_val = vec![f32::NEG_INFINITY; m];
    let mut best_id = vec![usize::MAX; m];
    for (pv, pi) in partials.into_iter().flatten() {
        for r in 0..m {
            let id = pi[r];
            if id == 0 {
                best_val[r] = pv[r];
                best_id[r] = 0;
            } else if id != usize::MAX && (best_id[r] == usize::MAX || pv[r] > best_val[r]) {
                best_val[r] = pv[r];
                best_id[r] = id;
            }
        }
    }
    for id in &mut best_id {
        if *id == usize::MAX {
            *id = 0;
        }
    }
    best_id
}

/// Per-worker online `(max, exp_sum, top_k)` accumulators for fused CPU LM-head,
/// `log_sum_exp`, suppress-mask, and `top-K` (`Rules::Transformers`), avoiding
/// materialization of an `m x vocab` logits buffer.
pub(crate) struct BeamOffersPartial {
    pub(crate) max_v: Vec<f32>,
    pub(crate) sum_v: Vec<f32>,
    pub(crate) top: Vec<Vec<(usize, f32)>>,
}

#[inline(always)]
fn offer_topk(col: usize, v: f32, count: usize, best: &mut Vec<(usize, f32)>) {
    if v == f32::NEG_INFINITY || (best.len() == count && v <= best[count - 1].1) {
        return;
    }
    let at = best.partition_point(|(_, b)| *b >= v);
    best.insert(at, (col, v));
    best.truncate(count);
}

/// Computes per-row online `(max, exp_sum)` over ALL columns in `cols` and
/// `top-offered` over unsuppressed columns (`suppress[col] == 0`) directly from
/// L1d/L2 GEMM tiles, matching `beam::log_sum_exp` + `mask` + `beam::top`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_beam_offers_cols<W: Weight>(
    x: &[f32],
    m: usize,
    k: usize,
    w: &[W],
    cols: std::ops::Range<usize>,
    bias: Option<&[f32]>,
    suppress: &[u8],
    offered: usize,
) -> Option<BeamOffersPartial> {
    if m == 0 || cols.is_empty() || offered == 0 {
        return None;
    }
    let level = level();
    let (_, col_block) = tile_layout::<W>(level, k);
    const STACK_TILE: usize = 24 * 66;
    let mut stack_buf = [0.0f32; STACK_TILE];
    let mut heap_buf = Vec::new();
    let tile_buf: &mut [f32] = if m * col_block <= STACK_TILE {
        &mut stack_buf[..m * col_block]
    } else {
        heap_buf.resize(m * col_block, 0.0);
        &mut heap_buf
    };
    let mut max_v = vec![f32::NEG_INFINITY; m];
    let mut sum_v = vec![0.0f32; m];
    let mut top: Vec<Vec<(usize, f32)>> = (0..m).map(|_| Vec::with_capacity(offered + 1)).collect();

    let mut p_start = cols.start;
    while p_start < cols.end {
        let p_end = (p_start + col_block).min(cols.end);
        let p_len = p_end - p_start;
        let out_ptr = OutPtr(tile_buf.as_mut_ptr());
        let block_bias = bias.map(|b| &b[p_start..p_end]);
        let mut r0 = 0;
        while r0 < m {
            let r1 = (r0 + ROW_BLOCK).min(m);
            if W::WIDEN && (r1 - r0) > 4 && !level.widens_in_tile() {
                PANEL.with(|panel| {
                    let mut panel = panel.borrow_mut();
                    panel.resize(p_len * k, 0.0);
                    W::widen(&w[p_start * k..p_end * k], &mut panel);
                    // SAFETY: `tile_buf` has `m * p_len` elements and is private to this thread.
                    unsafe {
                        block(
                            level,
                            x,
                            k,
                            &panel[..],
                            p_len,
                            r0..r1,
                            0..p_len,
                            block_bias,
                            false,
                            out_ptr,
                        )
                    };
                });
            } else {
                // SAFETY: `tile_buf` has `m * p_len` elements; `w` slice covers `p_start..p_end`.
                unsafe {
                    block(
                        level,
                        x,
                        k,
                        &w[p_start * k..p_end * k],
                        p_len,
                        r0..r1,
                        0..p_len,
                        block_bias,
                        false,
                        out_ptr,
                    )
                };
            }
            r0 = r1;
        }
        let sup_tile = &suppress[p_start..p_end];
        for r in 0..m {
            let row = &tile_buf[r * p_len..(r + 1) * p_len];
            let tmax = super::activation::max(row);
            let tsum = super::activation::exp_sum(row, tmax);
            if sum_v[r] == 0.0 {
                max_v[r] = tmax;
                sum_v[r] = tsum;
            } else if tmax > max_v[r] {
                sum_v[r] = sum_v[r] * (max_v[r] - tmax).exp() + tsum;
                max_v[r] = tmax;
            } else {
                sum_v[r] += tsum * (tmax - max_v[r]).exp();
            }
            let best = &mut top[r];
            let floor = if best.len() == offered {
                best[offered - 1].1
            } else {
                f32::NEG_INFINITY
            };
            if tmax > floor || tmax.is_nan() || floor.is_nan() {
                for (j, (&v, &sup)) in row.iter().zip(sup_tile).enumerate() {
                    if sup == 0 {
                        offer_topk(p_start + j, v, offered, best);
                    }
                }
            }
        }
        p_start = p_end;
    }
    Some(BeamOffersPartial { max_v, sum_v, top })
}

/// Merges per-worker `BeamOffersPartial` records (in ascending column order)
/// into final per-beam `(token, log_prob)` offers.
pub(crate) fn merge_beam_offers(
    partials: Vec<Option<BeamOffersPartial>>,
    m: usize,
    offered: usize,
) -> Vec<Vec<(usize, f32)>> {
    let mut fm = vec![f32::NEG_INFINITY; m];
    let mut fs = vec![0.0f32; m];
    let mut out: Vec<Vec<(usize, f32)>> = (0..m).map(|_| Vec::with_capacity(offered + 1)).collect();
    for p in partials.into_iter().flatten() {
        for r in 0..m {
            let pm = p.max_v[r];
            let ps = p.sum_v[r];
            if ps > 0.0 {
                if fs[r] == 0.0 {
                    fm[r] = pm;
                    fs[r] = ps;
                } else if pm > fm[r] {
                    fs[r] = fs[r] * (fm[r] - pm).exp() + ps;
                    fm[r] = pm;
                } else {
                    fs[r] += ps * (pm - fm[r]).exp();
                }
            }
            let best = &mut out[r];
            for &(col, v) in &p.top[r] {
                offer_topk(col, v, offered, best);
            }
        }
    }
    for r in 0..m {
        let log_sum = fs[r].ln();
        let max = fm[r];
        for (_, logit) in &mut out[r] {
            *logit = (*logit - max) - log_sum;
        }
    }
    out
}

/// `matmul` into `out` (`m x n`), on the calling thread, for a task that
/// is itself one of many parallel tasks. Each value is the one `matmul`
/// gives: a value's sum does not depend on the tile around it.
pub fn matmul_into(x: &[f32], m: usize, k: usize, w: &[f32], n: usize, out: &mut [f32]) {
    let _product = crate::prof::product(crate::prof::Product::F32Into, n, k, m);
    assert!(x.len() >= m * k && w.len() >= n * k && out.len() >= m * n);
    // SAFETY: the block covers `out` exactly; the level was detected from the CPU.
    unsafe {
        block(
            level(),
            x,
            k,
            w,
            n,
            0..m,
            0..n,
            None,
            false,
            OutPtr(out.as_mut_ptr()),
        )
    };
}

/// `matmul_then` into `out` (`m x n`), on the calling thread, for a task that
/// is itself one of many parallel tasks. Each value is the one `matmul_then`
/// gives: a value's sum does not depend on the tile around it.
#[allow(clippy::too_many_arguments)]
pub fn matmul_into_then<W: Weight>(
    x: &[f32],
    m: usize,
    k: usize,
    w: &[W],
    n: usize,
    bias: Option<&[f32]>,
    relu: bool,
    out: &mut [f32],
) {
    let _product = crate::prof::product(W::PRODUCT, n, k, m);
    assert!(
        x.len() >= m * k
            && w.len() >= n * k
            && out.len() >= m * n
            && bias.is_none_or(|b| b.len() >= n)
    );
    if m == 0 || n == 0 {
        return;
    }
    // SAFETY: the block covers `out` exactly; the level was detected from the CPU.
    unsafe {
        block(
            level(),
            x,
            k,
            w,
            n,
            0..m,
            0..n,
            bias,
            relu,
            OutPtr(out.as_mut_ptr()),
        )
    };
}

/// `out[i][j] = sum_k x[i][k] * w[j][k]` where the weights come from
/// `widen(cols, panel)`, which writes rows `cols` of `w` as f32 into a
/// `cols.len() x k` panel. Each block widens its columns once, then runs
/// the f32 tiles with optional `bias` and ReLU; for int8 storage with f32 math.
pub fn matmul_widened(
    x: &[f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    relu: bool,
    widen: impl Fn(std::ops::Range<usize>, &mut [f32]) + Sync,
) -> Buf {
    let _product = crate::prof::product(crate::prof::Product::Q8Widened, n, k, m);
    assert!(x.len() >= m * k && bias.is_none_or(|b| b.len() >= n));
    if m == 0 || n == 0 {
        return Buf::scratch(0);
    }
    let mut out = Buf::scratch(m * n);
    let level = level();
    let (tile_c, col_block) = tile_layout::<f32>(level, k);
    let (row_blocks, col_blocks) = block_counts(m, n, k, tile_c, col_block);
    let ptr = OutPtr(out.as_mut_ptr());
    team::for_each(row_blocks * col_blocks, |task| {
        let (rows, cols) = block_span(task, row_blocks, col_blocks, m, n, tile_c);
        PANEL.with(|panel| {
            let mut panel = panel.borrow_mut();
            let mut p_start = cols.start;
            while p_start < cols.end {
                let p_end = (p_start + col_block).min(cols.end);
                let panel_cols = p_start..p_end;
                panel.resize(panel_cols.len() * k, 0.0);
                widen(panel_cols.clone(), &mut panel);
                let shifted = OutPtr(ptr.get().wrapping_add(panel_cols.start));
                let block_bias = bias.map(|b| &b[panel_cols.start..panel_cols.end]);
                // SAFETY: the panel holds this block's columns from 0, so the output
                // pointer moves to the block's first column; the block belongs to
                // this task only; the level was detected from the CPU.
                unsafe {
                    block(
                        level,
                        x,
                        k,
                        &panel[..],
                        n,
                        rows.clone(),
                        0..panel_cols.len(),
                        block_bias,
                        relu,
                        shifted,
                    )
                };
                p_start = p_end;
            }
        });
    });
    out
}

fn block_counts(m: usize, n: usize, k: usize, tile_c: usize, col_block: usize) -> (usize, usize) {
    let row_blocks = m.div_ceil(ROW_BLOCK);
    let col_tiles = n.div_ceil(tile_c);
    let base_cols = n.div_ceil(col_block);
    let threads = team::threads().max(1);
    let hetero = team::is_heterogeneous();
    // Heterogeneous teams (e.g. Intel P+E, Apple M5 Super+Performance, ARM big.LITTLE)
    // keep >= 4 waves in the queue so fast cores dynamically steal work from slower cores.
    let min_waves = if hetero { 4 } else { 1 };
    let col_blocks = if threads == 1 {
        1
    } else if row_blocks == 1 {
        let max_by_work = (m * n * k / MIN_COL_WORK).max(1);
        let limit = col_tiles.min(max_by_work);
        if hetero {
            base_cols
                .max(min_waves * threads)
                .min(8 * threads)
                .min(limit)
        } else if base_cols <= 6 * threads {
            let waves = (base_cols + threads / 2) / threads;
            (waves.max(1) * threads).min(limit)
        } else {
            // Keep fine-grained dynamic load balancing (up to 16 waves) while capping
            // ultra-wide vocabularies (e.g. 151,936 -> 2,374 panels).
            base_cols.min(16 * threads).min(col_tiles)
        }
    } else if row_blocks * base_cols < min_waves * threads {
        let max_by_work = (m * n * k / MIN_COL_WORK).max(1);
        (min_waves * threads)
            .div_ceil(row_blocks)
            .min(col_tiles)
            .min(max_by_work.div_ceil(row_blocks).max(1))
    } else {
        base_cols.min(col_tiles)
    };
    (row_blocks, col_blocks.max(1))
}

fn block_span(
    task: usize,
    row_blocks: usize,
    col_blocks: usize,
    m: usize,
    n: usize,
    tile_c: usize,
) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    let row = task / col_blocks;
    let col = task % col_blocks;
    let rows = if row_blocks == 1 {
        0..m
    } else {
        let row_tiles = m.div_ceil(4);
        let start = (row * row_tiles / row_blocks) * 4;
        let end = (((row + 1) * row_tiles / row_blocks) * 4).min(m);
        start..end
    };
    let col_tiles = n.div_ceil(tile_c);
    let col_start = (col * col_tiles / col_blocks) * tile_c;
    let col_end = (((col + 1) * col_tiles / col_blocks) * tile_c).min(n);
    (rows, col_start..col_end)
}

/// On the calling thread.
#[allow(clippy::too_many_arguments)]
unsafe fn block<W: Weight>(
    level: Level,
    x: &[f32],
    k: usize,
    w: &[W],
    n: usize,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    bias: Option<&[f32]>,
    relu: bool,
    out: OutPtr,
) {
    match level {
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => avx512::block(x, k, w, n, rows, cols, bias, relu, out.0),
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => avx2::block(x, k, w, n, rows, cols, bias, relu, out.0),
        #[cfg(target_arch = "aarch64")]
        Level::Neon => neon::block(x, k, w, n, rows, cols, bias, relu, out.0),
        Level::Scalar => {
            for i in rows {
                for j in cols.clone() {
                    let mut total = dot_scalar(&x[i * k..(i + 1) * k], &w[j * k..(j + 1) * k]);
                    if let Some(bias) = bias {
                        total += bias[j];
                    }
                    if relu {
                        total = total.max(0.0);
                    }
                    *out.0.add(i * n + j) = total;
                }
            }
        }
    }
}

fn dot_scalar<W: Weight>(a: &[f32], b: &[W]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for ((lane, xv), yv) in lanes.iter_mut().zip(x).zip(y) {
            *lane += xv * yv.to_f32();
        }
    }
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y.to_f32()).sum();
    lanes.iter().sum::<f32>() + tail
}

#[cfg(target_arch = "x86_64")]
pub(super) use avx2::{hsum as avx2_hsum, hsum4 as avx2_hsum4};
#[cfg(target_arch = "x86_64")]
pub(super) use avx512::hsum4 as avx512_hsum4;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! dispatch_rc {
    ($tile:ident, $W:ty, $r:expr, $c:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr, $a4:expr, $a5:expr, $a6:expr; [$(($R:literal, $C:literal)),+]) => {
        match ($r, $c) {
            $(($R, $C) => $tile::<$R, $C, $W>($a0, $a1, $a2, $a3, $a4, $a5, $a6),)+
            _ => $tile::<1, 1, $W>($a0, $a1, $a2, $a3, $a4, $a5, $a6),
        }
    };
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! by_rows {
    ($tile:ident :: < $V:literal, $FIRST:ident >, $r:expr, $args:tt; [$($R:literal),+]) => {
        match $r {
            $($R => $tile::<$V, $R, $FIRST> $args,)+
            _ => $tile::<$V, 1, $FIRST> $args,
        }
    };
    ($tile:ident :: < $FIRST:ident >, $r:expr, $args:tt; [$($R:literal),+]) => {
        match $r {
            $($R => $tile::<$R, $FIRST> $args,)+
            _ => $tile::<1, $FIRST> $args,
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::Weight;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn block<W: Weight>(
        x: &[f32],
        k: usize,
        w: &[W],
        n: usize,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        relu: bool,
        out: *mut f32,
    ) {
        let max_c = if k.is_multiple_of(W::ALIAS_K) { 3 } else { 4 };
        let mut i = rows.start;
        while i < rows.end {
            let r = if max_c == 4 {
                match rows.end - i {
                    left @ 1..=6 => left,
                    7 | 8 => 4,
                    9 => 5,
                    _ => 6,
                }
            } else {
                match rows.end - i {
                    left @ (1..=3 | 5) => left,
                    _ => 4,
                }
            };
            let mut j = cols.start;
            while j < cols.end {
                let c = (cols.end - j).min(max_c);
                let (xp, wp, bp, op) = (
                    x.as_ptr().add(i * k),
                    w.as_ptr().add(j * k),
                    bias.map(|b| b.as_ptr().add(j)),
                    out.add(i * n + j),
                );
                dispatch_rc!(tile, W, r, c, xp, wp, k, op, n, bp, relu; [
                    (6,4),(6,3),(6,2),(6,1),(5,4),(5,3),(5,2),(5,1),(4,4),(4,3),(4,2),(4,1),
                    (3,4),(3,3),(3,2),(3,1),(2,4),(2,3),(2,2),(2,1),(1,4),(1,3),(1,2)
                ]);
                j += c;
            }
            i += r;
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(crate) unsafe fn hsum4(a0: __m512, a1: __m512, a2: __m512, a3: __m512) -> __m128 {
        let sum01 = _mm512_add_ps(
            _mm512_shuffle_f32x4::<0x44>(a0, a1),
            _mm512_shuffle_f32x4::<0xEE>(a0, a1),
        );
        let sum23 = _mm512_add_ps(
            _mm512_shuffle_f32x4::<0x44>(a2, a3),
            _mm512_shuffle_f32x4::<0xEE>(a2, a3),
        );
        let q = _mm512_add_ps(
            _mm512_shuffle_f32x4::<0x88>(sum01, sum23),
            _mm512_shuffle_f32x4::<0xDD>(sum01, sum23),
        );
        let q_lo = _mm512_castps512_ps256(q);
        let q_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(q)));
        let s = _mm256_add_ps(
            _mm256_unpacklo_ps(q_lo, q_hi),
            _mm256_unpackhi_ps(q_lo, q_hi),
        );
        let (s_lo, s_hi) = (_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
        _mm_add_ps(_mm_unpacklo_ps(s_lo, s_hi), _mm_unpackhi_ps(s_lo, s_hi))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma,f16c")]
    #[allow(clippy::needless_range_loop)]
    unsafe fn tile<const R: usize, const C: usize, W: Weight>(
        x: *const f32,
        w: *const W,
        k: usize,
        out: *mut f32,
        n: usize,
        bias: Option<*const f32>,
        relu: bool,
    ) {
        let mut acc = [[_mm512_setzero_ps(); C]; R];
        let mut kk = 0;
        macro_rules! step16 {
            ($off:expr) => {{
                let wv = std::array::from_fn::<_, C, _>(|c| W::load16(w.add(c * k + $off)));
                for (r, row) in acc.iter_mut().enumerate() {
                    let xv = _mm512_loadu_ps(x.add(r * k + $off));
                    for (c, a) in row.iter_mut().enumerate() {
                        *a = _mm512_fmadd_ps(xv, wv[c], *a);
                    }
                }
            }};
        }
        while kk + 32 <= k {
            step16!(kk);
            step16!(kk + 16);
            kk += 32;
        }
        if kk + 16 <= k {
            step16!(kk);
            kk += 16;
        }
        if kk < k {
            let mask: __mmask16 = (1u32 << (k - kk)) as u16 - 1;
            let wv = std::array::from_fn::<_, C, _>(|c| W::load16_masked(w.add(c * k + kk), mask));
            for (r, row) in acc.iter_mut().enumerate() {
                let xv = _mm512_maskz_loadu_ps(mask, x.add(r * k + kk));
                for (c, a) in row.iter_mut().enumerate() {
                    *a = _mm512_fmadd_ps(xv, wv[c], *a);
                }
            }
        }
        if C == 4 || C == 3 {
            let bv = bias.map(|b| {
                if C == 4 {
                    _mm_loadu_ps(b)
                } else {
                    _mm_setr_ps(*b, *b.add(1), *b.add(2), 0.0)
                }
            });
            let (zero, z512) = (_mm_setzero_ps(), _mm512_setzero_ps());
            for (r, row) in acc.iter().enumerate() {
                let mut sum = hsum4(row[0], row[1], row[2], if C == 4 { row[3] } else { z512 });
                if let Some(bv) = bv {
                    sum = _mm_add_ps(sum, bv);
                }
                if relu {
                    sum = _mm_max_ps(sum, zero);
                }
                let dst = out.add(r * n);
                if C == 4 {
                    _mm_storeu_ps(dst, sum);
                } else {
                    std::ptr::write_unaligned(
                        dst.cast::<i64>(),
                        _mm_cvtsi128_si64(_mm_castps_si128(sum)),
                    );
                    *dst.add(2) = _mm_cvtss_f32(_mm_movehl_ps(sum, sum));
                }
            }
            return;
        }
        let b = std::array::from_fn::<f32, C, _>(|c| bias.map_or(0.0, |p| *p.add(c)));
        for (r, row) in acc.iter().enumerate() {
            for (c, a) in row.iter().enumerate() {
                let mut v = _mm512_reduce_add_ps(*a);
                if bias.is_some() {
                    v += b[c];
                }
                if relu {
                    v = v.max(0.0);
                }
                *out.add(r * n + c) = v;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::Weight;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn five_rows<W: Weight>(
        x: &[f32],
        k: usize,
        w: &[W],
        n: usize,
        cols: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        relu: bool,
        out: *mut f32,
    ) {
        for column in cols.clone().step_by(2) {
            let (weights, dst) = (w.as_ptr().add(column * k), out.add(column));
            let bp = bias.map(|b| b.as_ptr().add(column));
            if column + 1 < cols.end {
                tile::<5, 2, W>(x.as_ptr(), weights, k, dst, n, bp, relu);
            } else {
                tile::<5, 1, W>(x.as_ptr(), weights, k, dst, n, bp, relu);
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn block<W: Weight>(
        x: &[f32],
        k: usize,
        w: &[W],
        n: usize,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        relu: bool,
        out: *mut f32,
    ) {
        let mut i = rows.start;
        while i < rows.end {
            let r = (rows.end - i).min(4);
            let mut j = cols.start;
            while j < cols.end {
                let c = (cols.end - j).min(3);
                let (xp, wp, bp, op) = (
                    x.as_ptr().add(i * k),
                    w.as_ptr().add(j * k),
                    bias.map(|b| b.as_ptr().add(j)),
                    out.add(i * n + j),
                );
                dispatch_rc!(tile, W, r, c, xp, wp, k, op, n, bp, relu; [
                    (4,3),(4,2),(4,1),(3,3),(3,2),(3,1),(2,3),(2,2),(2,1),(1,3),(1,2)
                ]);
                j += c;
            }
            i += r;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn hsum(v: __m256) -> f32 {
        let pair = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let quad = _mm_add_ps(pair, _mm_movehl_ps(pair, pair));
        _mm_cvtss_f32(_mm_add_ss(quad, _mm_shuffle_ps(quad, quad, 1)))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn hsum4(a0: __m256, a1: __m256, a2: __m256, a3: __m256) -> __m128 {
        macro_rules! fold {
            ($v:expr) => {
                _mm_add_ps(_mm256_castps256_ps128($v), _mm256_extractf128_ps::<1>($v))
            };
        }
        let (v0, v1, v2, v3) = (fold!(a0), fold!(a1), fold!(a2), fold!(a3));
        let s01 = _mm_add_ps(_mm_unpacklo_ps(v0, v1), _mm_unpackhi_ps(v0, v1));
        let s23 = _mm_add_ps(_mm_unpacklo_ps(v2, v3), _mm_unpackhi_ps(v2, v3));
        _mm_add_ps(_mm_movelh_ps(s01, s23), _mm_movehl_ps(s23, s01))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::needless_range_loop)]
    unsafe fn tile<const R: usize, const C: usize, W: Weight>(
        x: *const f32,
        w: *const W,
        k: usize,
        out: *mut f32,
        n: usize,
        bias: Option<*const f32>,
        relu: bool,
    ) {
        let mut acc = [[_mm256_setzero_ps(); C]; R];
        let mut kk = 0;
        while kk + 8 <= k {
            let wv = std::array::from_fn::<_, C, _>(|c| W::load8(w.add(c * k + kk)));
            for (r, row) in acc.iter_mut().enumerate() {
                let xv = _mm256_loadu_ps(x.add(r * k + kk));
                for (c, a) in row.iter_mut().enumerate() {
                    *a = _mm256_fmadd_ps(xv, wv[c], *a);
                }
            }
            kk += 8;
        }
        if kk == k && C == 3 {
            let bv = bias.map(|b| _mm_setr_ps(*b, *b.add(1), *b.add(2), 0.0));
            let (zero, z256) = (_mm_setzero_ps(), _mm256_setzero_ps());
            for r in 0..R {
                let mut sum = hsum4(acc[r][0], acc[r][1], acc[r][2], z256);
                if let Some(bv) = bv {
                    sum = _mm_add_ps(sum, bv);
                }
                if relu {
                    sum = _mm_max_ps(sum, zero);
                }
                let dst = out.add(r * n);
                std::ptr::write_unaligned(
                    dst.cast::<i64>(),
                    _mm_cvtsi128_si64(_mm_castps_si128(sum)),
                );
                *dst.add(2) = _mm_cvtss_f32(_mm_movehl_ps(sum, sum));
            }
            return;
        }
        for r in 0..R {
            for c in 0..C {
                let mut total = hsum(acc[r][c]);
                for t in kk..k {
                    total += *x.add(r * k + t) * (*w.add(c * k + t)).to_f32();
                }
                if let Some(bias) = bias {
                    total += *bias.add(c);
                }
                if relu {
                    total = total.max(0.0);
                }
                *out.add(r * n + c) = total;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Weight;
    use std::arch::aarch64::*;

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn block<W: Weight>(
        x: &[f32],
        k: usize,
        w: &[W],
        n: usize,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        bias: Option<&[f32]>,
        relu: bool,
        out: *mut f32,
    ) {
        let mut i = rows.start;
        while i < rows.end {
            let r = match rows.end - i {
                left @ 1..=5 => left,
                6 => 3,
                7 | 8 => 4,
                9 => 5,
                _ => 4,
            };
            let mut j = cols.start;
            while j < cols.end {
                let c = (cols.end - j).min(4);
                let (xp, wp, bp, op) = (
                    x.as_ptr().add(i * k),
                    w.as_ptr().add(j * k),
                    bias.map(|b| b.as_ptr().add(j)),
                    out.add(i * n + j),
                );
                dispatch_rc!(tile, W, r, c, xp, wp, k, op, n, bp, relu; [
                    (5,4),(5,3),(5,2),(5,1),(4,4),(4,3),(4,2),(4,1),
                    (3,4),(3,3),(3,2),(3,1),(2,4),(2,3),(2,2),(2,1),(1,4),(1,3),(1,2)
                ]);
                j += c;
            }
            i += r;
        }
    }

    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    unsafe fn tile<const R: usize, const C: usize, W: Weight>(
        x: *const f32,
        w: *const W,
        k: usize,
        out: *mut f32,
        n: usize,
        bias: Option<*const f32>,
        relu: bool,
    ) {
        let mut acc = [[vdupq_n_f32(0.0); C]; R];
        let mut kk = 0;
        while kk + 8 <= k {
            let wv = std::array::from_fn::<_, C, _>(|c| W::load8_neon(w.add(c * k + kk)));
            for (r, row) in acc.iter_mut().enumerate() {
                let xv0 = vld1q_f32(x.add(r * k + kk));
                let xv1 = vld1q_f32(x.add(r * k + kk + 4));
                for (c, a) in row.iter_mut().enumerate() {
                    *a = vfmaq_f32(*a, xv0, wv[c].0);
                    *a = vfmaq_f32(*a, xv1, wv[c].1);
                }
            }
            kk += 8;
        }
        if kk + 4 <= k {
            let wv = std::array::from_fn::<_, C, _>(|c| W::load4(w.add(c * k + kk)));
            for (r, row) in acc.iter_mut().enumerate() {
                let xv = vld1q_f32(x.add(r * k + kk));
                for (c, a) in row.iter_mut().enumerate() {
                    *a = vfmaq_f32(*a, xv, wv[c]);
                }
            }
            kk += 4;
        }
        if kk == k && C == 4 {
            let bv = bias.map(|b| vld1q_f32(b));
            let zero = vdupq_n_f32(0.0);
            for r in 0..R {
                let mut sum = vpaddq_f32(
                    vpaddq_f32(acc[r][0], acc[r][1]),
                    vpaddq_f32(acc[r][2], acc[r][3]),
                );
                if let Some(bv) = bv {
                    sum = vaddq_f32(sum, bv);
                }
                if relu {
                    sum = vmaxnmq_f32(sum, zero);
                }
                vst1q_f32(out.add(r * n), sum);
            }
            return;
        }
        for r in 0..R {
            for c in 0..C {
                let mut total = vaddvq_f32(acc[r][c]);
                for t in kk..k {
                    total += *x.add(r * k + t) * (*w.add(c * k + t)).to_f32();
                }
                if let Some(bias) = bias {
                    total += *bias.add(c);
                }
                if relu {
                    total = total.max(0.0);
                }
                *out.add(r * n + c) = total;
            }
        }
    }
}

/// K-block length for `matmul_nn_into` so each `k_blk x n` slice of `w`
/// stays within ~16 KB (L1d resident across all row tiles and column strips).
fn nn_k_block(n: usize) -> usize {
    (4096 / n.max(1)).clamp(32, 256)
}

/// `out = x * w` (m x n) for row-major `x` (m x k) and `w` (k x n), on the
/// calling thread, for a task that is itself one of many parallel tasks:
/// every output row is a sum of `w` rows scaled by `x` values. The tiles
/// broadcast one `x` value and add it times a strip of a `w` row to 6 x 32
/// (AVX-512) or 6 x 16 (AVX2) accumulators, so a short `k` (an attention
/// head) costs no horizontal sums. Long `k` (`scores * V`) is K-blocked so
/// each slice of `w` stays hot in L1d while keeping exact `0..k` FMA order.
pub fn matmul_nn_into(x: &[f32], m: usize, k: usize, w: &[f32], n: usize, out: &mut [f32]) {
    let _product = crate::prof::product(crate::prof::Product::F32Broadcast, n, k, m);
    assert!(x.len() >= m * k && w.len() >= k * n && out.len() >= m * n);
    if m == 0 || n == 0 {
        return;
    }
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the block covers `out` exactly; the level was detected from the CPU.
        Level::Avx512 => unsafe { nn_avx512::block(x, k, w, n, 0..m, 0..n, out.as_mut_ptr()) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as above.
        Level::Avx2 => unsafe { nn_avx2::block(x, k, w, n, 0..m, 0..n, out.as_mut_ptr()) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: as above; NEON is part of every arm64 CPU.
        Level::Neon => unsafe { nn_neon::block(x, k, w, n, m, out.as_mut_ptr()) },
        Level::Scalar => {
            for (i, row) in out.chunks_exact_mut(n).take(m).enumerate() {
                row.fill(0.0);
                for e in 0..k {
                    let a = x[i * k + e];
                    for (o, w) in row.iter_mut().zip(&w[e * n..(e + 1) * n]) {
                        *o += a * w;
                    }
                }
            }
        }
    }
}

/// Columns of one strip of `matmul_nn_strips_into` on this CPU, or `0` on scalar.
///
/// Matches each SIMD level's register tile width so every strip row is read
/// sequentially with zero skipped bytes: 32 floats (128 B, 2 x86 lines) on
/// AVX-512, 16 floats (64 B, 1 x86 line / half an Apple Silicon line) on
/// AVX2 and NEON.
pub fn nn_strip_cols() -> usize {
    match level() {
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => 32,
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => 16,
        #[cfg(target_arch = "aarch64")]
        Level::Neon => 16,
        Level::Scalar => 0,
    }
}

/// `matmul_nn_into` for weights in strips of `S = nn_strip_cols()` columns:
/// strip `s` holds columns `s * S..` of the `k` weight rows, one row after
/// the other (`[strip][k][S]`; the last strip can have fewer columns, and its
/// other places are not read). A tile then reads one contiguous run of bytes.
/// With `k x n` weights a tile reads `k` runs that are `n` values apart, and
/// keys that are in no cache came 1.5 times slower that way: the
/// cross-attention of a Whisper decoder step, after the token table went
/// through the caches. Each value is the one `matmul_nn_into` gives.
/// Only when `nn_strip_cols() > 0`.
pub fn matmul_nn_strips_into(x: &[f32], m: usize, k: usize, w: &[f32], n: usize, out: &mut [f32]) {
    let _product = crate::prof::product(crate::prof::Product::F32Broadcast, n, k, m);
    let strip = nn_strip_cols();
    assert!(strip > 0, "this CPU has no kernel for weights in strips");
    assert!(x.len() >= m * k && w.len() >= n.div_ceil(strip) * k * strip);
    assert!(out.len() >= m * n);
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the asserts keep every access inside the three buffers; level was detected from the CPU.
        Level::Avx512 => unsafe {
            nn_avx512::strips(x.as_ptr(), m, k, w.as_ptr(), n, out.as_mut_ptr());
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as above.
        Level::Avx2 => unsafe {
            nn_avx2::strips(x.as_ptr(), m, k, w.as_ptr(), n, out.as_mut_ptr());
        },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: as above; NEON is part of every arm64 CPU.
        Level::Neon => unsafe {
            nn_neon::strips(x.as_ptr(), m, k, w.as_ptr(), n, out.as_mut_ptr());
        },
        Level::Scalar => unreachable!("nn_strip_cols is 0 for Scalar"),
    }
}

#[cfg(target_arch = "x86_64")]
mod nn_avx512 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512vl,fma")]
    pub unsafe fn block(
        x: &[f32],
        k: usize,
        w: &[f32],
        n: usize,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        out: *mut f32,
    ) {
        // AVX-512 consumes up to 64 columns in one pass (`full_cols::<4>`), so
        // only K-block when `cols > 64` (multi-strip pass) and for `rows == 1`
        // only when `cols > 512`, avoiding extra `out` reload/store traffic.
        let k_blk = super::nn_k_block(cols.len());
        if k > k_blk && cols.len() > 64 && !(rows.len() == 1 && cols.len() <= 512) {
            let mut e0 = 0;
            while e0 < k {
                let e1 = (e0 + k_blk).min(k);
                if e0 == 0 {
                    panel::<true>(x, k, e0..e1, w, n, rows.clone(), cols.clone(), out);
                } else {
                    panel::<false>(x, k, e0..e1, w, n, rows.clone(), cols.clone(), out);
                }
                e0 = e1;
            }
        } else {
            panel::<true>(x, k, 0..k, w, n, rows, cols, out);
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn panel<const FIRST: bool>(
        x: &[f32],
        k: usize,
        es: std::ops::Range<usize>,
        w: &[f32],
        n: usize,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        out: *mut f32,
    ) {
        let k_len = es.len();
        let x = x.as_ptr().add(es.start);
        let w = w.as_ptr().add(es.start * n + cols.start);
        let c = cols.len();
        if rows.len() == 1 {
            m1::<FIRST>(
                x.add(rows.start * k),
                k_len,
                w,
                n,
                c,
                out.add(rows.start * n + cols.start),
            );
            return;
        }
        let mut i = rows.start;
        let max_r = if c >= 64 { 6 } else { 12 };
        while i < rows.end {
            let r = (rows.end - i).min(max_r);
            let (xr, o) = (x.add(i * k), out.add(i * n + cols.start));
            if r == 1 {
                m1::<FIRST>(xr, k_len, w, n, c, o);
                i += 1;
                continue;
            }
            let mut j = 0;
            if c >= 64 {
                while j + 64 <= c {
                    by_rows!(full_cols::<4, FIRST>, r, (xr, k, k_len, w.add(j), n, o.add(j), n); [6,5,4,3,2]);
                    j += 64;
                }
            }
            if j < c {
                columns::<FIRST>(r, xr, k, k_len, w.add(j), n, c - j, o.add(j), n);
            }
            i += r;
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,fma")]
    pub unsafe fn strips(
        x: *const f32,
        m: usize,
        k: usize,
        w: *const f32,
        n: usize,
        out: *mut f32,
    ) {
        const FIRST: bool = true;
        if m == 1 {
            let mut j = 0;
            while j + 32 <= n {
                m1_chunk::<2, true>(x, k, w.add(j * k), 32, out.add(j));
                j += 32;
            }
            if j < n {
                columns::<true>(1, x, k, k, w.add(j * k), 32, n - j, out.add(j), n);
            }
            return;
        }
        let mut col = 0;
        while col + 64 <= n {
            let strip = w.add(col * k);
            for row in (0..m).step_by(6) {
                let rows = (m - row).min(6);
                let queries = x.add(row * k);
                let scores = out.add(row * n + col);
                by_rows!(full_two_strips::<FIRST>, rows, (queries, k, k, strip, scores, n); [6,5,4,3,2]);
            }
            col += 64;
        }
        while col < n {
            for row in (0..m).step_by(12) {
                let rows = (m - row).min(12);
                columns::<true>(
                    rows,
                    x.add(row * k),
                    k,
                    k,
                    w.add(col * k),
                    32,
                    (n - col).min(32),
                    out.add(row * n + col),
                    n,
                );
            }
            col += 32;
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,fma")]
    unsafe fn m1<const FIRST: bool>(
        x: *const f32,
        k_len: usize,
        w: *const f32,
        stride: usize,
        c: usize,
        out: *mut f32,
    ) {
        let mut j = 0;
        while j + 128 <= c {
            m1_chunk::<8, FIRST>(x, k_len, w.add(j), stride, out.add(j));
            j += 128;
        }
        if j + 64 <= c {
            m1_chunk::<4, FIRST>(x, k_len, w.add(j), stride, out.add(j));
            j += 64;
        }
        if j + 32 <= c {
            m1_chunk::<2, FIRST>(x, k_len, w.add(j), stride, out.add(j));
            j += 32;
        }
        if j + 16 <= c {
            m1_chunk::<1, FIRST>(x, k_len, w.add(j), stride, out.add(j));
            j += 16;
        }
        if j < c {
            columns::<FIRST>(1, x, 1, k_len, w.add(j), stride, c - j, out.add(j), 1);
        }
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::needless_range_loop)]
    unsafe fn m1_chunk<const V: usize, const FIRST: bool>(
        x: *const f32,
        k_len: usize,
        w: *const f32,
        stride: usize,
        out: *mut f32,
    ) {
        let mut acc = if FIRST {
            [_mm512_setzero_ps(); V]
        } else {
            std::array::from_fn(|v| _mm512_loadu_ps(out.add(v * 16)))
        };
        let mut e = 0;
        while e + 4 <= k_len {
            let a0 = _mm512_set1_ps(*x.add(e));
            let a1 = _mm512_set1_ps(*x.add(e + 1));
            let a2 = _mm512_set1_ps(*x.add(e + 2));
            let a3 = _mm512_set1_ps(*x.add(e + 3));
            let w0 = w.add(e * stride);
            let w1 = w0.add(stride);
            let w2 = w1.add(stride);
            let w3 = w2.add(stride);
            for v in 0..V {
                acc[v] = _mm512_fmadd_ps(a0, _mm512_loadu_ps(w0.add(v * 16)), acc[v]);
            }
            for v in 0..V {
                acc[v] = _mm512_fmadd_ps(a1, _mm512_loadu_ps(w1.add(v * 16)), acc[v]);
            }
            for v in 0..V {
                acc[v] = _mm512_fmadd_ps(a2, _mm512_loadu_ps(w2.add(v * 16)), acc[v]);
            }
            for v in 0..V {
                acc[v] = _mm512_fmadd_ps(a3, _mm512_loadu_ps(w3.add(v * 16)), acc[v]);
            }
            e += 4;
        }
        while e < k_len {
            let a = _mm512_set1_ps(*x.add(e));
            let we = w.add(e * stride);
            for v in 0..V {
                acc[v] = _mm512_fmadd_ps(a, _mm512_loadu_ps(we.add(v * 16)), acc[v]);
            }
            e += 1;
        }
        for v in 0..V {
            _mm512_storeu_ps(out.add(v * 16), acc[v]);
        }
    }

    #[target_feature(enable = "avx512f,avx512vl,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn columns<const FIRST: bool>(
        r: usize,
        x: *const f32,
        x_stride: usize,
        k_len: usize,
        w: *const f32,
        stride: usize,
        c: usize,
        out: *mut f32,
        n: usize,
    ) {
        let mut j = 0;
        while j < c {
            let part = match c - j {
                left @ (1..=16 | 25..=32) => left,
                17..=24 => 16,
                _ => 32,
            };
            let (w, o) = (w.add(j), out.add(j));
            match part {
                32 => {
                    by_rows!(full_cols::<2, FIRST>, r, (x, x_stride, k_len, w, stride, o, n); [12,11,10,9,8,7,6,5,4,3,2])
                }
                17..=31 => {
                    by_rows!(pair::<FIRST>, r, (x, x_stride, k_len, w, stride, part, o, n); [12,11,10,9,8,7,6,5,4,3,2])
                }
                9..=16 => {
                    by_rows!(single::<FIRST>, r, (x, x_stride, k_len, w, stride, part, o, n); [12,11,10,9,8,7,6,5,4,3,2])
                }
                _ => {
                    by_rows!(half::<FIRST>, r, (x, x_stride, k_len, w, stride, part, o, n); [12,11,10,9,8,7,6,5,4,3,2])
                }
            }
            j += part;
        }
    }

    /// Two adjacent 32-column strips (`64` columns = 4 ZMMs) for `R <= 6`: keeps
    /// `6 * 4 + 4 + 1 = 29 <= 32` ZMMs (`25` for `R = 5`), zero spills, bit-exact `0..k_len` order.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
    unsafe fn full_two_strips<const R: usize, const FIRST: bool>(
        x: *const f32,
        x_stride: usize,
        k_len: usize,
        w: *const f32,
        out: *mut f32,
        n: usize,
    ) {
        let mut acc = if FIRST {
            [[_mm512_setzero_ps(); 4]; R]
        } else {
            std::array::from_fn(|r| {
                let o = out.add(r * n);
                std::array::from_fn(|v| _mm512_loadu_ps(o.add(v * 16)))
            })
        };
        let w1 = w.add(32 * k_len);
        macro_rules! step {
            ($e:expr) => {{
                let row0 = w.add($e * 32);
                let row1 = w1.add($e * 32);
                let b0 = _mm512_loadu_ps(row0);
                let b1 = _mm512_loadu_ps(row0.add(16));
                let b2 = _mm512_loadu_ps(row1);
                let b3 = _mm512_loadu_ps(row1.add(16));
                for r in 0..R {
                    let a = _mm512_set1_ps(*x.add(r * x_stride + $e));
                    acc[r][0] = _mm512_fmadd_ps(a, b0, acc[r][0]);
                    acc[r][1] = _mm512_fmadd_ps(a, b1, acc[r][1]);
                    acc[r][2] = _mm512_fmadd_ps(a, b2, acc[r][2]);
                    acc[r][3] = _mm512_fmadd_ps(a, b3, acc[r][3]);
                }
            }};
        }
        let mut e = 0;
        while e + 4 <= k_len {
            step!(e);
            step!(e + 1);
            step!(e + 2);
            step!(e + 3);
            e += 4;
        }
        while e < k_len {
            step!(e);
            e += 1;
        }
        for r in 0..R {
            let o = out.add(r * n);
            for v in 0..4 {
                _mm512_storeu_ps(o.add(v * 16), acc[r][v]);
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
    unsafe fn full_cols<const V: usize, const R: usize, const FIRST: bool>(
        x: *const f32,
        x_stride: usize,
        k_len: usize,
        w: *const f32,
        stride: usize,
        out: *mut f32,
        n: usize,
    ) {
        let mut acc = if FIRST {
            [[_mm512_setzero_ps(); V]; R]
        } else {
            std::array::from_fn(|r| {
                let o = out.add(r * n);
                std::array::from_fn(|v| _mm512_loadu_ps(o.add(v * 16)))
            })
        };
        macro_rules! step {
            ($e:expr) => {{
                let row = w.add($e * stride);
                let b = std::array::from_fn::<_, V, _>(|v| _mm512_loadu_ps(row.add(v * 16)));
                for r in 0..R {
                    let a = _mm512_set1_ps(*x.add(r * x_stride + $e));
                    for v in 0..V {
                        acc[r][v] = _mm512_fmadd_ps(a, b[v], acc[r][v]);
                    }
                }
            }};
        }
        let mut e = 0;
        while e + 4 <= k_len {
            step!(e);
            step!(e + 1);
            step!(e + 2);
            step!(e + 3);
            e += 4;
        }
        while e < k_len {
            step!(e);
            e += 1;
        }
        for r in 0..R {
            let o = out.add(r * n);
            for v in 0..V {
                _mm512_storeu_ps(o.add(v * 16), acc[r][v]);
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
    unsafe fn pair<const R: usize, const FIRST: bool>(
        x: *const f32,
        x_stride: usize,
        k_len: usize,
        w: *const f32,
        stride: usize,
        c: usize,
        out: *mut f32,
        n: usize,
    ) {
        let mask_hi: __mmask16 = ((1u32 << (c - 16)) - 1) as u16;
        let (mut lo, mut hi) = if FIRST {
            ([_mm512_setzero_ps(); R], [_mm512_setzero_ps(); R])
        } else {
            (
                std::array::from_fn(|r| _mm512_loadu_ps(out.add(r * n))),
                std::array::from_fn(|r| _mm512_maskz_loadu_ps(mask_hi, out.add(r * n + 16))),
            )
        };
        for e in 0..k_len {
            let row = w.add(e * stride);
            let (b0, b1) = (
                _mm512_loadu_ps(row),
                _mm512_maskz_loadu_ps(mask_hi, row.add(16)),
            );
            for r in 0..R {
                let a = _mm512_set1_ps(*x.add(r * x_stride + e));
                lo[r] = _mm512_fmadd_ps(a, b0, lo[r]);
                hi[r] = _mm512_fmadd_ps(a, b1, hi[r]);
            }
        }
        for r in 0..R {
            let o = out.add(r * n);
            _mm512_storeu_ps(o, lo[r]);
            _mm512_mask_storeu_ps(o.add(16), mask_hi, hi[r]);
        }
    }

    macro_rules! narrow {
        ($name:ident, $mask:ty, $zero:ident, $load:ident, $set1:ident, $fmadd:ident, $store:ident) => {
            #[target_feature(enable = "avx512f,avx512vl,fma")]
            #[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
            unsafe fn $name<const R: usize, const FIRST: bool>(
                x: *const f32,
                x_stride: usize,
                k_len: usize,
                w: *const f32,
                stride: usize,
                c: usize,
                out: *mut f32,
                n: usize,
            ) {
                let mask = ((1u32 << c) - 1) as $mask;
                let mut acc = if FIRST {
                    [$zero(); R]
                } else {
                    std::array::from_fn(|r| $load(mask, out.add(r * n)))
                };
                for e in 0..k_len {
                    let b = $load(mask, w.add(e * stride));
                    for r in 0..R {
                        acc[r] = $fmadd($set1(*x.add(r * x_stride + e)), b, acc[r]);
                    }
                }
                for r in 0..R {
                    $store(out.add(r * n), mask, acc[r]);
                }
            }
        };
    }

    narrow!(
        single,
        __mmask16,
        _mm512_setzero_ps,
        _mm512_maskz_loadu_ps,
        _mm512_set1_ps,
        _mm512_fmadd_ps,
        _mm512_mask_storeu_ps
    );
    narrow!(
        half,
        __mmask8,
        _mm256_setzero_ps,
        _mm256_maskz_loadu_ps,
        _mm256_set1_ps,
        _mm256_fmadd_ps,
        _mm256_mask_storeu_ps
    );
}

#[cfg(target_arch = "x86_64")]
mod nn_avx2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn block(
        x: &[f32],
        k: usize,
        w: &[f32],
        n: usize,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        out: *mut f32,
    ) {
        let k_blk = super::nn_k_block(cols.len());
        let block_k = if rows.len() == 1 {
            cols.len() > 512
        } else {
            rows.len() > 6 || cols.len() > 16
        };
        if k > k_blk && block_k {
            let mut e0 = 0;
            while e0 < k {
                let e1 = (e0 + k_blk).min(k);
                if e0 == 0 {
                    panel::<true>(x, k, e0..e1, w, n, rows.clone(), cols.clone(), out);
                } else {
                    panel::<false>(x, k, e0..e1, w, n, rows.clone(), cols.clone(), out);
                }
                e0 = e1;
            }
        } else {
            panel::<true>(x, k, 0..k, w, n, rows, cols, out);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn panel<const FIRST: bool>(
        x: &[f32],
        k: usize,
        es: std::ops::Range<usize>,
        w: &[f32],
        n: usize,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        out: *mut f32,
    ) {
        let k_len = es.len();
        let x = x.as_ptr().add(es.start);
        let w = w.as_ptr().add(es.start * n + cols.start);
        if rows.len() == 1 {
            m1::<FIRST>(
                x.add(rows.start * k),
                k_len,
                w,
                n,
                cols.len(),
                out.add(rows.start * n + cols.start),
            );
            return;
        }
        let mut i = rows.start;
        while i < rows.end {
            let r = (rows.end - i).min(6);
            columns::<FIRST>(
                r,
                x.add(i * k),
                k,
                k_len,
                w,
                n,
                cols.len(),
                out.add(i * n + cols.start),
                n,
            );
            i += r;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn strips(
        x: *const f32,
        m: usize,
        k: usize,
        w: *const f32,
        n: usize,
        out: *mut f32,
    ) {
        const FIRST: bool = true;
        let (full, tail) = (n & !15, n & 15);
        if m == 1 {
            let mut j = 0;
            while j < full {
                m1_chunk::<2, true>(x, k, w.add(j * k), 16, out.add(j));
                j += 16;
            }
            if tail > 0 {
                columns::<true>(1, x, k, k, w.add(full * k), 16, tail, out.add(full), n);
            }
            return;
        }
        let mut i = 0;
        while i < m {
            let r = (m - i).min(6);
            let (xr, or) = (x.add(i * k), out.add(i * n));
            let mut j = 0;
            while j < full {
                by_rows!(tile::<2, FIRST>, r, (xr, k, k, w.add(j * k), 16, or.add(j), n); [6,5,4,3,2]);
                j += 16;
            }
            if tail > 0 {
                columns::<true>(r, xr, k, k, w.add(full * k), 16, tail, or.add(full), n);
            }
            i += r;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn m1<const FIRST: bool>(
        x: *const f32,
        k_len: usize,
        w: *const f32,
        stride: usize,
        c: usize,
        out: *mut f32,
    ) {
        let mut j = 0;
        while j + 32 <= c {
            m1_chunk::<4, FIRST>(x, k_len, w.add(j), stride, out.add(j));
            j += 32;
        }
        if j + 16 <= c {
            m1_chunk::<2, FIRST>(x, k_len, w.add(j), stride, out.add(j));
            j += 16;
        }
        if j + 8 <= c {
            m1_chunk::<1, FIRST>(x, k_len, w.add(j), stride, out.add(j));
            j += 8;
        }
        if j < c {
            m1_masked::<FIRST>(x, k_len, w.add(j), stride, c - j, out.add(j));
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::needless_range_loop)]
    unsafe fn m1_chunk<const V: usize, const FIRST: bool>(
        x: *const f32,
        k_len: usize,
        w: *const f32,
        stride: usize,
        out: *mut f32,
    ) {
        let mut acc = if FIRST {
            [_mm256_setzero_ps(); V]
        } else {
            std::array::from_fn(|v| _mm256_loadu_ps(out.add(v * 8)))
        };
        let mut e = 0;
        while e + 4 <= k_len {
            let a0 = _mm256_broadcast_ss(&*x.add(e));
            let a1 = _mm256_broadcast_ss(&*x.add(e + 1));
            let a2 = _mm256_broadcast_ss(&*x.add(e + 2));
            let a3 = _mm256_broadcast_ss(&*x.add(e + 3));
            let w0 = w.add(e * stride);
            let w1 = w0.add(stride);
            let w2 = w1.add(stride);
            let w3 = w2.add(stride);
            for v in 0..V {
                acc[v] = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(v * 8)), acc[v]);
            }
            for v in 0..V {
                acc[v] = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(v * 8)), acc[v]);
            }
            for v in 0..V {
                acc[v] = _mm256_fmadd_ps(a2, _mm256_loadu_ps(w2.add(v * 8)), acc[v]);
            }
            for v in 0..V {
                acc[v] = _mm256_fmadd_ps(a3, _mm256_loadu_ps(w3.add(v * 8)), acc[v]);
            }
            e += 4;
        }
        while e < k_len {
            let a = _mm256_broadcast_ss(&*x.add(e));
            let we = w.add(e * stride);
            for v in 0..V {
                acc[v] = _mm256_fmadd_ps(a, _mm256_loadu_ps(we.add(v * 8)), acc[v]);
            }
            e += 1;
        }
        for v in 0..V {
            _mm256_storeu_ps(out.add(v * 8), acc[v]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn m1_masked<const FIRST: bool>(
        x: *const f32,
        k_len: usize,
        w: *const f32,
        stride: usize,
        c: usize,
        out: *mut f32,
    ) {
        let mut mask_lanes = [0i32; 8];
        mask_lanes[..c].fill(-1);
        let mask = _mm256_loadu_si256(mask_lanes.as_ptr().cast());
        let mut acc = if FIRST {
            _mm256_setzero_ps()
        } else {
            _mm256_maskload_ps(out, mask)
        };
        let mut e = 0;
        while e + 4 <= k_len {
            let a0 = _mm256_broadcast_ss(&*x.add(e));
            let a1 = _mm256_broadcast_ss(&*x.add(e + 1));
            let a2 = _mm256_broadcast_ss(&*x.add(e + 2));
            let a3 = _mm256_broadcast_ss(&*x.add(e + 3));
            let w0 = w.add(e * stride);
            let w1 = w0.add(stride);
            let w2 = w1.add(stride);
            let w3 = w2.add(stride);
            acc = _mm256_fmadd_ps(a0, _mm256_maskload_ps(w0, mask), acc);
            acc = _mm256_fmadd_ps(a1, _mm256_maskload_ps(w1, mask), acc);
            acc = _mm256_fmadd_ps(a2, _mm256_maskload_ps(w2, mask), acc);
            acc = _mm256_fmadd_ps(a3, _mm256_maskload_ps(w3, mask), acc);
            e += 4;
        }
        while e < k_len {
            let a = _mm256_broadcast_ss(&*x.add(e));
            acc = _mm256_fmadd_ps(a, _mm256_maskload_ps(w.add(e * stride), mask), acc);
            e += 1;
        }
        _mm256_maskstore_ps(out, mask, acc);
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn columns<const FIRST: bool>(
        r: usize,
        x: *const f32,
        x_stride: usize,
        k_len: usize,
        w: *const f32,
        stride: usize,
        c: usize,
        out: *mut f32,
        n: usize,
    ) {
        let mut j = 0;
        while j + 16 <= c {
            by_rows!(tile::<2, FIRST>, r, (x, x_stride, k_len, w.add(j), stride, out.add(j), n); [6,5,4,3,2]);
            j += 16;
        }
        if j + 8 <= c {
            by_rows!(tile::<1, FIRST>, r, (x, x_stride, k_len, w.add(j), stride, out.add(j), n); [6,5,4,3,2]);
            j += 8;
        }
        if j < c {
            by_rows!(tile_masked::<FIRST>, r, (x, x_stride, k_len, w.add(j), stride, c - j, out.add(j), n); [6,5,4,3,2]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
    unsafe fn tile<const V: usize, const R: usize, const FIRST: bool>(
        x: *const f32,
        x_stride: usize,
        k_len: usize,
        w: *const f32,
        stride: usize,
        out: *mut f32,
        n: usize,
    ) {
        let mut acc = if FIRST {
            [[_mm256_setzero_ps(); V]; R]
        } else {
            std::array::from_fn(|r| {
                let o = out.add(r * n);
                std::array::from_fn(|v| _mm256_loadu_ps(o.add(v * 8)))
            })
        };
        for e in 0..k_len {
            let row = w.add(e * stride);
            let b = std::array::from_fn::<_, V, _>(|v| _mm256_loadu_ps(row.add(v * 8)));
            for r in 0..R {
                let a = _mm256_broadcast_ss(&*x.add(r * x_stride + e));
                for v in 0..V {
                    acc[r][v] = _mm256_fmadd_ps(a, b[v], acc[r][v]);
                }
            }
        }
        for r in 0..R {
            let o = out.add(r * n);
            for v in 0..V {
                _mm256_storeu_ps(o.add(v * 8), acc[r][v]);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
    unsafe fn tile_masked<const R: usize, const FIRST: bool>(
        x: *const f32,
        x_stride: usize,
        k_len: usize,
        w: *const f32,
        stride: usize,
        c: usize,
        out: *mut f32,
        n: usize,
    ) {
        let mut mask_lanes = [0i32; 8];
        mask_lanes[..c].fill(-1);
        let mask = _mm256_loadu_si256(mask_lanes.as_ptr().cast());
        let mut acc = if FIRST {
            [_mm256_setzero_ps(); R]
        } else {
            std::array::from_fn(|r| _mm256_maskload_ps(out.add(r * n), mask))
        };
        for e in 0..k_len {
            let b = _mm256_maskload_ps(w.add(e * stride), mask);
            for r in 0..R {
                acc[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x.add(r * x_stride + e)), b, acc[r]);
            }
        }
        for r in 0..R {
            _mm256_maskstore_ps(out.add(r * n), mask, acc[r]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod nn_neon {
    use std::arch::aarch64::*;

    pub unsafe fn block(x: &[f32], k: usize, w: &[f32], n: usize, m: usize, out: *mut f32) {
        let k_blk = super::nn_k_block(n);
        let block_k = if m == 1 { n > 512 } else { m > 6 || n > 16 };
        if k > k_blk && block_k {
            let mut e0 = 0;
            while e0 < k {
                let e1 = (e0 + k_blk).min(k);
                if e0 == 0 {
                    panel::<true>(x, k, e0..e1, w, n, m, out);
                } else {
                    panel::<false>(x, k, e0..e1, w, n, m, out);
                }
                e0 = e1;
            }
        } else {
            panel::<true>(x, k, 0..k, w, n, m, out);
        }
    }

    unsafe fn panel<const FIRST: bool>(
        x: &[f32],
        k: usize,
        es: std::ops::Range<usize>,
        w: &[f32],
        n: usize,
        m: usize,
        out: *mut f32,
    ) {
        let k_len = es.len();
        let x = x.as_ptr().add(es.start);
        let w = w.as_ptr().add(es.start * n);
        if m == 1 {
            m1::<FIRST>(x, k_len, w, n, n, out);
            return;
        }
        let mut i = 0;
        while i < m {
            let r = (m - i).min(6);
            columns::<FIRST>(r, x.add(i * k), k, k_len, w, n, n, out.add(i * n), n);
            i += r;
        }
    }

    pub unsafe fn strips(
        x: *const f32,
        m: usize,
        k: usize,
        w: *const f32,
        n: usize,
        out: *mut f32,
    ) {
        const FIRST: bool = true;
        let (full, tail) = (n & !15, n & 15);
        if m == 1 {
            let mut j = 0;
            while j < full {
                m1_chunk::<4, true>(x, k, w.add(j * k), 16, out.add(j));
                j += 16;
            }
            if tail > 0 {
                columns::<true>(1, x, k, k, w.add(full * k), 16, tail, out.add(full), n);
            }
            return;
        }
        let mut i = 0;
        while i < m {
            let r = (m - i).min(6);
            let (xr, or) = (x.add(i * k), out.add(i * n));
            let mut j = 0;
            while j < full {
                by_rows!(tile::<4, FIRST>, r, (xr, k, k, w.add(j * k), 16, or.add(j), n); [6,5,4,3,2]);
                j += 16;
            }
            if tail > 0 {
                columns::<true>(r, xr, k, k, w.add(full * k), 16, tail, or.add(full), n);
            }
            i += r;
        }
    }

    unsafe fn m1<const FIRST: bool>(
        x: *const f32,
        k_len: usize,
        w: *const f32,
        stride: usize,
        c: usize,
        out: *mut f32,
    ) {
        let mut j = 0;
        while j + 32 <= c {
            m1_chunk::<8, FIRST>(x, k_len, w.add(j), stride, out.add(j));
            j += 32;
        }
        if j + 16 <= c {
            m1_chunk::<4, FIRST>(x, k_len, w.add(j), stride, out.add(j));
            j += 16;
        }
        if j + 8 <= c {
            m1_chunk::<2, FIRST>(x, k_len, w.add(j), stride, out.add(j));
            j += 8;
        }
        if j + 4 <= c {
            m1_chunk::<1, FIRST>(x, k_len, w.add(j), stride, out.add(j));
            j += 4;
        }
        for col in j..c {
            let mut total = if FIRST { 0.0f32 } else { *out.add(col) };
            for e in 0..k_len {
                total = (*x.add(e)).mul_add(*w.add(e * stride + col), total);
            }
            *out.add(col) = total;
        }
    }

    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    unsafe fn m1_chunk<const V: usize, const FIRST: bool>(
        x: *const f32,
        k_len: usize,
        w: *const f32,
        stride: usize,
        out: *mut f32,
    ) {
        let mut acc = if FIRST {
            [vdupq_n_f32(0.0); V]
        } else {
            std::array::from_fn(|q| vld1q_f32(out.add(q * 4)))
        };
        let mut e = 0;
        while e + 4 <= k_len {
            let xv = vld1q_f32(x.add(e));
            let w0 = w.add(e * stride);
            let w1 = w0.add(stride);
            let w2 = w1.add(stride);
            let w3 = w2.add(stride);
            for q in 0..V {
                acc[q] = vfmaq_laneq_f32::<0>(acc[q], vld1q_f32(w0.add(q * 4)), xv);
            }
            for q in 0..V {
                acc[q] = vfmaq_laneq_f32::<1>(acc[q], vld1q_f32(w1.add(q * 4)), xv);
            }
            for q in 0..V {
                acc[q] = vfmaq_laneq_f32::<2>(acc[q], vld1q_f32(w2.add(q * 4)), xv);
            }
            for q in 0..V {
                acc[q] = vfmaq_laneq_f32::<3>(acc[q], vld1q_f32(w3.add(q * 4)), xv);
            }
            e += 4;
        }
        while e < k_len {
            let a = vld1q_dup_f32(x.add(e));
            let we = w.add(e * stride);
            for q in 0..V {
                acc[q] = vfmaq_f32(acc[q], a, vld1q_f32(we.add(q * 4)));
            }
            e += 1;
        }
        for q in 0..V {
            vst1q_f32(out.add(q * 4), acc[q]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn columns<const FIRST: bool>(
        r: usize,
        x: *const f32,
        x_stride: usize,
        k_len: usize,
        w: *const f32,
        stride: usize,
        c: usize,
        out: *mut f32,
        n: usize,
    ) {
        let mut j = 0;
        while j + 16 <= c {
            by_rows!(tile::<4, FIRST>, r, (x, x_stride, k_len, w.add(j), stride, out.add(j), n); [6,5,4,3,2]);
            j += 16;
        }
        if j + 8 <= c {
            by_rows!(tile::<2, FIRST>, r, (x, x_stride, k_len, w.add(j), stride, out.add(j), n); [6,5,4,3,2]);
            j += 8;
        }
        if j + 4 <= c {
            by_rows!(tile::<1, FIRST>, r, (x, x_stride, k_len, w.add(j), stride, out.add(j), n); [6,5,4,3,2]);
            j += 4;
        }
        for row in 0..r {
            for col in j..c {
                let mut total = if FIRST {
                    0.0f32
                } else {
                    *out.add(row * n + col)
                };
                for e in 0..k_len {
                    total = (*x.add(row * x_stride + e)).mul_add(*w.add(e * stride + col), total);
                }
                *out.add(row * n + col) = total;
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
    unsafe fn tile<const V: usize, const R: usize, const FIRST: bool>(
        x: *const f32,
        x_stride: usize,
        k_len: usize,
        w: *const f32,
        stride: usize,
        out: *mut f32,
        n: usize,
    ) {
        let mut acc = if FIRST {
            [[vdupq_n_f32(0.0); V]; R]
        } else {
            std::array::from_fn(|r| {
                let o = out.add(r * n);
                std::array::from_fn(|q| vld1q_f32(o.add(q * 4)))
            })
        };
        for e in 0..k_len {
            let row = w.add(e * stride);
            let b = std::array::from_fn::<_, V, _>(|q| vld1q_f32(row.add(q * 4)));
            for r in 0..R {
                let a = vld1q_dup_f32(x.add(r * x_stride + e));
                for q in 0..V {
                    acc[r][q] = vfmaq_f32(acc[r][q], a, b[q]);
                }
            }
        }
        for r in 0..R {
            let o = out.add(r * n);
            for q in 0..V {
                vst1q_f32(o.add(q * 4), acc[r][q]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tensors::{f16_to_f32, f32_to_f16};
    use super::*;

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        bits * 2.0 - 1.0
    }

    fn ref_matmul(
        x: &[f32],
        m: usize,
        k: usize,
        w: &[f32],
        n: usize,
        bias: Option<&[f32]>,
        relu: bool,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.0f64;
                for i in 0..k {
                    sum += f64::from(x[r * k + i]) * f64::from(w[c * k + i]);
                }
                let mut v = sum as f32;
                if let Some(b) = bias {
                    v += b[c];
                }
                if relu {
                    v = v.max(0.0);
                }
                out[r * n + c] = v;
            }
        }
        out
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
        assert_eq!(got.len(), want.len(), "{tag}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(g.is_finite(), "{tag}: non-finite {g} at {i}");
            let diff = (g - w).abs();
            assert!(
                diff <= tol,
                "{tag}: at {i} got={g} want={w} diff={diff} > {tol}"
            );
        }
    }

    #[test]
    fn matmul_and_epilogue_cover_all_tile_and_k_paths() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        assert!(matmul::<f32>(&[], 0, 16, &[0.0; 128], 8).is_empty());
        assert!(matmul::<f32>(&[0.0; 64], 4, 16, &[], 0).is_empty());

        // Covers k % 512 == 0 (3-col AVX-512 path) and non-512 k (6x4 AVX-512/NEON path),
        // odd k tails, every row remainder 1..=10 plus multi-block m = 65, and odd n.
        let shapes = [
            (1, 1, 1),
            (2, 2, 7),
            (3, 3, 15),
            (4, 4, 16),
            (5, 5, 17),
            (5, 5, 288),
            (5, 137, 384),
            (6, 7, 33),
            (7, 13, 64),
            (8, 19, 127),
            (9, 4, 32),
            (10, 11, 512),
            (13, 67, 48),
            (16, 17, 512),
            (32, 9, 24),
            (65, 70, 31),
        ];
        for (m, n, k) in shapes {
            let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
            let w: Vec<f32> = (0..n * k).map(|_| lcg(&mut seed)).collect();
            let bias: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 0.5).collect();
            let w_f16: Vec<u16> = w.iter().map(|&v| f32_to_f16(v)).collect();
            let w_f16_ref: Vec<f32> = w_f16.iter().map(|&b| f16_to_f32(b)).collect();
            let tol = (k as f32).sqrt() * 2e-5 + 1e-4;

            for use_bias in [false, true] {
                let b_opt = use_bias.then_some(bias.as_slice());
                for relu in [false, true] {
                    let tag = format!("m={m} n={n} k={k} bias={use_bias} relu={relu}");
                    let want32 = ref_matmul(&x, m, k, &w, n, b_opt, relu);
                    let got32 = matmul_then(&x, m, k, &w, n, b_opt, relu);
                    assert_close(&got32, &want32, tol, &format!("f32 {tag}"));

                    let mut into32 = vec![f32::NAN; m * n];
                    matmul_into_then(&x, m, k, &w, n, b_opt, relu, &mut into32);
                    assert_close(&into32, &want32, tol, &format!("f32_into {tag}"));

                    let want16 = ref_matmul(&x, m, k, &w_f16_ref, n, b_opt, relu);
                    let got16 = matmul_then(&x, m, k, &w_f16, n, b_opt, relu);
                    assert_close(&got16, &want16, tol, &format!("f16 {tag}"));

                    #[cfg(target_arch = "x86_64")]
                    if level() == Level::Avx2 && m == 5 && k.is_multiple_of(8) && !use_bias && !relu
                    {
                        let expanded = matmul(&x, m, k, &w_f16_ref, n);
                        assert!(
                            got16
                                .iter()
                                .zip(expanded.iter())
                                .all(|(packed, wide)| { packed.to_bits() == wide.to_bits() }),
                            "f16 widening changed the sum: {tag}"
                        );
                    }

                    let mut into16 = vec![f32::NAN; m * n];
                    matmul_into_then(&x, m, k, &w_f16, n, b_opt, relu, &mut into16);
                    assert_close(&into16, &want16, tol, &format!("f16_into {tag}"));

                    let w_bf16: Vec<Bf16> = w
                        .iter()
                        .map(|&v| Bf16((v.to_bits() >> 16) as u16))
                        .collect();
                    let w_bf16_ref: Vec<f32> = w_bf16.iter().map(|&b| b.to_f32()).collect();
                    let want_bf = ref_matmul(&x, m, k, &w_bf16_ref, n, b_opt, relu);
                    let got_bf = matmul_then(&x, m, k, &w_bf16, n, b_opt, relu);
                    assert_close(&got_bf, &want_bf, tol, &format!("bf16 {tag}"));

                    let mut into_bf = vec![f32::NAN; m * n];
                    matmul_into_then(&x, m, k, &w_bf16, n, b_opt, relu, &mut into_bf);
                    assert_close(&into_bf, &want_bf, tol, &format!("bf16_into {tag}"));
                }
            }
            let mut plain = vec![f32::NAN; m * n];
            matmul_into(&x, m, k, &w, n, &mut plain);
            let want = ref_matmul(&x, m, k, &w, n, None, false);
            assert_close(
                &plain,
                &want,
                tol,
                &format!("matmul_into m={m} n={n} k={k}"),
            );
        }

        // ReLU must clamp negatives, -0.0, and NaN to 0.0 across C = 1, 2, 3, 4 tiles.
        for k in [16, 512] {
            for n in [1, 2, 3, 4, 7] {
                let m = 6;
                let mut x = vec![-1.0f32; m * k];
                x[0] = f32::NAN;
                x[k] = -0.0;
                let w = vec![1.0f32; n * k];
                let got = matmul_then(&x, m, k, &w, n, None, true);
                for (i, &v) in got.iter().enumerate() {
                    assert!(v == 0.0 && !v.is_nan(), "relu k={k} n={n} at {i}: got {v}");
                }
            }
        }
    }

    #[test]
    fn matmul_nn_and_strips_match_reference() {
        let mut seed = 0xfeed_face_cafe_beefu64;
        let strip = nn_strip_cols();
        for &m in &[1, 2, 5, 6, 7, 12, 13, 48] {
            for &k in &[1, 7, 19, 64] {
                for &n in &[
                    1, 3, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 40, 63, 64, 65, 68, 96, 128,
                    129,
                ] {
                    let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
                    let w: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed)).collect();
                    let mut want = vec![0.0f32; m * n];
                    for r in 0..m {
                        for c in 0..n {
                            let mut s = 0.0f64;
                            for e in 0..k {
                                s += f64::from(x[r * k + e]) * f64::from(w[e * n + c]);
                            }
                            want[r * n + c] = s as f32;
                        }
                    }
                    let mut got = vec![f32::NAN; m * n];
                    matmul_nn_into(&x, m, k, &w, n, &mut got);
                    assert_close(&got, &want, 1e-4, &format!("nn m={m} k={k} n={n}"));

                    if strip > 0 {
                        // Fill unused trailing strip lanes with NaN to verify they are never read.
                        let strips = n.div_ceil(strip);
                        let mut packed = vec![f32::NAN; strips * k * strip];
                        for s in 0..strips {
                            let col0 = s * strip;
                            let cols = (n - col0).min(strip);
                            for e in 0..k {
                                packed[(s * k + e) * strip..][..cols]
                                    .copy_from_slice(&w[e * n + col0..][..cols]);
                            }
                        }
                        let mut got_s = vec![f32::NAN; m * n];
                        matmul_nn_strips_into(&x, m, k, &packed, n, &mut got_s);
                        assert_eq!(got_s, got, "packed m={m} k={k} n={n}");
                        assert_close(&got_s, &want, 1e-4, &format!("nn_strips m={m} k={k} n={n}"));
                    }
                }
            }
        }
    }

    #[test]
    fn matmul_nn_m1_matches_fma_reference_bit_exact() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let lvl = level();
        for &(k, n) in &[
            (1usize, 1usize),
            (3, 7),
            (4, 15),
            (7, 31),
            (16, 64),
            (128, 265),
            (265, 128),
            (265, 529),
        ] {
            let x: Vec<f32> = (0..k).map(|_| lcg(&mut seed)).collect();
            let w: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed)).collect();
            let mut want = vec![0.0f32; n];
            for c in 0..n {
                let mut acc = 0.0f32;
                for e in 0..k {
                    acc = x[e].mul_add(w[e * n + c], acc);
                }
                want[c] = acc;
            }
            let mut got = vec![f32::NAN; n];
            matmul_nn_into(&x, 1, k, &w, n, &mut got);
            if lvl == Level::Scalar {
                assert_close(&got, &want, 1e-4, &format!("nn_m1 scalar k={k} n={n}"));
            } else {
                for c in 0..n {
                    assert_eq!(
                        got[c].to_bits(),
                        want[c].to_bits(),
                        "nn_m1 k={k} n={n} c={c}: got={} want={}",
                        got[c],
                        want[c]
                    );
                }
            }
        }
    }

    #[test]
    fn parallel_argmax_matches_layers_on_nan_and_ties() {
        let k = 128usize;
        let n = 1024usize;
        // Zero input & weights so every output equals bias[j] across all kernels.
        let x = vec![0.0f32; 4 * k];
        let w = vec![0.0f32; n * k];
        let codes = vec![0i8; n * k];
        let scales = vec![1.0f32; n * (k / 32)];
        let int8_layer = crate::cpu::int8::Int8::from_q8_0(n, k, &codes, &scales);

        let cases: &[(&str, Vec<f32>)] = &[
            ("all_finite_peak_late", {
                let mut b = vec![-1.0f32; n];
                b[777] = 5.0;
                b
            }),
            ("col0_nan_locks_zero", {
                let mut b = vec![10.0f32; n];
                b[0] = f32::NAN;
                b[512] = 99.0;
                b
            }),
            ("partition_leading_nans_ignored", {
                let mut b = vec![-2.0f32; n];
                for p in (32..n).step_by(32) {
                    b[p] = f32::NAN;
                }
                b[513] = 42.0;
                b
            }),
            ("all_nan_in_later_partition", {
                let mut b = vec![-5.0f32; n];
                for v in &mut b[256..512] {
                    *v = f32::NAN;
                }
                b[900] = 3.5;
                b
            }),
            ("exact_tie_first_wins", {
                let mut b = vec![-1.0f32; n];
                b[128] = 7.0;
                b[640] = 7.0;
                b
            }),
            ("all_neg_inf_first_wins", vec![f32::NEG_INFINITY; n]),
        ];

        for (name, bias) in cases {
            let want = crate::layers::argmax(bias);
            let got_all = matmul_argmax_all(&x, 4, k, &w, n, Some(bias), 1.0);
            assert_eq!(got_all, vec![want; 4], "matmul_argmax_all {name}");
            let got_1d = crate::cpu::half::matvec_argmax(&w, n, k, &x[..k], Some(bias), 1.0);
            assert_eq!(got_1d, want, "half::matvec_argmax {name}");
            let got_i8 = int8_layer.forward_argmax_all(&x, 4, Some(bias), n, 1.0);
            assert_eq!(got_i8, vec![want; 4], "int8::forward_argmax_all {name}");
        }
    }
}
