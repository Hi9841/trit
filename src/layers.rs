//! Transformer pieces that several families share: layer norm, GELU,
//! rotary positions, multi-head attention, and layer loading.

use crate::cpu::{activation, buf::Buf, fgemm, gemm::Dense, half::narrow, team, tensors::Tensors};
use crate::models::parts::silence::Counts;

const LAYER_NORM_EPS: f32 = 1e-5;

/// Layers with the same input and `out` rows each, stacked by output rows
/// (`Dense::load`: int8 where the shape allows). A missing bias is zero.
pub fn stacked(t: &Tensors, names: &[&str], out: usize, inp: usize) -> Result<Dense, String> {
    let parts: Vec<(&str, usize)> = names.iter().map(|name| (*name, out)).collect();
    Dense::load(t, &parts, inp)
}

pub fn linear(t: &Tensors, name: &str, out: usize, inp: usize) -> Result<Dense, String> {
    stacked(t, &[name], out, inp)
}

/// Layer norm over rows of `d`; the bias is optional (Moonshine has none).
pub struct Norm {
    weight: Vec<f32>,
    /// Zeros when the model has no bias.
    bias: Vec<f32>,
    eps: f32,
}

impl Norm {
    /// `name.weight` and `name.bias`, with epsilon 1e-5 (PyTorch's default).
    pub fn load(t: &Tensors, name: &str, d: usize) -> Result<Self, String> {
        let bias = format!("{name}.bias");
        Ok(Self {
            weight: t.f32_len(&format!("{name}.weight"), d)?,
            bias: if t.has(&bias) {
                t.f32_len(&bias, d)?
            } else {
                vec![0.0; d]
            },
            eps: LAYER_NORM_EPS,
        })
    }

    pub fn new(weight: Vec<f32>, bias: Vec<f32>, eps: f32) -> Self {
        Self { weight, bias, eps }
    }

    /// The same norm with epsilon `eps` (ALBERT and BERT use 1e-12).
    pub fn with_eps(self, eps: f32) -> Self {
        Self { eps, ..self }
    }

    /// Its weight, bias, and epsilon.
    #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
    pub(crate) fn parts(&self) -> (&[f32], &[f32], f32) {
        (&self.weight, &self.bias, self.eps)
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn weight(&self) -> &[f32] {
        &self.weight
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn bias(&self) -> &[f32] {
        &self.bias
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn eps(&self) -> f32 {
        self.eps
    }

    #[inline]
    pub(crate) fn apply_row(&self, row: &[f32], out: &mut [f32]) {
        normalize_row(row, &self.weight, &self.bias, self.eps, out);
    }

    #[inline]
    pub(crate) fn residual_row(
        &self,
        row: &mut [f32],
        add: &[f32],
        scales: (f32, f32),
        out: &mut [f32],
    ) {
        residual_normalize_row(row, add, scales, (&self.weight, &self.bias), self.eps, out);
    }

    pub fn apply(&self, x: &[f32], d: usize) -> Buf {
        assert!(d > 0 && d == self.weight.len() && x.len().is_multiple_of(d));
        let _span = crate::prof::span(crate::prof::Stage::Norm);
        let mut out = Buf::scratch(x.len());
        let rows_per_task = team::balanced_rows(x.len() / d, d);
        team::chunks_mut(&mut out, rows_per_task * d, |block, chunk| {
            let first = block * rows_per_task;
            for (r, o) in chunk.chunks_exact_mut(d).enumerate() {
                let row = first + r;
                normalize_row(
                    &x[row * d..(row + 1) * d],
                    &self.weight,
                    &self.bias,
                    self.eps,
                    o,
                );
            }
        });
        out
    }

    pub fn residual(&self, x: &mut [f32], y: &[f32], scale: f32) -> Buf {
        let size = self.weight.len();
        assert!(size > 0 && x.len() == y.len() && x.len().is_multiple_of(size));
        let _span = crate::prof::span(crate::prof::Stage::Norm);
        let mut out = Buf::scratch(x.len());
        let rows_per_task = team::balanced_rows(x.len() / size, size);
        let rows = team::SendPtr::new(x);
        team::chunks_mut(&mut out, rows_per_task * size, |block, chunk| {
            let first = block * rows_per_task;
            for (r, o) in chunk.chunks_exact_mut(size).enumerate() {
                let at = (first + r) * size;
                // SAFETY: each row of `x` belongs to the task of the same output row.
                let row = unsafe { rows.slice_mut(at, size) };
                if scale == 1.0 {
                    add_plain(row, &y[at..at + size]);
                } else {
                    add_scaled(row, &y[at..at + size], scale);
                }
                normalize_row(row, &self.weight, &self.bias, self.eps, o);
            }
        });
        out
    }
}

multiversion! {
    fn normalize_row(row: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
        let (mean, var) = moments(row);
        let inv = 1.0 / (var + eps).sqrt();
        for (((o, v), w), b) in out.iter_mut().zip(row).zip(weight).zip(bias) {
            *o = (v - mean) * inv * w + b;
        }
    }
}

multiversion! {
    fn residual_normalize_row(
        row: &mut [f32],
        add: &[f32],
        scales: (f32, f32),
        wb: (&[f32], &[f32]),
        eps: f32,
        out: &mut [f32],
    ) {
        let (w0, w1) = scales;
        let (weight, bias) = wb;
        match (w0 == 1.0, w1 == 1.0) {
            (true, true) => {
                for (v, a) in row.iter_mut().zip(add) {
                    *v += a;
                }
            }
            (true, false) => {
                for (v, a) in row.iter_mut().zip(add) {
                    *v += w1 * a;
                }
            }
            (false, true) => {
                for (v, a) in row.iter_mut().zip(add) {
                    let s = *v * w0;
                    *v = s + a;
                }
            }
            (false, false) => {
                for (v, a) in row.iter_mut().zip(add) {
                    let s = *v * w0;
                    *v = s + w1 * a;
                }
            }
        }
        let (mean, var) = moments(row);
        let inv = 1.0 / (var + eps).sqrt();
        for (((o, v), w), b) in out.iter_mut().zip(row.iter()).zip(weight).zip(bias) {
            *o = (v - mean) * inv * w + b;
        }
    }
}

multiversion! {
    fn add_plain(row: &mut [f32], add: &[f32]) {
        for (v, a) in row.iter_mut().zip(add) {
            *v += a;
        }
    }
}

multiversion! {
    fn add_scaled(row: &mut [f32], add: &[f32], scale: f32) {
        for (v, a) in row.iter_mut().zip(add) {
            *v += scale * a;
        }
    }
}

/// Mean and variance of a row, two passes, each summed in 32 lanes so the
/// adds do not wait on each other: eight 4-wide chains even on plain SSE2.
/// A lane adds the same values in the same order at any vector width.
#[inline(always)]
fn moments(row: &[f32]) -> (f32, f32) {
    let n = row.len() as f32;
    let mean = lane_sum(row, |v| v) / n;
    let var = lane_sum(row, |v| (v - mean) * (v - mean)) / n;
    (mean, var)
}

#[inline(always)]
fn lane_sum(row: &[f32], term: impl Fn(f32) -> f32) -> f32 {
    let mut lanes = [0.0f32; 32];
    let (chunks, tail) = row.as_chunks::<32>();
    for chunk in chunks {
        for (lane, v) in lanes.iter_mut().zip(chunk) {
            *lane += term(*v);
        }
    }
    lanes.iter().sum::<f32>() + tail.iter().map(|v| term(*v)).sum::<f32>()
}

/// RMS norm over rows of `d`: `x * weight / sqrt(mean(x^2) + eps)`.
pub struct RmsNorm {
    weight: Vec<f32>,
    eps: f32,
}

impl RmsNorm {
    pub fn load(t: &Tensors, name: &str, d: usize, eps: f32) -> Result<Self, String> {
        Ok(Self {
            weight: t.f32_len(&format!("{name}.weight"), d)?,
            eps,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn weight(&self) -> &[f32] {
        &self.weight
    }

    pub fn apply_in_place(&self, x: &mut [f32]) {
        let d = self.weight.len();
        for row in x.chunks_exact_mut(d) {
            rms_norm_row_in_place(row, &self.weight, self.eps);
        }
    }

    #[inline]
    pub(crate) fn apply_row(&self, row: &[f32], out: &mut [f32]) {
        rms_norm_row(row, &self.weight, self.eps, out);
    }

    #[inline]
    pub(crate) fn apply_row_in_place(&self, row: &mut [f32]) {
        rms_norm_row_in_place(row, &self.weight, self.eps);
    }

    pub fn apply(&self, x: &[f32]) -> Buf {
        let d = self.weight.len();
        assert!(d > 0 && x.len().is_multiple_of(d));
        let _span = crate::prof::span(crate::prof::Stage::Norm);
        let mut out = Buf::scratch(x.len());
        let rows_per_task = team::balanced_rows(x.len() / d, d);
        team::chunks_mut(&mut out, rows_per_task * d, |block, chunk| {
            let first = block * rows_per_task;
            for (r, o) in chunk.chunks_exact_mut(d).enumerate() {
                let row = first + r;
                rms_norm_row(&x[row * d..(row + 1) * d], &self.weight, self.eps, o);
            }
        });
        out
    }
}

multiversion! {
    fn rms_norm_row(row: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        let inv = 1.0 / (lane_sum(row, |v| v * v) / row.len() as f32 + eps).sqrt();
        for ((o, &v), &w) in out.iter_mut().zip(row).zip(weight) {
            *o = v * (inv * w);
        }
    }
}

multiversion! {
    fn rms_norm_row_in_place(row: &mut [f32], weight: &[f32], eps: f32) {
        let inv = 1.0 / (lane_sum(row, |v| v * v) / row.len() as f32 + eps).sqrt();
        for (v, &w) in row.iter_mut().zip(weight) {
            *v *= inv * w;
        }
    }
}

/// The two GELU forms. The reference models (PyTorch, Transformers) use
/// the exact one; whisper.cpp uses tanh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gelu {
    /// `x * (1 + erf(x / sqrt 2)) / 2`: config `gelu`.
    Exact,
    /// The tanh approximation: config `gelu_new`, `gelu_pytorch_tanh`, `gelu_fast`.
    Tanh,
}

impl Gelu {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "gelu" => Ok(Self::Exact),
            "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => Ok(Self::Tanh),
            other => Err(format!(
                "config.json asks for activation `{other}`; Trit runs gelu forms here"
            )),
        }
    }

    pub fn apply(self, values: &mut [f32], d: usize) {
        const C: f32 = 0.797_884_6; // sqrt(2 / pi)
        let _span = crate::prof::span(crate::prof::Stage::Gelu);
        let d = d.max(1);
        let rows = values.len() / d;
        let rows_per_task = team::balanced_rows(rows, d);
        team::chunks_mut(values, rows_per_task * d, |_, chunk| match self {
            Self::Exact => activation::gelu(chunk),
            Self::Tanh => {
                let mut inner = [0.0f32; 256];
                for block in chunk.chunks_mut(inner.len()) {
                    let inner = &mut inner[..block.len()];
                    for (t, x) in inner.iter_mut().zip(block.iter()) {
                        *t = C * (x + 0.044_715 * x * x * x);
                    }
                    activation::tanh(inner);
                    for (x, t) in block.iter_mut().zip(inner.iter()) {
                        *x *= 0.5 * (1.0 + t);
                    }
                }
            }
        });
    }
}

/// Batch norm at inference as `x * scale + shift`: `(scale, shift)`. `x_bias`
/// is a bias the layer before the norm adds to `x`.
pub fn folded_batch_norm(
    weight: &[f32],
    bias: &[f32],
    mean: &[f32],
    var: &[f32],
    x_bias: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    const EPS: f32 = 1e-5;
    let scale: Vec<f32> = (weight.iter().zip(var))
        .map(|(weight, var)| weight / (var + EPS).sqrt())
        .collect();
    let shift = (0..scale.len())
        .map(|i| bias[i] + (x_bias[i] - mean[i]) * scale[i])
        .collect();
    (scale, shift)
}

multiversion! {
    fn scale_slice(values: &mut [f32], w: f32) {
        for v in values.iter_mut() {
            *v *= w;
        }
    }
}

multiversion! {
    fn relu_slice(values: &mut [f32]) {
        for v in values.iter_mut() {
            *v = v.max(0.0);
        }
    }
}

/// `x *= w`, spread over the team. Nothing for 1, so a model without a
/// multiplier keeps its sums.
pub fn scale_all(x: &mut [f32], w: f32) {
    if w != 1.0 {
        let chunk = team::balanced_chunk(x.len(), 4096);
        team::chunks_mut(x, chunk, |_, values| scale_slice(values, w));
    }
}

/// `x += w * y`, spread over the team.
pub fn add_scaled_into(x: &mut [f32], y: &[f32], w: f32) {
    if w == 1.0 {
        add_into(x, y);
        return;
    }
    let chunk = team::balanced_chunk(x.len(), 4096);
    team::chunks_mut(x, chunk, |i, row| {
        add_scaled(row, &y[i * chunk..i * chunk + row.len()], w);
    });
}

/// `max(x, 0)`, spread over the team.
pub fn relu(x: &mut [f32]) {
    let chunk = team::balanced_chunk(x.len(), 4096);
    team::chunks_mut(x, chunk, |_, values| relu_slice(values));
}

pub fn add_into(x: &mut [f32], y: &[f32]) {
    let _span = crate::prof::span(crate::prof::Stage::Add);
    let chunk = team::balanced_chunk(x.len(), 4096);
    team::chunks_mut(x, chunk, |i, xs| {
        add_plain(xs, &y[i * chunk..i * chunk + xs.len()]);
    });
}

/// A fixed position table, `rows x d`: row `p` is `[sin | cos]` of
/// `(first + p) * exp(-i * ln_timescale / (d/2 - 1))` for `i < d/2`, times
/// `scale`. Whisper's table is `first` 0, `ln_timescale` `ln(10000)`, `scale` 1.
pub fn sinusoids(rows: usize, d: usize, first: usize, ln_timescale: f64, scale: f64) -> Vec<f32> {
    let half = d / 2;
    let increment = if half > 1 {
        ln_timescale / (half as f64 - 1.0)
    } else {
        0.0
    };
    let mut table = vec![0.0f32; rows * d];
    for (p, row) in table.chunks_exact_mut(d.max(1)).enumerate() {
        let position = (first + p) as f64;
        for i in 0..half {
            let angle = position * (-increment * i as f64).exp();
            row[i] = (angle.sin() * scale) as f32;
            row[half + i] = (angle.cos() * scale) as f32;
        }
    }
    table
}

/// Rotary positions on the first `dims` values of each head. Pair `i`
/// turns by `position * base^(-2i / dims)`. Interleaved pairs are values
/// `2i` and `2i + 1` (Moonshine); halves pairs are `i` and `i + dims / 2`
/// (Llama, Qwen).
pub struct Rotary {
    dims: usize,
    inv_freq: Vec<f32>,
    interleaved: bool,
}

impl Rotary {
    pub fn interleaved(dims: usize, base: f32) -> Self {
        Self::new(dims, base, true)
    }

    pub fn halves(dims: usize, base: f32) -> Self {
        Self::new(dims, base, false)
    }

    pub(crate) fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }

    #[allow(dead_code)]
    pub(crate) fn is_interleaved(&self) -> bool {
        self.interleaved
    }

    fn new(dims: usize, base: f32, interleaved: bool) -> Self {
        Self {
            dims,
            inv_freq: (0..dims / 2)
                .map(|i| base.powf(-((2 * i) as f32) / dims as f32))
                .collect(),
            interleaved,
        }
    }

    /// Rotates every head of `rows` rows of `x` (row stride `stride`, heads
    /// of `hd` from offset 0); row `r` is at position `first + r`.
    pub fn apply(
        &self,
        x: &mut [f32],
        (rows, stride): (usize, usize),
        (heads, hd): (usize, usize),
        first: usize,
    ) {
        let half = self.dims / 2;
        TURNS.with(|turns| {
            let mut turns = turns.borrow_mut();
            for r in 0..rows {
                let position = (first + r) as f32;
                // The turn of a pair at this position is the same for every
                // head. A `sin_cos` per head was 7 % of a Moonshine tiny clip.
                turns.clear();
                turns.extend(self.inv_freq.iter().map(|f| (position * f).sin_cos()));
                for h in 0..heads {
                    let head = &mut x[r * stride + h * hd..][..self.dims];
                    for (i, (sin, cos)) in turns.iter().enumerate() {
                        let (ia, ib) = if self.interleaved {
                            (2 * i, 2 * i + 1)
                        } else {
                            (i, i + half)
                        };
                        let (a, b) = (head[ia], head[ib]);
                        head[ia] = a * cos - b * sin;
                        head[ib] = b * cos + a * sin;
                    }
                }
            }
        });
    }

    /// Rotates both Q (`heads * hd`) and K (`kv_heads * hd`) for one row at `pos`,
    /// computing `sin_cos` once per row instead of twice.
    pub(crate) fn apply_qk_row(
        &self,
        q_slice: &mut [f32],
        k_slice: &mut [f32],
        heads: usize,
        kv_heads: usize,
        hd: usize,
        pos: usize,
    ) {
        let half = self.dims / 2;
        let position = pos as f32;
        TURNS.with(|turns| {
            let mut turns = turns.borrow_mut();
            turns.clear();
            turns.extend(self.inv_freq.iter().map(|f| (position * f).sin_cos()));
            for h in 0..heads {
                let head = &mut q_slice[h * hd..][..self.dims];
                for (i, &(sin, cos)) in turns.iter().enumerate() {
                    let (ia, ib) = if self.interleaved {
                        (2 * i, 2 * i + 1)
                    } else {
                        (i, i + half)
                    };
                    let (a, b) = (head[ia], head[ib]);
                    head[ia] = a * cos - b * sin;
                    head[ib] = b * cos + a * sin;
                }
            }
            for h in 0..kv_heads {
                let head = &mut k_slice[h * hd..][..self.dims];
                for (i, &(sin, cos)) in turns.iter().enumerate() {
                    let (ia, ib) = if self.interleaved {
                        (2 * i, 2 * i + 1)
                    } else {
                        (i, i + half)
                    };
                    let (a, b) = (head[ia], head[ib]);
                    head[ia] = a * cos - b * sin;
                    head[ib] = b * cos + a * sin;
                }
            }
        });
    }
}

/// Softmax attention of `tq` queries over `tk` keys for every head.
/// `q`, `k`, `v` are row-major with row strides `qs`, `ks`, `vs`; query head
/// `h` uses columns `h * hd..(h + 1) * hd` of the first `d`, and key and
/// value head `h / (heads / kv_heads)` (grouped-query attention when
/// `kv_heads < heads`). With `causal`, query `i` sees keys up to
/// `tk - tq + i` (the queries are the last `tq` positions). Returns `tq x d`.
pub fn attention(
    (q, qs): (&[f32], usize),
    (k, ks): (&[f32], usize),
    (v, vs): (&[f32], usize),
    (tq, tk): (usize, usize),
    (d, heads, kv_heads): (usize, usize, usize),
    causal: bool,
) -> Buf {
    if tq == 0 || tk == 0 || d == 0 || heads == 0 || kv_heads == 0 {
        return Buf::zeroed(tq.saturating_mul(d));
    }
    let kv = HeadMajor::new((k, ks), (v, vs), tk, (d / heads, kv_heads));
    attention_with((q, qs), &kv, tq, (d, heads), causal)
}

/// Keys and values per key/value head, laid out for `attention_with`: K
/// transposed (hd x tk) and V as it is (tk x hd), so both products are
/// `matmul_nn`, whose tiles need no horizontal sums. Where the CPU has a
/// strip kernel (`fgemm::nn_strip_cols() > 0`), the transposed K is packed in
/// strips matching the tile width (`[strip][hd][S]`, 32 on AVX-512, 16 on
/// AVX2 and NEON): a tile of the scores then reads one contiguous run of
/// bytes. Build it once for keys that do not change (Whisper's
/// cross-attention over one window).
pub struct HeadMajor {
    kt: Buf,
    vh: Buf,
    tk: usize,
    hd: usize,
    kv_heads: usize,
    /// The values of one head in `kt`: `hd * tk`, or whole strips.
    keys: usize,
    strips: bool,
    /// `kt` and `vh` hold f16 values, two in each f32 (`halved`).
    half: bool,
    /// Keys that stand for several positions.
    counts: Option<Counts>,
}

/// The f16 values that a buffer of a halved `HeadMajor` holds.
fn halves(values: &[f32]) -> &[u16] {
    // SAFETY: an f32 has the size of two u16 and a stricter alignment, and
    // every bit pattern is a u16.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), 2 * values.len()) }
}

impl HeadMajor {
    /// With keys that count more than once.
    pub(crate) fn counted(self, counts: Option<Counts>) -> Self {
        Self { counts, ..self }
    }

    /// The same keys and values as f16, for a decoder that reads them again
    /// for each token. The keys and values of a 30 s window take 110 MB in
    /// Whisper small and 295 MB in medium, more than the L3 cache holds, so
    /// each token waits for them to come from memory: the products ran at
    /// 6 to 16 % of the peak. A task widens one head into its own cache.
    pub fn halved(self) -> Self {
        let values = self.tk * self.hd;
        let halved = |from: &Buf, each: usize| {
            // A head starts on a whole f32.
            let words = each.div_ceil(2);
            let mut to = Buf::scratch(self.kv_heads * words);
            let ptr = team::SendPtr::new(&mut to);
            team::for_each(self.kv_heads, |g| {
                // SAFETY: head `g` owns its words of `to`, which outlives the
                // step; an f32 has the size of two u16.
                let dst = unsafe {
                    let words = ptr.slice_mut(g * words, words);
                    std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u16>(), each)
                };
                narrow(&from[g * each..][..each], dst);
            });
            to
        };
        Self {
            kt: halved(&self.kt, self.keys),
            vh: halved(&self.vh, values),
            half: true,
            ..self
        }
    }

    /// Room for `tk` keys and values of `heads` heads, as `new` or `halved`
    /// lays them out. `HeadTiles` fills it.
    pub(crate) fn blank(tk: usize, (hd, heads): (usize, usize), half: bool) -> Self {
        let strip = fgemm::nn_strip_cols();
        let keys = tk.next_multiple_of(strip.max(1)) * hd;
        let room = |each: usize| Buf::scratch(heads * if half { each.div_ceil(2) } else { each });
        Self {
            kt: room(keys),
            vh: room(tk * hd),
            tk,
            hd,
            kv_heads: heads,
            keys,
            strips: strip > 0,
            half,
            counts: None,
        }
    }

    /// Writes this `HeadMajor` from tiles of a product, on many threads.
    pub(crate) fn tiles(&mut self) -> HeadTiles {
        HeadTiles {
            kt: team::SendPtr::new(&mut self.kt),
            vh: team::SendPtr::new(&mut self.vh),
            tk: self.tk,
            hd: self.hd,
            keys: self.keys,
            strip: if self.strips {
                fgemm::nn_strip_cols()
            } else {
                0
            },
            half: self.half,
        }
    }

    /// From `tk` rows of keys and values (row strides `ks`, `vs`).
    pub fn new(
        (k, ks): (&[f32], usize),
        (v, vs): (&[f32], usize),
        tk: usize,
        (hd, kv_heads): (usize, usize),
    ) -> Self {
        let _span = crate::prof::span(crate::prof::Stage::HeadMajor);
        let strip_cols = fgemm::nn_strip_cols();
        let strips = strip_cols > 0;
        let keys = match strip_cols {
            0 => hd * tk,
            s => tk.div_ceil(s) * hd * s,
        };
        // From the pool, on the calling thread: the workers allocate nothing,
        // so their allocator heaps do not grow with every clip.
        let (mut kt, mut vh) = (
            Buf::scratch(kv_heads * keys),
            Buf::scratch(kv_heads * tk * hd),
        );
        let (kt_ptr, vh_ptr) = (team::SendPtr::new(&mut kt), team::SendPtr::new(&mut vh));
        match strip_cols {
            32 | 16 => {
                let total_strips = tk.div_ceil(strip_cols);
                let threads = team::threads().max(1);
                let chunks_per_head = if kv_heads == 0
                    || tk == 0
                    || kv_heads * tk * hd <= team::ELEMENTWISE_CHUNK
                    || (kv_heads >= threads && !team::is_heterogeneous())
                {
                    1
                } else {
                    let target = if team::is_heterogeneous() {
                        4 * threads
                    } else {
                        2 * threads
                    };
                    target.div_ceil(kv_heads).min(total_strips.max(1)).max(1)
                };
                let strips_per_chunk = total_strips.div_ceil(chunks_per_head).max(1);
                let chunks_per_head = total_strips.div_ceil(strips_per_chunk).max(1);
                team::for_each(kv_heads * chunks_per_head, |task| {
                    let g = task / chunks_per_head;
                    let chunk = task % chunks_per_head;
                    let s_start = chunk * strips_per_chunk;
                    let s_end = ((chunk + 1) * strips_per_chunk).min(total_strips);
                    if s_start >= s_end {
                        return;
                    }
                    let j_start = s_start * strip_cols;
                    let j_end = (s_end * strip_cols).min(tk);
                    // SAFETY: `(g, s_start..s_end)` owns a disjoint slice of `kt` and `vh`, which outlive the step.
                    let (kt_chunk, vh_chunk) = unsafe {
                        (
                            kt_ptr.slice_mut(
                                g * keys + s_start * hd * strip_cols,
                                (s_end - s_start) * hd * strip_cols,
                            ),
                            vh_ptr.slice_mut(g * tk * hd + j_start * hd, (j_end - j_start) * hd),
                        )
                    };
                    for s_local in 0..(s_end - s_start) {
                        let s = s_start + s_local;
                        let strip_j0 = s * strip_cols;
                        let strip_j1 = (strip_j0 + strip_cols).min(tk);
                        let strip_buf =
                            &mut kt_chunk[s_local * hd * strip_cols..][..hd * strip_cols];
                        let mut j = strip_j0;
                        while j + 8 <= strip_j1 {
                            let col = j - strip_j0;
                            let base_k = j * ks + g * hd;
                            transpose_8_keys(
                                &k[base_k..],
                                ks,
                                hd,
                                &mut strip_buf[col..],
                                strip_cols,
                            );
                            for dj in 0..8 {
                                let jj = j + dj;
                                let vh_off = (jj - j_start) * hd;
                                vh_chunk[vh_off..vh_off + hd]
                                    .copy_from_slice(&v[jj * vs + g * hd..][..hd]);
                            }
                            j += 8;
                        }
                        while j < strip_j1 {
                            let col = j - strip_j0;
                            let key = &k[j * ks + g * hd..][..hd];
                            for (e, &value) in key.iter().enumerate() {
                                strip_buf[e * strip_cols + col] = value;
                            }
                            let vh_off = (j - j_start) * hd;
                            vh_chunk[vh_off..vh_off + hd]
                                .copy_from_slice(&v[j * vs + g * hd..][..hd]);
                            j += 1;
                        }
                    }
                });
            }
            0 => {
                team::for_each(kv_heads, |g| {
                    // SAFETY: head g owns its range of both buffers, which outlive the step.
                    let (kt, vh) = unsafe {
                        (
                            kt_ptr.slice_mut(g * keys, keys),
                            vh_ptr.slice_mut(g * tk * hd, tk * hd),
                        )
                    };
                    for j in 0..tk {
                        let key = &k[j * ks + g * hd..][..hd];
                        for (e, value) in key.iter().enumerate() {
                            kt[e * tk + j] = *value;
                        }
                        vh[j * hd..(j + 1) * hd].copy_from_slice(&v[j * vs + g * hd..][..hd]);
                    }
                });
            }
            _ => unreachable!("unsupported strip_cols {strip_cols}"),
        }
        Self {
            kt,
            vh,
            tk,
            hd,
            kv_heads,
            keys,
            strips,
            half: false,
            counts: None,
        }
    }

    /// The scores of `m` queries against the keys of key/value head `g`.
    fn scores(&self, g: usize, m: usize, qh: &[f32], probs: &mut [f32]) {
        let (hd, tk) = (self.hd, self.tk);
        if self.half {
            let each = self.keys;
            let words = each.div_ceil(2);
            let kt = &halves(&self.kt[g * words..][..words])[..each];
            match self.strips {
                true => fgemm::matmul_nn_strips_into_w(qh, m, hd, kt, tk, probs),
                false => fgemm::matmul_nn_into_w(qh, m, hd, kt, tk, probs),
            }
        } else {
            let kt = &self.kt[g * self.keys..][..self.keys];
            match self.strips {
                true => fgemm::matmul_nn_strips_into(qh, m, hd, kt, tk, probs),
                false => fgemm::matmul_nn_into(qh, m, hd, kt, tk, probs),
            }
        }
        if let Some(counts) = &self.counts {
            counts.add_to(probs, tk);
        }
    }

    /// The values of key/value head `g`, weighted by `probs`, for `m` queries.
    fn values(&self, g: usize, m: usize, probs: &[f32], out: &mut [f32]) {
        let (hd, tk) = (self.hd, self.tk);
        let each = tk * hd;
        if self.half {
            let words = each.div_ceil(2);
            let vh = &halves(&self.vh[g * words..][..words])[..each];
            fgemm::matmul_nn_into_w(probs, m, tk, vh, hd, out);
        } else {
            let vh = &self.vh[g * each..][..each];
            fgemm::matmul_nn_into(probs, m, tk, vh, hd, out);
        }
    }
}

/// Transposes 8 consecutive key rows (`8 x hd`, row stride `ks`) into 8
/// consecutive columns of a head-major strip (`hd x 8`, row stride `dst_stride`).
/// Bit-exact across all SIMD and scalar paths.
fn transpose_8_keys(src: &[f32], ks: usize, hd: usize, dst: &mut [f32], dst_stride: usize) {
    if hd == 0 {
        return;
    }
    assert!(src.len() >= 7 * ks + hd && dst.len() >= (hd - 1) * dst_stride + 8);
    let mut e = 0;
    #[cfg(target_arch = "x86_64")]
    if fgemm::level() != fgemm::Level::Scalar && hd >= 8 {
        // SAFETY: `fgemm::level() != Scalar` guarantees AVX2; assert above bounds all accesses.
        e = unsafe { transpose_8_keys_avx2(src.as_ptr(), ks, hd, dst.as_mut_ptr(), dst_stride) };
    }
    #[cfg(target_arch = "aarch64")]
    if fgemm::level() == fgemm::Level::Neon && hd >= 4 {
        // SAFETY: NEON is mandatory on aarch64; assert above bounds all accesses.
        e = unsafe { transpose_8_keys_neon(src.as_ptr(), ks, hd, dst.as_mut_ptr(), dst_stride) };
    }
    while e < hd {
        let out = &mut dst[e * dst_stride..][..8];
        for r in 0..8 {
            out[r] = src[r * ks + e];
        }
        e += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_8_keys_avx2(
    src: *const f32,
    ks: usize,
    hd: usize,
    dst: *mut f32,
    dst_stride: usize,
) -> usize {
    use std::arch::x86_64::*;
    let mut e = 0;
    while e + 8 <= hd {
        let r0 = _mm256_loadu_ps(src.add(e));
        let r1 = _mm256_loadu_ps(src.add(ks + e));
        let r2 = _mm256_loadu_ps(src.add(2 * ks + e));
        let r3 = _mm256_loadu_ps(src.add(3 * ks + e));
        let r4 = _mm256_loadu_ps(src.add(4 * ks + e));
        let r5 = _mm256_loadu_ps(src.add(5 * ks + e));
        let r6 = _mm256_loadu_ps(src.add(6 * ks + e));
        let r7 = _mm256_loadu_ps(src.add(7 * ks + e));
        let t0 = _mm256_unpacklo_ps(r0, r1);
        let t1 = _mm256_unpackhi_ps(r0, r1);
        let t2 = _mm256_unpacklo_ps(r2, r3);
        let t3 = _mm256_unpackhi_ps(r2, r3);
        let t4 = _mm256_unpacklo_ps(r4, r5);
        let t5 = _mm256_unpackhi_ps(r4, r5);
        let t6 = _mm256_unpacklo_ps(r6, r7);
        let t7 = _mm256_unpackhi_ps(r6, r7);
        let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
        let d = dst.add(e * dst_stride);
        _mm256_storeu_ps(d, _mm256_permute2f128_ps::<0x20>(s0, s4));
        _mm256_storeu_ps(d.add(dst_stride), _mm256_permute2f128_ps::<0x20>(s1, s5));
        _mm256_storeu_ps(
            d.add(2 * dst_stride),
            _mm256_permute2f128_ps::<0x20>(s2, s6),
        );
        _mm256_storeu_ps(
            d.add(3 * dst_stride),
            _mm256_permute2f128_ps::<0x20>(s3, s7),
        );
        _mm256_storeu_ps(
            d.add(4 * dst_stride),
            _mm256_permute2f128_ps::<0x31>(s0, s4),
        );
        _mm256_storeu_ps(
            d.add(5 * dst_stride),
            _mm256_permute2f128_ps::<0x31>(s1, s5),
        );
        _mm256_storeu_ps(
            d.add(6 * dst_stride),
            _mm256_permute2f128_ps::<0x31>(s2, s6),
        );
        _mm256_storeu_ps(
            d.add(7 * dst_stride),
            _mm256_permute2f128_ps::<0x31>(s3, s7),
        );
        e += 8;
    }
    e
}

#[cfg(target_arch = "aarch64")]
unsafe fn transpose_8_keys_neon(
    src: *const f32,
    ks: usize,
    hd: usize,
    dst: *mut f32,
    dst_stride: usize,
) -> usize {
    use std::arch::aarch64::*;
    let mut e = 0;
    while e + 4 <= hd {
        let d = dst.add(e * dst_stride);
        for half in 0..2 {
            let base = src.add(half * 4 * ks + e);
            let r0 = vld1q_f32(base);
            let r1 = vld1q_f32(base.add(ks));
            let r2 = vld1q_f32(base.add(2 * ks));
            let r3 = vld1q_f32(base.add(3 * ks));
            let t0 = vreinterpretq_u64_f32(vtrn1q_f32(r0, r1));
            let t1 = vreinterpretq_u64_f32(vtrn2q_f32(r0, r1));
            let t2 = vreinterpretq_u64_f32(vtrn1q_f32(r2, r3));
            let t3 = vreinterpretq_u64_f32(vtrn2q_f32(r2, r3));
            let col = half * 4;
            vst1q_f32(d.add(col), vreinterpretq_f32_u64(vtrn1q_u64(t0, t2)));
            vst1q_f32(
                d.add(dst_stride + col),
                vreinterpretq_f32_u64(vtrn1q_u64(t1, t3)),
            );
            vst1q_f32(
                d.add(2 * dst_stride + col),
                vreinterpretq_f32_u64(vtrn2q_u64(t0, t2)),
            );
            vst1q_f32(
                d.add(3 * dst_stride + col),
                vreinterpretq_f32_u64(vtrn2q_u64(t1, t3)),
            );
        }
        e += 4;
    }
    e
}

/// The buffers of a `HeadMajor` while tasks fill it.
pub(crate) struct HeadTiles {
    kt: team::SendPtr<f32>,
    vh: team::SendPtr<f32>,
    tk: usize,
    hd: usize,
    keys: usize,
    strip: usize,
    half: bool,
}

impl HeadTiles {
    /// `values` from place `at` on of head `h` of `buf`, whose heads have
    /// `each` values.
    unsafe fn put(
        &self,
        buf: team::SendPtr<f32>,
        (h, each): (usize, usize),
        at: usize,
        values: &[f32],
    ) {
        if self.half {
            // SAFETY of the cast: an f32 has the size of two u16.
            let head = buf.as_mut_ptr().add(h * each.div_ceil(2)).cast::<u16>();
            narrow(
                values,
                std::slice::from_raw_parts_mut(head.add(at), values.len()),
            );
        } else {
            buf.slice_mut(h * each + at, values.len())
                .copy_from_slice(values);
        }
    }

    /// Keys: columns `col..` of all heads for the rows from `first` on, which
    /// starts a strip. `tile` has a row of `width` columns for each key.
    ///
    /// # Safety
    /// No other thread writes these columns of these rows, and the
    /// `HeadMajor` lives.
    pub(crate) unsafe fn put_keys(&self, tile: &[f32], width: usize, first: usize, col: usize) {
        const MOST: usize = 128;
        let (h, e) = (col / self.hd, col % self.hd);
        let run = if self.strip == 0 { MOST } else { self.strip };
        let mut line = [0.0f32; MOST];
        for (i, rows) in tile.chunks(run * width).enumerate() {
            let (j, len) = (first + i * run, rows.len() / width);
            for column in 0..width {
                for (slot, row) in line.iter_mut().zip(rows.chunks_exact(width)) {
                    *slot = row[column];
                }
                let at = match self.strip {
                    0 => (e + column) * self.tk + j,
                    s => j / s * self.hd * s + (e + column) * s,
                };
                self.put(self.kt, (h, self.keys), at, &line[..len]);
            }
        }
    }

    /// Values, as `put_keys`.
    ///
    /// # Safety
    /// As `put_keys`.
    pub(crate) unsafe fn put_values(&self, tile: &[f32], width: usize, first: usize, col: usize) {
        let (h, e) = (col / self.hd, col % self.hd);
        for (r, row) in tile.chunks_exact(width).enumerate() {
            let at = (first + r) * self.hd + e;
            self.put(self.vh, (h, self.tk * self.hd), at, row);
        }
    }
}

/// Attention of query head `h` for `rows` of the `tq` queries, on the calling
/// thread: `emit` gets each row and its `hd` values.
#[allow(clippy::too_many_arguments)]
fn attention_rows(
    (q, qs): (&[f32], usize),
    (tq, tk): (usize, usize),
    hd: usize,
    (h, rows): (usize, std::ops::Range<usize>),
    causal: bool,
    scores: impl Fn(usize, usize, &[f32], &mut [f32]),
    values: impl Fn(usize, usize, &[f32], &mut [f32]),
    mut emit: impl FnMut(usize, &[f32]),
) {
    let scale = 1.0 / (hd as f32).sqrt();
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let m = rows.len();
        let need = m * (2 * hd + tk);
        if scratch.len() < need {
            scratch.resize(need, 0.0);
        }
        let (qh, rest) = scratch.split_at_mut(m * hd);
        let (probs, rest) = rest.split_at_mut(m * tk);
        let heads_out = &mut rest[..m * hd];
        for (row, i) in qh.chunks_exact_mut(hd).zip(rows.clone()) {
            for (o, x) in row.iter_mut().zip(&q[i * qs + h * hd..][..hd]) {
                *o = x * scale;
            }
        }
        let span = crate::prof::span(crate::prof::Stage::Scores);
        scores(h, m, qh, probs);
        span.end();
        let softmax = crate::prof::span(crate::prof::Stage::Softmax);
        softmax_rows(probs, tk, |local| match causal {
            true => tk - tq + rows.start + local + 1,
            false => tk,
        });
        softmax.end();
        let _values = crate::prof::span(crate::prof::Stage::Values);
        values(h, m, probs, heads_out);
        for (part, i) in heads_out.chunks_exact(hd).zip(rows) {
            emit(i, part);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn attention_chunks(
    (q, qs): (&[f32], usize),
    (tq, tk): (usize, usize),
    (d, heads, kv_heads, hd): (usize, usize, usize, usize),
    causal: bool,
    scores: impl Fn(usize, usize, &[f32], &mut [f32]) + Sync,
    values: impl Fn(usize, usize, &[f32], &mut [f32]) + Sync,
) -> Buf {
    assert_eq!(hd * heads, d);
    if tq == 0 || tk == 0 {
        return Buf::zeroed(tq.saturating_mul(d));
    }
    assert!(kv_heads > 0 && heads > 0 && heads.is_multiple_of(kv_heads) && hd > 0);
    let chunk = ATTENTION_ROWS.min(tq);
    let chunks = tq.div_ceil(chunk);
    let mut out = Buf::scratch(tq * d);
    let out_ptr = team::SendPtr::new(&mut out);
    let run_task = |task: usize| {
        let (h, c) = (task / chunks, task % chunks);
        let rows = c * chunk..((c + 1) * chunk).min(tq);
        attention_rows(
            (q, qs),
            (tq, tk),
            hd,
            (h, rows),
            causal,
            &scores,
            &values,
            |i, part| {
                // SAFETY: row i, head h belongs to this task only; `out` outlives the step.
                unsafe { out_ptr.slice_mut(i * d + h * hd, hd) }.copy_from_slice(part);
            },
        );
    };
    team::for_each(heads * chunks, run_task);
    out
}

pub fn attention_with(
    (q, qs): (&[f32], usize),
    kv: &HeadMajor,
    tq: usize,
    (d, heads): (usize, usize),
    causal: bool,
) -> Buf {
    let _span = crate::prof::span(crate::prof::Stage::Attention);
    let (hd, tk) = (kv.hd, kv.tk);
    if tq == 0 {
        return Buf::scratch(0);
    }
    assert!(heads > 0 && kv.kv_heads > 0 && heads.is_multiple_of(kv.kv_heads));
    let group = heads / kv.kv_heads;
    attention_chunks(
        (q, qs),
        (tq, tk),
        (d, heads, kv.kv_heads, hd),
        causal,
        |h, m, qh, probs| kv.scores(h / group, m, qh, probs),
        |h, m, probs, out| kv.values(h / group, m, probs, out),
    )
}

/// `attention_with` for query head `h`, on the calling thread, into columns
/// `h * hd..` of `out`, whose rows are `d` apart.
///
/// # Safety
/// `out` must point to `tq * d` floats, and no other thread may use the
/// columns of head `h`.
pub(crate) unsafe fn attention_with_head(
    (q, qs): (&[f32], usize),
    kv: &HeadMajor,
    h: usize,
    tq: usize,
    (d, heads): (usize, usize),
    causal: bool,
    out: *mut f32,
) {
    let (hd, tk) = (kv.hd, kv.tk);
    assert!(hd * heads == d && h < heads && tk > 0);
    assert!(kv.kv_heads > 0 && heads.is_multiple_of(kv.kv_heads));
    let group = heads / kv.kv_heads;
    for start in (0..tq).step_by(ATTENTION_ROWS) {
        attention_rows(
            (q, qs),
            (tq, tk),
            hd,
            (h, start..(start + ATTENTION_ROWS).min(tq)),
            causal,
            |h, m, qh, probs| kv.scores(h / group, m, qh, probs),
            |h, m, probs, out| kv.values(h / group, m, probs, out),
            // SAFETY: the caller owns the columns of head `h` of `tq` rows.
            |i, part| unsafe {
                std::ptr::copy_nonoverlapping(part.as_ptr(), out.add(i * d + h * hd), hd);
            },
        );
    }
}

/// Persistent head-major key/value cache for autoregressive decoder steps:
/// stores contiguous `[tk][hd]` rows per KV head so decode appends in O(1)
/// and runs GQA directly without rebuilding `HeadMajor` every token.
#[derive(Debug)]
pub struct HeadCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    kv_heads: usize,
    hd: usize,
}

impl HeadCache {
    pub fn new(kv_heads: usize, max_len: usize, hd: usize) -> Self {
        let cap = max_len.saturating_mul(hd);
        Self {
            k: (0..kv_heads).map(|_| Vec::with_capacity(cap)).collect(),
            v: (0..kv_heads).map(|_| Vec::with_capacity(cap)).collect(),
            kv_heads,
            hd,
        }
    }

    pub fn append_strided(&mut self, src: &[f32], stride: usize, k_off: usize, v_off: usize) {
        let hd = self.hd;
        for row in src.chunks_exact(stride) {
            for g in 0..self.kv_heads {
                let off = g * hd;
                self.k[g].extend_from_slice(&row[k_off + off..][..hd]);
                self.v[g].extend_from_slice(&row[v_off + off..][..hd]);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.k.first().map_or(0, |h| h.len() / self.hd.max(1))
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn head(&self, g: usize) -> (&[f32], &[f32]) {
        (&self.k[g], &self.v[g])
    }
}

multiversion! {
    /// Scores `probs[r * tk + j] = dot(qh[r * hd..][..hd], keys[j * hd..][..hd])`
    /// with a fixed 8-lane reduction order so every ISA gives identical bits,
    /// reading each key row once per pair of query heads or rows.
    fn step_scores_gqa(qh: &[f32], queries: usize, keys: &[f32], tk: usize, probs: &mut [f32]) {
        let hd = qh.len().checked_div(queries).unwrap_or(0);
        let mut r = 0;
        while r + 2 <= queries {
            let (ac0, at0) = qh[r * hd..][..hd].as_chunks::<8>();
            let (ac1, at1) = qh[(r + 1) * hd..][..hd].as_chunks::<8>();
            let (p0, p1) = probs[r * tk..(r + 2) * tk].split_at_mut(tk);
            for j in 0..tk {
                let k = &keys[j * hd..][..hd];
                let (bc, bt) = k.as_chunks::<8>();
                let mut acc0 = [0.0f32; 8];
                let mut acc1 = [0.0f32; 8];
                for ((x0, x1), y) in ac0.iter().zip(ac1).zip(bc) {
                    for i in 0..8 {
                        acc0[i] += x0[i] * y[i];
                        acc1[i] += x1[i] * y[i];
                    }
                }
                let mut sum0 = ((acc0[0] + acc0[4]) + (acc0[1] + acc0[5]))
                    + ((acc0[2] + acc0[6]) + (acc0[3] + acc0[7]));
                let mut sum1 = ((acc1[0] + acc1[4]) + (acc1[1] + acc1[5]))
                    + ((acc1[2] + acc1[6]) + (acc1[3] + acc1[7]));
                for ((&x0, &x1), &y) in at0.iter().zip(at1).zip(bt) {
                    sum0 += x0 * y;
                    sum1 += x1 * y;
                }
                p0[j] = sum0;
                p1[j] = sum1;
            }
            r += 2;
        }
        while r < queries {
            let (ac, at) = qh[r * hd..][..hd].as_chunks::<8>();
            let row_probs = &mut probs[r * tk..(r + 1) * tk];
            for (j, p) in row_probs.iter_mut().enumerate() {
                let k = &keys[j * hd..][..hd];
                let (bc, bt) = k.as_chunks::<8>();
                let mut acc = [0.0f32; 8];
                for (x, y) in ac.iter().zip(bc) {
                    for i in 0..8 {
                        acc[i] += x[i] * y[i];
                    }
                }
                let mut sum =
                    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
                for (&x, &y) in at.iter().zip(bt) {
                    sum += x * y;
                }
                *p = sum;
            }
            r += 1;
        }
    }
}

/// Computes one KV head group of single-token GQA attention (`group` query heads
/// over `tk` `[tk][hd]` keys/values) directly into `dst` (`group * hd`), using
/// thread-local scratch and zero thread-pool dispatch.
pub(crate) fn attention_group_step(
    q_group: &[f32],
    kh: &[f32],
    vh: &[f32],
    group: usize,
    tk: usize,
    hd: usize,
    dst: &mut [f32],
) {
    let scale = 1.0 / (hd as f32).sqrt();
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let need = group * (hd + tk);
        if scratch.len() < need {
            scratch.resize(need, 0.0);
        }
        let (qh, probs) = scratch.split_at_mut(group * hd);
        let probs = &mut probs[..group * tk];
        for (o, &x) in qh.iter_mut().zip(q_group) {
            *o = x * scale;
        }
        let scores = crate::prof::span(crate::prof::Stage::Scores);
        step_scores_gqa(qh, group, kh, tk, probs);
        scores.end();
        let softmax = crate::prof::span(crate::prof::Stage::Softmax);
        softmax_rows(probs, tk, |_| tk);
        softmax.end();
        let _values = crate::prof::span(crate::prof::Stage::Values);
        fgemm::matmul_nn_into(probs, group, tk, vh, hd, dst);
    });
}

/// Single-token GQA step reading persistent head-major `[tk][hd]` cache directly
/// into `out`, grouping `heads / kv_heads` query heads per KV head and sharing `K`/`V` reads.
pub fn attention_step_gqa(q: &[f32], kv: &HeadCache, (d, heads): (usize, usize)) -> Buf {
    let _span = crate::prof::span(crate::prof::Stage::StepAttention);
    if d == 0 || heads == 0 || kv.kv_heads == 0 {
        return Buf::zeroed(d);
    }
    let hd = kv.hd;
    assert_eq!(hd * heads, d);
    assert!(heads.is_multiple_of(kv.kv_heads) && q.len() >= d);
    let group = heads / kv.kv_heads;
    let tk = kv.len();
    let mut out = Buf::scratch(d);
    if tk == 0 {
        out.fill(0.0);
        return out;
    }
    let out_ptr = team::SendPtr::new(&mut out);
    let run_group = |g: usize| {
        let (kh, vh) = kv.head(g);
        // SAFETY: KV group `g` owns contiguous output range `g * group * hd..`; `out` outlives step.
        let dst = unsafe { out_ptr.slice_mut(g * group * hd, group * hd) };
        attention_group_step(
            &q[g * group * hd..][..group * hd],
            kh,
            vh,
            group,
            tk,
            hd,
            dst,
        );
    };
    team::for_each(kv.kv_heads, run_group);
    out
}

/// Attention over a persistent `HeadCache`: single-token steps run `attention_step_gqa`;
/// multi-row prefill reads each cached `[tk][hd]` head directly without copying `HeadMajor`.
pub fn attention_cache(
    (q, qs): (&[f32], usize),
    kv: &HeadCache,
    tq: usize,
    (d, heads): (usize, usize),
    causal: bool,
) -> Buf {
    if tq == 0 || d == 0 || heads == 0 || kv.kv_heads == 0 || kv.is_empty() {
        return Buf::zeroed(tq.saturating_mul(d));
    }
    if tq == 1 {
        return attention_step_gqa(&q[..d], kv, (d, heads));
    }
    let _span = crate::prof::span(crate::prof::Stage::StepAttention);
    assert!(heads.is_multiple_of(kv.kv_heads));
    let group = heads / kv.kv_heads;
    let (tk, hd) = (kv.len(), kv.hd);
    attention_chunks(
        (q, qs),
        (tq, tk),
        (d, heads, kv.kv_heads, hd),
        causal,
        |h, m, qh, probs| step_scores_gqa(qh, m, kv.head(h / group).0, tk, probs),
        |h, m, probs, out| fgemm::matmul_nn_into(probs, m, tk, kv.head(h / group).1, hd, out),
    )
}

multiversion! {
    /// Scores `probs[j] = dot(qh, keys[j * stride + head_off..][..hd])` with a
    /// fixed 8-lane reduction order so every ISA gives identical bits.
    fn step_scores(qh: &[f32], keys: &[f32], stride: usize, head_off: usize, probs: &mut [f32]) {
        let hd = qh.len();
        let (ac, at) = qh.as_chunks::<8>();
        for (j, p) in probs.iter_mut().enumerate() {
            let k = &keys[j * stride + head_off..][..hd];
            let (bc, bt) = k.as_chunks::<8>();
            let mut acc = [0.0f32; 8];
            for (x, y) in ac.iter().zip(bc) {
                for i in 0..8 {
                    acc[i] += x[i] * y[i];
                }
            }
            let mut sum =
                ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
            for (&x, &y) in at.iter().zip(bt) {
                sum += x * y;
            }
            *p = sum;
        }
    }
}

multiversion! {
    /// `dst = sum_j probs[j] * values[j * stride + head_off..][..hd]`.
    fn step_weighted_sum(
        probs: &[f32],
        values: &[f32],
        stride: usize,
        head_off: usize,
        dst: &mut [f32],
    ) {
        let hd = dst.len();
        dst.fill(0.0);
        for (j, &w) in probs.iter().enumerate() {
            let v = &values[j * stride + head_off..][..hd];
            for (o, &val) in dst.iter_mut().zip(v) {
                *o += w * val;
            }
        }
    }
}

/// Runs one `(seq_row, kv_group)` GQA step task directly on the calling thread
/// (for persistent CPU megakernel sessions) and delivers each query head's `hd`
/// outputs in L1d scratch to `on_head(head_idx, head_out)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_step_kv_group(
    q_row: &[f32],
    keys: &[f32],
    values: &[f32],
    (heads, kv_heads, hd): (usize, usize, usize),
    g: usize,
    mut on_head: impl FnMut(usize, &[f32]),
) {
    let group = heads / kv_heads;
    let stride = kv_heads * hd;
    let tk = keys.len() / stride;
    let head_off = g * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let need = tk + 2 * hd;
        if scratch.len() < need {
            scratch.resize(need, 0.0);
        }
        if tk == 0 {
            let zeros = &mut scratch[..hd];
            zeros.fill(0.0);
            for h in g * group..(g + 1) * group {
                on_head(h, zeros);
            }
            return;
        }
        let (probs, rest) = scratch.split_at_mut(tk);
        let (qh, dst) = rest.split_at_mut(hd);
        let dst = &mut dst[..hd];
        for h in g * group..(g + 1) * group {
            for (o, x) in qh.iter_mut().zip(&q_row[h * hd..][..hd]) {
                *o = x * scale;
            }
            step_scores(qh, keys, stride, head_off, probs);
            softmax_rows(probs, tk, |_| tk);
            step_weighted_sum(probs, values, stride, head_off, dst);
            on_head(h, dst);
        }
    });
}

/// The self-attention of one decoder step: sequence `b` asks its one query
/// (row `b` of `q`, stride `qs`) over its own keys and values (`cache(b)`:
/// one row of `kv_heads * hd` values for each token so far). Reads keys and
/// values directly from the cache without transposing or copying into a
/// `HeadMajor` buffer. `out` is `sequences x d`.
pub fn attention_steps<'a>(
    (q, qs): (&[f32], usize),
    cache: impl Fn(usize) -> (&'a [f32], &'a [f32]) + Sync,
    sequences: usize,
    (d, heads, kv_heads): (usize, usize, usize),
    out: &mut [f32],
) {
    let _span = crate::prof::span(crate::prof::Stage::StepAttention);
    if sequences == 0 || d == 0 || heads == 0 || kv_heads == 0 {
        return;
    }
    let hd = d / heads;
    let group = heads / kv_heads;
    let stride = kv_heads * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    assert!(out.len() >= sequences * d);
    let out_ptr = team::SendPtr::new(out);
    team::for_each(sequences * kv_heads, |task| {
        let (b, g) = (task / kv_heads, task % kv_heads);
        let (keys, values) = cache(b);
        let tk = keys.len() / stride;
        let head_off = g * hd;
        if tk == 0 {
            for h in g * group..(g + 1) * group {
                // SAFETY: head h of sequence b belongs to this task only; `out` outlives the step.
                unsafe { out_ptr.slice_mut(b * d + h * hd, hd) }.fill(0.0);
            }
            return;
        }
        SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let need = tk + hd;
            if scratch.len() < need {
                scratch.resize(need, 0.0);
            }
            let (probs, rest) = scratch.split_at_mut(tk);
            let qh = &mut rest[..hd];
            for h in g * group..(g + 1) * group {
                for (o, x) in qh.iter_mut().zip(&q[b * qs + h * hd..][..hd]) {
                    *o = x * scale;
                }
                step_scores(qh, keys, stride, head_off, probs);
                softmax_rows(probs, tk, |_| tk);
                // SAFETY: head h of sequence b belongs to this task only; `out` outlives the step.
                let dst = unsafe { out_ptr.slice_mut(b * d + h * hd, hd) };
                step_weighted_sum(probs, values, stride, head_off, dst);
            }
        });
    });
}

/// Softmax of each row of `scores` (rows of `width` values), in place. Row
/// `r` sees its first `visible(r)` keys; the others get no weight. Each row
/// adds its exponentials in the order of its values. With a pass for the
/// maximum, one for `exp`, and one for the sum, a row of 1,500 values took
/// 3,400 cycles, where its `exp` takes 1,800. So a group of rows (as many as
/// `activation::exp_sums` takes side by side) gets its maximums, then one
/// pass for `exp` and the sums.
pub(crate) fn softmax_rows(scores: &mut [f32], width: usize, visible: impl Fn(usize) -> usize) {
    if width == 0 {
        return;
    }
    for (g, group) in scores.chunks_mut(activation::SIDE * width).enumerate() {
        let rows = group.len() / width;
        let mut max = [0.0f32; activation::SIDE];
        for (r, row) in group.chunks_exact_mut(width).enumerate() {
            // A key with no weight is minus infinity and leaves a maximum as it is.
            let vis = visible(g * activation::SIDE + r).min(width);
            row[vis..].fill(f32::NEG_INFINITY);
            max[r] = activation::max(row);
        }
        let mut sum = [0.0f32; activation::SIDE];
        activation::exp_sums(group, width, &max[..rows], &mut sum[..rows]);
        for ((row, sum), m) in group.chunks_exact_mut(width).zip(sum).zip(max) {
            if m.is_finite() && sum > 0.0 && sum.is_finite() {
                scale_slice(row, 1.0 / sum);
            } else {
                row.fill(0.0);
            }
        }
    }
}

thread_local! {
    /// The sine and cosine of each pair of `Rotary::apply` for one row. It
    /// grows once per thread, so a task allocates nothing.
    static TURNS: std::cell::RefCell<Vec<(f32, f32)>> = const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
    /// One attention task's queries, probabilities, and head output. It grows
    /// to the largest task once per thread and is then reused.
    static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

const ATTENTION_ROWS: usize = 48;

/// Index of the largest value; the first one wins a tie.
pub fn argmax(values: &[f32]) -> usize {
    if values.len() <= 32 {
        let mut best = 0;
        if let Some(&first) = values.first() {
            let mut best_val = first;
            for (i, &v) in values.iter().enumerate().skip(1) {
                if v > best_val {
                    best_val = v;
                    best = i;
                }
            }
        }
        return best;
    }
    let mut best = 0;
    argmax_blocks(values, &mut best);
    best
}

multiversion! {
    /// Scans in 32-element branchless blocks so long logit rows (e.g. 8,192
    /// transducer tokens) vectorize while preserving exact first-wins ties.
    fn argmax_blocks(values: &[f32], out: &mut usize) {
        let mut best = 0usize;
        let mut best_val = values[0];
        let (chunks, tail) = values.as_chunks::<32>();
        for (block, chunk) in chunks.iter().enumerate() {
            if chunk.iter().fold(false, |hit, &v| hit | (v > best_val)) {
                let base = block * 32;
                for (j, &v) in chunk.iter().enumerate() {
                    if v > best_val {
                        best_val = v;
                        best = base + j;
                    }
                }
            }
        }
        let base = chunks.len() * 32;
        for (j, &v) in tail.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best = base + j;
            }
        }
        *out = best;
    }
}

/// Im2col for a 1-D convolution over time-major `x` (`frames x channels`):
/// output row `t` holds `x[t * stride + tap - pad][c]` at `c * kernel + tap`,
/// the order of a `[out][in][kernel]` weight. Positions outside are zero.
pub fn conv_columns(
    x: &[f32],
    (frames, channels): (usize, usize),
    (kernel, stride, pad): (usize, usize, usize),
    out_frames: usize,
) -> Buf {
    let row_len = channels * kernel;
    let mut cols = Buf::scratch(out_frames * row_len);
    if out_frames == 0 || row_len == 0 {
        return cols;
    }
    let rows_per_task = team::balanced_rows(out_frames, row_len);
    team::chunks_mut(&mut cols, rows_per_task * row_len, |block, chunk| {
        let first = block * rows_per_task;
        column_rows(x, (frames, channels), (kernel, stride, pad), first, chunk);
    });
    cols
}

/// The rows of `conv_columns` from row `first` on into `out`.
fn column_rows(
    x: &[f32],
    (frames, channels): (usize, usize),
    (kernel, stride, pad): (usize, usize, usize),
    first: usize,
    out: &mut [f32],
) {
    if kernel == 3 {
        for (r, row) in out.chunks_exact_mut(channels * 3).enumerate() {
            let base = (first + r) * stride;
            let s0 = base.checked_sub(pad).filter(|&s| s < frames);
            let s1 = (base + 1).checked_sub(pad).filter(|&s| s < frames);
            let s2 = (base + 2).checked_sub(pad).filter(|&s| s < frames);
            if let (Some(a), Some(b), Some(c)) = (s0, s1, s2) {
                let xa = &x[a * channels..][..channels];
                let xb = &x[b * channels..][..channels];
                let xc = &x[c * channels..][..channels];
                for (((dst, &va), &vb), &vc) in row
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(xa)
                    .zip(xb)
                    .zip(xc)
                {
                    dst[0] = va;
                    dst[1] = vb;
                    dst[2] = vc;
                }
            } else {
                let xa = s0.map(|s| &x[s * channels..][..channels]);
                let xb = s1.map(|s| &x[s * channels..][..channels]);
                let xc = s2.map(|s| &x[s * channels..][..channels]);
                for (c, dst) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    dst[0] = xa.map_or(0.0, |s| s[c]);
                    dst[1] = xb.map_or(0.0, |s| s[c]);
                    dst[2] = xc.map_or(0.0, |s| s[c]);
                }
            }
        }
        return;
    }
    for (r, row) in out.chunks_exact_mut(channels * kernel).enumerate() {
        let t = first + r;
        for tap in 0..kernel {
            match (t * stride + tap).checked_sub(pad).filter(|s| *s < frames) {
                Some(s) => {
                    let input = &x[s * channels..][..channels];
                    for (c, &v) in input.iter().enumerate() {
                        row[c * kernel + tap] = v;
                    }
                }
                None => {
                    for c in 0..channels {
                        row[c * kernel + tap] = 0.0;
                    }
                }
            }
        }
    }
}

/// Output frames of one task of `conv_strips`: the columns of 512 channels
/// and 3 taps take 0.6 MB, which stay in the L2 cache of the core.
const CONV_STRIP: usize = 96;

/// The product of each of `convs` with the `conv_columns` of its own
/// `channels` of `x` (`frames x (convs * channels)`), side by side in rows of
/// all outputs. A task makes the columns of one strip, multiplies them, and
/// calls `finish` on the outputs, so the columns, `kernel` times the input,
/// never go to memory: 400 MB for 20 s of audio in wav2vec 2.0. A row does
/// not depend on the strip around it.
pub fn conv_strips(
    convs: &[Dense],
    x: &[f32],
    (frames, channels): (usize, usize),
    (kernel, stride, pad): (usize, usize, usize),
    out_frames: usize,
    finish: impl Fn(&mut [f32]) + Sync,
) -> Buf {
    let groups = convs.len();
    let width = convs[0].out_features;
    assert_eq!(x.len(), frames * groups * channels);
    let mut out = Buf::scratch(out_frames * groups * width);
    let split = (groups > 1).then(|| {
        let mut split = Buf::scratch(x.len());
        team::chunks_mut(&mut split, frames * channels, |g, part| {
            let rows = x.chunks_exact(groups * channels);
            for (row, values) in rows.zip(part.chunks_exact_mut(channels)) {
                values.copy_from_slice(&row[g * channels..][..channels]);
            }
        });
        split
    });
    let input = split.as_deref().unwrap_or(x);
    let input = |g: usize| &input[g * frames * channels..][..frames * channels];
    let out_ptr = team::SendPtr::new(&mut out);
    // The outputs of group `g` from frame `first` on, to their columns.
    let place = |g: usize, first: usize, product: &[f32]| {
        for (r, row) in product.chunks_exact(width).enumerate() {
            let at = ((first + r) * groups + g) * width;
            // SAFETY: a row of one group belongs to one task only; `out` outlives the tasks.
            unsafe { out_ptr.slice_mut(at, width) }.copy_from_slice(row);
        }
    };
    // On the GPU, one product for each group: every strip would be a round trip.
    if convs.iter().any(Dense::has_gpu_copy) {
        for (g, conv) in convs.iter().enumerate() {
            let shape = (kernel, stride, pad);
            let cols = conv_columns(input(g), (frames, channels), shape, out_frames);
            let mut product = conv.forward(&cols, out_frames);
            finish(&mut product);
            place(g, 0, &product);
        }
        return out;
    }
    // Persistent column-partitioned strip loop for single-group convolutions with
    // large weights (Whisper conv1/conv2, wav2vec2): each worker owns a fixed
    // 1/P slice of the weights across all strips (L2/L3 resident instead of
    // streaming the entire weight matrix 2x per strip), writes directly into `out`,
    // and avoids all per-strip worker `Buf::scratch` pool allocations.
    if groups == 1
        && out_frames >= 64
        && team::persistent_enabled()
        && convs[0].supports_persistent_cpu()
        && convs[0]
            .quant_spec()
            .is_none_or(|s| (channels * kernel).is_multiple_of(s.group))
        && width.saturating_mul(channels).saturating_mul(kernel) >= 131_072
    {
        const PERSIST_STRIP: usize = 64;
        let conv = &convs[0];
        let row_len = channels * kernel;
        let q_spec = conv.quant_spec();
        let mut cols_buf = if q_spec.is_none() {
            Buf::scratch(PERSIST_STRIP * row_len)
        } else {
            Buf::scratch(0)
        };
        let cols_ptr = team::SendPtr::new(&mut cols_buf);
        let mut q_buf = q_spec.map(|spec| {
            crate::cpu::kernels::Quantized::workspace(PERSIST_STRIP, row_len, row_len / spec.group)
        });
        let q_ref = q_buf.as_mut().map(crate::cpu::kernels::Quantized::slab);
        let src = input(0);
        team::persistent_run(|w| {
            SCRATCH.with(|scratch| {
                let mut row_scratch = scratch.borrow_mut();
                if q_spec.is_some() && row_scratch.len() < row_len {
                    row_scratch.resize(row_len, 0.0);
                }
                let mut first = 0;
                while first < out_frames {
                    let rows = PERSIST_STRIP.min(out_frames - first);
                    let my_rows = w.range(rows);
                    if let (Some(spec), Some(slab)) = (q_spec, q_ref.as_ref()) {
                        let tmp = &mut row_scratch[..row_len];
                        for r in my_rows.clone() {
                            column_rows(
                                src,
                                (frames, channels),
                                (kernel, stride, pad),
                                first + r,
                                tmp,
                            );
                            // SAFETY: worker owns row `r` of `slab` exclusively until barrier.
                            unsafe { slab.put(spec, tmp, r, row_len, 0) };
                        }
                    } else if !my_rows.is_empty() {
                        // SAFETY: worker owns `my_rows` of `cols_buf` exclusively until barrier.
                        let dst = unsafe {
                            cols_ptr.slice_mut(my_rows.start * row_len, my_rows.len() * row_len)
                        };
                        column_rows(
                            src,
                            (frames, channels),
                            (kernel, stride, pad),
                            first + my_rows.start,
                            dst,
                        );
                    }
                    w.barrier();
                    let q_opt = q_spec.zip(q_ref.as_ref()).map(|(spec, slab)| {
                        // SAFETY: all rows `0..rows` were written before the barrier.
                        unsafe { slab.view(rows, row_len, spec.group) }
                    });
                    // SAFETY: `cols_buf` was filled for `0..rows` before the barrier (when float),
                    // and `forward_worker_into` writes disjoint column ranges of `out[first..]`.
                    unsafe {
                        let cols_slice = if q_spec.is_none() {
                            cols_ptr.slice(0, rows * row_len)
                        } else {
                            &[]
                        };
                        conv.forward_worker_into(
                            cols_slice,
                            q_opt,
                            rows,
                            out_ptr.as_mut_ptr().add(first * width),
                            w,
                        );
                    }
                    w.barrier();
                    if !my_rows.is_empty() {
                        // SAFETY: all columns of `out[first..first + rows]` completed before barrier;
                        // each worker finishes its own disjoint row slice in-place.
                        let dst = unsafe {
                            out_ptr
                                .slice_mut((first + my_rows.start) * width, my_rows.len() * width)
                        };
                        finish(dst);
                    }
                    first += rows;
                }
            });
        });
        return out;
    }
    let strips = out_frames.div_ceil(CONV_STRIP);
    team::for_each(groups * strips, |task| {
        let (g, first) = (task / strips, task % strips * CONV_STRIP);
        let rows = CONV_STRIP.min(out_frames - first);
        let mut cols = Buf::scratch(rows * channels * kernel);
        column_rows(
            input(g),
            (frames, channels),
            (kernel, stride, pad),
            first,
            &mut cols,
        );
        let mut product = convs[g].forward(&cols, rows);
        finish(&mut product);
        place(g, first, &product);
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(len: usize, seed: u32) -> Vec<f32> {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 8) as f32 / (1 << 23) as f32 - 1.0
        };
        (0..len).map(|_| next()).collect()
    }

    #[test]
    fn halved_keys_and_values_give_the_bits_of_rounded_ones() {
        let (tq, tk, heads, hd) = (5, 70, 3, 24);
        let d = heads * hd;
        let rounded = |values: Vec<f32>| -> Vec<f32> {
            let half = |v: f32| crate::cpu::tensors::f32_to_f16(v);
            let whole = |h: u16| crate::cpu::tensors::f16_to_f32(h);
            values.into_iter().map(|v| whole(half(v))).collect()
        };
        let q = noise(tq * d, 1);
        let (k, v) = (noise(tk * d, 2), noise(tk * d, 3));
        let of = |k: &[f32], v: &[f32]| HeadMajor::new((k, d), (v, d), tk, (hd, heads));
        let got = attention_with((&q, d), &of(&k, &v).halved(), tq, (d, heads), false);
        let kv = of(&rounded(k), &rounded(v));
        let want = attention_with((&q, d), &kv, tq, (d, heads), false);
        assert_eq!(&*got, &*want);
    }

    #[test]
    fn head_tiles_give_the_attention_of_head_major() {
        let (tq, tk, heads, hd, width, rows) = (5, 70, 3, 32, 16, 64);
        let d = heads * hd;
        let (q, k, v) = (noise(tq * d, 1), noise(tk * d, 2), noise(tk * d, 3));
        for half in [false, true] {
            let whole = HeadMajor::new((&k, d), (&v, d), tk, (hd, heads));
            let whole = if half { whole.halved() } else { whole };
            let mut tiled = HeadMajor::blank(tk, (hd, heads), half);
            let tiles = tiled.tiles();
            for first in (0..tk).step_by(rows) {
                for col in (0..d).step_by(width) {
                    let cut = |x: &[f32]| -> Vec<f32> {
                        let rows = first..(first + rows).min(tk);
                        rows.flat_map(|r| x[r * d + col..][..width].to_vec())
                            .collect()
                    };
                    // SAFETY: one thread, and `tiled` lives.
                    unsafe {
                        tiles.put_keys(&cut(&k), width, first, col);
                        tiles.put_values(&cut(&v), width, first, col);
                    }
                }
            }
            let run = |kv: &HeadMajor| attention_with((&q, d), kv, tq, (d, heads), false);
            assert_eq!(&*run(&tiled), &*run(&whole), "half {half}");
        }
    }

    #[test]
    fn conv_strips_give_the_bits_of_whole_products() {
        let (groups, channels, width, kernel) = (3, 4, 16, 8);
        let convs: Vec<Dense> = (0..groups)
            .map(|g| {
                let weight = noise(width * channels * kernel, 7 + g as u32);
                let bias = noise(width, 70 + g as u32);
                Dense::new(weight, Some(bias), width, channels * kernel).unwrap()
            })
            .collect();
        for (frames, stride, pad) in [(9, 1, 4), (2 * CONV_STRIP + 5, 1, 4), (700, 2, 0)] {
            let out_frames = (frames + 2 * pad - kernel) / stride + 1;
            let x = noise(frames * groups * channels, 3);
            let got = conv_strips(
                &convs,
                &x,
                (frames, channels),
                (kernel, stride, pad),
                out_frames,
                |rows| Gelu::Exact.apply(rows, width),
            );
            for (g, conv) in convs.iter().enumerate() {
                let rows = x.chunks_exact(groups * channels);
                let own: Vec<f32> = rows
                    .flat_map(|row| row[g * channels..][..channels].to_vec())
                    .collect();
                let cols =
                    conv_columns(&own, (frames, channels), (kernel, stride, pad), out_frames);
                let mut want = conv.forward(&cols, out_frames);
                Gelu::Exact.apply(&mut want, width);
                for (r, row) in want.chunks_exact(width).enumerate() {
                    let at = (r * groups + g) * width;
                    assert_eq!(&got[at..at + width], row, "group {g} row {r}");
                }
            }
        }
    }

    #[test]
    #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
    fn conv_strips_on_the_gpu_give_the_values_of_the_cpu() {
        let (groups, channels, width, kernel) = (2, 4, 16, 8);
        let (frames, stride, pad) = (2 * CONV_STRIP + 5, 1, 4);
        let out_frames = frames + 2 * pad - kernel + 1;
        let x = noise(frames * groups * channels, 3);
        let run = |make: &dyn Fn(Vec<f32>) -> Dense| {
            let convs: Vec<Dense> = (0..groups as u32)
                .map(|g| make(noise(width * channels * kernel, 7 + g)))
                .collect();
            conv_strips(
                &convs,
                &x,
                (frames, channels),
                (kernel, stride, pad),
                out_frames,
                |rows| Gelu::Exact.apply(rows, width),
            )
        };
        let k = channels * kernel;
        let cpu = run(&|w| Dense::new(w, None, width, k).unwrap());
        let gpu = run(&|w| Dense::deferred_f32_for_test(w, None, width, k).unwrap());
        for (i, (got, want)) in gpu.iter().zip(cpu.iter()).enumerate() {
            // The GPU copy holds the weights as f16.
            assert!((got - want).abs() < 3e-3, "value {i}: {got}, not {want}");
        }
    }

    #[test]
    fn sinusoids_and_softmax_handle_edge_sizes() {
        let s = sinusoids(2, 2, 0, 10_000f64.ln(), 1.0);
        assert!(s.iter().all(|v| v.is_finite()));
        let mut scores = vec![1.0f32; 4];
        softmax_rows(&mut scores, 4, |_| 0);
        assert_eq!(scores, vec![0.0; 4]);
        let empty = attention((&[], 0), (&[], 0), (&[], 0), (0, 0), (0, 0, 0), false);
        assert!(empty.is_empty());
    }

    #[test]
    fn head_cache_and_attention_step_gqa_match_attention() {
        let mut s = 0x1234_5678_abcd_ef01u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as u32) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };
        for &(heads, kv_heads, hd, prefill, steps) in &[
            (4usize, 4usize, 32usize, 4usize, 10usize),
            (8, 4, 128, 3, 25),
            (6, 2, 45, 5, 16),
        ] {
            let d = heads * hd;
            let kvd = kv_heads * hd;
            let stride = d + 2 * kvd;
            let mut cache = HeadCache::new(kv_heads, prefill + steps, hd);
            let mut flat_k = Vec::new();
            let mut flat_v = Vec::new();

            let qkv_prefill: Vec<f32> = (0..prefill * stride).map(|_| next()).collect();
            cache.append_strided(&qkv_prefill, stride, d, d + kvd);
            for row in qkv_prefill.chunks_exact(stride) {
                flat_k.extend_from_slice(&row[d..d + kvd]);
                flat_v.extend_from_slice(&row[d + kvd..]);
            }
            let got_pre =
                attention_cache((&qkv_prefill, stride), &cache, prefill, (d, heads), true);
            let want_pre = attention(
                (&qkv_prefill, stride),
                (&flat_k, kvd),
                (&flat_v, kvd),
                (prefill, prefill),
                (d, heads, kv_heads),
                true,
            );
            for (i, (&g, &w)) in got_pre.iter().zip(want_pre.iter()).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-5,
                    "prefill ({heads},{kv_heads},{hd}) i={i}: got={g} want={w}"
                );
            }

            for step in 0..steps {
                let qkv_step: Vec<f32> = (0..stride).map(|_| next()).collect();
                cache.append_strided(&qkv_step, stride, d, d + kvd);
                flat_k.extend_from_slice(&qkv_step[d..d + kvd]);
                flat_v.extend_from_slice(&qkv_step[d + kvd..]);
                let tk = prefill + step + 1;
                let got = attention_cache((&qkv_step, stride), &cache, 1, (d, heads), true);
                let want = attention(
                    (&qkv_step, stride),
                    (&flat_k, kvd),
                    (&flat_v, kvd),
                    (1, tk),
                    (d, heads, kv_heads),
                    true,
                );
                for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                    assert!(
                        (g - w).abs() <= 1e-5,
                        "step {step} ({heads},{kv_heads},{hd}) i={i}: got={g} want={w}"
                    );
                }
            }
        }
    }
}
