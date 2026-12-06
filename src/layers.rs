//! Transformer pieces that several families share: layer norm, GELU,
//! rotary positions, multi-head attention, and layer loading.

use crate::cpu::{activation, buf::Buf, fgemm, gemm::Dense, team, tensors::Tensors};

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

    pub fn apply_in_place(&self, x: &mut [f32]) {
        let d = self.weight.len();
        for row in x.chunks_exact_mut(d) {
            rms_norm_row_in_place(row, &self.weight, self.eps);
        }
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
}

impl HeadMajor {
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
                            let r0 = &k[j * ks + g * hd..][..hd];
                            let r1 = &k[(j + 1) * ks + g * hd..][..hd];
                            let r2 = &k[(j + 2) * ks + g * hd..][..hd];
                            let r3 = &k[(j + 3) * ks + g * hd..][..hd];
                            let r4 = &k[(j + 4) * ks + g * hd..][..hd];
                            let r5 = &k[(j + 5) * ks + g * hd..][..hd];
                            let r6 = &k[(j + 6) * ks + g * hd..][..hd];
                            let r7 = &k[(j + 7) * ks + g * hd..][..hd];
                            for e in 0..hd {
                                let dst = &mut strip_buf[e * strip_cols + col..][..8];
                                dst[0] = r0[e];
                                dst[1] = r1[e];
                                dst[2] = r2[e];
                                dst[3] = r3[e];
                                dst[4] = r4[e];
                                dst[5] = r5[e];
                                dst[6] = r6[e];
                                dst[7] = r7[e];
                            }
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
        }
    }

    /// K transposed (hd x tk, or in strips) and V (tk x hd) of key/value head `g`.
    fn head(&self, g: usize) -> (&[f32], &[f32]) {
        let values = self.tk * self.hd;
        (
            &self.kt[g * self.keys..][..self.keys],
            &self.vh[g * values..][..values],
        )
    }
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
    assert_eq!(hd * heads, d);
    // No queries: nothing to split into tasks.
    if tq == 0 {
        return Buf::scratch(0);
    }
    assert!(kv.kv_heads > 0 && heads > 0 && heads.is_multiple_of(kv.kv_heads) && hd > 0 && tk > 0);
    let group = heads / kv.kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    // One task per head and block of queries: 20 heads alone would leave
    // part of a 16-thread team idle for the second round.
    let chunk = ATTENTION_ROWS.min(tq);
    let chunks = tq.div_ceil(chunk);
    let mut out = Buf::scratch(tq * d);
    let out_ptr = team::SendPtr::new(&mut out);
    team::for_each(heads * chunks, |task| {
        let (h, c) = (task / chunks, task % chunks);
        let rows = c * chunk..((c + 1) * chunk).min(tq);
        let (kt, vh) = kv.head(h / group);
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
            let scores = crate::prof::span(crate::prof::Stage::Scores);
            match kv.strips {
                true => fgemm::matmul_nn_strips_into(qh, m, hd, kt, tk, probs),
                false => fgemm::matmul_nn_into(qh, m, hd, kt, tk, probs),
            }
            scores.end();
            let softmax = crate::prof::span(crate::prof::Stage::Softmax);
            softmax_rows(probs, tk, |local| match causal {
                true => tk - tq + rows.start + local + 1,
                false => tk,
            });
            softmax.end();
            let _values = crate::prof::span(crate::prof::Stage::Values);
            fgemm::matmul_nn_into(probs, m, tk, vh, hd, heads_out);
            for (part, i) in heads_out.chunks_exact(hd).zip(rows.clone()) {
                // SAFETY: row i, head h belongs to this task only; `out` outlives the step.
                unsafe { out_ptr.slice_mut(i * d + h * hd, hd) }.copy_from_slice(part);
            }
        });
    });
    out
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
        for (r, row) in chunk.chunks_exact_mut(row_len).enumerate() {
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
    });
    cols
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
