//! Matrix products for the speech model. Weights are row-major `[out][in]`,
//! as the model file stores them, so every output is a dot product of two
//! contiguous rows.

use super::buf::Buf;
use super::fgemm;
use super::int8::{Int8, Q8_0_BLOCK};
use super::q4_0::{Q4Table, Q4_0, Q4_0_BLOCK, Q4_0_BYTES};
use super::store::Store;
use super::team;

fn dense_tag(
    parts: &[(&str, usize)],
    out_features: usize,
    in_features: usize,
    precision: Precision,
) -> String {
    let mut tag = format!("dense:{}:{out_features}x{in_features}:", precision.name());
    for (index, (name, rows)) in parts.iter().enumerate() {
        if index > 0 {
            tag.push('+');
        }
        tag.push_str(name);
        tag.push(':');
        tag.push_str(&rows.to_string());
    }
    tag
}

/// Output rows per task of the bias and ReLU pass.
const EPILOGUE_ROWS: usize = 64;

#[cfg(feature = "gpu")]
enum GpuCopy {
    Ready(std::sync::Arc<crate::gpu::Layer>),
    Deferred(parking_lot::Mutex<DeferredLayer>),
}

#[cfg(feature = "gpu")]
#[derive(Default)]
enum DeferredLayer {
    #[default]
    Pending,
    Ready(std::sync::Arc<crate::gpu::Layer>),
    Failed,
}

/// Dense layer with f32, f16, or int8 weights, `[out][in]`.
pub struct Dense {
    pub out_features: usize,
    pub in_features: usize,
    weight: Weights,
    bias: Option<Vec<f32>>,
    /// A GPU copy of the weights, present when the load asked for the GPU.
    #[cfg(feature = "gpu")]
    gpu: Option<GpuCopy>,
}

enum Weights {
    F32(Store<f32>),
    /// f16 bits, as stored; widened to f32 inside the product.
    F16(Store<u16>),
    /// Native bfloat16 bits (GGUF BF16); widened via exact bit shift with
    /// half the memory and bandwidth of f32 and identical accuracy.
    Bf16(Store<fgemm::Bf16>),
    /// Int8 with a scale per row and 128 inputs; i8 activations.
    Int8(Int8),
    /// Int8 storage with a scale per row and 128 inputs, widened to f32 for
    /// f32 math: half the memory of f16, the accuracy of f16 (the error of
    /// int8 products came from quantizing the activations).
    Q8(Q8),
    /// Native packed `Q4_0` weights run directly against `Q8_0` activations.
    Q4_0(Q4_0),
    /// Row-major `Q4_0` table (embeddings, tied output heads, narrow layers).
    Q4Table(Q4Table),
}

/// Rows of int8 values with one f32 scale per `Q8_GROUP` values.
pub struct Q8 {
    values: Store<i8>,
    scales: Store<f32>,
    groups: usize,
    packed: std::sync::OnceLock<Option<Int8>>,
}

const Q8_GROUP: usize = Q8_0_BLOCK;

/// ggml Q8_0 blocks of a row-major matrix: `Q8_0_BLOCK` codes per block and
/// the block's scale (stored as f16 in a GGUF file, widened to f32 here).
pub struct Blocks {
    pub codes: Vec<i8>,
    pub scales: Vec<f32>,
}

impl Blocks {
    /// Quantizes as ggml's `quantize_row_q8_0_ref`: per block `d = max|x| / 127`,
    /// codes `round(x * (1 / d))` (half away from zero) from the f32 `d`, and
    /// `d` stored as f16. A GGUF converter writes the same bytes from the
    /// same f32 weights. `values.len()` is a multiple of `Q8_0_BLOCK`.
    pub fn quantize(values: &[f32]) -> Self {
        let mut codes = vec![0i8; values.len()];
        let mut scales = Vec::with_capacity(values.len() / Q8_0_BLOCK);
        for (block, out) in values
            .as_chunks::<Q8_0_BLOCK>()
            .0
            .iter()
            .zip(codes.as_chunks_mut::<Q8_0_BLOCK>().0)
        {
            let max = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = max / 127.0;
            let inverse = if d != 0.0 { 1.0 / d } else { 0.0 };
            for (o, v) in out.iter_mut().zip(block) {
                *o = (v * inverse).round() as i8;
            }
            scales.push(super::tensors::f16_to_f32(super::tensors::f32_to_f16(d)));
        }
        Self { codes, scales }
    }

    /// `a` (`rows x ka`) and `b` (`rows x kb`) joined row by row; both widths
    /// are whole blocks, so every block stays as it is.
    pub fn side_by_side(a: &Self, b: &Self, rows: usize, ka: usize, kb: usize) -> Self {
        let (ga, gb) = (ka / Q8_0_BLOCK, kb / Q8_0_BLOCK);
        let mut codes = Vec::with_capacity(rows * (ka + kb));
        let mut scales = Vec::with_capacity(rows * (ga + gb));
        for row in 0..rows {
            codes.extend_from_slice(&a.codes[row * ka..(row + 1) * ka]);
            codes.extend_from_slice(&b.codes[row * kb..(row + 1) * kb]);
            scales.extend_from_slice(&a.scales[row * ga..(row + 1) * ga]);
            scales.extend_from_slice(&b.scales[row * gb..(row + 1) * gb]);
        }
        Self { codes, scales }
    }

    /// The values as f32: `code * scale`, in parallel spans (a load
    /// widens about 600 million values of Parakeet this way).
    pub fn to_f32(&self) -> Vec<f32> {
        const SPAN_BLOCKS: usize = 2048;
        // Whole blocks that have a scale, as a zip of the two would give.
        let blocks = (self.codes.len() / Q8_0_BLOCK).min(self.scales.len());
        let mut out = vec![0.0f32; blocks * Q8_0_BLOCK];
        team::chunks_mut(&mut out, SPAN_BLOCKS * Q8_0_BLOCK, |span, values| {
            let first = span * SPAN_BLOCKS;
            let codes = &self.codes[first * Q8_0_BLOCK..][..values.len()];
            for ((out, block), scale) in values
                .chunks_mut(Q8_0_BLOCK)
                .zip(codes.chunks(Q8_0_BLOCK))
                .zip(&self.scales[first..])
            {
                for (o, c) in out.iter_mut().zip(block) {
                    *o = f32::from(*c) * scale;
                }
            }
        });
        out
    }
}

impl Q8 {
    fn load_cached(tag: &str, n: usize, k: usize) -> Option<Self> {
        let groups = k.div_ceil(Q8_GROUP);
        let values = Store::<i8>::mapped(&format!("{tag}:v"), n * k)?;
        let scales = Store::<f32>::mapped(&format!("{tag}:s"), n * groups)?;
        Some(Self {
            values,
            scales,
            groups,
            packed: std::sync::OnceLock::new(),
        })
    }

    fn quantize_named(tag: Option<&str>, weight: &[f32], n: usize, k: usize) -> Self {
        let groups = k.div_ceil(Q8_GROUP);
        let mut values = vec![0i8; n * k];
        let mut scales = vec![0.0f32; n * groups];
        let (all_v, all_s) = (
            team::SendPtr::new(&mut values),
            team::SendPtr::new(&mut scales),
        );
        team::for_each(n, |row| {
            // SAFETY: each row belongs to one task; the buffers outlive the step.
            let (v, s) = unsafe {
                (
                    all_v.slice_mut(row * k, k),
                    all_s.slice_mut(row * groups, groups),
                )
            };
            let src = &weight[row * k..(row + 1) * k];
            for ((span, out), scale) in src
                .chunks(Q8_GROUP)
                .zip(v.chunks_mut(Q8_GROUP))
                .zip(s.iter_mut())
            {
                let max = span.iter().fold(0.0f32, |m, w| m.max(w.abs()));
                *scale = super::int8::group_scale(max);
                for (o, w) in out.iter_mut().zip(span) {
                    *o = super::int8::quantize_code(*w, *scale);
                }
            }
        });
        let (values, scales) = match tag {
            Some(tag) => (
                Store::named(&format!("{tag}:v"), values),
                Store::named(&format!("{tag}:s"), scales),
            ),
            None => (Store::weights(values), Store::weights(scales)),
        };
        Self {
            values,
            scales,
            groups,
            packed: std::sync::OnceLock::new(),
        }
    }

    fn to_f32(&self, n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n * k];
        for row in 0..n {
            widen_q8(
                &self.values[row * k..(row + 1) * k],
                &self.scales[row * self.groups..(row + 1) * self.groups],
                &mut out[row * k..(row + 1) * k],
            );
        }
        out
    }

    fn matmul_then(
        &self,
        x: &[f32],
        m: usize,
        k: usize,
        n: usize,
        bias: Option<&[f32]>,
        relu: bool,
    ) -> Buf {
        if m == 1 && !relu && k.is_multiple_of(Q8_GROUP) {
            return super::half::q8_matvec(
                &self.values,
                &self.scales,
                self.groups,
                n,
                k,
                &x[..k],
                bias,
            );
        }
        if m >= 2 && bias.is_none() && !relu && k >= 384 && k.is_multiple_of(Q8_GROUP) {
            if let Some(packed) = self
                .packed
                .get_or_init(|| Int8::from_q8_padded(n, k, &self.values, &self.scales))
            {
                let wide = packed.forward_biased(x, m, None);
                let padded_n = wide.len() / m;
                if padded_n == n {
                    return wide;
                }
                let mut out = Buf::scratch(m * n);
                for (dst, src) in out.chunks_exact_mut(n).zip(wide.chunks_exact(padded_n)) {
                    dst.copy_from_slice(&src[..n]);
                }
                return out;
            }
        }
        fgemm::matmul_widened(x, m, k, n, bias, relu, |cols, panel| {
            for (j, row) in cols.enumerate() {
                widen_q8(
                    &self.values[row * k..(row + 1) * k],
                    &self.scales[row * self.groups..(row + 1) * self.groups],
                    &mut panel[j * k..(j + 1) * k],
                );
            }
        })
    }
}

multiversion! {
    fn widen_q8(values: &[i8], scales: &[f32], out: &mut [f32]) {
        for ((group, out), scale) in values.chunks(Q8_GROUP).zip(out.chunks_mut(Q8_GROUP)).zip(scales) {
            for (o, v) in out.iter_mut().zip(group) {
                *o = f32::from(*v) * scale;
            }
        }
    }
}

impl Dense {
    pub fn new(
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, String> {
        Self::new_named(None, weight, bias, out_features, in_features)
    }

    pub(crate) fn new_named(
        tag: Option<&str>,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, String> {
        let len = weight.len();
        let store = match tag {
            Some(tag) => Store::named(tag, weight),
            None => Store::weights(weight),
        };
        Self::checked(Weights::F32(store), len, bias, out_features, in_features)
    }

    pub(crate) fn load_f32_cached(
        tag: &str,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    ) -> Option<Self> {
        let len = out_features.checked_mul(in_features)?;
        let weight = Store::<f32>::mapped(tag, len)?;
        Self::checked(Weights::F32(weight), len, bias, out_features, in_features).ok()
    }

    /// A layer with native bfloat16 weights; half the memory of `new`, exact f32 values.
    pub(crate) fn bf16_named(
        tag: Option<&str>,
        weight: Vec<fgemm::Bf16>,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, String> {
        let len = weight.len();
        let store = match tag {
            Some(tag) => Store::named(tag, weight),
            None => Store::weights(weight),
        };
        Self::checked(Weights::Bf16(store), len, bias, out_features, in_features)
    }

    /// A layer with f16 weights (as bits); half the memory of `new`.
    pub(crate) fn half_named(
        tag: Option<&str>,
        weight: Vec<u16>,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, String> {
        let len = weight.len();
        let store = match tag {
            Some(tag) => Store::named(tag, weight),
            None => Store::weights(weight),
        };
        Self::checked(Weights::F16(store), len, bias, out_features, in_features)
    }

    /// A layer with ggml Q8_0 weights, as stored: int8 activations in groups
    /// of 32 where the int8 kernels take the shape, f32 math elsewhere.
    pub(crate) fn q8_0_named(
        tag: Option<&str>,
        blocks: Blocks,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, String> {
        let len = blocks.codes.len();
        let weight = if Int8::fits_group(out_features, in_features, Q8_0_BLOCK) {
            Weights::Int8(Int8::from_q8_0_named(
                tag,
                out_features,
                in_features,
                &blocks.codes,
                &blocks.scales,
            ))
        } else {
            let (values, scales) = match tag {
                Some(tag) => (
                    Store::named(&format!("{tag}:v"), blocks.codes),
                    Store::named(&format!("{tag}:s"), blocks.scales),
                ),
                None => (Store::weights(blocks.codes), Store::weights(blocks.scales)),
            };
            Weights::Q8(Q8 {
                values,
                scales,
                groups: in_features / Q8_GROUP,
                packed: std::sync::OnceLock::new(),
            })
        };
        Self::checked(weight, len, bias, out_features, in_features)
    }

    pub(crate) fn load_cached(
        tag: &str,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
        precision: Precision,
    ) -> Option<Self> {
        let len = out_features.checked_mul(in_features)?;
        let weight = if precision == Precision::Q8_0 && in_features.is_multiple_of(Q8_0_BLOCK) {
            if Int8::fits_group(out_features, in_features, Q8_0_BLOCK) {
                Weights::Int8(Int8::load_cached(
                    tag,
                    out_features,
                    in_features,
                    Q8_0_BLOCK,
                    true,
                )?)
            } else {
                Weights::Q8(Q8::load_cached(tag, out_features, in_features)?)
            }
        } else {
            let int8 = Self::int8(out_features, in_features, precision);
            if !int8 && matches!(precision, Precision::Auto | Precision::F16) {
                Weights::F16(Store::<u16>::mapped(tag, len)?)
            } else if int8 {
                Weights::Int8(Int8::load_cached(
                    tag,
                    out_features,
                    in_features,
                    super::kernels::GROUP,
                    false,
                )?)
            } else if precision == Precision::Int8 {
                Weights::Q8(Q8::load_cached(tag, out_features, in_features)?)
            } else {
                Weights::F32(Store::<f32>::mapped(tag, len)?)
            }
        };
        Self::checked(weight, len, bias, out_features, in_features).ok()
    }

    /// A layer from the model file: `parts` are tensor names (without
    /// `.weight`) with their output rows, stacked in order; a missing bias is
    /// zero, and no bias at all gives a layer without one. Weights are read
    /// at the file's precision and stored as `Tensors::precision` says
    /// (see `Precision`).
    pub fn load(
        t: &super::tensors::Tensors,
        parts: &[(&str, usize)],
        in_features: usize,
    ) -> Result<Self, String> {
        Self::load_in(t, parts, in_features, true)
    }

    /// `load`, with no GPU copy. The subsampler and the speech head use this.
    pub(crate) fn load_cpu(
        t: &super::tensors::Tensors,
        parts: &[(&str, usize)],
        in_features: usize,
    ) -> Result<Self, String> {
        Self::load_in(t, parts, in_features, false)
    }

    /// Keep the CPU weights and upload a GPU copy only when a product is
    /// large enough to use it.
    pub(crate) fn load_deferred(
        t: &super::tensors::Tensors,
        parts: &[(&str, usize)],
        in_features: usize,
    ) -> Result<Self, String> {
        let layer = Self::load_cpu(t, parts, in_features)?;
        #[cfg(feature = "gpu")]
        let layer = if t.device() == crate::Device::Gpu {
            Self {
                gpu: Some(GpuCopy::Deferred(parking_lot::Mutex::default())),
                ..layer
            }
        } else {
            layer
        };
        Ok(layer)
    }

    fn load_in(
        t: &super::tensors::Tensors,
        parts: &[(&str, usize)],
        in_features: usize,
        gpu: bool,
    ) -> Result<Self, String> {
        let out_features: usize = parts.iter().map(|(_, rows)| rows).sum();
        let mut bias = Vec::with_capacity(out_features);
        let mut any_bias = false;
        for (name, rows) in parts {
            if t.has(&format!("{name}.bias")) {
                bias.extend(t.f32_len(&format!("{name}.bias"), *rows)?);
                any_bias = true;
            } else {
                bias.extend(std::iter::repeat_n(0.0, *rows));
            }
        }
        let bias = any_bias.then_some(bias);
        let len = out_features
            .checked_mul(in_features)
            .ok_or_else(|| format!("dense layer {out_features}x{in_features}: size overflow"))?;
        if !parts.is_empty()
            && in_features.is_multiple_of(Q4_0_BLOCK)
            && parts
                .iter()
                .all(|(name, _)| t.is_native_q4_0(&format!("{name}.weight")))
        {
            let use_packed = Q4_0::fits(out_features, in_features);
            let tag = format!(
                "{}:{}",
                if use_packed { "q4_0" } else { "q4t" },
                dense_tag(parts, out_features, in_features, Precision::Auto)
            );
            let cached = if use_packed {
                Q4_0::load_cached(&tag, out_features, in_features).map(Weights::Q4_0)
            } else {
                Q4Table::load_cached(&tag, out_features, in_features).map(Weights::Q4Table)
            };
            let weight = match cached {
                Some(weight) => weight,
                None => {
                    let stream =
                        |pack: &mut dyn FnMut(usize, &[u8; Q4_0_BYTES])| -> Result<(), String> {
                            let mut offset = 0usize;
                            for (name, rows) in parts {
                                let part_len = rows.checked_mul(in_features).ok_or_else(|| {
                                    format!("dense part {name} {rows}x{in_features}: size overflow")
                                })?;
                                t.visit_q4_0(
                                    &format!("{name}.weight"),
                                    part_len,
                                    &mut |idx, raw| pack(offset + idx, raw),
                                )?;
                                offset += rows * (in_features / Q4_0_BLOCK);
                            }
                            Ok(())
                        };
                    if use_packed {
                        Weights::Q4_0(Q4_0::from_stream(
                            Some(&tag),
                            out_features,
                            in_features,
                            stream,
                        )?)
                    } else {
                        Weights::Q4Table(Q4Table::from_stream(
                            Some(&tag),
                            out_features,
                            in_features,
                            stream,
                        )?)
                    }
                }
            };
            let layer = Self::checked(weight, len, bias, out_features, in_features)?;
            return if gpu {
                layer.on_gpu(t.device())
            } else {
                Ok(layer)
            };
        }
        if parts
            .iter()
            .all(|(name, _)| t.is_native_bf16(&format!("{name}.weight")))
        {
            let tag = format!(
                "bf16:{}",
                dense_tag(parts, out_features, in_features, Precision::Auto)
            );
            if let Some(store) = Store::<fgemm::Bf16>::mapped(&tag, len) {
                let layer =
                    Self::checked(Weights::Bf16(store), len, bias, out_features, in_features)?;
                return if gpu {
                    layer.on_gpu(t.device())
                } else {
                    Ok(layer)
                };
            }
            let mut bits = Vec::with_capacity(len);
            for (name, rows) in parts {
                bits.extend(t.bf16_bits(&format!("{name}.weight"), rows * in_features)?);
            }
            let layer = Self::bf16_named(Some(&tag), bits, bias, out_features, in_features)?;
            return if gpu {
                layer.on_gpu(t.device())
            } else {
                Ok(layer)
            };
        }
        let precision = t.precision_of(&format!("{}.weight", parts[0].0));
        let tag = dense_tag(parts, out_features, in_features, precision);
        if parts
            .iter()
            .all(|(name, _)| t.has(&format!("{name}.weight")))
        {
            if let Some(layer) =
                Self::load_cached(&tag, bias.clone(), out_features, in_features, precision)
            {
                return if gpu {
                    layer.on_gpu(t.device())
                } else {
                    Ok(layer)
                };
            }
        }
        if precision == Precision::Q8_0 && in_features.is_multiple_of(Q8_0_BLOCK) {
            let mut blocks = Blocks {
                codes: Vec::with_capacity(len),
                scales: Vec::with_capacity(len / Q8_0_BLOCK),
            };
            for (name, rows) in parts {
                let part = t.q8_0(&format!("{name}.weight"), rows * in_features)?;
                blocks.codes.extend(part.codes);
                blocks.scales.extend(part.scales);
            }
            let layer = Self::q8_0_named(Some(&tag), blocks, bias, out_features, in_features)?;
            return if gpu {
                layer.on_gpu(t.device())
            } else {
                Ok(layer)
            };
        }
        if !Self::int8(out_features, in_features, precision)
            && matches!(precision, Precision::Auto | Precision::F16)
        {
            // f16: read as f16 bits directly; no f32 copy of the layer exists.
            let mut half = Vec::with_capacity(len);
            for (name, rows) in parts {
                half.extend(t.f16_bits(&format!("{name}.weight"), rows * in_features)?);
            }
            let layer = Self::half_named(Some(&tag), half, bias, out_features, in_features)?;
            return if gpu {
                layer.on_gpu(t.device())
            } else {
                Ok(layer)
            };
        }
        let mut weight = Vec::with_capacity(len);
        for (name, rows) in parts {
            weight.extend(t.f32_len(&format!("{name}.weight"), rows * in_features)?);
        }
        let layer = Self::with_precision_named(
            Some(&tag),
            weight,
            bias,
            out_features,
            in_features,
            precision,
        )?;
        if gpu {
            layer.on_gpu(t.device())
        } else {
            Ok(layer)
        }
    }

    /// Whether `load` stores a layer of this shape with int8 activations.
    fn int8(out_features: usize, in_features: usize, precision: Precision) -> bool {
        Int8::fits(out_features, in_features)
            && match precision {
                Precision::Int8 => true,
                Precision::Auto => out_features.min(in_features) >= INT8_MIN_WIDTH,
                Precision::F16 | Precision::F32 | Precision::Q8_0 => false,
            }
    }

    /// f32 weights (`out x in`) stored as `precision` says, by the rules of
    /// `load`: for a layer that is not one tensor of the file.
    pub(crate) fn with_precision_named(
        tag: Option<&str>,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
        precision: Precision,
    ) -> Result<Self, String> {
        let len = weight.len();
        if precision == Precision::Q8_0 && in_features.is_multiple_of(Q8_0_BLOCK) {
            return Self::q8_0_named(
                tag,
                Blocks::quantize(&weight),
                bias,
                out_features,
                in_features,
            );
        }
        let int8 = Self::int8(out_features, in_features, precision);
        if !int8 && matches!(precision, Precision::Auto | Precision::F16) {
            let half = weight
                .iter()
                .map(|v| super::tensors::f32_to_f16(*v))
                .collect();
            return Self::half_named(tag, half, bias, out_features, in_features);
        }
        let weight = if int8 {
            Weights::Int8(Int8::quantize_named(
                tag,
                out_features,
                in_features,
                |row, out| {
                    out.copy_from_slice(&weight[row * in_features..(row + 1) * in_features]);
                },
            ))
        } else if precision == Precision::Int8 {
            // A shape the int8 kernels cannot take: int8 storage, f32 math.
            Weights::Q8(Q8::quantize_named(tag, &weight, out_features, in_features))
        } else {
            Weights::F32(match tag {
                Some(tag) => Store::named(tag, weight),
                None => Store::weights(weight),
            })
        };
        Self::checked(weight, len, bias, out_features, in_features)
    }

    /// A token table `[rows][cols]` (embedding, output projection) without
    /// bias: f32 under `Precision::F32`, int8 storage with f32 math under
    /// `Precision::Int8`, Q8_0 blocks with f32 math under `Precision::Q8_0`,
    /// else f16. Never int8 activations: the logits decide every token.
    pub fn table(
        t: &super::tensors::Tensors,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| format!("dense table {rows}x{cols}: size overflow"))?;
        if t.is_native_q4_0(name) && cols.is_multiple_of(Q4_0_BLOCK) {
            let tag = format!("q4t:table:{rows}x{cols}:{name}");
            let weight = match Q4Table::load_cached(&tag, rows, cols) {
                Some(table) => Weights::Q4Table(table),
                None => Weights::Q4Table(Q4Table::from_stream(Some(&tag), rows, cols, |pack| {
                    t.visit_q4_0(name, len, pack)
                })?),
            };
            return Self::checked(weight, len, None, rows, cols);
        }
        if t.is_native_bf16(name) {
            let tag = format!("table:bf16:{rows}x{cols}:{name}");
            if let Some(store) = Store::<fgemm::Bf16>::mapped(&tag, len) {
                return Self::checked(Weights::Bf16(store), len, None, rows, cols);
            }
            let bits = t.bf16_bits(name, len)?;
            return Self::bf16_named(Some(&tag), bits, None, rows, cols);
        }
        let precision = t.precision_of(name);
        let tag = format!("table:{}:{rows}x{cols}:{name}", precision.name());
        if t.has(name) {
            let cached = match precision {
                Precision::Q8_0 if cols.is_multiple_of(Q8_0_BLOCK) => {
                    Q8::load_cached(&tag, rows, cols).map(Weights::Q8)
                }
                Precision::F32 => Store::<f32>::mapped(&tag, len).map(Weights::F32),
                Precision::Int8 => Q8::load_cached(&tag, rows, cols).map(Weights::Q8),
                Precision::Auto if cols >= INT8_TABLE_WIDTH => {
                    Q8::load_cached(&tag, rows, cols).map(Weights::Q8)
                }
                Precision::Auto | Precision::F16 | Precision::Q8_0 => {
                    Store::<u16>::mapped(&tag, len).map(Weights::F16)
                }
            };
            if let Some(weight) = cached {
                return Self::checked(weight, len, None, rows, cols);
            }
        }
        let weight = match precision {
            Precision::Q8_0 if cols.is_multiple_of(Q8_0_BLOCK) => {
                let blocks = t.q8_0(name, len)?;
                Weights::Q8(Q8 {
                    values: Store::named(&format!("{tag}:v"), blocks.codes),
                    scales: Store::named(&format!("{tag}:s"), blocks.scales),
                    groups: cols / Q8_GROUP,
                    packed: std::sync::OnceLock::new(),
                })
            }
            Precision::F32 => Weights::F32(Store::named(&tag, t.f32_len(name, len)?)),
            Precision::Int8 => Weights::Q8(Q8::quantize_named(
                Some(&tag),
                &t.f32_len(name, len)?,
                rows,
                cols,
            )),
            Precision::Auto if cols >= INT8_TABLE_WIDTH => Weights::Q8(Q8::quantize_named(
                Some(&tag),
                &t.f32_len(name, len)?,
                rows,
                cols,
            )),
            Precision::Auto | Precision::F16 | Precision::Q8_0 => {
                Weights::F16(Store::named(&tag, t.f16_bits(name, len)?))
            }
        };
        Self::checked(weight, len, None, rows, cols)
    }

    /// Row `index` of the weights as f32 (a token embedding).
    pub fn row(&self, index: usize, out: &mut [f32]) {
        let k = self.in_features;
        let range = index * k..(index + 1) * k;
        match &self.weight {
            Weights::F32(w) => out.copy_from_slice(&w[range]),
            Weights::F16(w) => {
                for (o, h) in out.iter_mut().zip(&w[range]) {
                    *o = super::tensors::f16_to_f32(*h);
                }
            }
            Weights::Bf16(w) => {
                for (o, h) in out.iter_mut().zip(&w[range]) {
                    *o = fgemm::Weight::to_f32(*h);
                }
            }
            Weights::Q8(q) => widen_q8(
                &q.values[range],
                &q.scales[index * q.groups..(index + 1) * q.groups],
                out,
            ),
            Weights::Q4_0(q) => q.widen_row(index, out),
            Weights::Q4Table(q) => q.widen_row(index, out),
            Weights::Int8(_) => unreachable!("token tables are never int8 activations"),
        }
    }

    fn checked(
        weight: Weights,
        len: usize,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, String> {
        if out_features.checked_mul(in_features) != Some(len)
            || bias.as_ref().is_some_and(|b| b.len() != out_features)
        {
            return Err(format!(
                "dense layer {out_features}x{in_features} has {len} weights"
            ));
        }
        Ok(Self {
            out_features,
            in_features,
            weight,
            bias,
            #[cfg(feature = "gpu")]
            gpu: None,
        })
    }

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub(crate) fn clm_mat_upload(&self) -> Option<crate::gpu::cuda::causal_lm::ClmMatUpload<'_>> {
        use crate::gpu::cuda::causal_lm::ClmMatUpload;
        if self.bias.is_some() {
            return None;
        }
        match &self.weight {
            Weights::Bf16(w) => {
                // SAFETY: `fgemm::Bf16` is `#[repr(transparent)]` over `u16`.
                let bits = unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u16>(), w.len()) };
                Some(ClmMatUpload::Bf16(bits))
            }
            Weights::F16(w) => Some(ClmMatUpload::F16(w)),
            Weights::Q8(w) => {
                // SAFETY: `i8` and `u8` have identical size and alignment.
                let bytes = unsafe {
                    std::slice::from_raw_parts(w.values.as_ptr().cast::<u8>(), w.values.len())
                };
                Some(ClmMatUpload::I8Borrowed {
                    data: bytes,
                    scales: &w.scales,
                    group: Q8_GROUP,
                })
            }
            Weights::Int8(w) if matches!(w.group(), 32 | 128) => {
                let (data, scales) = w.unpack_row_major_i8();
                Some(ClmMatUpload::I8Owned {
                    data,
                    scales,
                    group: w.group(),
                })
            }
            Weights::Q4_0(w) => {
                let (data, scales) = w.unpack_row_major_i8();
                Some(ClmMatUpload::I8Owned {
                    data,
                    scales,
                    group: Q4_0_BLOCK,
                })
            }
            _ => None,
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_mat(&self) -> Option<crate::gpu::encoder::Mat> {
        self.resolve_gpu()
            .as_deref()
            .map(crate::gpu::encoder::Mat::from_layer)
    }

    #[cfg(all(test, feature = "gpu", not(target_vendor = "apple")))]
    pub(crate) fn deferred_f32_for_test(
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, String> {
        let len = weight.len();
        let mut layer = Self::checked(
            Weights::F32(Store::owned(weight)),
            len,
            bias,
            out_features,
            in_features,
        )?;
        layer.gpu = Some(GpuCopy::Deferred(parking_lot::Mutex::default()));
        Ok(layer)
    }

    #[cfg(feature = "gpu")]
    fn resolve_gpu(&self) -> Option<std::sync::Arc<crate::gpu::Layer>> {
        match self.gpu.as_ref()? {
            GpuCopy::Ready(layer) => Some(std::sync::Arc::clone(layer)),
            GpuCopy::Deferred(slot) => {
                let mut guard = slot.lock();
                if matches!(*guard, DeferredLayer::Pending) {
                    let mut upload_err = false;
                    if let Some(uploaded) = crate::gpu::try_product(|| {
                        self.upload_gpu(crate::gpu::Upload::BeforeProduct)
                            .inspect_err(|_| upload_err = true)
                    }) {
                        *guard = DeferredLayer::Ready(std::sync::Arc::new(uploaded));
                    } else {
                        if upload_err {
                            *guard = DeferredLayer::Failed;
                        }
                        return None;
                    }
                }
                match &*guard {
                    DeferredLayer::Ready(layer) => Some(std::sync::Arc::clone(layer)),
                    DeferredLayer::Pending | DeferredLayer::Failed => None,
                }
            }
        }
    }

    /// Uploads a GPU copy when `device` is `Gpu`. The CPU weights stay.
    pub(crate) fn on_gpu(self, device: crate::Device) -> Result<Self, String> {
        #[cfg(feature = "gpu")]
        if device == crate::Device::Gpu {
            let uploaded = self.upload_gpu(crate::gpu::Upload::AtLoad)?;
            let mut layer = self;
            layer.gpu = Some(GpuCopy::Ready(std::sync::Arc::new(uploaded)));
            return Ok(layer);
        }
        #[cfg(not(feature = "gpu"))]
        let _ = device;
        Ok(self)
    }

    #[cfg(feature = "gpu")]
    fn upload_gpu(&self, mode: crate::gpu::Upload) -> Result<crate::gpu::Layer, String> {
        let bias = self.bias.as_deref();
        let (n, k) = (self.out_features, self.in_features);
        let native_int8 =
            k.is_multiple_of(32) && crate::gpu::Gpu::get().is_ok_and(|gpu| gpu.supports_int8());
        match &self.weight {
            Weights::F32(weight) => crate::gpu::Layer::f32(n, k, weight, bias, mode),
            Weights::F16(weight) => crate::gpu::Layer::f16_bits(n, k, weight, bias, mode),
            Weights::Bf16(weight) => {
                let mut wide = vec![0.0f32; weight.len()];
                fgemm::Weight::widen(weight, &mut wide);
                upload_wide(&wide, n, k, bias, mode)
            }
            Weights::Q8(weight) if native_int8 => crate::gpu::Layer::int8_bytes(
                n,
                k,
                Q8_GROUP,
                &weight.values,
                &weight.scales,
                bias,
                mode,
            ),
            Weights::Q8(weight) => upload_wide(&weight.to_f32(n, k), n, k, bias, mode),
            Weights::Int8(weight) if native_int8 && matches!(weight.group(), 32 | 128) => {
                let (words, scales) = weight.unpack_row_major_i8();
                crate::gpu::Layer::int8_words(n, k, weight.group(), &words, &scales, bias, mode)
            }
            Weights::Int8(weight) => upload_wide(&weight.dequant_f32(), n, k, bias, mode),
            Weights::Q4_0(weight) if native_int8 => {
                let (words, scales) = weight.unpack_row_major_i8();
                crate::gpu::Layer::int8_words(n, k, Q4_0_BLOCK, &words, &scales, bias, mode)
            }
            Weights::Q4_0(weight) => upload_wide(&weight.dequant_f32(), n, k, bias, mode),
            Weights::Q4Table(weight) => upload_wide(&weight.to_f32(n, k), n, k, bias, mode),
        }
    }

    /// The layer with int8-storage weights (`Weights::Q8`) widened to f32
    /// once, the values each product would widen: a product then gives the
    /// same values. For a small layer that runs one row at a time (the
    /// transducer's joint), where widening its weights costs more than the
    /// product. Other weights stay as they are.
    pub(crate) fn widened_named(mut self, tag: Option<&str>) -> Self {
        if let Weights::Q8(weight) = &self.weight {
            let values = weight.to_f32(self.out_features, self.in_features);
            self.weight = Weights::F32(match tag {
                Some(tag) => Store::named(tag, values),
                None => Store::weights(values),
            });
        }
        self
    }

    /// `x` is `rows x in_features`; the result is `rows x out_features`.
    pub fn forward(&self, x: &[f32], rows: usize) -> Buf {
        self.forward_then(x, rows, false)
    }

    pub fn forward_relu(&self, x: &[f32], rows: usize) -> Buf {
        self.forward_then(x, rows, true)
    }

    /// Runs `self(x) -> gelu -> second` in one GPU submission when both layers
    /// are GPU-eligible and `gelu` is `Gelu::Exact`, else runs the CPU sequence.
    pub fn forward_gelu_pair(
        &self,
        second: &Self,
        x: Buf,
        rows: usize,
        gelu: crate::layers::Gelu,
    ) -> Buf {
        #[cfg(feature = "gpu")]
        if gelu == crate::layers::Gelu::Exact
            && rows >= crate::gpu::MIN_ROWS
            && self.gpu.is_some()
            && second.gpu.is_some()
            && crate::gpu::can_fuse_gelu()
        {
            if let (Some(first), Some(next)) = (self.resolve_gpu(), second.resolve_gpu()) {
                if let Some(out) =
                    crate::gpu::try_product(|| first.forward_gelu_pair(&next, &x, rows))
                {
                    drop(x);
                    return out;
                }
            }
        }
        let mut hidden = self.forward(&x, rows);
        drop(x);
        gelu.apply(&mut hidden, self.out_features);
        second.forward(&hidden, rows)
    }

    pub(crate) fn quant_spec(&self) -> Option<super::kernels::QuantSpec> {
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            return None;
        }
        match &self.weight {
            Weights::Int8(w) => w.quant_spec(),
            _ => None,
        }
    }

    pub(crate) fn as_int8(&self) -> Option<(&Int8, Option<&[f32]>)> {
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            return None;
        }
        match &self.weight {
            Weights::Int8(w) => Some((w, self.bias.as_deref())),
            _ => None,
        }
    }

    /// True if this CPU layer can run inside a `team::persistent_run` worker
    /// session without launching nested parallel jobs (`F32`, `F16`, `Bf16`, or `Int8`).
    pub(crate) fn supports_persistent_cpu(&self) -> bool {
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            return false;
        }
        matches!(
            self.weight,
            Weights::F32(_) | Weights::F16(_) | Weights::Bf16(_) | Weights::Int8(_)
        )
    }

    /// True if this CPU layer supports fused worker-level argmax (`F32`, `F16`,
    /// `Bf16`, `Int8`, or `Q8`).
    pub(crate) fn supports_persistent_argmax(&self) -> bool {
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            return false;
        }
        match &self.weight {
            Weights::F32(_) | Weights::F16(_) | Weights::Bf16(_) | Weights::Int8(_) => true,
            Weights::Q8(_) => {
                self.bias.is_none() && self.in_features.is_multiple_of(super::int8::Q8_0_BLOCK)
            }
            _ => false,
        }
    }

    /// Pre-initializes any lazy `OnceLock` packed weight view (such as `Q8`'s
    /// multi-row `Int8` cache) BEFORE entering `team::persistent_run`, so worker
    /// threads never contend on initialization locks inside a barrier session.
    pub(crate) fn prepare_for_persistent_argmax(
        &self,
        m: usize,
    ) -> Option<super::kernels::QuantSpec> {
        if let Weights::Q8(w) = &self.weight {
            if m >= 2
                && self.bias.is_none()
                && self.in_features >= 384
                && self.in_features.is_multiple_of(super::int8::Q8_0_BLOCK)
            {
                if let Some(packed) = w.packed.get_or_init(|| {
                    Int8::from_q8_padded(self.out_features, self.in_features, &w.values, &w.scales)
                }) {
                    return packed.quant_spec();
                }
            }
            return None;
        }
        self.quant_spec()
    }

    /// Computes this worker's static column slice of `x * W^T + bias` into `out`
    /// (`m x out_features`) inside a `team::persistent_run` session.
    ///
    /// # Safety
    /// `out` must point to at least `m * self.out_features` writable floats, and
    /// all participating workers must call this with the same `m` before a barrier.
    pub(crate) unsafe fn forward_worker_into(
        &self,
        x: &[f32],
        q_opt: Option<super::kernels::QuantRef<'_>>,
        m: usize,
        out: *mut f32,
        worker: &team::Worker<'_>,
    ) {
        let n = self.out_features;
        let k = self.in_features;
        let bias = self.bias.as_deref();
        match &self.weight {
            Weights::Int8(w) => {
                let q = q_opt.expect("Int8 persistent layer requires Quantized input");
                let units = worker.range(w.units());
                w.forward_q_units(q, units, bias, out, n);
            }
            Weights::F32(w) if m == 1 && k.is_multiple_of(16) => {
                let rows = worker.aligned_range(n, 8);
                if !rows.is_empty() {
                    let dst = std::slice::from_raw_parts_mut(out.add(rows.start), rows.len());
                    super::half::matvec_rows_into(w, k, &x[..k], bias, rows, dst);
                }
            }
            Weights::F16(w) if m == 1 && k.is_multiple_of(16) => {
                let rows = worker.aligned_range(n, 8);
                if !rows.is_empty() {
                    let dst = std::slice::from_raw_parts_mut(out.add(rows.start), rows.len());
                    super::half::matvec_rows_into(w, k, &x[..k], bias, rows, dst);
                }
            }
            Weights::Bf16(w) if m == 1 && k.is_multiple_of(16) => {
                let rows = worker.aligned_range(n, 8);
                if !rows.is_empty() {
                    let dst = std::slice::from_raw_parts_mut(out.add(rows.start), rows.len());
                    super::half::matvec_rows_into(w, k, &x[..k], bias, rows, dst);
                }
            }
            Weights::F32(w) => {
                let cols = worker.aligned_range(n, 12);
                fgemm::matmul_cols_into(x, m, k, w, n, cols, bias, false, out);
            }
            Weights::F16(w) => {
                let cols = worker.aligned_range(n, 12);
                fgemm::matmul_cols_into(x, m, k, w, n, cols, bias, false, out);
            }
            Weights::Bf16(w) => {
                let cols = worker.aligned_range(n, 12);
                fgemm::matmul_cols_into(x, m, k, w, n, cols, bias, false, out);
            }
            _ => unreachable!("forward_worker_into called on unsupported Dense weight"),
        }
    }

    /// Computes this worker's static column slice and adds `res_scale * y` directly
    /// into `residual` (`m x out_features`) without an intermediate output buffer,
    /// preserving exact `residual + res_scale * projected` rounding order.
    ///
    /// # Safety
    /// `residual` must point to at least `m * self.out_features` writable floats.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn forward_worker_residual(
        &self,
        x: &[f32],
        q_opt: Option<super::kernels::QuantRef<'_>>,
        m: usize,
        res_scale: f32,
        residual: *mut f32,
        worker: &team::Worker<'_>,
    ) {
        let n = self.out_features;
        let k = self.in_features;
        let bias = self.bias.as_deref();
        match &self.weight {
            Weights::Int8(w) => {
                let q = q_opt.expect("Int8 persistent layer requires Quantized input");
                let units = worker.range(w.units());
                w.forward_q_units_residual(q, units, bias, res_scale, residual, n);
            }
            Weights::F32(w) => {
                Self::float_worker_residual(w, x, m, k, n, bias, res_scale, residual, worker);
            }
            Weights::F16(w) => {
                Self::float_worker_residual(w, x, m, k, n, bias, res_scale, residual, worker);
            }
            Weights::Bf16(w) => {
                Self::float_worker_residual(w, x, m, k, n, bias, res_scale, residual, worker);
            }
            _ => unreachable!("forward_worker_residual called on unsupported Dense weight"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn float_worker_residual<W: fgemm::Weight>(
        w: &[W],
        x: &[f32],
        m: usize,
        k: usize,
        n: usize,
        bias: Option<&[f32]>,
        res_scale: f32,
        residual: *mut f32,
        worker: &team::Worker<'_>,
    ) {
        const PANEL: usize = 64;
        let cols = worker.aligned_range(n, 8);
        if cols.is_empty() || m == 0 {
            return;
        }
        let mut tile = vec![0.0f32; m * PANEL];
        let unit_scale = res_scale == 1.0;
        let mut c0 = cols.start;
        while c0 < cols.end {
            let c1 = (c0 + PANEL).min(cols.end);
            let clen = c1 - c0;
            if m == 1 && k.is_multiple_of(16) {
                super::half::matvec_rows_into(w, k, &x[..k], bias, c0..c1, &mut tile[..clen]);
            } else {
                fgemm::matmul_cols_into(
                    x,
                    m,
                    k,
                    &w[c0 * k..c1 * k],
                    clen,
                    0..clen,
                    bias.map(|b| &b[c0..c1]),
                    false,
                    tile.as_mut_ptr(),
                );
            }
            for r in 0..m {
                let dst = std::slice::from_raw_parts_mut(residual.add(r * n + c0), clen);
                let src = &tile[r * clen..(r + 1) * clen];
                if unit_scale {
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d += s;
                    }
                } else {
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d += res_scale * s;
                    }
                }
            }
            c0 = c1;
        }
    }

    /// Computes this worker's partial per-row `(best_val, best_id)` over its
    /// static vocabulary slice inside `team::persistent_run` (zero logits buffer!).
    pub(crate) fn argmax_worker(
        &self,
        x: &[f32],
        q_opt: Option<super::kernels::QuantRef<'_>>,
        m: usize,
        inv_scale: f32,
        worker: &team::Worker<'_>,
    ) -> Option<(Vec<f32>, Vec<usize>)> {
        let n = self.out_features;
        let k = self.in_features;
        let bias = self.bias.as_deref();
        if m == 0 || n == 0 {
            return None;
        }
        match &self.weight {
            Weights::Q8(w) if m == 1 && k.is_multiple_of(super::int8::Q8_0_BLOCK) => {
                let rows = worker.aligned_range(n, 8);
                super::half::q8_matvec_argmax_rows(
                    &w.values,
                    &w.scales,
                    w.groups,
                    k,
                    &x[..k],
                    bias,
                    rows,
                    inv_scale,
                )
                .map(|(v, id)| (vec![v], vec![id]))
            }
            Weights::Q8(w)
                if m >= 2
                    && bias.is_none()
                    && k >= 384
                    && k.is_multiple_of(super::int8::Q8_0_BLOCK) =>
            {
                if let Some(Some(packed)) = w.packed.get() {
                    let q = q_opt.expect("Q8 multi-row persistent argmax requires Quantized input");
                    let total_units = n.div_ceil(packed.unit_rows()).min(packed.units());
                    let units = worker.range(total_units);
                    if units.is_empty() {
                        return None;
                    }
                    let mut bv = vec![f32::NEG_INFINITY; m];
                    let mut bi = vec![usize::MAX; m];
                    packed.forward_q_argmax_units(q, units, None, n, inv_scale, &mut bv, &mut bi);
                    return Some((bv, bi));
                }
                let cols = worker.aligned_range(n, 8);
                if cols.is_empty() {
                    return None;
                }
                let mut bv = vec![f32::NEG_INFINITY; m];
                let mut bi = vec![usize::MAX; m];
                let mut panel = vec![0.0f32; 64 * k];
                let mut c0 = cols.start;
                while c0 < cols.end {
                    let c1 = (c0 + 64).min(cols.end);
                    let clen = c1 - c0;
                    for (j, row) in (c0..c1).enumerate() {
                        widen_q8(
                            &w.values[row * k..(row + 1) * k],
                            &w.scales[row * w.groups..(row + 1) * w.groups],
                            &mut panel[j * k..(j + 1) * k],
                        );
                    }
                    fgemm::matmul_argmax_cols(
                        x,
                        m,
                        k,
                        &panel[..clen * k],
                        0..clen,
                        c0,
                        None,
                        inv_scale,
                        &mut bv,
                        &mut bi,
                    );
                    c0 = c1;
                }
                Some((bv, bi))
            }
            Weights::Int8(w) => {
                let q = q_opt.expect("Int8 persistent argmax requires Quantized input");
                let total_units = n.div_ceil(w.unit_rows()).min(w.units());
                let units = worker.range(total_units);
                if units.is_empty() {
                    return None;
                }
                let mut bv = vec![f32::NEG_INFINITY; m];
                let mut bi = vec![usize::MAX; m];
                w.forward_q_argmax_units(q, units, bias, n, inv_scale, &mut bv, &mut bi);
                Some((bv, bi))
            }
            Weights::F32(w) if m == 1 && k.is_multiple_of(16) => {
                let rows = worker.aligned_range(n, 8);
                super::half::matvec_argmax_rows(w, k, &x[..k], bias, rows, inv_scale)
                    .map(|(v, id)| (vec![v], vec![id]))
            }
            Weights::F16(w) if m == 1 && k.is_multiple_of(16) => {
                let rows = worker.aligned_range(n, 8);
                super::half::matvec_argmax_rows(w, k, &x[..k], bias, rows, inv_scale)
                    .map(|(v, id)| (vec![v], vec![id]))
            }
            Weights::Bf16(w) if m == 1 && k.is_multiple_of(16) => {
                let rows = worker.aligned_range(n, 8);
                super::half::matvec_argmax_rows(w, k, &x[..k], bias, rows, inv_scale)
                    .map(|(v, id)| (vec![v], vec![id]))
            }
            Weights::F32(w) => {
                let cols = worker.aligned_range(n, 12);
                if cols.is_empty() {
                    return None;
                }
                let mut bv = vec![f32::NEG_INFINITY; m];
                let mut bi = vec![usize::MAX; m];
                fgemm::matmul_argmax_cols(x, m, k, w, cols, 0, bias, inv_scale, &mut bv, &mut bi);
                Some((bv, bi))
            }
            Weights::F16(w) => {
                let cols = worker.aligned_range(n, 12);
                if cols.is_empty() {
                    return None;
                }
                let mut bv = vec![f32::NEG_INFINITY; m];
                let mut bi = vec![usize::MAX; m];
                fgemm::matmul_argmax_cols(x, m, k, w, cols, 0, bias, inv_scale, &mut bv, &mut bi);
                Some((bv, bi))
            }
            Weights::Bf16(w) => {
                let cols = worker.aligned_range(n, 12);
                if cols.is_empty() {
                    return None;
                }
                let mut bv = vec![f32::NEG_INFINITY; m];
                let mut bi = vec![usize::MAX; m];
                fgemm::matmul_argmax_cols(x, m, k, w, cols, 0, bias, inv_scale, &mut bv, &mut bi);
                Some((bv, bi))
            }
            _ => unreachable!("argmax_worker called on unsupported Dense weight"),
        }
    }

    /// True if this CPU layer supports fused worker-level beam `log_sum_exp + mask + top-K`.
    pub(crate) fn supports_beam_offers(&self) -> bool {
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            return false;
        }
        matches!(
            self.weight,
            Weights::F32(_) | Weights::F16(_) | Weights::Bf16(_)
        )
    }

    /// Computes this worker's partial `(max, exp_sum, top_k)` over its static
    /// vocabulary slice inside `team::persistent_run` (zero `m x vocab` buffer).
    pub(crate) fn beam_offers_worker(
        &self,
        x: &[f32],
        m: usize,
        suppress: &[u8],
        offered: usize,
        worker: &team::Worker<'_>,
    ) -> Option<fgemm::BeamOffersPartial> {
        let n = self.out_features;
        let k = self.in_features;
        let bias = self.bias.as_deref();
        if m == 0 || n == 0 || suppress.len() < n {
            return None;
        }
        match &self.weight {
            Weights::F32(w) => {
                let cols = worker.aligned_range(n, 16);
                fgemm::matmul_beam_offers_cols(x, m, k, w, cols, bias, suppress, offered)
            }
            Weights::F16(w) => {
                let cols = worker.aligned_range(n, 16);
                fgemm::matmul_beam_offers_cols(x, m, k, w, cols, bias, suppress, offered)
            }
            Weights::Bf16(w) => {
                let cols = worker.aligned_range(n, 12);
                fgemm::matmul_beam_offers_cols(x, m, k, w, cols, bias, suppress, offered)
            }
            _ => None,
        }
    }

    /// Fused `argmax_j((x * W^T + bias)[r, j] * inv_scale)` for every row
    /// `r in 0..m`, avoiding allocation and scanning of large `m x vocab` logits
    /// buffers (e.g. 10.9 MiB at `m=18, vocab=151,936`).
    pub(crate) fn forward_argmax_all(&self, x: &[f32], m: usize, inv_scale: f32) -> Vec<usize> {
        let n = self.out_features;
        let k = self.in_features;
        let bias = self.bias.as_deref();
        if m == 0 || n == 0 {
            return vec![0; m];
        }
        #[cfg(feature = "gpu")]
        if m >= crate::gpu::MIN_ROWS && self.resolve_gpu().is_some() {
            let mut logits = self.forward(x, m);
            if inv_scale != 1.0 {
                for v in logits.iter_mut() {
                    *v *= inv_scale;
                }
            }
            return logits.chunks_exact(n).map(crate::layers::argmax).collect();
        }
        match &self.weight {
            Weights::F32(w) if m == 1 && k.is_multiple_of(16) => {
                vec![super::half::matvec_argmax(
                    w,
                    n,
                    k,
                    &x[..k],
                    bias,
                    inv_scale,
                )]
            }
            Weights::F16(w) if m == 1 && k.is_multiple_of(16) => {
                vec![super::half::matvec_argmax(
                    w,
                    n,
                    k,
                    &x[..k],
                    bias,
                    inv_scale,
                )]
            }
            Weights::Bf16(w) if m == 1 && k.is_multiple_of(16) => {
                vec![super::half::matvec_argmax(
                    w,
                    n,
                    k,
                    &x[..k],
                    bias,
                    inv_scale,
                )]
            }
            Weights::F32(w) => fgemm::matmul_argmax_all(x, m, k, w, n, bias, inv_scale),
            Weights::F16(w) => fgemm::matmul_argmax_all(x, m, k, w, n, bias, inv_scale),
            Weights::Bf16(w) => fgemm::matmul_argmax_all(x, m, k, w, n, bias, inv_scale),
            Weights::Int8(w) => w.forward_argmax_all(x, m, bias, n, inv_scale),
            Weights::Q8(w) if m == 1 && k.is_multiple_of(super::int8::Q8_0_BLOCK) => {
                vec![super::half::q8_matvec_argmax(
                    &w.values,
                    &w.scales,
                    w.groups,
                    n,
                    k,
                    &x[..k],
                    bias,
                    inv_scale,
                )]
            }
            Weights::Q8(w)
                if m >= 2
                    && bias.is_none()
                    && k >= 384
                    && k.is_multiple_of(super::int8::Q8_0_BLOCK) =>
            {
                if let Some(packed) = w
                    .packed
                    .get_or_init(|| Int8::from_q8_padded(n, k, &w.values, &w.scales))
                {
                    return packed.forward_argmax_all(x, m, None, n, inv_scale);
                }
                let mut logits = self.forward(x, m);
                if inv_scale != 1.0 {
                    for v in logits.iter_mut() {
                        *v *= inv_scale;
                    }
                }
                logits.chunks_exact(n).map(crate::layers::argmax).collect()
            }
            _ => {
                let mut logits = self.forward(x, m);
                if inv_scale != 1.0 {
                    for v in logits.iter_mut() {
                        *v *= inv_scale;
                    }
                }
                logits.chunks_exact(n).map(crate::layers::argmax).collect()
            }
        }
    }

    pub(crate) fn forward_quantized(&self, q: &super::kernels::Quantized, frames: usize) -> Buf {
        match &self.weight {
            Weights::Int8(w) => w.forward_biased_quantized(q, frames, self.bias.as_deref()),
            _ => unreachable!("forward_quantized called on non-Int8 Dense"),
        }
    }

    /// True when `forward_relu_into` can run on the calling thread without
    /// launching parallel tasks (F32 or F16 CPU weights).
    pub(crate) fn can_forward_into(&self) -> bool {
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            return false;
        }
        matches!(
            self.weight,
            Weights::F32(_) | Weights::F16(_) | Weights::Bf16(_)
        )
    }

    /// `forward_relu` into `out` on the calling thread, for a task that is
    /// itself one of many parallel tasks. Call only when `can_forward_into()`.
    pub(crate) fn forward_relu_into(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        let n = self.out_features;
        let bias = self.bias.as_deref();
        match &self.weight {
            Weights::F32(w) => {
                fgemm::matmul_into_then(x, rows, self.in_features, w, n, bias, true, out);
            }
            Weights::F16(w) => {
                fgemm::matmul_into_then(x, rows, self.in_features, w, n, bias, true, out);
            }
            Weights::Bf16(w) => {
                fgemm::matmul_into_then(x, rows, self.in_features, w, n, bias, true, out);
            }
            _ => unreachable!("forward_relu_into called on non-float Dense"),
        }
    }

    fn forward_then(&self, x: &[f32], rows: usize, relu: bool) -> Buf {
        #[cfg(feature = "gpu")]
        if rows >= crate::gpu::MIN_ROWS {
            if let Some(layer) = self.resolve_gpu() {
                if let Some(out) = crate::gpu::try_product(|| layer.forward(x, rows, relu)) {
                    return out;
                }
            }
        }
        let n = self.out_features;
        let mut bias = self.bias.as_deref();
        let mut relu = relu;
        let mut out = match &self.weight {
            Weights::F32(w) if rows == 1 && !relu && self.in_features.is_multiple_of(16) => {
                super::half::matvec_slice(
                    w,
                    n,
                    self.in_features,
                    &x[..self.in_features],
                    bias.take(),
                )
            }
            Weights::F32(w) => fgemm::matmul_then(
                x,
                rows,
                self.in_features,
                w,
                n,
                bias.take(),
                std::mem::take(&mut relu),
            ),
            Weights::F16(w) if rows == 1 && !relu && self.in_features.is_multiple_of(16) => {
                super::half::matvec_slice(
                    w,
                    n,
                    self.in_features,
                    &x[..self.in_features],
                    bias.take(),
                )
            }
            Weights::F16(w) => fgemm::matmul_then(
                x,
                rows,
                self.in_features,
                w,
                n,
                bias.take(),
                std::mem::take(&mut relu),
            ),
            Weights::Bf16(w) if rows == 1 && !relu && self.in_features.is_multiple_of(16) => {
                super::half::matvec_slice(
                    w,
                    n,
                    self.in_features,
                    &x[..self.in_features],
                    bias.take(),
                )
            }
            Weights::Bf16(w) => fgemm::matmul_then(
                x,
                rows,
                self.in_features,
                w,
                n,
                bias.take(),
                std::mem::take(&mut relu),
            ),
            // The tile adds the bias directly: no extra pass over the output.
            Weights::Int8(w) => w.forward_biased(x, rows, bias.take()),
            Weights::Q8(w) => w.matmul_then(
                x,
                rows,
                self.in_features,
                n,
                bias.take(),
                std::mem::take(&mut relu),
            ),
            Weights::Q4_0(w) => w.forward_biased(x, rows, bias.take()),
            Weights::Q4Table(w) => w.matmul_then(
                x,
                rows,
                self.in_features,
                n,
                bias.take(),
                std::mem::take(&mut relu),
            ),
        };
        if bias.is_none() && !relu {
            return out;
        }
        let _span = crate::prof::span(crate::prof::Stage::Bias);
        team::chunks_mut(&mut out, EPILOGUE_ROWS * n, |_, block| {
            for row in block.chunks_exact_mut(n) {
                if let Some(bias) = bias {
                    for (value, b) in row.iter_mut().zip(bias) {
                        *value += b;
                    }
                }
                if relu {
                    row.iter_mut().for_each(|v| *v = v.max(0.0));
                }
            }
        });
        out
    }
}

/// Int8 and Q8 weights become f16 on the GPU when the adapter has
/// `SHADER_F16`, and f32 otherwise.
#[cfg(feature = "gpu")]
fn upload_wide(
    weight: &[f32],
    n: usize,
    k: usize,
    bias: Option<&[f32]>,
    mode: crate::gpu::Upload,
) -> Result<crate::gpu::Layer, String> {
    if crate::gpu::Gpu::get()?.shader_f16() {
        let bits: Vec<u16> = weight
            .iter()
            .copied()
            .map(super::tensors::f32_to_f16)
            .collect();
        crate::gpu::Layer::f16_bits(n, k, &bits, bias, mode)
    } else {
        crate::gpu::Layer::f32(n, k, weight, bias, mode)
    }
}

/// `Precision::Auto` gives int8 weights and activations to layers this wide
/// and more, f16 to the rest. With beam search on the 456 English test clips,
/// int8 from 384 wide gave Whisper tiny 760 and base.en 468 errors (f16:
/// 768 and 479) at 64 and 111 ms per clip (f16: 87 and 174). Moonshine tiny
/// (288 wide) lost accuracy to int8 (568 against 557), so it stays f16.
const INT8_MIN_WIDTH: usize = 384;
/// `Precision::Auto` keeps token tables this wide and more as int8 (f32
/// math): a decoder reads the whole output projection for every token.
const INT8_TABLE_WIDTH: usize = 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// Int8 where it keeps the accuracy (layers 384 wide and more), f16
    /// elsewhere. The fastest choice that keeps the reference accuracy.
    #[default]
    Auto,
    /// Int8 everywhere: int8 activations where the kernels take the shape,
    /// int8 storage with f32 math elsewhere. The least memory; narrow
    /// models lose some accuracy.
    Int8,
    /// f16 weights, f32 math: half the memory of f32, the same text.
    F16,
    /// The weights as the reference runtimes hold them; the slowest.
    F32,
    /// ggml's Q8_0, as llama.cpp and transcribe.cpp run it: weights in
    /// blocks of 32 int8 values with an f16 scale, activations quantized the
    /// same way, i8 x i8 products. A GGUF file's Q8_0 tensors are used as
    /// stored; other weights are quantized at load as ggml quantizes them.
    Q8_0,
}

impl Precision {
    pub const NAMES: [&str; 5] = ["auto", "int8", "f16", "f32", "q8_0"];

    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "auto" => Ok(Self::Auto),
            "int8" => Ok(Self::Int8),
            "f16" => Ok(Self::F16),
            "f32" => Ok(Self::F32),
            "q8_0" => Ok(Self::Q8_0),
            other => Err(format!(
                "precision `{other}`: use one of {}",
                Self::NAMES.join(", ")
            )),
        }
    }

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}
