//! Weights on their way from the model's files to the GPU.

use super::encoder::Mat;
use super::{Gpu, Layer, Upload};
use crate::cpu::gemm::{Dense, Precision};
use crate::cpu::int8::Q8_0_BLOCK;
use crate::cpu::kernels::GROUP;
use crate::cpu::store::Store;
use crate::cpu::team;
use crate::cpu::tensors::Tensors;

/// A matrix of `n` rows of `k` values.
pub(crate) struct HostMat {
    pub n: usize,
    pub k: usize,
    pub values: Values,
    pub bias: Option<Vec<f32>>,
}

pub(crate) enum Values {
    F32(Vec<f32>),
    F16(Vec<u16>),
    /// Codes, and a scale for each `group` of them.
    Int8 {
        group: usize,
        codes: Store<i8>,
        scales: Store<f32>,
    },
}

/// The tensors `.0` with `.1` rows each, one after the other.
type Parts<'a> = &'a [(&'a str, usize)];

impl HostMat {
    /// `parts` as one matrix, in the form that the CPU has at this precision
    /// (`Dense::load`) and the GPU takes.
    pub(crate) fn load(t: &Tensors, parts: Parts<'_>, k: usize) -> Result<Self, String> {
        let gpu = Gpu::get()?;
        let weight = |name: &str| format!("{name}.weight");
        let first = weight(parts.first().ok_or("a GPU layer has no parts")?.0);
        if parts
            .iter()
            .any(|(name, _)| t.is_native_q4_0(&weight(name)))
        {
            return Err("Q4_0 weights go to the GPU after the CPU has them".into());
        }
        let n = rows(parts);
        let precision = t.precision_of(&first);
        let blocks = k.is_multiple_of(Q8_0_BLOCK);
        let values = if parts
            .iter()
            .all(|(name, _)| t.is_native_bf16(&weight(name)))
        {
            Values::f16(t, parts, k)?
        } else if gpu.supports_int8() && precision == Precision::Q8_0 && blocks {
            Values::q8_0(t, parts, k)?
        } else if gpu.supports_int8() && Dense::int8(n, k, precision) {
            Values::quantized(t, parts, k, GROUP)?
        } else if gpu.supports_int8() && precision == Precision::Int8 && blocks {
            Values::quantized(t, parts, k, Q8_0_BLOCK)?
        } else if precision == Precision::F32 && !gpu.is_cuda() {
            // The kernels for CUDA have no f32 weights.
            Values::f32(t, parts, k)?
        } else {
            Values::f16(t, parts, k)?
        };
        Self::with_bias(t, parts, k, values)
    }

    /// `parts` as the file has them: Q8_0, or else f16. With `f32`, floats of
    /// 32 bits stay that wide.
    pub(crate) fn stored(
        t: &Tensors,
        parts: Parts<'_>,
        k: usize,
        f32: bool,
    ) -> Result<Self, String> {
        let all = |precision| {
            let of = |name: &str| t.precision_of(&format!("{name}.weight"));
            parts.iter().all(|(name, _)| of(name) == precision)
        };
        let values = if k.is_multiple_of(Q8_0_BLOCK) && all(Precision::Q8_0) {
            Values::q8_0(t, parts, k)?
        } else if f32 && all(Precision::F32) {
            Values::f32(t, parts, k)?
        } else {
            Values::f16(t, parts, k)?
        };
        Self::with_bias(t, parts, k, values)
    }

    fn with_bias(t: &Tensors, parts: Parts<'_>, k: usize, values: Values) -> Result<Self, String> {
        let n = rows(parts);
        let mut bias = Vec::new();
        for &(name, rows) in parts {
            let name = format!("{name}.bias");
            if t.has(&name) {
                bias.extend(t.f32_len(&name, rows)?);
            } else {
                bias.resize(bias.len() + rows, 0.0);
            }
        }
        let any = parts.iter().any(|(name, _)| t.has(&format!("{name}.bias")));
        let bias = any.then_some(bias);
        Ok(Self { n, k, values, bias })
    }

    pub(crate) fn upload(self) -> Result<Mat, String> {
        let (n, k, bias, at) = (self.n, self.k, self.bias.as_deref(), Upload::AtLoad);
        let layer = match &self.values {
            Values::F32(weight) => Layer::f32(n, k, weight, bias, at),
            Values::F16(bits) => Layer::f16_bits(n, k, bits, bias, at),
            Values::Int8 {
                group,
                codes,
                scales,
            } => Layer::int8_bytes(n, k, *group, codes, scales, bias, at),
        };
        Ok(Mat::from_layer(&layer?))
    }
}

/// The matrices `read(0..count)` on the GPU, read with all cores.
///
/// With CUDA each worker uploads what it read: the driver copies for many
/// threads at a time, and the host holds one matrix for each. The queue of
/// wgpu takes them one after the other, so there one thread uploads, a few
/// matrices at a time, and the host never holds the whole model.
pub(crate) fn upload_all(
    count: usize,
    read: impl Fn(usize) -> Result<HostMat, String> + Sync,
) -> Result<Vec<Mat>, String> {
    if Gpu::get()?.is_cuda() {
        let upload = |i| read(i)?.upload();
        return team::map(count, upload).into_iter().collect();
    }
    const CHUNK: usize = 18;
    let mut out = Vec::with_capacity(count);
    for first in (0..count).step_by(CHUNK) {
        for mat in team::map(CHUNK.min(count - first), |i| read(first + i)) {
            out.push(mat?.upload()?);
        }
    }
    Ok(out)
}

fn rows(parts: Parts<'_>) -> usize {
    parts.iter().map(|(_, rows)| rows).sum()
}

fn len(parts: Parts<'_>, k: usize) -> Result<usize, String> {
    let n = rows(parts);
    n.checked_mul(k)
        .ok_or_else(|| format!("GPU layer {n}x{k}: size overflow"))
}

impl Values {
    fn q8_0(t: &Tensors, parts: Parts<'_>, k: usize) -> Result<Self, String> {
        let len = len(parts, k)?;
        let mut codes = Vec::with_capacity(len);
        let mut scales = Vec::with_capacity(len / Q8_0_BLOCK);
        for (name, rows) in parts {
            t.read_q8_0_into(&format!("{name}.weight"), rows * k, &mut codes, &mut scales)?;
        }
        Ok(Self::Int8 {
            group: Q8_0_BLOCK,
            codes: Store::owned(codes),
            scales: Store::owned(scales),
        })
    }

    fn quantized(t: &Tensors, parts: Parts<'_>, k: usize, group: usize) -> Result<Self, String> {
        let len = len(parts, k)?;
        // Parakeet v3 has 2.5 GB of floats, and 0.6 GB of these.
        let names: Vec<&str> = parts.iter().map(|(name, _)| *name).collect();
        let tag = format!("gpu:{group}:{k}:{}", names.join("+"));
        let (codes_tag, scales_tag) = (format!("{tag}:c"), format!("{tag}:s"));
        if let (Some(codes), Some(scales)) = (
            Store::mapped(&codes_tag, len),
            Store::mapped(&scales_tag, len / group),
        ) {
            return Ok(Self::Int8 {
                group,
                codes,
                scales,
            });
        }
        let (mut codes, mut scales) = (vec![0i8; len], vec![0.0f32; len / group]);
        let mut row = 0;
        for &(name, rows) in parts {
            let values = row * k..(row + rows) * k;
            t.quantize_int8_into(
                &format!("{name}.weight"),
                rows,
                k,
                group,
                &mut codes[values.clone()],
                &mut scales[values.start / group..values.end / group],
            )?;
            row += rows;
        }
        Ok(Self::Int8 {
            group,
            codes: Store::passed(&codes_tag, codes),
            scales: Store::passed(&scales_tag, scales),
        })
    }

    fn f32(t: &Tensors, parts: Parts<'_>, k: usize) -> Result<Self, String> {
        let mut out = Vec::with_capacity(len(parts, k)?);
        for (name, rows) in parts {
            out.extend(t.f32_len(&format!("{name}.weight"), rows * k)?);
        }
        Ok(Self::F32(out))
    }

    fn f16(t: &Tensors, parts: Parts<'_>, k: usize) -> Result<Self, String> {
        let mut out = Vec::with_capacity(len(parts, k)?);
        for (name, rows) in parts {
            out.extend(t.f16_bits(&format!("{name}.weight"), rows * k)?);
        }
        Ok(Self::F16(out))
    }
}
