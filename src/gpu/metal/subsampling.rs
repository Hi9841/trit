//! The f32 2-D subsampler of the 128-bin, 256-channel Parakeet models.
use super::{compile_pipeline, dispatch_tg, set_buf, set_bytes, MetalBuf, MetalGpu, Pipe};
use crate::cpu::buf::Buf;
use objc2::rc::autoreleasepool;
use objc2_foundation::{NSObjectProtocol, NSString};
use objc2_metal::{MTLCompileOptions, MTLComputeCommandEncoder, MTLDevice, MTLMathMode};
use std::sync::OnceLock;

const MELS: usize = 128;
const CHANNELS: usize = 256;
const BINS: usize = MELS / 8;
const TILE: usize = 32;
const FLOAT: usize = size_of::<f32>();

// The spatial taps use separate multiplies and adds. Compiling them with
// the encoder's fast math contracts those operations and can change text.
fn pipelines(gpu: &MetalGpu) -> Result<&'static [Pipe; 2], String> {
    static PIPES: OnceLock<Result<[Pipe; 2], String>> = OnceLock::new();
    PIPES
        .get_or_init(|| {
            let opts = MTLCompileOptions::new();
            if opts.respondsToSelector(objc2::sel!(setMathMode:)) {
                opts.setMathMode(MTLMathMode::Safe);
            } else {
                #[allow(deprecated)]
                opts.setFastMathEnabled(false);
            }
            let source = NSString::from_str(include_str!("shaders/subsampling.metal"));
            let lib = gpu
                .device
                .newLibraryWithSource_options_error(&source, Some(&opts))
                .map_err(|e| {
                    format!(
                        "Metal subsampler compilation failed: {}",
                        e.localizedDescription()
                    )
                })?;
            Ok([
                compile_pipeline(&gpu.device, &lib, "sub_stride2", &[], &[])?,
                compile_pipeline(&gpu.device, &lib, "sub_pointwise", &[], &[])?,
            ])
        })
        .as_ref()
        .map_err(Clone::clone)
}

struct Layer {
    weight: MetalBuf,
    bias: MetalBuf,
}

pub(crate) struct Subsampler {
    layers: [Layer; 5],
}

impl Subsampler {
    pub(crate) fn upload(weights: [(&[f32], &[f32]); 5]) -> Result<Self, String> {
        autoreleasepool(|_| {
            let gpu = MetalGpu::get()?;
            pipelines(gpu)?;
            let layer = |(w, b): (&[f32], &[f32]), width| {
                if w.len() != width * CHANNELS || b.len() != CHANNELS {
                    return Err("Metal subsampler has the wrong layer dimensions".to_owned());
                }
                Ok(Layer {
                    weight: gpu.upload_pod(w, true)?,
                    bias: gpu.upload_pod(b, true)?,
                })
            };
            let [first, depth1, point1, depth2, point2] = weights;
            Ok(Self {
                layers: [
                    layer(first, 9)?,
                    layer(depth1, 9)?,
                    layer(point1, CHANNELS)?,
                    layer(depth2, 9)?,
                    layer(point2, CHANNELS)?,
                ],
            })
        })
    }

    pub(crate) fn forward(&self, features: &[f32], frames: usize) -> Result<(Buf, usize), String> {
        autoreleasepool(|_| {
            let gpu = MetalGpu::get()?;
            let [spatial, pointwise] = pipelines(gpu)?;
            if frames == 0 || frames.checked_mul(MELS) != Some(features.len()) {
                return Err("Metal subsampler needs 128 mel values per frame".into());
            }
            let rows = frames.div_ceil(8);
            let row_bytes = CHANNELS * BINS * FLOAT;
            let bytes = rows
                .checked_mul(row_bytes)
                .ok_or("Metal subsampler output too large")?;
            let input = gpu.upload_pod(features, false)?;
            let output = gpu.alloc_shared(bytes, false)?;
            // Alternate between two private buffers, at most 10.32 MiB together.
            let capacity = rows.min(TILE + 1);
            let a = gpu.alloc_private(capacity * 4 * 64 * CHANNELS * FLOAT, false)?;
            let b = gpu.alloc_private(capacity * 2 * 32 * CHANNELS * FLOAT, false)?;
            let cb = gpu.command_buffer()?;
            let enc = MetalGpu::compute_encoder(&cb)?;
            let [first, depth1, point1, depth2, point2] = &self.layers;
            let bind = |layer: &Layer, (src, src_offset), (dst, dst_offset), params: [u32; 4]| {
                set_buf(&enc, src, src_offset, 0);
                set_buf(&enc, &layer.weight, 0, 1);
                set_buf(&enc, &layer.bias, 0, 2);
                set_buf(&enc, dst, dst_offset, 3);
                set_bytes(&enc, &params, 4);
            };
            let conv = |layer: &Layer, src, dst, time: usize, bins: usize| {
                enc.setComputePipelineState(spatial);
                bind(
                    layer,
                    src,
                    (dst, 0),
                    [time as u32, bins as u32, u32::from(bins == MELS), 0],
                );
                dispatch_tg(&enc, (1, time.div_ceil(2), bins / 8), (CHANNELS, 1, 1));
            };
            let project = |layer: &Layer, src, dst, time: usize, bins: usize| {
                enc.setComputePipelineState(pointwise);
                bind(
                    layer,
                    src,
                    dst,
                    [time as u32, bins as u32, 0, u32::from(bins == BINS)],
                );
                dispatch_tg(&enc, (8, (time * bins).div_ceil(32), 1), (16, 16, 1));
            };
            // Three stride-two convolutions read mel rows 8i-7 through 8i+7.
            // Include one leading output step to keep the stride aligned, then
            // skip it in the final pointwise layer. The right edge needs no halo.
            for start in (0..rows).step_by(TILE) {
                let skip = usize::from(start != 0);
                let from = (start - skip) * 8;
                let time = (frames - from).min((TILE + skip) * 8);
                let count = (rows - start).min(TILE);
                conv(first, (&input, from * MELS * FLOAT), &a, time, MELS);
                conv(depth1, (&a, 0), &b, time.div_ceil(2), 64);
                project(point1, (&b, 0), (&a, 0), time.div_ceil(4), 32);
                conv(depth2, (&a, 0), &b, time.div_ceil(4), 32);
                project(
                    point2,
                    (&b, skip * row_bytes),
                    (&output, start * row_bytes),
                    count,
                    BINS,
                );
            }
            enc.finish();
            MetalGpu::commit(cb).wait()?;
            let mut flat = Buf::scratch(bytes / FLOAT);
            output.read_pod(0, &mut flat);
            Ok((flat, rows))
        })
    }
}
