//! Project encoder output for every Moonshine decoder layer in one submission.
use super::*;
use fastconformer::Mat;

impl StandaloneScratch {
    /// Project one encoder result through every decoder layer in a single submission.
    pub(super) fn cross_kv(
        &mut self,
        gpu: &MetalGpu,
        mats: &[Mat],
        x: &[f32],
        rows: usize,
        d: usize,
    ) -> Result<(MetalBuf, usize), String> {
        let m = i32::try_from(rows).map_err(|_| "Metal cross_kv rows overflow i32")?;
        let k = i32::try_from(d).map_err(|_| "Metal cross_kv width overflows i32")?;
        let n = k
            .checked_mul(2)
            .ok_or("Metal cross_kv width overflows i32")?;
        if rows == 0
            || d == 0
            || mats.is_empty()
            || rows.checked_mul(d) != Some(x.len())
            || mats
                .iter()
                .any(|mat| mat.k() != d || mat.n() != 2 * d || mat.is_ternary())
        {
            return Err("invalid Metal cross_kv projections".into());
        }
        let layer_bytes = std::mem::size_of_val(x) * 2;
        let bytes = layer_bytes
            .checked_mul(mats.len())
            .ok_or("Metal cross_kv output overflows")?;
        // After the cast, only the half buffer is read. Reuse the large shared
        // input buffer from the convolutional stem for all the f32 results.
        let shared = Self::ensure(&mut self.x_f32, gpu, bytes)?;
        let half = Self::ensure(&mut self.x_f16, gpu, x.len() * 2)?;
        shared.write_pod(0, x);
        let cb = gpu.command_buffer()?;
        let enc = MetalGpu::compute_encoder(&cb)?;
        gpu.encode_f32_to_f16(&enc, (shared, 0), (half, 0), x.len())?;
        let params = GemmParams {
            m,
            n,
            k,
            valid_rows: m,
            scale: 1.0,
            pad: [0; 3],
        };
        for (i, mat) in mats.iter().enumerate() {
            gpu.encode_mat(
                &enc,
                mat.weights(),
                mat.bias().map(|b| (b.as_ref(), 0)),
                (half, 0),
                None,
                (shared, i * layer_bytes),
                params,
                Epi::Float,
                false,
            )?;
        }
        enc.finish();
        MetalGpu::commit(cb).wait()?;
        Ok((self.x_f32.take().expect("allocated"), bytes))
    }
}

/// Pack Moonshine's keys and values straight from shared memory. Take the
/// output out of the pool so no GPU lock is held while starting CPU jobs.
pub(crate) fn cross_kv(
    mats: &[Mat],
    encoded: &[f32],
    frames: usize,
    d: usize,
    heads: usize,
) -> Result<Vec<crate::layers::HeadMajor>, String> {
    if heads == 0 || !d.is_multiple_of(heads) {
        return Err("invalid Moonshine head count".into());
    }
    let gpu = MetalGpu::get()?;
    let (mut output, bytes) = gpu.scratch.lock().cross_kv(gpu, mats, encoded, frames, d)?;
    let projected: &[f32] = bytemuck::cast_slice(&output.as_mut_slice()[..bytes]);
    let packed = projected
        .chunks_exact(frames * 2 * d)
        .map(|kv| {
            crate::layers::HeadMajor::new(
                (kv, 2 * d),
                (&kv[d..], 2 * d),
                frames,
                (d / heads, heads),
            )
        })
        .collect();
    let mut scratch = gpu.scratch.lock();
    // A trim clears both slots. Another product may have replaced the buffer.
    if scratch.x_f16.is_some() && scratch.x_f32.is_none() {
        scratch.x_f32 = Some(output);
    }
    Ok(packed)
}
