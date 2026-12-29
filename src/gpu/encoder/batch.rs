//! Independent Parakeet recordings sharing a resident encoder pass.

use super::{ops, Encoder, EncoderInner, Inner, Stamps, Tokens};
use crate::gpu::{pop_scopes, push_scopes};

impl Encoder {
    pub(crate) fn encode_and_decode_batch_wgpu(
        &self,
        inputs: &[(&[f32], usize)],
        mels: usize,
        sine: impl Fn(usize) -> Vec<f32>,
        banned: &[usize],
        while_running: impl FnOnce(),
    ) -> Result<Vec<Tokens>, String> {
        let EncoderInner::Wgpu(inner) = &self.inner else {
            return Err("expected wgpu encoder".into());
        };
        let mut inner = inner.lock();
        let lengths = inner.encode_clips(inputs, mels, sine)?;
        // The encoder submission is in flight and its error scopes have
        // been released. The callback may wait for the CPU team, but must
        // not lock this encoder again.
        while_running();
        crate::cpu::team::rest();
        let gpu = inner.gpu;
        let output = inner.output().clone();
        let decoder = inner.tdt.as_mut().ok_or("the decoder is on the CPU")?;
        decoder.decode_batch(gpu, &output, &lengths, banned)
    }
}

impl Inner {
    fn encode_clips(
        &mut self,
        inputs: &[(&[f32], usize)],
        mels: usize,
        sine: impl Fn(usize) -> Vec<f32>,
    ) -> Result<Vec<u32>, String> {
        let sub = self.sub.as_ref().ok_or("the subsampler is on the CPU")?;
        let mut lengths = Vec::with_capacity(inputs.len());
        for &(features, frames) in inputs {
            if !sub.takes(features, frames, mels) || u32::try_from(features.len()).is_err() {
                return Err("the features are not whole frames of this model".into());
            }
            let rows = sub.rows(frames);
            if rows == 0 {
                return Err("an empty recording cannot share an encoder pass".into());
            }
            lengths.push(rows as u32);
        }
        let rows = self.prepare_batch(&lengths, sine)?;
        let gpu = self.gpu;
        let (device, queue) = (gpu.device(), gpu.queue());
        let sub = self.sub.as_mut().expect("checked above");
        // The QKV scratch is free until attention. Reuse it as the
        // projection destination for all batch slots. Slot zero stays
        // bound to act.a for ordinary single-window calls.
        for (i, (&(features, _), &t)) in inputs.iter().zip(&lengths).enumerate() {
            sub.prepare_slot(gpu, features, t, (&self.act.qkv, self.act.rows), i + 1)?;
        }

        let scopes = push_scopes(device);
        let mut commands = device.create_command_encoder(&Default::default());
        let stamps = Stamps::new(device, gpu.timestamps());
        let mut marks = stamps.marks();
        let mut offset = 0;
        for (i, (&(_, frames), &t)) in inputs.iter().zip(&lengths).enumerate() {
            {
                let pass = &mut commands.begin_compute_pass(&Default::default());
                sub.record_slot(pass, frames as u32, t, &mut marks, i + 1);
            }
            let bytes = 4 * u64::from(t) * u64::from(self.cfg.d);
            commands.copy_buffer_to_buffer(&self.act.qkv, 0, &self.act.a, offset, bytes);
            offset += bytes;
        }
        {
            let pass = &mut commands.begin_compute_pass(&Default::default());
            ops::run(&self.steps, pass, rows, &mut marks);
            marks.at(pass, "end");
        }
        stamps.submit(device, queue, commands, &marks.into_names());
        pop_scopes(scopes)?;
        Ok(lengths)
    }
}
