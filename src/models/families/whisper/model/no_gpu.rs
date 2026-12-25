//! `gpu.rs` for a build without CUDA, Vulkan and DirectX 12: there is no engine.
//! On Metal the encoder of `CpuWhisper` runs on the GPU, and the decoder on the
//! CPU.

use super::{Buf, Config, CpuWhisper, PromptReq, StepReq, Whisper};
use crate::models::files::Files;
use crate::models::parts::beam::StepOut;
use crate::{Device, Precision};
use parking_lot::MutexGuard;

pub(super) enum Engine {}

#[derive(Clone)]
pub(super) enum Place {}

impl Place {
    pub(super) fn rewind(&mut self, _: usize) {
        match *self {}
    }

    pub(super) fn into_parts(self) -> (std::sync::Arc<[f32]>, Vec<usize>) {
        match self {}
    }

    pub(super) fn mel(&self) -> &std::sync::Arc<[f32]> {
        match *self {}
    }
}

impl Engine {
    pub(super) fn cuda(_: &Files, _: Precision, _: &Config, _: Device) -> Option<Self> {
        None
    }

    pub(super) fn wgpu(_: &CpuWhisper, _: &Config) -> Option<Self> {
        None
    }

    pub(super) fn window(&self) -> MutexGuard<'_, ()> {
        match *self {}
    }

    pub(super) fn block(&self, _: usize, _: &[usize]) {
        match *self {}
    }

    pub(super) fn batch_capacity(&self, _: usize) -> usize {
        match *self {}
    }

    pub(super) fn begin_slot<R>(
        &self,
        _: &Whisper,
        _: usize,
        _: &[f32],
        _: usize,
        _: impl FnOnce() -> R,
    ) -> (Option<Place>, Option<R>) {
        match *self {}
    }

    pub(super) fn feed_batch(&self, _: &Whisper, _: &mut [PromptReq<'_>]) -> Option<Vec<Buf>> {
        match *self {}
    }

    pub(super) fn step_batch(&self, _: &Whisper, _: &mut [StepReq<'_>]) -> Option<Vec<StepOut>> {
        match *self {}
    }
}
