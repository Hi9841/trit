//! Shared window descriptors for multi-window GPU batching across families.

/// One mel feature window and prompt for batched Cohere Transcribe 2 decoding.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) struct FeatureWindow<'a> {
    pub features: &'a [f32],
    pub t_mel: usize,
    pub n_valid: usize,
    pub prompt: &'a [usize],
}

/// One mel feature window and banned-token slice for batched Parakeet TDT.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) struct TdtWindow<'a> {
    pub features: &'a [f32],
    pub frames: usize,
    pub banned: &'a [usize],
}
