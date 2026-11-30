//! Audio in: WAV files, the log-mel frontends of the model families, and
//! long recordings cut into windows.

pub mod centered_mel;
pub mod dft;
pub mod kaldi_fbank;
pub mod mel;
pub mod resample;
pub mod stft;
pub mod table_mel;
pub mod wav;
pub mod whisper_mel;

use std::borrow::Cow;

/// Windows of at most `max` samples, cut at the quietest 100 ms in the last
/// third of each window, so a cut rarely splits a word.
pub fn windows(samples: &[f32], max: usize) -> Vec<&[f32]> {
    const FRAME: usize = 1600;
    let mut out = Vec::new();
    let mut rest = samples;
    while rest.len() > max {
        let energy =
            |start: usize| -> f32 { rest[start..start + FRAME].iter().map(|s| s * s).sum() };
        let cut = (max * 2 / 3..max.saturating_sub(FRAME))
            .step_by(FRAME / 2)
            .min_by(|a, b| energy(*a).total_cmp(&energy(*b)))
            .map_or(max, |start| start + FRAME / 2);
        out.push(&rest[..cut]);
        rest = &rest[cut..];
    }
    if !rest.is_empty() {
        out.push(rest);
    }
    out
}

/// Where `part` (a window of `all`) starts in `all`, in samples.
pub fn offset(all: &[f32], part: &[f32]) -> usize {
    (part.as_ptr() as usize - all.as_ptr() as usize) / std::mem::size_of::<f32>()
}

/// One bad sample from a driver or a resampler
/// otherwise turns the features of its whole window into NaN, and the take
/// into no text.
pub fn sanitized(samples: &[f32]) -> Cow<'_, [f32]> {
    // Far above any PCM scale (32-bit full scale is 2.1e9), far below the
    // level where a power spectrum overflows f32 (about 1e16).
    const PEAK: f32 = 1e10;
    // NaN fails the comparison too.
    if samples.iter().all(|s| s.abs() <= PEAK) {
        return Cow::Borrowed(samples);
    }
    samples
        .iter()
        .map(|s| {
            if s.is_finite() {
                s.clamp(-PEAK, PEAK)
            } else {
                0.0
            }
        })
        .collect()
}

/// Reject silence and steady low-level noise without discarding quiet speech
/// whose short frames are louder than the window as a whole.
pub fn is_silent(samples: &[f32]) -> bool {
    const SILENT_RMS: f32 = 1e-3;
    const FRAME: usize = crate::SAMPLE_RATE as usize / 50;
    if samples.is_empty() {
        return true;
    }
    let mean_power = |samples: &[f32]| {
        samples.iter().map(|sample| sample * sample).sum::<f32>() / samples.len() as f32
    };
    let floor = SILENT_RMS * SILENT_RMS;
    let power = mean_power(samples);
    if power == 0.0 {
        return true;
    }
    if power >= floor {
        return false;
    }
    let threshold = floor.max(4.0 * power);
    let (frames, tail) = samples.as_chunks::<FRAME>();
    if frames.iter().any(|frame| mean_power(frame) >= threshold) {
        return false;
    }
    if !tail.is_empty()
        && samples.len() >= FRAME
        && mean_power(&samples[samples.len() - FRAME..]) >= threshold
    {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::is_silent;

    #[test]
    fn is_silent_handles_tail_speech_short_clips_and_steady_noise() {
        assert!(is_silent(&[]));
        assert!(is_silent(&[0.0; 16_000]));
        assert!(is_silent(&[5e-4; 120]));
        assert!(!is_silent(&[2e-3; 120]));

        // Quiet speech burst straddling the trailing partial frame (320 * 20 + 137 samples).
        let mut tail_speech = vec![0.0f32; 320 * 20 + 137];
        for (i, sample) in tail_speech[320 * 20 - 40..].iter_mut().enumerate() {
            *sample = if i % 2 == 0 { 2.5e-3 } else { -2.5e-3 };
        }
        assert!(!is_silent(&tail_speech));

        // Steady noise just under -60 dBFS with non-multiple-of-320 lengths stays silent.
        let mut state = 0x1234_5678_9abc_def0u64;
        for extra in [0usize, 1, 137, 319] {
            let mut raw = Vec::with_capacity(16_000 + extra);
            for _ in 0..16_000 + extra {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                raw.push(u);
            }
            let rms = (raw.iter().map(|v| v * v).sum::<f32>() / raw.len() as f32).sqrt();
            let scale = 9.8e-4 / rms;
            for v in &mut raw {
                *v *= scale;
            }
            assert!(is_silent(&raw), "noise with extra={extra} was not silent");
        }
    }
}
