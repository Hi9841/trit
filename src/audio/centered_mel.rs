//! Power mels of a centered STFT from a model file's own window and
//! filterbank (Granite Speech, Voxtral Realtime): frames centered on every
//! `hop`-th sample with reflected samples past each end (torch.stft with
//! `center=True`), the window in the middle of the transform, the power
//! spectrum, and the filterbank. The caller takes the log.

use super::dft::PowerSpectrum;
use crate::config::Json;
use crate::cpu::{buf::Buf, fgemm, team, tensors::Tensors};

const MAX_N_FFT: usize = 4096;
pub(crate) const MAX_F32_LEN: usize = isize::MAX as usize / size_of::<f32>();

pub(crate) fn positive_dimension(json: &Json, path: &str) -> Result<usize, String> {
    json.get(path)
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .filter(|&value| value > 0)
        .ok_or_else(|| format!("config.json: {path} must be a positive size"))
}

pub struct CenteredMel {
    n_fft: usize,
    pub hop: usize,
    pub mels: usize,
    spectrum: PowerSpectrum,
    /// `mels x bins`.
    filters: Vec<f32>,
}

impl CenteredMel {
    /// `n_fft`, `win_length`, `num_mel_bins`, and `hop_length` of
    /// `feature_extractor`; the tensors `frontend.window` and
    /// `frontend.mel_filterbank`.
    pub fn load(json: &Json, t: &Tensors) -> Result<Self, String> {
        let fe = |key: &str| positive_dimension(json, &format!("feature_extractor.{key}"));
        let (n_fft, win, mels, hop) = (
            fe("n_fft")?,
            fe("win_length")?,
            fe("num_mel_bins")?,
            fe("hop_length")?,
        );
        if n_fft > MAX_N_FFT {
            return Err(format!(
                "config.json: feature_extractor.n_fft exceeds {MAX_N_FFT}"
            ));
        }
        if win > n_fft {
            return Err("config.json: the window is longer than the transform".into());
        }
        let filter_len = mels
            .checked_mul(n_fft / 2 + 1)
            .filter(|&len| len <= MAX_F32_LEN)
            .ok_or("config.json: the mel filterbank is too large")?;
        let window = t.f32_len("frontend.window", win)?;
        let filters = t.f32_len("frontend.mel_filterbank", filter_len)?;
        let mut padded = vec![0.0f32; n_fft];
        padded[(n_fft - win) / 2..][..win].copy_from_slice(&window);
        Ok(Self {
            n_fft,
            hop,
            mels,
            spectrum: PowerSpectrum::new(n_fft, &padded),
            filters,
        })
    }

    /// Complete hops, excluding the last center. Zero if reflection padding
    /// needs more samples than the input provides.
    pub fn frames(&self, samples: usize) -> usize {
        if samples <= self.n_fft / 2 {
            0
        } else {
            samples / self.hop
        }
    }

    /// `frames x mels`. `samples` must be longer than `n_fft / 2`.
    pub fn power(&self, samples: &[f32], frames: usize) -> Buf {
        let len = samples.len() as isize;
        let reflect = |i: isize| -> f32 {
            let i = if i < 0 { -i } else { i };
            let i = if i >= len { 2 * (len - 1) - i } else { i };
            samples[i.clamp(0, len - 1) as usize]
        };
        let half = (self.n_fft / 2) as isize;
        let mut windows = Buf::scratch(frames * self.n_fft);
        team::chunks_mut(&mut windows, self.n_fft, |f, row| {
            let start = (f * self.hop) as isize - half;
            for (n, value) in row.iter_mut().enumerate() {
                *value = reflect(start + n as isize);
            }
        });
        let power = self.spectrum.compute(&windows, frames);
        fgemm::matmul(
            &power,
            frames,
            self.spectrum.bins(),
            &self.filters,
            self.mels,
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{Device, Precision};
    use serde_json::json;

    pub(crate) fn with_tensors(filters: &[f32], test: impl FnOnce(&Tensors)) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "trit-centered-mel-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join(crate::cpu::tensors::WEIGHTS);
        let filter_count = filters.len();
        let header = json!({
            "frontend.window": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "frontend.mel_filterbank": {
                "dtype": "F32", "shape": [filter_count], "data_offsets": [8, 8 + 4 * filter_count]
            },
        })
        .to_string();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend(
            [1.0f32, 1.0]
                .iter()
                .chain(filters)
                .flat_map(|value| value.to_le_bytes()),
        );
        std::fs::write(&path, file).unwrap();
        let tensors = Tensors::open_dir(&dir, Precision::F32, Device::Cpu).unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| test(&tensors)));
        drop(tensors);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
        if let Err(panic) = result {
            std::panic::resume_unwind(panic);
        }
    }

    pub(crate) fn config(hop: usize) -> serde_json::Value {
        json!({"feature_extractor": {
            "n_fft": 4, "win_length": 2, "num_mel_bins": 1, "hop_length": hop
        }})
    }

    #[test]
    fn centered_mel_rejects_invalid_dimensions_at_load() {
        with_tensors(&[1.0, 0.0, 0.0], |tensors| {
            for (key, size, expected) in [
                ("hop_length", 0, "hop_length"),
                ("win_length", 0, "win_length"),
                ("num_mel_bins", 0, "num_mel_bins"),
                ("n_fft", 0, "n_fft"),
                ("win_length", 5, "window is longer"),
                ("n_fft", MAX_N_FFT + 1, "n_fft exceeds"),
                ("n_fft", usize::MAX, "n_fft exceeds"),
                ("num_mel_bins", 2, "expected 6"),
            ] {
                let mut value = config(2);
                value["feature_extractor"][key] = json!(size);
                let error = CenteredMel::load(&Json::from_value(value), tensors)
                    .err()
                    .expect("invalid dimensions reached the frontend");
                assert!(error.contains(expected), "{key}={size}: {error}");
            }
        });
    }

    #[test]
    fn centered_mel_rejects_overflowing_filter_size() {
        with_tensors(&[1.0, 0.0], |tensors| {
            let mut value = config(2);
            value["feature_extractor"]["num_mel_bins"] = json!(usize::MAX / 3 + 1);
            let error = CenteredMel::load(&Json::from_value(value), tensors)
                .err()
                .expect("wrapped filter size passed the tensor length check");
            assert!(error.contains("filterbank is too large"), "{error}");
        });
    }
}
