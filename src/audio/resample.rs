//! Audio at another rate, as the 16 kHz samples that the models take.
//!
//! A polyphase filter: a sinc with a Kaiser window, as
//! `scipy.signal.resample_poly` and SoX build theirs. The ratio of the two
//! rates is a ratio of whole numbers (48 kHz is 1 to 3, 44.1 kHz is 160 to
//! 441), so each output sample has one of `up` exact tap sets, and no tap is
//! interpolated.
//!
//! Each tap set is one 16-lane FMA dot product with a fixed binary-tree
//! reduction (`dot16`), so every CPU gives the same samples, bit for bit,
//! and the text does not change with the CPU.

use parking_lot::Mutex;
use std::sync::{Arc, OnceLock};

/// Zero crossings of the sinc on each side of an output sample. The cutoff
/// is the lower of the two Nyquist rates, as in `resample_poly`: for 48 kHz
/// audio the level is full up to 6.8 kHz, half at 8 kHz, and silence from
/// 9.3 kHz. A cutoff at 0.95 of that rate kept more of the audio above
/// 8 kHz out, and cost Moonshine tiny 6 errors more on 100 clips (63 for
/// 57): the models learned from audio with the band up to 8 kHz.
const ZEROS: usize = 16;
/// The Kaiser window for about 80 dB below the pass band.
const BETA: f64 = 7.857;
/// The rates a recording or a microphone has: 4 kHz to 384 kHz.
const RATES: std::ops::RangeInclusive<u32> = 4_000..=384_000;
/// The most taps of all tap sets together (4 MB). The usual rates need
/// under 40,000. A rate that shares no factor with 16,000 (44,101 Hz) would
/// need 16,000 tap sets.
const MAX_TAPS: usize = 1 << 20;
/// The lanes of the dot product: a tap set is a whole number of them.
const LANES: usize = 16;

/// `samples` at `rate` Hz as 16 kHz samples, for `Trit::transcribe`. Mono
/// in, mono out; the length is `samples.len() * 16000 / rate`, rounded up.
/// Fails for a rate outside 4,000 to 384,000 Hz, and for a rate that has
/// too few factors in common with 16,000 (not a rate of audio hardware).
pub fn resample(samples: &[f32], rate: u32) -> Result<Vec<f32>, String> {
    if rate == crate::SAMPLE_RATE {
        return Ok(samples.to_vec());
    }
    let filter = Filter::of(rate)?;
    let count =
        usize::try_from((samples.len() as u128 * filter.up as u128).div_ceil(filter.down as u128))
            .map_err(|_| "resampled audio length overflows")?;
    let mut out = vec![0.0f32; count];
    filter.run(samples, &mut out);
    Ok(out)
}

/// The filter of one rate: `up` tap sets of `taps` taps each.
struct Filter {
    rate: u32,
    /// 16000 / rate as a ratio of whole numbers with no common factor.
    up: usize,
    down: usize,
    /// Input samples before the sample of an output that its tap set reads.
    reach: usize,
    taps: usize,
    /// `up x taps`.
    table: Vec<f32>,
}

/// Keep the 60 KiB table for 44.1 kHz separately so switching to a 48 kHz
/// microphone and back does not rebuild all 160 phases. Other rates share
/// one slot since an uncommon rate can need up to 4 MiB.
static HZ_44100: OnceLock<Result<Arc<Filter>, String>> = OnceLock::new();
static LAST: Mutex<Option<Arc<Filter>>> = Mutex::new(None);

impl Filter {
    fn of(rate: u32) -> Result<Arc<Self>, String> {
        if rate == 44_100 {
            return HZ_44100
                .get_or_init(|| Self::new(rate).map(Arc::new))
                .clone();
        }
        if let Some(filter) = LAST.lock().as_ref().filter(|filter| filter.rate == rate) {
            return Ok(Arc::clone(filter));
        }
        let filter = Arc::new(Self::new(rate)?);
        *LAST.lock() = Some(Arc::clone(&filter));
        Ok(filter)
    }

    fn new(rate: u32) -> Result<Self, String> {
        if !RATES.contains(&rate) {
            return Err(format!(
                "{rate} Hz is not a sample rate of audio; Trit takes {} to {} Hz",
                RATES.start(),
                RATES.end()
            ));
        }
        let common = gcd(rate, crate::SAMPLE_RATE);
        let up = (crate::SAMPLE_RATE / common) as usize;
        let down = (rate / common) as usize;
        // The filter runs at `rate * up` samples per second. One zero
        // crossing of its sinc is `widest` of those samples.
        let widest = up.max(down);
        let half = ZEROS * widest;
        let reach = half / up;
        let taps = (2 * reach + 2).next_multiple_of(LANES);
        if up.saturating_mul(taps) > MAX_TAPS {
            return Err(format!(
                "Trit cannot resample {rate} Hz; give 16000 Hz, or a usual rate (8000, 22050, 24000, 32000, 44100, 48000, 96000 Hz)"
            ));
        }
        Ok(Self {
            rate,
            up,
            down,
            reach,
            taps,
            table: tap_sets(up, widest, half, reach, taps),
        })
    }

    /// Each output sample: the dot product of its tap set and the input
    /// around it. Output `n` sits at input position `n * down / up`: sample
    /// `at` with phase `phase`. Its tap set reads from input `at - reach`.
    fn run(&self, samples: &[f32], out: &mut [f32]) {
        let (whole, part) = (self.down / self.up, self.down % self.up);
        let (mut at, mut phase) = (0usize, 0usize);
        // The inputs of an output near the start or the end, with zeros
        // where the audio has no sample.
        let mut edge = vec![0.0f32; self.taps];
        for value in out.iter_mut() {
            let set = &self.table[phase * self.taps..][..self.taps];
            let inside = at >= self.reach && at - self.reach + self.taps <= samples.len();
            let window = if inside {
                &samples[at - self.reach..][..self.taps]
            } else {
                for (t, slot) in edge.iter_mut().enumerate() {
                    let index = (at + t).checked_sub(self.reach);
                    *slot = index.and_then(|i| samples.get(i)).copied().unwrap_or(0.0);
                }
                &edge[..]
            };
            // Fixed 16-lane FMA dot product: one sum order on every CPU, so the
            // resampled audio does not change with the CPU or TRIT_ISA.
            *value = dot16(window, set);
            at += whole;
            phase += part;
            if phase >= self.up {
                phase -= self.up;
                at += 1;
            }
        }
    }
}

/// The taps of each phase, `up x taps`. Tap `t` of phase `p` weighs input
/// `at - reach + t`, which is `p + (reach - t) * up` filter samples before
/// the output. Each set sums to 1, so the level does not change with the phase.
fn tap_sets(up: usize, widest: usize, half: usize, reach: usize, taps: usize) -> Vec<f32> {
    let cutoff = 1.0 / widest as f64;
    let window_peak = bessel_i0(BETA);
    let mut table = vec![0.0f32; up * taps];
    let mut set = vec![0.0f64; taps];
    for (phase, row) in table.chunks_exact_mut(taps).enumerate() {
        for (t, tap) in set.iter_mut().enumerate() {
            let distance = phase as f64 + (reach as f64 - t as f64) * up as f64;
            let edge = distance / half as f64;
            *tap = if edge.abs() >= 1.0 {
                0.0
            } else {
                let window = bessel_i0(BETA * (1.0 - edge * edge).sqrt()) / window_peak;
                sinc(cutoff * distance) * window
            };
        }
        let sum: f64 = set.iter().sum();
        for (out, tap) in row.iter_mut().zip(&set) {
            *out = (tap / sum) as f32;
        }
    }
    table
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let angle = std::f64::consts::PI * x;
    angle.sin() / angle
}

/// The modified Bessel function of the first kind, order 0, by its series.
fn bessel_i0(x: f64) -> f64 {
    let quarter = x * x / 4.0;
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..64 {
        term *= quarter / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Deterministic 16-lane FMA dot product of two slices whose lengths are equal
/// multiples of 16. Reduces lanes with the binary tree of `_mm512_reduce_add_ps`,
/// so AVX-512, AVX2, NEON, and scalar produce bit-identical results.
fn dot16(x: &[f32], w: &[f32]) -> f32 {
    use crate::cpu::fgemm::{level, Level};
    debug_assert!(x.len() == w.len() && x.len().is_multiple_of(LANES));
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` confirmed AVX-512F + FMA.
        Level::Avx512 => unsafe { dot16_avx512(x, w) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` confirmed AVX2 + FMA.
        Level::Avx2 => unsafe { dot16_avx2(x, w) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is part of every arm64 CPU.
        Level::Neon => unsafe { dot16_neon(x, w) },
        Level::Scalar => dot16_scalar(x, w),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dot16_avx512(x: &[f32], w: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut sum = _mm512_setzero_ps();
    for (xc, wc) in x
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(w.as_chunks::<LANES>().0)
    {
        sum = _mm512_fmadd_ps(
            _mm512_loadu_ps(xc.as_ptr()),
            _mm512_loadu_ps(wc.as_ptr()),
            sum,
        );
    }
    _mm512_reduce_add_ps(sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot16_avx2(x: &[f32], w: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let (mut lo, mut hi) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    for (xc, wc) in x
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(w.as_chunks::<LANES>().0)
    {
        lo = _mm256_fmadd_ps(
            _mm256_loadu_ps(xc.as_ptr()),
            _mm256_loadu_ps(wc.as_ptr()),
            lo,
        );
        hi = _mm256_fmadd_ps(
            _mm256_loadu_ps(xc.as_ptr().add(8)),
            _mm256_loadu_ps(wc.as_ptr().add(8)),
            hi,
        );
    }
    let v = _mm256_add_ps(lo, hi);
    let four = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps::<1>(two, two)))
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot16_neon(x: &[f32], w: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let mut sums = [vdupq_n_f32(0.0); 4];
    for (xc, wc) in x
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(w.as_chunks::<LANES>().0)
    {
        for (q, sum) in sums.iter_mut().enumerate() {
            *sum = vfmaq_f32(
                *sum,
                vld1q_f32(xc.as_ptr().add(4 * q)),
                vld1q_f32(wc.as_ptr().add(4 * q)),
            );
        }
    }
    let [a, b, c, d] = sums;
    let four = vaddq_f32(vaddq_f32(a, c), vaddq_f32(b, d));
    let two = vadd_f32(vget_low_f32(four), vget_high_f32(four));
    vget_lane_f32::<0>(two) + vget_lane_f32::<1>(two)
}

fn dot16_scalar(x: &[f32], w: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        static FMA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *FMA.get_or_init(|| is_x86_feature_detected!("fma")) {
            // SAFETY: CPU feature check confirmed FMA.
            return unsafe { dot16_scalar_fma(x, w) };
        }
    }
    dot16_scalar_any(x, w)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn dot16_scalar_fma(x: &[f32], w: &[f32]) -> f32 {
    dot16_scalar_any(x, w)
}

#[inline(always)]
fn dot16_scalar_any(x: &[f32], w: &[f32]) -> f32 {
    let mut lanes = [0.0f32; LANES];
    for (xc, wc) in x
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(w.as_chunks::<LANES>().0)
    {
        for ((lane, &xv), &wv) in lanes.iter_mut().zip(xc).zip(wc) {
            *lane = xv.mul_add(wv, *lane);
        }
    }
    let mut half = [0.0f32; 8];
    for (i, v) in half.iter_mut().enumerate() {
        *v = lanes[i] + lanes[i + 8];
    }
    let quarter = [
        half[0] + half[4],
        half[1] + half[5],
        half[2] + half[6],
        half[3] + half[7],
    ];
    let pair = [quarter[0] + quarter[2], quarter[1] + quarter[3]];
    pair[0] + pair[1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switching_rates_keeps_the_44100_filter() {
        let first = Filter::of(44_100).unwrap();
        for rate in [48_000, 8_000, 96_000] {
            assert_eq!(Filter::of(rate).unwrap().rate, rate);
            assert!(Arc::ptr_eq(&first, &Filter::of(44_100).unwrap()));
        }
        for rate in [0, 3_999, 44_101, 384_001, u32::MAX] {
            assert!(resample(&[], rate).is_err());
        }
        assert!(Arc::ptr_eq(&first, &Filter::of(44_100).unwrap()));
    }

    #[test]
    fn concurrent_rates_match_fresh_filters() {
        let input: Vec<_> = (0..997).map(|i| (i % 17) as f32 / 17.0).collect();
        let rates = [44_100, 48_000, 8_000, 32_000];
        let expected = rates.map(|rate| {
            let mut out = vec![0.0; (input.len() * 16_000).div_ceil(rate as usize)];
            Filter::new(rate).unwrap().run(&input, &mut out);
            out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        });
        let start = std::sync::Barrier::new(rates.len());
        std::thread::scope(|scope| {
            for offset in 0..rates.len() {
                let (input, expected, start) = (&input, &expected, &start);
                scope.spawn(move || {
                    start.wait();
                    for step in 0..32 {
                        let i = (offset + step) % rates.len();
                        let out = resample(input, rates[i]).unwrap();
                        assert!(out
                            .into_iter()
                            .map(f32::to_bits)
                            .eq(expected[i].iter().copied()));
                    }
                });
            }
        });
    }
}
