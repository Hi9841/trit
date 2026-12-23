//! Thins out the silence that fills a window of Whisper.
//!
//! Whisper reads windows of 30 s, and silence follows a shorter recording. The
//! model needs that silence: without it the word errors go from 4.7 to 28 %.
//! But its frames are copies of each other but for their position, so of each
//! few frames one can stand for all when it counts as often in every softmax:
//! `ln(count)` goes on its scores. A recording of 5 s then runs 580 positions
//! and not 1,500.
//!
//! The measure for how much this changes is the shift of the token
//! probabilities (KL divergence, teacher forced, 278 to 464 recordings of
//! LibriSpeech), next to the shift from storing the weights as Q8_0:
//!
//! | Model | 1 of 4 stays | 1 of 2 stays | Q8_0 weights |
//! |---|---:|---:|---:|
//! | small.en | 0.00003 | | 0.00008 |
//! | base.en | 0.00001 | | 0.00017 |
//! | small | 0.00012 | | 0.00010 |
//! | medium.en, medium | 0.00018, 0.00020 | | 0.00003, 0.00006 |
//! | large-v3-turbo | 0.0022 | 0.0003 | 0.00007 |
//! | tiny | 0.0076 | 0.0022 | 0.0004 |

/// Positions of silence after the audio that all stay.
const MARGIN: usize = 20;
/// Positions at the end of the window that all stay. The models use a few of
/// them as a place to look at when there is nothing to see: with 1 of 4 there
/// too, the shift of small.en was twice as large.
const END: usize = 50;
/// Positions around a gap in the features whose convolution sees the gap.
const SEAM: usize = 2;

/// The keys that stand for more than one position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Counts {
    /// The first of these keys, and the one after the last.
    pub(crate) first: usize,
    pub(crate) end: usize,
    /// `ln` of the positions that each stands for: their scores get it before
    /// the softmax.
    pub(crate) log: f32,
}

impl Counts {
    /// Adds the logarithm to rows of `keys` scores.
    pub(crate) fn add_to(&self, scores: &mut [f32], keys: usize) {
        for row in scores.chunks_exact_mut(keys) {
            for score in &mut row[self.first..self.end] {
                *score += self.log;
            }
        }
    }
}

/// What an encoder runs of one window.
#[derive(Debug)]
pub(crate) struct Thinned {
    /// The position in the window of each row that runs.
    pub(crate) positions: Vec<usize>,
    pub(crate) counts: Counts,
    /// Feature frames that the convolutions read from the start and from the
    /// end of the window. The frames between them are silence.
    front: usize,
    back: usize,
}

impl Thinned {
    /// For a window of `2 * positions` frames of `mels` features, whose last
    /// ones are the same when silence fills it. 1 of `keep` stays. `None`
    /// when all positions have to run.
    pub(crate) fn of(mel: &[f32], mels: usize, positions: usize, keep: usize) -> Option<Self> {
        if keep < 2 || mels == 0 || mel.len() != 2 * positions * mels {
            return None;
        }
        let silence = &mel[mel.len() - mels..];
        let audio = mel
            .rchunks_exact(mels)
            .position(|frame| frame != silence)
            .map_or(0, |same| 2 * positions - same);
        let first = audio.div_ceil(2) + MARGIN;
        let end = positions.checked_sub(END)?;
        if first + 2 * keep > end {
            return None;
        }
        // So that each kept position stands for `keep`.
        let first = first + (end - first) % keep;
        let blocks = (first..end).step_by(keep).map(|start| start + keep / 2);
        let kept: Vec<usize> = (0..first).chain(blocks).chain(end..positions).collect();
        let counts = Counts {
            first,
            end: kept.len() - END,
            log: (keep as f32).ln(),
        };
        Some(Self {
            positions: kept,
            counts,
            front: 2 * (first + SEAM),
            back: 2 * (END + SEAM),
        })
    }

    /// The feature frames that the convolutions read.
    pub(crate) fn features(&self, mel: &[f32], mels: usize) -> Vec<f32> {
        let mut short = Vec::with_capacity((self.front + self.back) * mels);
        short.extend_from_slice(&mel[..self.front * mels]);
        short.extend_from_slice(&mel[mel.len() - self.back * mels..]);
        short
    }

    /// The row of `convolved(features)` with the values of row `i`.
    pub(crate) fn row(&self, i: usize) -> usize {
        let front = self.front / 2;
        let from_end = self.positions.len() - i;
        match i {
            i if i < self.counts.first => i,
            // One silent position is like the next.
            i if i < self.counts.end => front - SEAM,
            _ => front + self.back / 2 - from_end,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MELS: usize = 3;

    /// `audio` frames of sound, then silence, 1,500 positions.
    fn window(audio: usize) -> Vec<f32> {
        (0..3000 * MELS)
            .map(|i| match i / MELS < audio {
                true => (i % 97) as f32,
                false => -0.5,
            })
            .collect()
    }

    #[test]
    fn the_counts_add_up_to_the_window() {
        for (audio, keep) in [(0, 4), (501, 4), (501, 2), (2700, 4), (2840, 3)] {
            let thin = Thinned::of(&window(audio), MELS, 1500, keep).unwrap();
            let Counts { first, end, log } = thin.counts;
            assert_eq!(
                first + (end - first) * log.exp().round() as usize + END,
                1500
            );
            assert!((0..keep).contains(&(first - audio.div_ceil(2) - MARGIN)));
            assert_eq!(thin.positions.len(), end + END);
            assert!(thin.positions.windows(2).all(|p| p[0] < p[1]));
            assert_eq!(thin.positions.last(), Some(&1499));
        }
        let five_seconds = Thinned::of(&window(500), MELS, 1500, 4).unwrap();
        assert_eq!(five_seconds.positions.len(), 615);
    }

    #[test]
    fn a_full_window_runs_whole() {
        assert!(Thinned::of(&window(3000), MELS, 1500, 4).is_none());
        assert!(Thinned::of(&window(2900), MELS, 1500, 4).is_none());
        assert!(Thinned::of(&window(500), MELS, 1500, 1).is_none());
        assert!(Thinned::of(&[0.0; 6], MELS, 1, 4).is_none());
    }

    /// Two convolutions of width 3, the second with stride 2, as in the stem.
    fn stem(mel: &[f32]) -> Vec<f32> {
        let at = |x: &[f32], i: isize| match usize::try_from(i) {
            Ok(i) if i < x.len() => x[i],
            _ => 0.0,
        };
        let sums: Vec<f32> = mel.chunks(MELS).map(|f| f.iter().sum()).collect();
        let of = |x: &[f32], i: isize| at(x, i - 1) + 2.0 * at(x, i) + 4.0 * at(x, i + 1);
        let one: Vec<f32> = (0..sums.len() as isize).map(|i| of(&sums, i)).collect();
        (0..one.len() as isize / 2)
            .map(|i| of(&one, 2 * i))
            .collect()
    }

    #[test]
    fn the_short_features_give_the_values_of_the_window() {
        for audio in [0, 7, 500, 2701] {
            let mel = window(audio);
            let thin = Thinned::of(&mel, MELS, 1500, 4).unwrap();
            let (whole, short) = (stem(&mel), stem(&thin.features(&mel, MELS)));
            for (i, &position) in thin.positions.iter().enumerate() {
                assert_eq!(short[thin.row(i)], whole[position], "{audio}: {position}");
            }
        }
    }

    #[test]
    fn a_counted_key_is_like_equal_keys() {
        let counts = Counts {
            first: 1,
            end: 2,
            log: 3f32.ln(),
        };
        let mut scores = [0.5, 0.2, 0.9, 0.1, -0.4, 0.3];
        counts.add_to(&mut scores, 3);
        let sum = |row: &[f32]| row.iter().map(|s| s.exp()).sum::<f32>();
        let whole = [0.5f32, 0.2, 0.2, 0.2, 0.9];
        assert!((sum(&scores[..3]) - sum(&whole)).abs() < 1e-5);
        assert_eq!(scores[3], 0.1);
        assert_eq!(scores[5], 0.3);
    }
}
