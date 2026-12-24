//! How a repeated step is split over cores that are not equally fast.
//!
//! The threads of a decoder step meet at a barrier after each phase, so a phase
//! takes as long as its slowest thread. With equal shares that is a core with
//! less speed (the E-cores of Intel, the LITTLE cores of ARM), a core with less
//! cache for its part of the weights, or a core that another program uses. A
//! [`Pace`] measures how fast each thread gets through its share, and gives the
//! next steps shares that end at the same time. The split never changes a value.
//!
//! With 8 of 16 threads made 2.2 times slower, a call of Cohere Transcribe 2
//! takes 0.69 of its time with equal shares, and one of Whisper medium.en 0.73.
//! On a 7950X3D the threads with 96 MB of L3 get about twice the weights of
//! those with 32 MB when a decoder does not fit in the small one.

use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

use super::team::{CachePadded, TEAMS};

/// Threads of a team that can have a pace. A larger team gets equal shares.
const RANKS: usize = 64;
/// Different counts of units that the phases of one decoder split.
const SPLITS: usize = 16;
/// Steps between two looks at the times.
const STEPS: usize = 8;
/// Part of the way to the measured speeds that one look goes.
const GAIN: f32 = 0.3;
/// The fastest thread against the slowest one: above the first the shares
/// follow the speeds, below the second they are equal again. Equal cores
/// measure 1.02 to 1.1.
const UNEVEN: f32 = 1.25;
const EVEN: f32 = 1.15;

/// The speeds of the threads for one decoder, on each team that runs it.
#[derive(Default)]
pub(crate) struct Pace([Seen; TEAMS]);

impl Pace {
    /// What the team `slot` knows. A team runs one session at a time, so one
    /// caller at a time uses it.
    pub(super) fn of(&self, slot: usize) -> &Seen {
        &self.0[slot]
    }
}

pub(super) struct Seen {
    /// Threads that `speed` is of.
    ranks: AtomicUsize,
    /// Whether the shares follow the speeds.
    uneven: AtomicUsize,
    /// Steps since the last look.
    steps: AtomicUsize,
    /// Splits that a phase needed and that have no place yet.
    wanted: [AtomicU32; SPLITS],
    /// The next place to give away.
    next: AtomicUsize,
    /// `f32` bits, 1 for the mean thread.
    speed: [AtomicU32; RANKS],
    /// The units of each split, 0 for none.
    totals: [AtomicU32; SPLITS],
    /// Where the part of each thread starts, and the end.
    starts: [[AtomicU32; RANKS + 1]; SPLITS],
    /// Ticks that each thread worked on each split.
    busy: [CachePadded<[AtomicU64; SPLITS]>; RANKS],
}

impl Default for Seen {
    fn default() -> Self {
        Self {
            ranks: AtomicUsize::new(0),
            uneven: AtomicUsize::new(0),
            steps: AtomicUsize::new(0),
            wanted: [const { AtomicU32::new(0) }; SPLITS],
            next: AtomicUsize::new(0),
            speed: [const { AtomicU32::new(0) }; RANKS],
            totals: [const { AtomicU32::new(0) }; SPLITS],
            starts: [const { [const { AtomicU32::new(0) }; RANKS + 1] }; SPLITS],
            busy: std::array::from_fn(|_| CachePadded(Default::default())),
        }
    }
}

impl Seen {
    /// What a team knows after it planned a split of `total` units for threads
    /// of these speeds.
    #[cfg(test)]
    pub(super) fn planned(total: usize, speeds: &[f32], uneven: bool) -> Self {
        let seen = Self::default();
        seen.ranks.store(speeds.len(), Relaxed);
        for (seen, speed) in seen.speed.iter().zip(speeds) {
            seen.store(speed.to_bits(), Relaxed);
        }
        seen.uneven.store(uneven.into(), Relaxed);
        seen.totals[0].store(total as u32, Relaxed);
        seen.plan(0, speeds.len());
        seen
    }

    /// Ends a step, before the next one or while the other threads wait: a
    /// thread must not read a share during this. Returns whether `ranks`
    /// threads can have a pace.
    pub(super) fn step(&self, ranks: usize) -> bool {
        if !(2..=RANKS).contains(&ranks) {
            return false;
        }
        if self.ranks.swap(ranks, Relaxed) != ranks {
            self.speed
                .iter()
                .for_each(|speed| speed.store(1f32.to_bits(), Relaxed));
            self.uneven.store(0, Relaxed);
            self.totals.iter().for_each(|total| total.store(0, Relaxed));
            self.forget_times();
        }
        if self.steps.fetch_add(1, Relaxed) + 1 >= STEPS {
            self.look(ranks);
            self.forget_times();
        }
        for wanted in &self.wanted {
            let total = wanted.swap(0, Relaxed);
            if total == 0 {
                break;
            }
            let split = self.next.fetch_add(1, Relaxed) % SPLITS;
            self.totals[split].store(total, Relaxed);
            for of_rank in &self.busy {
                of_rank[split].store(0, Relaxed);
            }
            self.plan(split, ranks);
        }
        true
    }

    fn forget_times(&self) {
        self.steps.store(0, Relaxed);
        for ticks in self.busy.iter().flat_map(|of_rank| of_rank.iter()) {
            ticks.store(0, Relaxed);
        }
    }

    fn look(&self, ranks: usize) {
        let ticks = |rank: usize, split: usize| self.busy[rank][split].load(Relaxed) as f32;
        let (mut work, mut time) = ([0f32; RANKS], [0f32; RANKS]);
        for split in 0..SPLITS {
            let total = self.totals[split].load(Relaxed) as usize;
            // With one unit or none for a thread, its time tells little.
            if total < 2 * ranks {
                continue;
            }
            let cost: f32 = (0..ranks).map(|rank| ticks(rank, split)).sum();
            for rank in 0..ranks {
                work[rank] += cost * self.part(split, rank).len() as f32 / total as f32;
                time[rank] += ticks(rank, split);
            }
        }
        if time[..ranks].iter().any(|&t| t <= 0.0) {
            return;
        }
        let measured = |rank: usize| work[rank] / time[rank];
        let mean = (0..ranks).map(measured).sum::<f32>() / ranks as f32;
        if mean.is_nan() || mean <= 0.0 {
            return;
        }
        let mut speeds = [0f32; RANKS];
        for (rank, speed) in speeds[..ranks].iter_mut().enumerate() {
            let old = f32::from_bits(self.speed[rank].load(Relaxed));
            // A thread that lost its core for a moment looks much slower.
            let new = (measured(rank) / mean).clamp(0.5 * old, 2.0 * old);
            *speed = (old + GAIN * (new - old)).max(0.02);
            self.speed[rank].store(speed.to_bits(), Relaxed);
        }
        let speeds = &speeds[..ranks];
        let most = speeds.iter().fold(0f32, |a, &b| a.max(b));
        let least = speeds.iter().fold(f32::MAX, |a, &b| a.min(b));
        let was = self.uneven.load(Relaxed) == 1;
        let uneven = most > least * if was { EVEN } else { UNEVEN };
        self.uneven.store(uneven.into(), Relaxed);
        if was || uneven {
            for split in 0..SPLITS {
                self.plan(split, ranks);
            }
        }
    }

    /// Writes where the parts of a split start.
    fn plan(&self, split: usize, ranks: usize) {
        let total = self.totals[split].load(Relaxed) as usize;
        let starts = &self.starts[split];
        if self.uneven.load(Relaxed) == 0 {
            for (rank, start) in starts[..=ranks].iter().enumerate() {
                start.store((rank * total / ranks) as u32, Relaxed);
            }
            return;
        }
        let mut speeds = [0f32; RANKS];
        for (speed, seen) in speeds[..ranks].iter_mut().zip(&self.speed) {
            *speed = f32::from_bits(seen.load(Relaxed));
        }
        let mut units = [0usize; RANKS];
        divide(total, &speeds[..ranks], &mut units[..ranks]);
        let mut at = 0;
        for (start, units) in starts.iter().zip(&units[..ranks]) {
            start.store(at as u32, Relaxed);
            at += units;
        }
        starts[ranks].store(at as u32, Relaxed);
    }

    /// The split of `total` units, `None` when `step` has not seen it yet.
    /// Rank 0 then asks for it; all threads get equal parts until it is there.
    pub(super) fn split(&self, total: usize, rank: usize) -> Option<usize> {
        if total == 0 {
            return None;
        }
        let same = |seen: &AtomicU32| seen.load(Relaxed) as usize == total;
        let split = self.totals.iter().position(same);
        if split.is_none() && rank == 0 && !self.wanted.iter().any(same) {
            let free = self.wanted.iter().find(|w| w.load(Relaxed) == 0);
            if let Some(free) = free {
                free.store(total as u32, Relaxed);
            }
        }
        split
    }

    pub(super) fn part(&self, split: usize, rank: usize) -> Range<usize> {
        let at = |rank: usize| self.starts[split][rank].load(Relaxed) as usize;
        at(rank)..at(rank + 1)
    }

    /// Adds the ticks that `rank` worked on its part of a split.
    pub(super) fn worked(&self, split: usize, rank: usize, ticks: u64) {
        // Only this thread writes the counter during a step.
        let busy = &self.busy[rank][split];
        busy.store(busy.load(Relaxed) + ticks, Relaxed);
    }
}

/// Splits `total` units so that the slowest part ends as early as possible.
fn divide(total: usize, speeds: &[f32], units: &mut [usize]) {
    let all: f32 = speeds.iter().sum();
    for (units, speed) in units.iter_mut().zip(speeds) {
        *units = (total as f32 * speed / all) as usize;
    }
    // Float rounding can give one unit too many.
    while units.iter().sum::<usize>() > total {
        let most = (0..units.len()).max_by_key(|&rank| units[rank]);
        units[most.unwrap_or(0)] -= 1;
    }
    for _ in units.iter().sum::<usize>()..total {
        let end = |rank: usize| (units[rank] + 1) as f32 / speeds[rank];
        let next = (0..units.len()).min_by(|&a, &b| end(a).total_cmp(&end(b)));
        units[next.unwrap_or(0)] += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `steps` steps of two splits on threads of the given speeds, and
    /// returns the time of the slowest one in the last step.
    fn run(seen: &Seen, speeds: &[f32], steps: usize) -> f32 {
        let ranks = speeds.len();
        let mut slowest = 0f32;
        for step in 0..steps {
            assert!(seen.step(ranks));
            slowest = 0.0;
            for (total, cost) in [(80, 900.0), (6500, 20.0)] {
                let mut at = 0;
                let mut phase = 0f32;
                for (rank, speed) in speeds.iter().enumerate() {
                    let Some(split) = seen.split(total, rank) else {
                        assert_eq!(step, 0);
                        continue;
                    };
                    let part = seen.part(split, rank);
                    assert_eq!(part.start, at);
                    at = part.end;
                    // Up to 4 % of noise.
                    let noise = 1.0 + ((step * 7 + rank * 5) % 9) as f32 / 200.0;
                    let time = part.len() as f32 * cost / speed * noise;
                    seen.worked(split, rank, time as u64);
                    phase = phase.max(time);
                }
                assert!(step == 0 || at == total);
                slowest += phase;
            }
        }
        slowest
    }

    #[test]
    fn slow_threads_get_less_and_the_shares_follow_a_change() {
        let seen = Seen::default();
        let mixed = [1.0, 1.0, 1.0, 1.0, 0.4, 0.4, 0.4, 0.4];
        let equal = run(&seen, &mixed, 2);
        let paced = run(&seen, &mixed, 200);
        assert!(paced < 0.62 * equal, "{paced} against {equal}");
        let turned = [0.4, 0.4, 0.4, 0.4, 1.0, 1.0, 1.0, 1.0];
        assert!(run(&seen, &turned, 200) < 0.62 * equal);
        // Another number of threads begins again.
        run(&seen, &[1.0; 6], 3);
        assert_eq!(seen.part(seen.split(80, 0).unwrap(), 1), 13..26);
    }

    #[test]
    fn equal_threads_keep_equal_shares() {
        let seen = Seen::default();
        run(&seen, &[1.0; 16], 100);
        for total in [80, 6500] {
            let split = seen.split(total, 0).unwrap();
            for rank in 0..16 {
                let equal = rank * total / 16..(rank + 1) * total / 16;
                assert_eq!(seen.part(split, rank), equal);
            }
        }
    }

    #[test]
    fn a_team_with_no_room_or_one_thread_has_no_pace() {
        let seen = Seen::default();
        assert!(!seen.step(1));
        assert!(!seen.step(RANKS + 1));
    }

    #[test]
    fn units_go_where_they_end_first() {
        let mut units = [0; 4];
        divide(11, &[1.0, 1.0, 0.5, 0.5], &mut units);
        assert_eq!(units, [4, 4, 2, 1]);
        divide(3, &[0.2, 1.0, 1.0, 1.0], &mut units);
        assert_eq!(units, [0, 1, 1, 1]);
    }
}
