//! The read bandwidth of this computer, the slow memory of `oploop/BOUNDS.md`:
//! every core reads its own part of a buffer, first one that fits in the
//! caches, then one that does not. Prints GB/s, the best of the rounds.

use std::sync::Barrier;
use std::time::Instant;

fn read(part: &[u64]) -> u64 {
    // Eight sums side by side: the loads limit the loop, not one chain of adds.
    let mut sums = [0u64; 8];
    for line in part.as_chunks::<8>().0 {
        for (sum, value) in sums.iter_mut().zip(line) {
            *sum = sum.wrapping_add(*value);
        }
    }
    sums.iter().fold(0, |a, b| a.wrapping_add(*b))
}

#[allow(clippy::print_stdout)]
fn main() {
    let threads = trit::threads(trit::Spread::AllCores);
    for mib in [8usize, 64, 1024] {
        let data: Vec<u64> = (0..mib << 17).map(|i| i as u64).collect();
        let part = data.len() / threads;
        let passes = (2048 / mib).max(2);
        let barrier = Barrier::new(threads + 1);
        let mut best = f64::MAX;
        std::thread::scope(|scope| {
            for t in 0..threads {
                let (data, barrier) = (&data[t * part..][..part], &barrier);
                scope.spawn(move || {
                    for _ in 0..5 {
                        barrier.wait();
                        for _ in 0..passes {
                            std::hint::black_box(read(std::hint::black_box(data)));
                        }
                        barrier.wait();
                    }
                });
            }
            for _ in 0..5 {
                barrier.wait();
                let start = Instant::now();
                barrier.wait();
                best = best.min(start.elapsed().as_secs_f64());
            }
        });
        let bytes = (part * threads * 8 * passes) as f64;
        println!(
            "{mib:5} MiB, {threads} threads: {:7.1} GB/s",
            bytes / best / 1e9
        );
    }
}
