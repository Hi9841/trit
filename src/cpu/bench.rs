//! Times the kernels in isolation inside the engine's worker team.

use crate::cpu::fgemm;
use crate::cpu::int8::Int8;
use crate::cpu::kernels::{Isa, Ternary, GROUP};
#[cfg(target_arch = "x86_64")]
use crate::cpu::team;
use crate::cpu::{enter, Spread};
use std::time::Instant;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A value in -1..1.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    /// Activations like a layer's: a sum of three values, some rows louder.
    fn activations(&mut self, m: usize, k: usize) -> Vec<f32> {
        let mut x = vec![0.0f32; m * k];
        for row in x.chunks_exact_mut(k) {
            let gain = 0.25 + 4.0 * self.unit().abs();
            for v in row {
                *v = gain * (self.unit() + self.unit() + self.unit());
            }
        }
        x
    }
}

/// The least and the median time of `run`, in ms, after two runs to warm up.
fn time_ms(rounds: usize, mut run: impl FnMut()) -> (f64, f64) {
    run();
    run();
    let mut times: Vec<f64> = (0..rounds)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    times.sort_by(f64::total_cmp);
    (times[0], times[times.len() / 2])
}

fn spread_of(name: &str) -> Spread {
    if name == "all" {
        Spread::AllCores
    } else {
        Spread::OneCache
    }
}

/// `vpdpbusd` alone, 12 sums in registers: the most int8 multiply-adds this
/// CPU does. Returns a value that depends on every sum.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dpbusd_only(iterations: usize, seed: i32) -> i32 {
    use std::arch::x86_64::*;
    let w = _mm512_set1_epi8(std::hint::black_box(2));
    let x = _mm512_set1_epi32(std::hint::black_box(seed));
    let mut acc = [_mm512_setzero_si512(); 12];
    for _ in 0..iterations {
        for a in acc.iter_mut() {
            *a = _mm512_dpbusd_epi32(*a, w, x);
        }
    }
    let mut total = _mm512_setzero_si512();
    for a in acc {
        total = _mm512_add_epi32(total, a);
    }
    _mm512_reduce_add_epi32(total)
}

/// `vfmadd231ps` alone, 12 sums in registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn fma_only(iterations: usize, seed: f32) -> f32 {
    use std::arch::x86_64::*;
    let w = _mm512_set1_ps(std::hint::black_box(1.0e-3));
    let x = _mm512_set1_ps(std::hint::black_box(seed));
    let mut acc = [_mm512_setzero_ps(); 12];
    for _ in 0..iterations {
        for a in acc.iter_mut() {
            *a = _mm512_fmadd_ps(w, x, *a);
        }
    }
    let mut total = _mm512_setzero_ps();
    for a in acc {
        total = _mm512_add_ps(total, a);
    }
    _mm512_reduce_add_ps(total)
}

/// A chain of dependent shifts and exclusive-ors: 6 cycles for each step on
/// every x86-64 CPU, so the time of `steps` gives the clock.
#[cfg(target_arch = "x86_64")]
fn clock_chain(steps: usize, seed: u64) -> u64 {
    let mut x = std::hint::black_box(seed | 1);
    for _ in 0..steps {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
    }
    x
}

/// The team with every thread busy: the clock in GHz, then the products per
/// cycle and core of `vpdpbusd` alone and of `vfmadd231ps` alone.
#[cfg(target_arch = "x86_64")]
pub(crate) fn peak(spread: Spread) -> (f64, f64, f64) {
    let _team = enter(spread);
    let threads = team::threads();
    let tasks = threads * 8;
    let sink = std::sync::atomic::AtomicU64::new(0);
    let relaxed = std::sync::atomic::Ordering::Relaxed;
    let steps = 300_000usize;
    let (clock_ms, _) = time_ms(9, || {
        team::for_each(tasks, |task| {
            sink.fetch_add(clock_chain(steps, task as u64), relaxed);
        });
    });
    let iterations = 150_000usize;
    let (int8_ms, _) = time_ms(9, || {
        team::for_each(tasks, |task| {
            // SAFETY: the caller checked AVX-512 VNNI before calling `peak`.
            let value = unsafe { dpbusd_only(iterations, task as i32) };
            sink.fetch_add(value as u64, relaxed);
        });
    });
    let (float_ms, _) = time_ms(9, || {
        team::for_each(tasks, |task| {
            // SAFETY: as above.
            let value = unsafe { fma_only(iterations, task as f32) };
            sink.fetch_add(value as u64, relaxed);
        });
    });
    let cycles = |ms: f64| (tasks * steps * 6) as f64 / clock_ms * ms / threads as f64;
    let products = (tasks * iterations * 12) as f64 / threads as f64;
    let ghz = (tasks * steps * 6) as f64 / threads as f64 / (clock_ms * 1e-3) / 1e9;
    (ghz, products / cycles(int8_ms), products / cycles(float_ms))
}

/// FNV-1a of the bits of `values`.
fn hash(values: &[f32]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
        (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Rounds for a product of `work` multiply-adds: about 0.3 s of them.
fn rounds_for(work: usize) -> usize {
    (60_000_000_000u64 / (work.max(1) as u64)).clamp(15, 4000) as usize
}

fn random_ternary(rng: &mut Rng, n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let codes: Vec<u8> = (0..n * k).map(|_| (rng.next() % 3) as u8).collect();
    let scales: Vec<f32> = (0..n * (k / GROUP))
        .map(|_| 0.01 + 0.02 * rng.unit().abs())
        .collect();
    (codes, scales)
}

fn numbers(args: &[String], from: usize) -> Vec<usize> {
    args.iter()
        .skip(from)
        .filter_map(|a| a.parse().ok())
        .collect()
}

fn bench_product(name: &str, work: usize, run: impl Fn() -> crate::cpu::buf::Buf) -> String {
    let sample = run();
    let digest = hash(&sample);
    let (least, median) = time_ms(rounds_for(work), || {
        std::hint::black_box(run());
    });
    let rate = work as f64 / (least * 1e-3) / 1e12;
    format!("{name}: least {least:.4} ms, median {median:.4} ms, {rate:.3} T/s; hash {digest:016x}")
}

/// One line per result. `args`:
/// - `peak [one|all]`: CPU clock and peak `vpdpbusd` / `vfmadd` throughput per core (x86-64 AVX-512 VNNI)
/// - `ternary|int8|q8_0|f32|f16|nn <one|all> <n> <k> <m>...`: matrix products
/// - `attention <one|all> <tq> <tk> <d> <heads> [layers] [cold]`: multi-head attention (`cold` flushes caches)
/// - `softmax <one|all> <rows> <width> [tasks]`: attention row softmax
/// - `beam <one|all> <vocabulary> [beams]`: beam-search scoring step
///
/// `one` runs on the one-L3-domain team, `all` on all physical cores.
pub fn run(args: &[String]) -> Vec<String> {
    let mut lines = Vec::new();
    let what = args.first().map(String::as_str).unwrap_or("help");
    let spread = spread_of(args.get(1).map(String::as_str).unwrap_or("one"));
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    match what {
        #[cfg(target_arch = "x86_64")]
        "peak" => {
            if !is_x86_feature_detected!("avx512vnni") {
                return vec!["peak: this CPU has no AVX-512 VNNI".into()];
            }
            let (ghz, int8, float) = peak(spread);
            let _team = enter(spread);
            let threads = team::threads();
            lines.push(format!(
                "peak {threads} threads: clock {ghz:.2} GHz, vpdpbusd {int8:.2} per cycle and core ({:.3} T/s), vfmadd {float:.2} ({:.3} T/s)",
                int8 * 64.0 * ghz * threads as f64 / 1e3,
                float * 16.0 * ghz * threads as f64 / 1e3,
            ));
        }
        "ternary" => {
            let shape = numbers(args, 2);
            let (n, k) = (shape[0], shape[1]);
            let (codes, scales) = random_ternary(&mut rng, n, k);
            let layer = Ternary::from_rows(Isa::detect(), &scales, n, k, |row, out| {
                out.copy_from_slice(&codes[row * k..(row + 1) * k]);
            });
            let _team = enter(spread);
            for &m in &shape[2..] {
                let x = rng.activations(m, k);
                lines.push(bench_product(
                    &format!("ternary {n}x{k} m={m}"),
                    m * n * k,
                    || layer.forward(&x, m),
                ));
            }
        }
        "int8" | "q8_0" => {
            let shape = numbers(args, 2);
            let (n, k) = (shape[0], shape[1]);
            let weights: Vec<f32> = (0..n * k).map(|_| 0.05 * rng.unit()).collect();
            let _team = enter(spread);
            let layer = if what == "int8" {
                Int8::quantize(n, k, |row, out| {
                    out.copy_from_slice(&weights[row * k..(row + 1) * k]);
                })
            } else {
                let blocks = crate::cpu::gemm::Blocks::quantize(&weights);
                Int8::from_q8_0(n, k, &blocks.codes, &blocks.scales)
            };
            for &m in &shape[2..] {
                let x = rng.activations(m, k);
                lines.push(bench_product(
                    &format!("{what} {n}x{k} m={m}"),
                    m * n * k,
                    || layer.forward(&x, m),
                ));
            }
        }
        "f32" | "f16" => {
            let shape = numbers(args, 2);
            let (n, k) = (shape[0], shape[1]);
            let weights: Vec<f32> = (0..n * k).map(|_| 0.05 * rng.unit()).collect();
            let half: Vec<u16> = weights
                .iter()
                .map(|v| crate::cpu::tensors::f32_to_f16(*v))
                .collect();
            let _team = enter(spread);
            for &m in &shape[2..] {
                let x = rng.activations(m, k);
                lines.push(bench_product(
                    &format!("{what} {n}x{k} m={m}"),
                    m * n * k,
                    || {
                        if what == "f32" {
                            fgemm::matmul(&x, m, k, &weights, n)
                        } else {
                            fgemm::matmul(&x, m, k, &half, n)
                        }
                    },
                ));
            }
        }
        "nn" => {
            // Broadcast-form product on one thread: `x` is `m x k`, weights `k x n`.
            let shape = numbers(args, 2);
            let (n, k) = (shape[0], shape[1]);
            let weights: Vec<f32> = (0..n * k).map(|_| 0.05 * rng.unit()).collect();
            for &m in &shape[2..] {
                let x = rng.activations(m, k);
                lines.push(bench_product(&format!("nn {n}x{k} m={m}"), m * n * k, || {
                    let mut out = crate::cpu::buf::Buf::scratch(m * n);
                    fgemm::matmul_nn_into(&x, m, k, &weights, n, &mut out);
                    out
                }));
            }
        }
        "attention" => {
            // `attention <one|all> <tq> <tk> <d> <heads> [layers] [cold]`:
            // the attention of `layers` layers in turn, each with its own
            // keys and values, as an encoder (many queries) or a decoder
            // step (one query for each beam) runs it.
            let shape = numbers(args, 2);
            let (tq, tk, d, heads) = (shape[0], shape[1], shape[2], shape[3]);
            let layers = shape.get(4).copied().unwrap_or(1);
            let cold = args.iter().any(|a| a == "cold");
            let _team = enter(spread);
            let sources: Vec<(Vec<f32>, Vec<f32>)> = (0..layers)
                .map(|_| (rng.activations(tk, d), rng.activations(tk, d)))
                .collect();
            let head_major = |(k, v): &(Vec<f32>, Vec<f32>)| {
                crate::layers::HeadMajor::new((k, d), (v, d), tk, (d / heads, heads))
            };
            let kv: Vec<_> = sources.iter().map(head_major).collect();
            let q = rng.activations(tq, d);
            let attend = |kv| crate::layers::attention_with((&q, d), kv, tq, (d, heads), false);
            let hash = hash(&attend(&kv[0]));
            let rounds = (2_000_000_000 / (tq * tk * d * layers).max(1)).clamp(15, 4000);
            // With `cold`, every thread first reads 40 MB that the attention
            // does not use, as the token table of a decoder step does: the
            // keys and values then are in no cache. Only the attention is timed.
            let filler = vec![1.0f32; if cold { 10 << 20 } else { 0 }];
            let sink = std::sync::atomic::AtomicU64::new(0);
            let mut times: Vec<f64> = (0..rounds + 2)
                .map(|_| {
                    crate::cpu::team::for_each(16, |task| {
                        let part = &filler[task * (filler.len() / 16)..][..filler.len() / 16];
                        let sum: u64 = part.iter().map(|v| u64::from(v.to_bits())).sum();
                        sink.fetch_add(sum, std::sync::atomic::Ordering::Relaxed);
                    });
                    let start = Instant::now();
                    for kv in &kv {
                        std::hint::black_box(attend(kv));
                    }
                    start.elapsed().as_secs_f64() * 1e3
                })
                .skip(2)
                .collect();
            times.sort_by(f64::total_cmp);
            let (least, median) = (times[times.len() / 20], times[times.len() / 2]);
            let (copy_least, copy_median) = time_ms(rounds.min(200), || {
                for source in &sources {
                    std::hint::black_box(head_major(source));
                }
            });
            let each = 1e3 / layers as f64;
            lines.push(format!(
                "attention {tq} queries x {tk} keys, d {d}, {heads} heads, {layers} layers{}: 5th percentile {:.2} us, median {:.2} us for each layer; head-major copy least {:.2} us, median {:.2} us; hash {hash:016x}",
                if cold { ", cold" } else { "" },
                least * each,
                median * each,
                copy_least * each,
                copy_median * each
            ));
        }
        "softmax" => {
            // `softmax <one|all> <rows> <width> [tasks]`: each task takes the
            // softmax of its own block of scores, as an attention task does.
            // The time is the thread time of the softmax alone.
            let shape = numbers(args, 2);
            let (rows, width) = (shape[0], shape[1]);
            let tasks = shape.get(2).copied().unwrap_or(1);
            let _team = enter(spread);
            let scores: Vec<f32> = (0..rows * width).map(|_| 6.0 * rng.unit()).collect();
            let mut blocks = vec![0.0f32; tasks * rows * width];
            let nanos = std::sync::atomic::AtomicU64::new(0);
            let relaxed = std::sync::atomic::Ordering::Relaxed;
            let mut times: Vec<f64> = (0..402)
                .map(|_| {
                    nanos.store(0, relaxed);
                    crate::cpu::team::chunks_mut(&mut blocks, rows * width, |_, block| {
                        block.copy_from_slice(&scores);
                        let start = Instant::now();
                        crate::layers::softmax_rows(block, width, |_| width);
                        nanos.fetch_add(start.elapsed().as_nanos() as u64, relaxed);
                    });
                    nanos.load(relaxed) as f64 / (tasks * rows) as f64
                })
                .skip(2)
                .collect();
            times.sort_by(f64::total_cmp);
            lines.push(format!(
                "softmax {rows} rows x {width}, {tasks} tasks: least {:.1} ns, median {:.1} ns of thread time for each row; hash {:016x}",
                times[0],
                times[times.len() / 2],
                hash(&blocks)
            ));
        }
        "beam" => {
            // `beam <one|all> <vocabulary> [beams]`: the score job of one
            // beam search step, one task for each beam.
            let shape = numbers(args, 2);
            let vocabulary = shape[0];
            let beams = shape.get(1).copied().unwrap_or(5);
            let _team = enter(spread);
            let logits: Vec<Vec<f32>> = (0..beams)
                .map(|_| (0..vocabulary).map(|_| 12.0 * rng.unit()).collect())
                .collect();
            #[derive(Clone)]
            struct Scored {
                max: f32,
                log_sum: f32,
                offers: Vec<(usize, f32)>,
            }
            let empty = Scored {
                max: 0.0,
                log_sum: 0.0,
                offers: Vec::with_capacity(beams + 2),
            };
            let mut scored = vec![empty; beams];
            let mut times: Vec<f64> = (0..2002)
                .map(|_| {
                    let start = Instant::now();
                    crate::cpu::team::chunks_mut(&mut scored, 1, |beam, scored| {
                        let scored = &mut scored[0];
                        (scored.max, scored.log_sum) =
                            crate::models::parts::beam::log_sum_exp(&logits[beam]);
                        crate::models::parts::beam::top(
                            &logits[beam],
                            beams + 1,
                            &mut scored.offers,
                        );
                    });
                    start.elapsed().as_secs_f64() * 1e6
                })
                .skip(2)
                .collect();
            times.sort_by(f64::total_cmp);
            let mut values = Vec::new();
            for beam in &scored {
                values.extend([beam.max, beam.log_sum]);
                values.extend(
                    beam.offers
                        .iter()
                        .flat_map(|(token, logit)| [*token as f32, *logit]),
                );
            }
            lines.push(format!(
                "beam scores, {beams} beams x {vocabulary}: least {:.2} us, median {:.2} us for each step; hash {:016x}",
                times[0],
                times[times.len() / 2],
                hash(&values)
            ));
        }
        _ => lines.push(
            "usage: kernel_bench peak [one|all] | ternary|int8|q8_0|f32|f16|nn <one|all> <n> <k> <m>... | attention <one|all> <tq> <tk> <d> <heads> [layers] [cold] | softmax <one|all> <rows> <width> [tasks] | beam <one|all> <vocabulary> [beams]"
                .into(),
        ),
    }
    lines
}
