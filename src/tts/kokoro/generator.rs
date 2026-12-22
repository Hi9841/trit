//! Kokoro's decoder and its iSTFTNet generator. The decoder joins the text
//! frames, the pitch and the energy, and doubles the frame rate. The
//! generator makes a harmonic source from the pitch (nine sines, as
//! `SineGen` does), takes its STFT, upsamples the decoder output twice,
//! adds the source at each stage, and turns the last layer into a
//! magnitude and a phase for the inverse STFT.

use super::blocks::{AdaInResBlock, SnakeBlock};
use super::Noise;
use crate::audio::stft::Stft;
use crate::config::Json;
use crate::cpu::{activation, buf::Buf, team, tensors::Tensors, turn};
use crate::layers::{add_into, scale_all};
use crate::tts::conv::{Conv1d, Upsample};

/// The source: the harmonics of F0 (the fundamental and 8 overtones).
const HARMONICS: usize = 9;
const SINE_AMP: f32 = 0.1;
const NOISE_STD: f32 = 0.003;
/// F0 above this (Hz) is voiced.
const VOICED: f32 = 10.0;
/// The slope of the leaky ReLU before each upsampling.
const SLOPE: f32 = 0.1;
/// The slope of the leaky ReLU before the last convolution (PyTorch's default).
const FINAL_SLOPE: f32 = 0.01;

pub struct Decoder {
    f0_conv: Conv1d,
    n_conv: Conv1d,
    encode: AdaInResBlock,
    decode: Vec<AdaInResBlock>,
    asr_res: Conv1d,
    generator: Generator,
    hidden: usize,
}

impl Decoder {
    pub fn load(
        t: &Tensors,
        c: &Json,
        (hidden, style): (usize, usize),
        sample_rate: u32,
    ) -> Result<Self, String> {
        let wide = 1024;
        let residual = 64;
        let joined = wide + residual + 2;
        let block = |name: &str, (i, o): (usize, usize), up: bool| {
            AdaInResBlock::load(t, name, (i, o, style), up)
        };
        Ok(Self {
            f0_conv: Conv1d::load_strided(t, "decoder.F0_conv", (1, 1), (3, 2, 1))?,
            n_conv: Conv1d::load_strided(t, "decoder.N_conv", (1, 1), (3, 2, 1))?,
            encode: block("decoder.encode", (hidden + 2, wide), false)?,
            decode: vec![
                block("decoder.decode.0", (joined, wide), false)?,
                block("decoder.decode.1", (joined, wide), false)?,
                block("decoder.decode.2", (joined, wide), false)?,
                block("decoder.decode.3", (joined, hidden), true)?,
            ],
            asr_res: Conv1d::load(t, "decoder.asr_res.0", (hidden, residual), (1, 1))?,
            generator: Generator::load(t, c, style, sample_rate)?,
            hidden,
        })
    }

    /// The waveform of `asr` (`frames x hidden`), with the pitch and energy
    /// curves of `2 * frames` values.
    pub fn forward(
        &self,
        asr: &[f32],
        frames: usize,
        (f0, energy): (&[f32], &[f32]),
        style: &[f32],
        noise: f32,
        rng: &mut Noise,
    ) -> Vec<f32> {
        let f0_down = self.f0_conv.forward(f0, 2 * frames, None);
        let n_down = self.n_conv.forward(energy, 2 * frames, None);
        let joined = |x: &[f32], width: usize, extra: &[&[f32]]| -> Buf {
            let wide = width + extra.iter().map(|e| e.len() / frames).sum::<usize>();
            let mut out = Buf::scratch(frames * wide);
            for (r, row) in out.chunks_exact_mut(wide).enumerate() {
                row[..width].copy_from_slice(&x[r * width..(r + 1) * width]);
                let mut at = width;
                for part in extra {
                    let w = part.len() / frames;
                    row[at..at + w].copy_from_slice(&part[r * w..(r + 1) * w]);
                    at += w;
                }
            }
            out
        };
        let x = joined(asr, self.hidden, &[&f0_down, &n_down]);
        let (mut x, _) = self.encode.forward(&x, frames, style);
        let residual = self.asr_res.forward(asr, frames, None);
        let mut length = frames;
        let mut add = true;
        for block in &self.decode {
            turn::pass(|| false);
            if add {
                x = joined(
                    &x,
                    block_inputs(&x, frames),
                    &[&residual, &f0_down, &n_down],
                );
            }
            (x, length) = block.forward(&x, length, style);
            if length != frames {
                add = false;
            }
        }
        self.generator.forward(&x, length, f0, style, noise, rng)
    }
}

fn block_inputs(x: &[f32], frames: usize) -> usize {
    x.len() / frames
}

struct Stage {
    up: Upsample,
    noise_conv: Conv1d,
    noise_res: SnakeBlock,
    blocks: Vec<SnakeBlock>,
}

struct Generator {
    stages: Vec<Stage>,
    post: Conv1d,
    /// `l_linear` of the source: 9 weights and a bias.
    merge: (Vec<f32>, f32),
    stft: Stft,
    /// Samples per F0 value: the upsampling rates times the STFT hop.
    scale: usize,
    sample_rate: f32,
}

impl Generator {
    fn load(t: &Tensors, c: &Json, style: usize, sample_rate: u32) -> Result<Self, String> {
        let list = |key: &str| -> Result<Vec<usize>, String> {
            c.get(key)
                .as_array()
                .and_then(|v| v.iter().map(|x| x.as_u64().map(|x| x as usize)).collect())
                .ok_or_else(|| format!("config.json has no {key}"))
        };
        let rates = list("istftnet.upsample_rates")?;
        let kernels = list("istftnet.upsample_kernel_sizes")?;
        let block_kernels = list("istftnet.resblock_kernel_sizes")?;
        let dilations: Vec<Vec<usize>> = c
            .get("istftnet.resblock_dilation_sizes")
            .as_array()
            .and_then(|rows| {
                rows.iter()
                    .map(|r| {
                        r.as_array()?
                            .iter()
                            .map(|x| x.as_u64().map(|x| x as usize))
                            .collect()
                    })
                    .collect()
            })
            .ok_or("config.json has no istftnet.resblock_dilation_sizes")?;
        let initial = c.num("istftnet.upsample_initial_channel")?;
        let n_fft = c.num("istftnet.gen_istft_n_fft")?;
        let hop = c.num("istftnet.gen_istft_hop_size")?;
        if rates.is_empty()
            || rates.len() != kernels.len()
            || rates.len() >= usize::BITS as usize
            || block_kernels.is_empty()
            || block_kernels.len() != dilations.len()
            || initial == 0
            || n_fft < 2
            || hop == 0
            || rates.contains(&0)
        {
            return Err("config.json: invalid istftnet generator dimensions".into());
        }
        let scale = rates
            .iter()
            .try_fold(1usize, |acc, &r| acc.checked_mul(r))
            .and_then(|p| p.checked_mul(hop))
            .ok_or("config.json: istftnet upsample scale overflows")?;
        let source = n_fft + 2;
        let name = "decoder.generator";
        let mut stages = Vec::new();
        for (i, (rate, kernel)) in rates.iter().zip(&kernels).enumerate() {
            let (inputs, outputs) = (initial >> i, initial >> (i + 1));
            let (noise_conv, noise_res) = if i + 1 < rates.len() {
                let stride: usize = rates[i + 1..].iter().product();
                (
                    Conv1d::load_strided(
                        t,
                        &format!("{name}.noise_convs.{i}"),
                        (source, outputs),
                        (2 * stride, stride, stride.div_ceil(2)),
                    )?,
                    SnakeBlock::load(
                        t,
                        &format!("{name}.noise_res.{i}"),
                        (outputs, style),
                        (7, &[1, 3, 5]),
                    )?,
                )
            } else {
                (
                    Conv1d::load(
                        t,
                        &format!("{name}.noise_convs.{i}"),
                        (source, outputs),
                        (1, 1),
                    )?,
                    SnakeBlock::load(
                        t,
                        &format!("{name}.noise_res.{i}"),
                        (outputs, style),
                        (11, &[1, 3, 5]),
                    )?,
                )
            };
            let blocks = crate::cpu::team::map(block_kernels.len(), |j| {
                SnakeBlock::load(
                    t,
                    &format!("{name}.resblocks.{}", i * block_kernels.len() + j),
                    (outputs, style),
                    (block_kernels[j], &dilations[j]),
                )
            })
            .into_iter()
            .collect::<Result<Vec<_>, String>>()?;
            stages.push(Stage {
                up: Upsample::load(
                    t,
                    &format!("{name}.ups.{i}"),
                    (inputs, outputs),
                    (*kernel, *rate),
                )?,
                noise_conv,
                noise_res,
                blocks,
            });
        }
        let last = initial >> rates.len();
        let weights = t.f32_len(&format!("{name}.m_source.l_linear.weight"), HARMONICS)?;
        let bias = t.f32_len(&format!("{name}.m_source.l_linear.bias"), 1)?[0];
        Ok(Self {
            stages,
            post: Conv1d::load(t, &format!("{name}.conv_post"), (last, source), (7, 1))?,
            merge: (weights, bias),
            stft: Stft::new(n_fft, hop),
            scale,
            sample_rate: sample_rate as f32,
        })
    }

    /// The harmonic source of `f0` (one value per `scale` samples), as
    /// `SourceModuleHnNSF` makes it: nine sines whose phase is the summed
    /// F0 at the frame rate, interpolated to the sample rate, then mixed by
    /// `l_linear` and tanh. The random start phase of `SineGen` does not
    /// reach the output (the frame-rate interpolation skips sample 0); the
    /// noise does, scaled by `noise`.
    fn source(&self, f0: &[f32], noise: f32, rng: &mut Noise) -> Vec<f32> {
        let scale = self.scale;
        if f0.is_empty() || scale == 0 {
            return Vec::new();
        }
        let samples = f0.len() * scale;
        // PyTorch's interpolation scales: 1 / scale_factor, in f64, then as f32.
        let step = (1.0f64 / scale as f64) as f32;
        let ratio = (1.0f64 / (1.0f64 / scale as f64)) as f32;
        // F0 per sample: nearest neighbor, with PyTorch's float index.
        let at = |i: usize| -> f32 { f0[((i as f32 * step).floor() as usize).min(f0.len() - 1)] };
        // The per-sample phase increment of each harmonic, (f / rate) mod 1,
        // averaged over the two middle samples of each frame (linear
        // interpolation down by `scale`).
        let increment = |i: usize, h: usize| -> f32 {
            let x = at(i) * (h + 1) as f32 / self.sample_rate;
            x - x.floor()
        };
        let frames = f0.len();
        let mut phase = vec![0.0f32; frames * HARMONICS];
        let mut sum = [0.0f64; HARMONICS];
        for d in 0..frames {
            let real = ratio * (d as f32 + 0.5) - 0.5;
            let i0 = real.floor() as usize;
            let lambda = real - i0 as f32;
            let i1 = (i0 + 1).min(samples - 1);
            for (h, s) in sum.iter_mut().enumerate() {
                let value = (1.0 - lambda) * increment(i0, h) + lambda * increment(i1, h);
                *s += f64::from(value);
                phase[d * HARMONICS + h] =
                    ((*s as f32) * 2.0 * std::f32::consts::PI) * scale as f32;
            }
        }
        let (weights, bias) = (&self.merge.0, self.merge.1);
        let mut out = vec![0.0f32; samples];
        let draws = if noise > 0.0 {
            let mut d = vec![0.0f32; samples * HARMONICS];
            d.iter_mut().for_each(|v| *v = rng.normal() * noise);
            d
        } else {
            Vec::new()
        };
        let has_noise = !draws.is_empty();
        let draws = &draws;
        let chunk = team::balanced_chunk(samples, 4096);
        team::chunks_mut(&mut out, chunk, |block_idx, block| {
            let base = block_idx * chunk;
            for (j, o) in block.iter_mut().enumerate() {
                let i = base + j;
                let voiced = at(i) > VOICED;
                let mut mixed = bias;
                if voiced {
                    let real = (step * (i as f32 + 0.5) - 0.5).max(0.0);
                    let i0 = real as usize;
                    let i1 = if i0 < frames - 1 { i0 + 1 } else { i0 };
                    let l1 = real - i0 as f32;
                    let l0 = 1.0 - l1;
                    let p0 = &phase[i0 * HARMONICS..][..HARMONICS];
                    let p1 = &phase[i1 * HARMONICS..][..HARMONICS];
                    if has_noise {
                        let dr = &draws[i * HARMONICS..][..HARMONICS];
                        for h in 0..HARMONICS {
                            let p = l0 * p0[h] + l1 * p1[h];
                            let value = p.sin() * SINE_AMP + NOISE_STD * dr[h];
                            mixed += weights[h] * value;
                        }
                    } else {
                        for h in 0..HARMONICS {
                            let p = l0 * p0[h] + l1 * p1[h];
                            mixed += weights[h] * (p.sin() * SINE_AMP);
                        }
                    }
                } else if has_noise {
                    let amp = SINE_AMP / 3.0;
                    let dr = &draws[i * HARMONICS..][..HARMONICS];
                    for h in 0..HARMONICS {
                        mixed += weights[h] * (amp * dr[h]);
                    }
                }
                *o = mixed;
            }
        });
        activation::tanh(&mut out);
        out
    }

    fn forward(
        &self,
        x: &[f32],
        frames: usize,
        f0: &[f32],
        style: &[f32],
        noise: f32,
        rng: &mut Noise,
    ) -> Vec<f32> {
        if self.stages.is_empty() || frames == 0 || f0.is_empty() {
            return Vec::new();
        }
        let source = self.source(f0, noise, rng);
        let spectrum = self.stft.forward(&source);
        let spectrum_frames = self.stft.frames(source.len());
        let mut x = {
            let mut copy = Buf::scratch(x.len());
            copy.copy_from_slice(x);
            copy
        };
        let mut length = frames;
        let last = self.stages.len() - 1;
        for (i, stage) in self.stages.iter().enumerate() {
            turn::pass(|| false);
            let harmonic = stage.noise_conv.forward(&spectrum, spectrum_frames, None);
            let harmonic_frames = stage.noise_conv.out_frames(spectrum_frames);
            let harmonic = stage.noise_res.forward(&harmonic, harmonic_frames, style);
            let mut up = stage.up.forward(&x, length, SLOPE);
            length *= stage.up.stride;
            let channels = stage.up.outputs;
            if i == last && length > 0 {
                let mut padded = Buf::scratch((length + 1) * channels);
                let reflect = if length >= 2 {
                    &up[channels..2 * channels]
                } else {
                    &up[..channels]
                };
                padded[..channels].copy_from_slice(reflect);
                padded[channels..].copy_from_slice(&up);
                up = padded;
                length += 1;
            }
            debug_assert_eq!(length, harmonic_frames);
            add_into(&mut up, &harmonic);
            drop(harmonic);
            let mut sum: Option<Buf> = None;
            for block in &stage.blocks {
                turn::pass(|| false);
                let y = block.forward(&up, length, style);
                match &mut sum {
                    None => sum = Some(y),
                    Some(acc) => add_into(acc, &y),
                }
            }
            let mut sum = sum.unwrap_or_else(|| Buf::zeroed(up.len()));
            if !stage.blocks.is_empty() {
                scale_all(&mut sum, 1.0 / stage.blocks.len() as f32);
            }
            x = sum;
        }
        let post = self.post.forward(&x, length, Some(FINAL_SLOPE));
        let bins = self.stft.bins();
        self.stft.inverse(length, |t, k| {
            let row = &post[t * 2 * bins..(t + 1) * 2 * bins];
            (row[k].exp(), row[bins + k].sin())
        })
    }
}
