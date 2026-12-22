//! VITS (Transformers `VitsModel`, the MMS-TTS checkpoints): text to
//! speech. A transformer reads the characters, a stochastic duration
//! predictor gives each character its frames, a normalizing flow turns the
//! noisy prior of each frame into a spectrogram latent, and a HiFi-GAN
//! writes the waveform. Inference only: the posterior encoder of training
//! is not loaded.

use crate::config::Json;
use crate::cpu::{activation, buf::Buf, team, tensors::Tensors, turn};
use crate::layers::{add_into, scale_all, Gelu, Norm};
use crate::tts::characters::Characters;
use crate::tts::conv::{Conv1d, Depthwise, Upsample};
use crate::tts::noise::Noise;
use crate::tts::{in_range, Voicing, NOISE_RANGE, SPEED_RANGE};
use crate::{Device, Precision};
use std::cell::RefCell;
use std::path::Path;

/// The leaky ReLU before the last convolution of HiFi-GAN: PyTorch's
/// default slope (the reference calls `leaky_relu` without one there).
const FINAL_SLOPE: f32 = 0.01;
/// Bounds of the rational-quadratic spline bins (the reference's defaults).
const MIN_BIN: f32 = 1e-3;

struct Config {
    hidden: usize,
    heads: usize,
    layers: usize,
    window: usize,
    ffn: usize,
    ffn_kernel: usize,
    flow: usize,
    vocab: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Durations are divided by it.
    pub speed: f32,
    /// Scale of the prior noise.
    pub noise: f32,
    /// Scale of the duration noise.
    pub noise_duration: f32,
}

pub struct Vits {
    config: Config,
    embed: Vec<f32>,
    encoder: Vec<EncoderLayer>,
    project: Conv1d,
    durations: DurationPredictor,
    flows: Vec<Coupling>,
    decoder: HifiGan,
    /// The defaults of `config.json`.
    pub defaults: Settings,
    pub sample_rate: u32,
}

impl Vits {
    pub fn load(dir: &Path, c: Json) -> Result<Self, String> {
        match c.str("model_type") {
            Some("vits") => {}
            other => {
                return Err(format!(
                    "{} holds a `{}` model; a voice is a `vits` model (MMS-TTS)",
                    dir.display(),
                    other.unwrap_or("unnamed")
                ))
            }
        }
        if c.num("num_speakers").unwrap_or(1) > 1 {
            return Err(
                "this VITS model has several speakers; Trit runs one-speaker models".into(),
            );
        }
        if c.flag("use_stochastic_duration_prediction") == Some(false) {
            return Err("this VITS model has a plain duration predictor; Trit runs the stochastic one (MMS-TTS)".into());
        }
        if c.num("depth_separable_channels")? != 2 {
            return Err("config.json: depth_separable_channels must be 2".into());
        }
        let config = Config {
            hidden: c.num("hidden_size")?,
            heads: c.num("num_attention_heads")?,
            layers: c.num("num_hidden_layers")?,
            window: c.num("window_size")?,
            ffn: c.num("ffn_dim")?,
            ffn_kernel: c.num("ffn_kernel_size")?,
            flow: c.num("flow_size")?,
            vocab: c.num("vocab_size")?,
        };
        if config.vocab == 0
            || config.hidden == 0
            || config.heads == 0
            || !config.hidden.is_multiple_of(config.heads)
            || config.ffn_kernel == 0
            || config.ffn_kernel.is_multiple_of(2)
            || c.str("hidden_act").is_some_and(|a| a != "relu")
        {
            return Err("config.json: Trit runs VITS with an odd ffn_kernel_size and relu".into());
        }
        let t = Tensors::open_dir(dir, Precision::F32, Device::Cpu)?;
        let d = config.hidden;
        let embed = t.f32_len("text_encoder.embed_tokens.weight", config.vocab * d)?;
        let encoder = (0..config.layers)
            .map(|i| EncoderLayer::load(&t, &format!("text_encoder.encoder.layers.{i}"), &config))
            .collect::<Result<Vec<_>, _>>()?;
        let project = Conv1d::linear(&t, "text_encoder.project", d, 2 * config.flow)?;
        let durations = DurationPredictor::load(&t, &c, d)?;
        let flows = (0..c.num("prior_encoder_num_flows")?)
            .map(|i| Coupling::load(&t, &format!("flow.flows.{i}"), &c, &config))
            .collect::<Result<Vec<_>, _>>()?;
        let decoder = HifiGan::load(&t, &c, config.flow)?;
        let float = |key: &str, default: f64| c.float(key).unwrap_or(default) as f32;
        Ok(Self {
            defaults: Settings {
                speed: float("speaking_rate", 1.0),
                noise: float("noise_scale", 0.667),
                noise_duration: float("noise_scale_duration", 0.8),
            },
            sample_rate: c.num("sampling_rate").unwrap_or(16_000) as u32,
            config,
            embed,
            encoder,
            project,
            durations,
            flows,
            decoder,
        })
    }

    /// Fails when the durations give more than `MAX_PASS_FRAMES` frames: the
    /// buffers of the vocoder grow with the frames, and a request for memory
    /// that fails ends the process.
    pub fn speak(
        &self,
        ids: &[usize],
        settings: &Settings,
        noise: &mut Noise,
    ) -> Result<Vec<f32>, String> {
        let (d, flow) = (self.config.hidden, self.config.flow);
        let tokens = ids.len();
        if tokens == 0 {
            return Ok(Vec::new());
        }
        let scale = (d as f32).sqrt();
        let mut h = Buf::scratch(tokens * d);
        for (row, id) in h.chunks_exact_mut(d).zip(ids) {
            let id = (*id).min(self.config.vocab - 1);
            for (o, e) in row.iter_mut().zip(&self.embed[id * d..(id + 1) * d]) {
                *o = e * scale;
            }
        }
        for layer in &self.encoder {
            h = layer.forward(h, tokens, &self.config);
        }
        let stats = self.project.forward(&h, tokens, None);

        // Durations: frames per token.
        let log_durations = self
            .durations
            .reverse(&h, tokens, settings.noise_duration, noise);
        let length_scale = 1.0 / settings.speed;
        let lengths: Vec<f32> = log_durations
            .iter()
            .map(|w| (w.exp() * length_scale).ceil().max(0.0))
            .collect();
        let total: f64 = lengths.iter().map(|n| f64::from(*n)).sum();
        if total.is_nan() || total > MAX_PASS_FRAMES as f64 {
            return Err(format!(
                "one part of the text gives more than {MAX_PASS_FRAMES} frames of speech; use a higher speed or a lower noise_duration"
            ));
        }
        let repeats: Vec<usize> = lengths.iter().map(|n| *n as usize).collect();
        let frames = repeats.iter().sum::<usize>().max(1);

        let mut z = Buf::zeroed(frames * flow);
        let mut row_at = 0;
        for (token, repeat) in repeats.iter().enumerate() {
            let means = &stats[token * 2 * flow..][..flow];
            let log_variances = &stats[token * 2 * flow + flow..][..flow];
            for _ in 0..*repeat {
                let row = &mut z[row_at * flow..(row_at + 1) * flow];
                for ((o, m), lv) in row.iter_mut().zip(means).zip(log_variances) {
                    *o = m + noise.normal() * lv.exp() * settings.noise;
                }
                row_at += 1;
            }
        }
        for coupling in self.flows.iter().rev() {
            z.chunks_exact_mut(flow).for_each(<[f32]>::reverse);
            coupling.reverse(&mut z, frames);
        }
        Ok(self.decoder.forward(&z, frames))
    }
}

/// The most frames of one pass: about two minutes of speech, five times a
/// part of `MAX_PART_CHARS` at the model's pace.
const MAX_PASS_FRAMES: usize = 8000;

struct EncoderLayer {
    q: Conv1d,
    k: Conv1d,
    v: Conv1d,
    out: Conv1d,
    /// `[2 * window + 1][head dim]`, shared by the heads.
    rel_k: Vec<f32>,
    rel_v: Vec<f32>,
    norm: Norm,
    ffn_in: Conv1d,
    ffn_out: Conv1d,
    final_norm: Norm,
}

thread_local! {
    /// One attention row's scores; it grows to the longest text once per thread.
    static SCORES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

impl EncoderLayer {
    fn load(t: &Tensors, name: &str, c: &Config) -> Result<Self, String> {
        let d = c.hidden;
        if d == 0 || c.heads == 0 || !d.is_multiple_of(c.heads) {
            return Err("config.json: invalid VITS attention dimensions".into());
        }
        let hd = d / c.heads;
        let attention = |part: &str| Conv1d::linear(t, &format!("{name}.attention.{part}"), d, d);
        let relative =
            |part: &str| t.f32_len(&format!("{name}.attention.{part}"), (2 * c.window + 1) * hd);
        Ok(Self {
            q: attention("q_proj")?,
            k: attention("k_proj")?,
            v: attention("v_proj")?,
            out: attention("out_proj")?,
            rel_k: relative("emb_rel_k")?,
            rel_v: relative("emb_rel_v")?,
            norm: Norm::load(t, &format!("{name}.layer_norm"), d)?,
            ffn_in: Conv1d::load(
                t,
                &format!("{name}.feed_forward.conv_1"),
                (d, c.ffn),
                (c.ffn_kernel, 1),
            )?,
            ffn_out: Conv1d::load(
                t,
                &format!("{name}.feed_forward.conv_2"),
                (c.ffn, d),
                (c.ffn_kernel, 1),
            )?,
            final_norm: Norm::load(t, &format!("{name}.final_layer_norm"), d)?,
        })
    }

    /// Post-norm: `x = norm(x + attention(x))`, then `x = norm(x + ffn(x))`.
    fn forward(&self, mut x: Buf, tokens: usize, c: &Config) -> Buf {
        let attended = self.attention(&x, tokens, c);
        let mut x = self.norm.residual(&mut x, &attended, 1.0);
        let inner = self.ffn_in.forward(&x, tokens, None);
        // ReLU, then the second convolution: a leaky ReLU of slope 0.
        let ffn = self.ffn_out.forward(&inner, tokens, Some(0.0));
        self.final_norm.residual(&mut x, &ffn, 1.0)
    }

    /// Self-attention with relative positions: key `j` of query `i` adds
    /// `q_i . rel_k[j - i + window]` to the score and `p_ij * rel_v[j - i + window]`
    /// to the output, for `|j - i| <= window`.
    fn attention(&self, x: &[f32], tokens: usize, c: &Config) -> Buf {
        let (d, heads, window) = (c.hidden, c.heads, c.window);
        let hd = d / heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let (q, k, v) = (
            self.q.forward(x, tokens, None),
            self.k.forward(x, tokens, None),
            self.v.forward(x, tokens, None),
        );
        let mut mixed = Buf::scratch(tokens * d);
        let mixed_ptr = team::SendPtr::new(&mut mixed);
        team::for_each(heads * tokens, |task| {
            let (h, i) = (task / tokens, task % tokens);
            let query = &q[i * d + h * hd..][..hd];
            // SAFETY: row i, head h belongs to this task only; `mixed` outlives the step.
            let out = unsafe { mixed_ptr.slice_mut(i * d + h * hd, hd) };
            SCORES.with(|scores| {
                let mut scores = scores.borrow_mut();
                scores.resize(tokens, 0.0);
                let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
                let near = i.saturating_sub(window)..(i + window + 1).min(tokens);
                for (j, score) in scores.iter_mut().enumerate() {
                    *score = dot(query, &k[j * d + h * hd..][..hd]) * scale;
                }
                for j in near.clone() {
                    let r = j + window - i;
                    scores[j] += dot(query, &self.rel_k[r * hd..][..hd]) * scale;
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                scores.iter_mut().for_each(|s| *s -= max);
                activation::exp(&mut scores);
                let inv = 1.0 / scores.iter().sum::<f32>();
                out.fill(0.0);
                for (j, p) in scores.iter().enumerate() {
                    let p = p * inv;
                    for (o, value) in out.iter_mut().zip(&v[j * d + h * hd..][..hd]) {
                        *o += p * value;
                    }
                }
                for j in near {
                    let (r, p) = (j + window - i, scores[j] * inv);
                    for (o, value) in out.iter_mut().zip(&self.rel_v[r * hd..][..hd]) {
                        *o += p * value;
                    }
                }
            });
        });
        self.out.forward(&mixed, tokens, None)
    }
}

/// Dilated depth-separable convolutions (`VitsDilatedDepthSeparableConv`):
/// per layer a depthwise convolution with dilation `kernel^i`, layer norm,
/// GELU, a pointwise convolution, layer norm, GELU, and a residual add.
struct Separable {
    layers: Vec<(Depthwise, Norm, Conv1d, Norm)>,
    channels: usize,
}

impl Separable {
    fn load(t: &Tensors, name: &str, c: &Json, channels: usize) -> Result<Self, String> {
        let kernel = c.num("duration_predictor_kernel_size")?;
        let layers = (0..c.num("depth_separable_num_layers")?)
            .map(|i| {
                let dilation = u32::try_from(i)
                    .ok()
                    .and_then(|exp| kernel.checked_pow(exp))
                    .ok_or("config.json: duration_predictor dilation overflows")?;
                Ok((
                    Depthwise::load(
                        t,
                        &format!("{name}.convs_dilated.{i}"),
                        channels,
                        (kernel, dilation),
                    )?,
                    Norm::load(t, &format!("{name}.norms_1.{i}"), channels)?,
                    Conv1d::linear(
                        t,
                        &format!("{name}.convs_pointwise.{i}"),
                        channels,
                        channels,
                    )?,
                    Norm::load(t, &format!("{name}.norms_2.{i}"), channels)?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self { layers, channels })
    }

    fn forward(&self, x: &mut [f32], frames: usize, condition: Option<&[f32]>) {
        if let Some(condition) = condition {
            x.iter_mut().zip(condition).for_each(|(v, c)| *v += c);
        }
        let channels = self.channels;
        for (depthwise, norm_1, pointwise, norm_2) in &self.layers {
            let h = depthwise.forward(x, frames);
            let mut h = norm_1.apply(&h, channels);
            Gelu::Exact.apply(&mut h, channels);
            let h = pointwise.forward(&h, frames, None);
            let mut h = norm_2.apply(&h, channels);
            Gelu::Exact.apply(&mut h, channels);
            x.iter_mut().zip(h.iter()).for_each(|(v, a)| *v += a);
        }
    }
}

/// A rational-quadratic spline flow on the second of two channels
/// (`VitsConvFlow`), conditioned on the text.
struct ConvFlow {
    pre: Conv1d,
    separable: Separable,
    project: Conv1d,
    bins: usize,
    tail: f32,
    /// `sqrt(filter channels)`: the widths and heights are divided by it.
    divisor: f32,
}

impl ConvFlow {
    fn load(t: &Tensors, name: &str, c: &Json, filter: usize) -> Result<Self, String> {
        let bins = c.num("duration_predictor_flow_bins")?;
        if bins == 0 {
            return Err("config.json: duration_predictor_flow_bins must be >= 1".into());
        }
        Ok(Self {
            pre: Conv1d::linear(t, &format!("{name}.conv_pre"), 1, filter)?,
            separable: Separable::load(t, &format!("{name}.conv_dds"), c, filter)?,
            project: Conv1d::linear(t, &format!("{name}.conv_proj"), filter, 3 * bins - 1)?,
            bins,
            tail: c.float("duration_predictor_tail_bound").unwrap_or(5.0) as f32,
            divisor: (filter as f32).sqrt(),
        })
    }

    /// The inverse flow on `z` (two channels per frame): the second channel
    /// through the inverse spline that the first channel and `condition`
    /// parameterize.
    fn reverse(&self, z: &mut [[f32; 2]], frames: usize, condition: &[f32]) {
        let first: Vec<f32> = z.iter().map(|pair| pair[0]).collect();
        let mut h = self.pre.forward(&first, frames, None);
        self.separable.forward(&mut h, frames, Some(condition));
        let params = self.project.forward(&h, frames, None);
        let bins = self.bins;
        let inv_div = 1.0 / self.divisor;
        let mut widths = vec![0.0f32; bins];
        let mut heights = vec![0.0f32; bins];
        let mut derivs = vec![0.0f32; bins + 1];
        let mut cum_w = vec![0.0f32; bins + 1];
        let mut cum_h = vec![0.0f32; bins + 1];
        for (pair, p) in z.iter_mut().zip(params.chunks_exact(3 * bins - 1)) {
            for i in 0..bins {
                widths[i] = p[i] * inv_div;
                heights[i] = p[bins + i] * inv_div;
            }
            pair[1] = inverse_spline(
                pair[1],
                &widths,
                &heights,
                &p[2 * bins..],
                self.tail,
                &mut derivs,
                &mut cum_w,
                &mut cum_h,
            );
        }
    }
}

/// The inverse of the monotonic rational-quadratic spline with `widths.len()`
/// bins on `[-tail, tail]` (identity outside), as `_rational_quadratic_spline`
/// computes it in reverse, in f32.
#[allow(clippy::too_many_arguments)]
fn inverse_spline(
    x: f32,
    widths: &[f32],
    heights: &[f32],
    inner: &[f32],
    tail: f32,
    derivatives: &mut [f32],
    cum_widths: &mut [f32],
    cum_heights: &mut [f32],
) -> f32 {
    if !(-tail..=tail).contains(&x) {
        return x;
    }
    let bins = widths.len();
    if bins == 0 {
        return x;
    }
    let softplus = |v: f32| if v > 20.0 { v } else { v.exp().ln_1p() };
    let edge = ((1.0f32 - MIN_BIN).exp() - 1.0).ln();
    derivatives[0] = MIN_BIN + softplus(edge);
    for (dst, &v) in derivatives[1..bins].iter_mut().zip(inner) {
        *dst = MIN_BIN + softplus(v);
    }
    derivatives[bins] = MIN_BIN + softplus(edge);
    let edges = |raw: &[f32], cumulative: &mut [f32]| {
        let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for (dst, &v) in cumulative[1..].iter_mut().zip(raw) {
            let e = (v - max).exp();
            *dst = e;
            sum += e;
        }
        let scale = (1.0 - MIN_BIN * bins as f32) / sum;
        let mut total = 0.0f32;
        cumulative[0] = -tail;
        for dst in &mut cumulative[1..bins] {
            total += MIN_BIN + scale * *dst;
            *dst = 2.0 * tail * total - tail;
        }
        cumulative[bins] = tail;
    };
    edges(widths, cum_widths);
    edges(heights, cum_heights);
    let last_edge = cum_heights[bins] + 1e-6;
    let bin = cum_heights[..bins]
        .iter()
        .chain(std::iter::once(&last_edge))
        .filter(|edge| x >= **edge)
        .count()
        .saturating_sub(1)
        .min(bins - 1);
    let width = cum_widths[bin + 1] - cum_widths[bin];
    let height = cum_heights[bin + 1] - cum_heights[bin];
    let delta = height / width;
    let (d0, d1) = (derivatives[bin], derivatives[bin + 1]);
    let sum = d0 + d1 - 2.0 * delta;
    let offset = x - cum_heights[bin];
    let a = height * (delta - d0) + offset * sum;
    let b = height * d0 - offset * sum;
    let c = -delta * offset;
    let discriminant = (b * b - 4.0 * a * c).max(0.0);
    let root = (2.0 * c) / (-b - discriminant.sqrt());
    root * width + cum_widths[bin]
}

/// `VitsStochasticDurationPredictor`, run in reverse: noise through the
/// inverse flows gives the log duration of each token.
struct DurationPredictor {
    pre: Conv1d,
    separable: Separable,
    project: Conv1d,
    /// The reverse order of the reference: flows 4, 3, 2 (flow 1 is unused
    /// in reverse, as the reference drops it).
    flows: Vec<ConvFlow>,
    /// The elementwise affine flow 0: `(translate, log_scale)` per channel.
    affine: ([f32; 2], [f32; 2]),
}

impl DurationPredictor {
    fn load(t: &Tensors, c: &Json, d: usize) -> Result<Self, String> {
        let name = "duration_predictor";
        let count = c.num("duration_predictor_num_flows")?;
        let flows = (2..=count)
            .rev()
            .map(|i| ConvFlow::load(t, &format!("{name}.flows.{i}"), c, d))
            .collect::<Result<Vec<_>, _>>()?;
        let pair = |part: &str| -> Result<[f32; 2], String> {
            let v = t.f32_len(&format!("{name}.flows.0.{part}"), 2)?;
            Ok([v[0], v[1]])
        };
        Ok(Self {
            pre: Conv1d::linear(t, &format!("{name}.conv_pre"), d, d)?,
            separable: Separable::load(t, &format!("{name}.conv_dds"), c, d)?,
            project: Conv1d::linear(t, &format!("{name}.conv_proj"), d, d)?,
            flows,
            affine: (pair("translate")?, pair("log_scale")?),
        })
    }

    fn reverse(&self, hidden: &[f32], tokens: usize, scale: f32, noise: &mut Noise) -> Vec<f32> {
        let mut x = self.pre.forward(hidden, tokens, None);
        self.separable.forward(&mut x, tokens, None);
        let condition = self.project.forward(&x, tokens, None);
        let mut z: Vec<[f32; 2]> = (0..tokens)
            .map(|_| [noise.normal() * scale, noise.normal() * scale])
            .collect();
        for flow in &self.flows {
            z.iter_mut().for_each(|pair| pair.swap(0, 1));
            flow.reverse(&mut z, tokens, &condition);
        }
        z.iter_mut().for_each(|pair| pair.swap(0, 1));
        let (translate, log_scale) = self.affine;
        z.iter()
            .map(|pair| (pair[0] - translate[0]) * (-log_scale[0]).exp())
            .collect()
    }
}

/// One affine coupling layer of the prior flow (`VitsResidualCouplingLayer`,
/// mean only): a WaveNet on the first half predicts a shift of the second.
struct Coupling {
    pre: Conv1d,
    /// `(input layer, residual and skip layer)` per WaveNet layer.
    wavenet: Vec<(Conv1d, Conv1d)>,
    post: Conv1d,
    hidden: usize,
    half: usize,
}

impl Coupling {
    fn load(t: &Tensors, name: &str, c: &Json, config: &Config) -> Result<Self, String> {
        let (hidden, half) = (config.hidden, config.flow / 2);
        let layers = c.num("prior_encoder_num_wavenet_layers")?;
        let kernel = c.num("wavenet_kernel_size")?;
        let rate = c.num("wavenet_dilation_rate")?;
        if kernel == 0 || kernel.is_multiple_of(2) || rate == 0 {
            return Err(
                "config.json: Trit runs VITS WaveNet with an odd wavenet_kernel_size and positive dilation rate"
                    .into(),
            );
        }
        let wavenet = (0..layers)
            .map(|i| {
                let skip = if i + 1 < layers { 2 * hidden } else { hidden };
                let dilation = u32::try_from(i)
                    .ok()
                    .and_then(|exp| rate.checked_pow(exp))
                    .ok_or("config.json: VITS WaveNet dilation overflows")?;
                Ok((
                    Conv1d::load(
                        t,
                        &format!("{name}.wavenet.in_layers.{i}"),
                        (hidden, 2 * hidden),
                        (kernel, dilation),
                    )?,
                    Conv1d::linear(
                        t,
                        &format!("{name}.wavenet.res_skip_layers.{i}"),
                        hidden,
                        skip,
                    )?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            pre: Conv1d::linear(t, &format!("{name}.conv_pre"), half, hidden)?,
            wavenet,
            post: Conv1d::linear(t, &format!("{name}.conv_post"), hidden, half)?,
            hidden,
            half,
        })
    }

    /// `second -= mean(first)` on every row of `z` (`frames x 2 * half`).
    fn reverse(&self, z: &mut [f32], frames: usize) {
        let (hidden, half) = (self.hidden, self.half);
        assert_eq!(Some(z.len()), frames.checked_mul(2 * half));
        if frames == 0 || half == 0 {
            return;
        }
        let mut first = Buf::scratch(frames * half);
        for (dst, row) in first.chunks_exact_mut(half).zip(z.chunks_exact(2 * half)) {
            dst.copy_from_slice(&row[..half]);
        }
        let mut h = self.pre.forward(&first, frames, None);
        drop(first);
        let mut skip = Buf::zeroed(frames * hidden);
        let mut acts = Buf::scratch(frames * hidden);
        for (i, (input, res_skip)) in self.wavenet.iter().enumerate() {
            let mut gate = input.forward(&h, frames, None);
            assert_eq!(gate.len(), frames * 2 * hidden);
            let acts_ptr = team::SendPtr::new(&mut acts);
            team::chunks_mut(&mut gate, 2 * hidden * 16, |block, rows| {
                let first_row = block * 16;
                for (r, row) in rows.chunks_exact_mut(2 * hidden).enumerate() {
                    let (a, b) = row.split_at_mut(hidden);
                    activation::tanh(a);
                    activation::sigmoid(b);
                    // SAFETY: each row belongs to this task; `acts` outlives the step.
                    let dst = unsafe { acts_ptr.slice_mut((first_row + r) * hidden, hidden) };
                    for ((o, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
                        *o = x * y;
                    }
                }
            });
            drop(gate);
            let out = res_skip.forward(&acts, frames, None);
            if i + 1 < self.wavenet.len() {
                for ((hr, sr), or) in h
                    .chunks_exact_mut(hidden)
                    .zip(skip.chunks_exact_mut(hidden))
                    .zip(out.chunks_exact(2 * hidden))
                {
                    hr.iter_mut().zip(&or[..hidden]).for_each(|(x, y)| *x += y);
                    sr.iter_mut().zip(&or[hidden..]).for_each(|(x, y)| *x += y);
                }
            } else {
                skip.iter_mut().zip(out.iter()).for_each(|(x, y)| *x += y);
            }
        }
        drop(acts);
        drop(h);
        let mean = self.post.forward(&skip, frames, None);
        for (row, m) in z.chunks_exact_mut(2 * half).zip(mean.chunks_exact(half)) {
            row[half..].iter_mut().zip(m).for_each(|(x, y)| *x -= y);
        }
    }
}

/// HiFi-GAN (`VitsHifiGan`): upsampling stages, each followed by the mean of
/// residual blocks with several kernel sizes.
struct HifiGan {
    pre: Conv1d,
    stages: Vec<Stage>,
    post: Conv1d,
    slope: f32,
}

/// One upsampling and its residual blocks. A block is its
/// `(dilated conv, conv)` pairs.
struct Stage {
    up: Upsample,
    blocks: Vec<Vec<(Conv1d, Conv1d)>>,
}

impl HifiGan {
    fn load(t: &Tensors, c: &Json, flow: usize) -> Result<Self, String> {
        let list = |key: &str| -> Result<Vec<usize>, String> {
            c.get(key)
                .as_array()
                .and_then(|values| {
                    values
                        .iter()
                        .map(|v| v.as_u64().map(|v| v as usize))
                        .collect()
                })
                .ok_or_else(|| format!("config.json has no {key}"))
        };
        let rates = list("upsample_rates")?;
        let kernels = list("upsample_kernel_sizes")?;
        let block_kernels = list("resblock_kernel_sizes")?;
        let dilations: Vec<Vec<usize>> = c
            .get("resblock_dilation_sizes")
            .as_array()
            .and_then(|rows| {
                rows.iter()
                    .map(|row| {
                        row.as_array()?
                            .iter()
                            .map(|v| v.as_u64().map(|v| v as usize))
                            .collect()
                    })
                    .collect()
            })
            .ok_or("config.json has no resblock_dilation_sizes")?;
        let initial = c.num("upsample_initial_channel")?;
        if rates.is_empty()
            || rates.len() != kernels.len()
            || rates.len() >= usize::BITS as usize
            || initial == 0
        {
            return Err("config.json: invalid VITS HiFi-GAN upsample dimensions".into());
        }
        let mut stages = Vec::new();
        for (i, (rate, kernel)) in rates.iter().zip(&kernels).enumerate() {
            let (inputs, outputs) = (initial >> i, initial >> (i + 1));
            let up = Upsample::load(
                t,
                &format!("decoder.upsampler.{i}"),
                (inputs, outputs),
                (*kernel, *rate),
            )?;
            let blocks = block_kernels
                .iter()
                .zip(&dilations)
                .enumerate()
                .map(|(j, (k, ds))| {
                    let name = format!("decoder.resblocks.{}", i * block_kernels.len() + j);
                    ds.iter()
                        .enumerate()
                        .map(|(n, dilation)| {
                            Ok((
                                Conv1d::load(
                                    t,
                                    &format!("{name}.convs1.{n}"),
                                    (outputs, outputs),
                                    (*k, *dilation),
                                )?,
                                Conv1d::load(
                                    t,
                                    &format!("{name}.convs2.{n}"),
                                    (outputs, outputs),
                                    (*k, 1),
                                )?,
                            ))
                        })
                        .collect::<Result<Vec<_>, String>>()
                })
                .collect::<Result<Vec<_>, String>>()?;
            stages.push(Stage { up, blocks });
        }
        let last = initial >> rates.len();
        Ok(Self {
            pre: Conv1d::load(t, "decoder.conv_pre", (flow, initial), (7, 1))?,
            stages,
            post: Conv1d::load(t, "decoder.conv_post", (last, 1), (7, 1))?,
            slope: c.float("leaky_relu_slope").unwrap_or(0.1) as f32,
        })
    }

    /// The waveform of a spectrogram latent (`frames x flow`), in -1..1.
    fn forward(&self, latent: &[f32], frames: usize) -> Vec<f32> {
        let mut x = self.pre.forward(latent, frames, None);
        let mut frames = frames;
        for Stage { up, blocks } in &self.stages {
            let upsampled = up.forward(&x, frames, self.slope);
            drop(x);
            frames *= up.stride;
            let mut sum: Option<Buf> = None;
            for block in blocks {
                turn::pass(|| false);
                let y = match block.split_first() {
                    Some(((dilated, plain), rest)) => {
                        let a = dilated.forward(&upsampled, frames, Some(self.slope));
                        let mut y = plain.forward(&a, frames, Some(self.slope));
                        drop(a);
                        add_into(&mut y, &upsampled);
                        for (dilated, plain) in rest {
                            let a = dilated.forward(&y, frames, Some(self.slope));
                            let b = plain.forward(&a, frames, Some(self.slope));
                            drop(a);
                            add_into(&mut y, &b);
                        }
                        y
                    }
                    None => {
                        let mut copy = Buf::scratch(upsampled.len());
                        copy.copy_from_slice(&upsampled);
                        copy
                    }
                };
                match &mut sum {
                    None => sum = Some(y),
                    Some(acc) => add_into(acc, &y),
                }
            }
            let mut sum = sum.unwrap_or_else(|| Buf::zeroed(frames * up.outputs));
            scale_all(&mut sum, 1.0 / blocks.len() as f32);
            x = sum;
        }
        let mut wave = self.post.forward(&x, frames, Some(FINAL_SLOPE));
        activation::tanh(&mut wave);
        wave.to_vec()
    }
}

/// Silence between two sentences of a VITS voice, in seconds. The model
/// speaks one sentence per pass; a pass ends close to its last sound.
const SENTENCE_PAUSE: f32 = 0.3;
/// Longest part of one VITS pass, in characters. A longer sentence is cut
/// at its last comma, else its last space, before this length: the text
/// attention grows with the square of the characters, and the vocoder's
/// buffers with the length of the audio.
const MAX_PART_CHARS: usize = 400;
/// The `noise_duration` a VITS voice takes. A duration is `exp` of a value
/// that grows with it: MMS-TTS English spoke one sentence in 3.9 s at 0.8
/// (its own value), 6.0 s at 1.5, 14 s at 2, and 47 s at 2.5.
const DURATION_NOISE_RANGE: (f32, f32) = (0.0, 2.0);

/// A VITS voice: the model and the characters it reads.
pub struct VitsVoice {
    model: Vits,
    characters: Characters,
}

impl VitsVoice {
    pub fn load(dir: &Path, c: Json) -> Result<Self, String> {
        Ok(Self {
            model: Vits::load(dir, c)?,
            characters: Characters::open(dir)?,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.model.sample_rate
    }

    /// The text lowercase, only the characters of the vocabulary.
    pub fn reads(&self, text: &str) -> String {
        self.characters.reads(text)
    }

    pub fn reads_nothing_help(&self) -> &'static str {
        "MMS-TTS English reads the letters a to z, digits 0 to 6, space, apostrophe, and hyphen"
    }

    /// One pass per sentence (`parts`), with `SENTENCE_PAUSE` before each
    /// pass after the first.
    pub fn speak_stream(
        &self,
        text: &str,
        voicing: &Voicing,
        noise: &mut Noise,
        on_part: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<(), String> {
        let model = &self.model;
        let defaults = model.defaults;
        let settings = Settings {
            speed: voicing.speed.unwrap_or(defaults.speed),
            noise: voicing.noise.unwrap_or(defaults.noise),
            noise_duration: voicing.noise_duration.unwrap_or(defaults.noise_duration),
        };
        in_range("speed", settings.speed, SPEED_RANGE)?;
        in_range("noise", settings.noise, NOISE_RANGE)?;
        in_range(
            "noise_duration",
            settings.noise_duration,
            DURATION_NOISE_RANGE,
        )?;
        if voicing.phonemes || voicing.voice.is_some() {
            return Err("a VITS voice reads letters: it has no phoneme input and one voice".into());
        }
        let pause = vec![0.0f32; (SENTENCE_PAUSE * model.sample_rate as f32) as usize];
        let mut first = true;
        for part in parts(text) {
            let ids = self.characters.encode(part);
            if ids.len() <= 1 {
                continue;
            }
            let mut audio = if first { Vec::new() } else { pause.clone() };
            audio.extend(model.speak(&ids, &settings, noise)?);
            first = false;
            if !on_part(&audio) {
                break;
            }
        }
        Ok(())
    }
}

/// `text` cut after each sentence end (`.`, `!`, `?`, `;`, `:` before a
/// space or the end) and at line breaks, with each part at most
/// `MAX_PART_CHARS` long.
fn parts(text: &str) -> Vec<&str> {
    let mut sentences = Vec::new();
    for line in text.lines() {
        let mut start = 0;
        for (i, c) in line.char_indices() {
            let end = i + c.len_utf8();
            let next = line[end..].chars().next();
            if matches!(c, '.' | '!' | '?' | ';' | ':') && next.is_none_or(char::is_whitespace) {
                sentences.push(&line[start..end]);
                start = end;
            }
        }
        sentences.push(&line[start..]);
    }
    let mut out = Vec::new();
    for mut sentence in sentences.into_iter().map(str::trim) {
        while sentence.chars().count() > MAX_PART_CHARS {
            let limit = sentence
                .char_indices()
                .nth(MAX_PART_CHARS)
                .map_or(sentence.len(), |(i, _)| i);
            let head = &sentence[..limit];
            let cut = head
                .rfind(',')
                .map(|i| i + 1)
                .or_else(|| head.rfind(' '))
                .filter(|i| *i > 0)
                .unwrap_or(limit);
            out.push(sentence[..cut].trim());
            sentence = sentence[cut..].trim_start();
        }
        if !sentence.is_empty() {
            out.push(sentence);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_spline_handles_large_tail_boundary() {
        let bins = 4;
        let tail = 100.0f32; // tail + 1e-6 == tail in f32
        let mut derivs = vec![0.0; bins + 1];
        let mut cw = vec![0.0; bins + 1];
        let mut ch = vec![0.0; bins + 1];
        let y = inverse_spline(
            tail,
            &[0.0; 4],
            &[0.0; 4],
            &[0.0; 3],
            tail,
            &mut derivs,
            &mut cw,
            &mut ch,
        );
        assert!(y.is_finite());
    }
}
