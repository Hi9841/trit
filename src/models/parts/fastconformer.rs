//! The FastConformer encoder of Parakeet and Canary, and the head that
//! follows it (`transducer.rs`, CTC, or none). The structure follows the
//! Apache-2.0 Hugging Face `ParakeetEncoder`.

use super::dictionary::Dictionary;
use super::transducer::Transducer;
use crate::config::Json;
use crate::cpu::activation;
use crate::cpu::buf::Buf;
use crate::cpu::fgemm;
use crate::cpu::gemm::{Dense, Precision};
use crate::cpu::int8::Int8;
use crate::cpu::kernels::{QuantRef, QuantSlab, QuantSpec, Quantized, Ternary};
use crate::cpu::store::Store;
use crate::cpu::team;
use crate::cpu::tensors::Tensors;
use crate::layers::{conv_columns, folded_batch_norm, relu, scale_all, softmax_rows, Norm, Rotary};
use crate::models::files::Files;
use crate::models::on_cpu::OnCpu;
use crate::Cancel;
use parking_lot::{Mutex, RwLock};
use std::sync::{Arc, Weak};

thread_local! {
    /// One attention task's queries (two biases), scores, position scores,
    /// and output. It grows to the longest take once per thread and is then
    /// reused, so the worker threads allocate nothing per task.
    static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Worker-local row & L1d tile scratch for `encode_persistent`, kept across clips so
    /// worker threads perform zero per-clip heap allocations and zero stack zero-fills.
    static PERSISTENT_SCRATCH: std::cell::RefCell<Vec<f32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Queries per attention task: aligns cleanly with AVX-512 6-row tiles (4x6 = 24),
/// trims the relative-position band to `t + 23`, and keeps task scratch L2-resident.
const ATTENTION_ROWS: usize = 24;

#[derive(Debug, Clone)]
pub struct Config {
    pub hidden: usize,
    pub ff: usize,
    pub heads: usize,
    pub layers: usize,
    pub mels: usize,
    pub conv_kernel: usize,
    pub sub_channels: usize,
    pub decoder_hidden: usize,
    pub decoder_layers: usize,
    pub vocab: usize,
    pub blank: usize,
    pub durations: Vec<usize>,
    pub max_symbols: usize,
    pub group: usize,
    /// `sqrt(hidden)` when the encoder scales its input (`scale_input`), else 1.
    pub input_scale: f32,
    pub head: HeadKind,
    /// Before every `encoder.` tensor name: `model.` in Canary files.
    pub prefix: &'static str,
    pub attention: Attention,
    /// Frames before and after a frame that the depthwise conv reads:
    /// `(kernel - 1) / 2` each, or `(kernel - 1, 0)` for a causal conv.
    pub conv_context: (usize, usize),
    /// NeMo's `causal_downsampling`: the subsampling convs pad two rows and
    /// columns before and one after, so 128 mels become 17 bins, not 16.
    pub causal_subsampling: bool,
    /// The conv module's norm: NeMo's `conv_norm_type`.
    pub conv_norm: ConvNormKind,
    /// A speaker kernel before layer 0 (NeMo's multitalker models), run
    /// for one speaker: the whole input is the target speaker's.
    pub speaker_kernel: bool,
    /// The language prompt of a prompt-conditioned model (Nemotron 3.5).
    pub prompt: Option<PromptConfig>,
    /// Per-bin normalization of the log-mel features over the take
    /// (`per_feature`), or none (the raw log-mel of a streaming model).
    pub normalize_features: bool,
    pub position: Position,
    pub subsampler: SubsamplerKind,
    /// The predictor's first input is zeros (GigaAM), not the embedding of
    /// the blank (NeMo, where that row is zero anyway).
    pub start_zero: bool,
    /// Every layer norm's epsilon: 1e-5 (PyTorch), 1e-6 (LASR).
    pub norm_eps: f32,
    /// `(w0, w1)`: a feed-forward module gives `w0 * x + w1 * ff(x)`
    /// (`(1, 0.5)` in a Conformer; LASR `(1.5, 0.5)`).
    pub ff_residual: (f32, f32),
    /// `(w0, w1)` for the conv module: `(1, 1)`; LASR `(2, 1)`.
    pub conv_residual: (f32, f32),
    /// A layer norm after the last block (LASR's `out_norm`).
    pub out_norm: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Position {
    /// Transformer-XL relative positions (NeMo): `relative_k_proj`, `bias_u`, `bias_v`.
    Relative,
    /// Rotary positions on the block input before the query and key
    /// projections (GigaAM): halves of each head, this base.
    RotaryInput { base: f32 },
    /// Rotary positions on the projected queries and keys (LASR): halves
    /// of each head, this base.
    Rotary { base: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubsamplerKind {
    /// NeMo's `dw_striding`: a 2-D conv and two depthwise-separable 2-D
    /// convs, each stride 2: 80 ms frames.
    Conv2d,
    /// Two 1-D convs over time, stride 2, with ReLU (GigaAM): 40 ms frames.
    Conv1d { kernel: usize },
    /// LASR's: a dense layer, two unpadded 1-D convs over time with this
    /// kernel and stride (the second to `channels`), then a dense layer
    /// back to the model width; ReLU after the first three.
    Lasr {
        kernel: usize,
        stride: usize,
        channels: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvNormKind {
    Batch,
    Layer,
}

/// NeMo's `EncDecRNNTBPEModelWithPrompt`: a one-hot of the language joins
/// every encoder frame, and an MLP maps the pair back to the model width.
#[derive(Debug, Clone)]
pub struct PromptConfig {
    pub count: usize,
    pub hidden: usize,
    /// Language codes (and aliases: `en`, `en-US`) and their prompt.
    pub dictionary: Vec<(String, usize)>,
    /// The prompt that lets the model find the language itself.
    pub auto: usize,
}

impl PromptConfig {
    fn parse(json: &Json) -> Result<Option<Self>, String> {
        let Some(dictionary) = json.get("prompt.dictionary").as_object() else {
            return Ok(None);
        };
        let dictionary = dictionary
            .iter()
            .map(|(code, index)| {
                index
                    .as_u64()
                    .map(|index| (code.clone(), index as usize))
                    .ok_or("config.json: a prompt index is not a number")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let config = Self {
            count: json.num("prompt.num_prompts")?,
            hidden: json.num("prompt.hidden")?,
            auto: json.num("prompt.auto_id")?,
            dictionary,
        };
        if config.auto >= config.count || config.dictionary.iter().any(|(_, i)| *i >= config.count)
        {
            return Err("config.json: a prompt index past num_prompts".into());
        }
        Ok(Some(config))
    }

    /// The prompt of language `code` (`en`, `en-US`), else the automatic one.
    fn index(&self, code: Option<&str>) -> usize {
        code.and_then(|code| {
            self.dictionary
                .iter()
                .find(|(known, _)| known.eq_ignore_ascii_case(code.trim()))
        })
        .map_or(self.auto, |(_, index)| *index)
    }
}

/// The keys of self-attention, as NeMo's `att_context_size` and
/// `att_context_style` set them. Hugging Face folders give `Full`; a GGUF
/// file of a model trained with a limited context gives the others
/// (`encoder_config.attention_context`, `attention_style`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Attention {
    Full,
    /// `regular` local attention: keys `i - left ..= i + right`.
    Band {
        left: usize,
        right: usize,
    },
    /// `chunked_limited` (cache-aware streaming): chunks of `right + 1`
    /// frames; a query reads its own chunk and `left / (right + 1)` before it.
    Chunked {
        chunk: usize,
        left_chunks: usize,
    },
}

impl Attention {
    fn parse(json: &Json) -> Result<Self, String> {
        let Some(sides) = json.get("encoder_config.attention_context").as_array() else {
            return Ok(Self::Full);
        };
        let side = |i: usize| sides.get(i).and_then(|v| v.as_i64()).unwrap_or(-1);
        let (left, right) = (side(0), side(1));
        if left < 0 && right < 0 {
            return Ok(Self::Full);
        }
        if left < 0 || right < 0 {
            return Err("config.json: an attention context with one open side".into());
        }
        let (left, right) = (
            usize::try_from(left).map_err(|_| "config.json: bad attention context")?,
            usize::try_from(right).map_err(|_| "config.json: bad attention context")?,
        );
        match json
            .str("encoder_config.attention_style")
            .unwrap_or("regular")
        {
            "regular" => Ok(Self::Band { left, right }),
            "chunked_limited" => {
                let chunk = right
                    .checked_add(1)
                    .ok_or("config.json: attention context overflows")?;
                Ok(Self::Chunked {
                    chunk,
                    left_chunks: left / chunk,
                })
            }
            other => Err(format!("config.json: attention style `{other}` is not run")),
        }
    }

    /// The keys query `i` reads, as a range of `0..t`.
    fn keys(self, i: usize, t: usize) -> std::ops::Range<usize> {
        match self {
            Self::Full => 0..t,
            Self::Band { left, right } => {
                i.saturating_sub(left)..i.saturating_add(right).saturating_add(1).min(t)
            }
            Self::Chunked { chunk, left_chunks } => {
                let own = i / chunk;
                own.saturating_sub(left_chunks).saturating_mul(chunk)
                    ..own.saturating_add(1).saturating_mul(chunk).min(t)
            }
        }
    }
}

/// The fewest mel frames the subsampling takes: one output frame per stage.
pub const MIN_FRAMES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadKind {
    /// TDT decoder and joint network (`parakeet_tdt`): the joint network
    /// gives each token a duration too.
    Transducer,
    /// RNNT decoder and joint network (`parakeet_rnnt`): a TDT without
    /// durations; a blank moves one frame, a token none.
    Rnnt,
    /// One projection per frame (`parakeet_ctc`).
    Ctc,
    /// None: another model (Canary) decodes the encoder output.
    Encoder,
}

impl Config {
    /// The encoder of `json` with the head that the family names.
    pub fn parse(json: &Json, head: HeadKind) -> Result<Self, String> {
        let enc = |key: &str| json.num(&format!("encoder_config.{key}"));
        // Only the shapes this engine implements are accepted.
        let (factor, kernel, stride) = (
            enc("subsampling_factor")?,
            enc("subsampling_conv_kernel_size")?,
            enc("subsampling_conv_stride")?,
        );
        let subsampler = match json.str("encoder_config.subsampling") {
            None | Some("dw_striding") if (factor, kernel, stride) == (8, 3, 2) => {
                SubsamplerKind::Conv2d
            }
            Some("conv1d") if factor == 4 && stride == 2 && !kernel.is_multiple_of(2) => {
                SubsamplerKind::Conv1d { kernel }
            }
            Some("lasr") if factor == stride * stride && stride > 1 => SubsamplerKind::Lasr {
                kernel,
                stride,
                channels: enc("subsampling_conv_channels")?,
            },
            _ => return Err("config.json describes a model shape this engine does not run".into()),
        };
        let hidden = enc("hidden_size")?;
        let transducer = matches!(head, HeadKind::Transducer | HeadKind::Rnnt);
        // Only the transducers have the decoder fields; a CTC blank is the pad token.
        let decoder = |key: &str| if transducer { json.num(key) } else { Ok(0) };
        let config = Self {
            hidden,
            ff: enc("intermediate_size")?,
            heads: enc("num_attention_heads")?,
            layers: enc("num_hidden_layers")?,
            mels: enc("num_mel_bins")?,
            conv_kernel: enc("conv_kernel_size")?,
            sub_channels: match subsampler {
                SubsamplerKind::Conv2d => enc("subsampling_conv_channels")?,
                SubsamplerKind::Conv1d { .. } | SubsamplerKind::Lasr { .. } => hidden,
            },
            subsampler,
            position: match json.str("encoder_config.position_embedding") {
                None | Some("relative") => Position::Relative,
                Some("rotary_input") => Position::RotaryInput {
                    base: json.float("encoder_config.rotary_base").unwrap_or(10_000.0) as f32,
                },
                Some("rotary") => Position::Rotary {
                    base: json.float("encoder_config.rotary_base").unwrap_or(10_000.0) as f32,
                },
                Some(other) => return Err(format!("config.json: positions `{other}` are not run")),
            },
            start_zero: json.str("decoder_start") == Some("zeros"),
            norm_eps: json.float("encoder_config.layer_norm_eps").unwrap_or(1e-5) as f32,
            ff_residual: weights(json, "encoder_config.ff_residual", (1.0, 0.5))?,
            conv_residual: weights(json, "encoder_config.conv_residual", (1.0, 1.0))?,
            out_norm: json.flag("encoder_config.output_norm") == Some(true),
            decoder_hidden: decoder("decoder_hidden_size")?,
            decoder_layers: decoder("num_decoder_layers")?,
            vocab: json.num("vocab_size")?,
            blank: json.num(if transducer {
                "blank_token_id"
            } else {
                "pad_token_id"
            })?,
            durations: match json.get("durations").as_array() {
                Some(list) => list
                    .iter()
                    .map(|d| d.as_u64().map(|d| d as usize).ok_or("bad duration"))
                    .collect::<Result<_, _>>()?,
                None if head != HeadKind::Transducer => Vec::new(),
                None => return Err("config.json has no durations".into()),
            },
            max_symbols: decoder("max_symbols_per_step")?,
            // Ternary models (Redux) only; dense models have no groups.
            group: json.num("ternary_group_size").unwrap_or(0),
            input_scale: if json.flag("encoder_config.scale_input") == Some(true) {
                (hidden as f32).sqrt()
            } else {
                1.0
            },
            head,
            prefix: if head == HeadKind::Encoder {
                "model."
            } else {
                ""
            },
            attention: Attention::parse(json)?,
            causal_subsampling: json.flag("encoder_config.causal_downsampling") == Some(true),
            conv_norm: match json.str("encoder_config.conv_norm_type") {
                None | Some("batch_norm") => ConvNormKind::Batch,
                Some("layer_norm") => ConvNormKind::Layer,
                Some(other) => return Err(format!("config.json: conv norm `{other}` is not run")),
            },
            speaker_kernel: match json.get("encoder_config.speaker_kernel_layers").as_array() {
                None => false,
                Some(layers) if layers.iter().map(|v| v.as_u64()).eq([Some(0)]) => true,
                Some(_) => {
                    return Err("config.json: a speaker kernel after layer 0 is not run".into())
                }
            },
            prompt: PromptConfig::parse(json)?,
            normalize_features: match json.str("feature_normalize") {
                None | Some("per_feature") => true,
                Some("none") => false,
                Some(other) => {
                    return Err(format!(
                        "config.json: feature normalization `{other}` is not run"
                    ))
                }
            },
            conv_context: match json.get("encoder_config.conv_context").as_array() {
                Some(sides) => (
                    sides.first().and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                    sides.get(1).and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                ),
                None => {
                    let k = enc("conv_kernel_size")?;
                    if k == 0 {
                        return Err("config.json: conv_kernel_size cannot be 0".into());
                    }
                    let half = (k - 1) / 2;
                    (half, half)
                }
            },
        };
        if config.heads == 0
            || config.hidden == 0
            || !config.hidden.is_multiple_of(config.heads)
            || (config.subsampler == SubsamplerKind::Conv2d
                && (config.sub_channels == 0 || !config.mels.is_multiple_of(8)))
            || (config.position != Position::Relative && config.attention != Attention::Full)
            || (head == HeadKind::Transducer && config.durations.is_empty())
            || (transducer && config.max_symbols == 0)
            || config.blank >= config.vocab
            || config
                .conv_context
                .0
                .checked_add(config.conv_context.1)
                .and_then(|s| s.checked_add(1))
                != Some(config.conv_kernel)
        {
            return Err("config.json has inconsistent sizes".into());
        }
        Ok(config)
    }

    /// Seconds per encoder frame: 10 ms mel frames, subsampled 8 or 4 times.
    pub fn frame_seconds(&self) -> f32 {
        match self.subsampler {
            SubsamplerKind::Conv2d => 0.08,
            SubsamplerKind::Conv1d { .. } => 0.04,
            SubsamplerKind::Lasr { stride, .. } => 0.01 * (stride * stride) as f32,
        }
    }

    /// Whether the GPU encoder runs this shape: full attention, a centered
    /// conv with batch norm, and no speaker kernel.
    #[cfg(feature = "gpu")]
    fn gpu_shape(&self) -> bool {
        self.attention == Attention::Full
            && self.position == Position::Relative
            && self.norm_eps == 1e-5
            && self.ff_residual == (1.0, 0.5)
            && self.conv_residual == (1.0, 1.0)
            && !self.out_norm
            && self.conv_context.0 == self.conv_context.1
            && self.conv_norm == ConvNormKind::Batch
            && !self.speaker_kernel
    }

    /// CUDA also handles cache-aware chunked attention, causal conv padding,
    /// and LayerNorm conv blocks (Nemotron streaming).
    #[cfg(feature = "gpu")]
    fn cuda_gpu_shape(&self) -> bool {
        let attn_ok = match self.attention {
            Attention::Full => true,
            Attention::Chunked { chunk, .. } => chunk > 0,
            Attention::Band { .. } => false,
        };
        attn_ok
            && self.position == Position::Relative
            && self.norm_eps == 1e-5
            && self.ff_residual == (1.0, 0.5)
            && self.conv_residual == (1.0, 1.0)
            && !self.out_norm
            && self.conv_context.0 + self.conv_context.1 + 1 == self.conv_kernel
            && matches!(self.conv_norm, ConvNormKind::Batch | ConvNormKind::Layer)
            && !self.speaker_kernel
    }
}

/// `(w0, w1)` residual weights at `path`, else `default`.
fn weights(json: &Json, path: &str, default: (f32, f32)) -> Result<(f32, f32), String> {
    match json.get(path).as_array().map(|pair| pair.as_slice()) {
        None => Ok(default),
        Some([w0, w1]) => match (w0.as_f64(), w1.as_f64()) {
            (Some(w0), Some(w1)) => Ok((w0 as f32, w1 as f32)),
            _ => Err(format!("config.json: {path} is not two numbers")),
        },
        Some(_) => Err(format!("config.json: {path} is not two numbers")),
    }
}

/// A projection of the encoder: ternary weights (Parakeet Redux) or dense
/// weights (Parakeet TDT v3), whichever the file holds.
enum Linear {
    Ternary(Ternary),
    Dense(Dense),
}

impl Linear {
    pub(crate) fn quant_spec(&self) -> Option<QuantSpec> {
        match self {
            Self::Ternary(layer) => layer.quant_spec(),
            Self::Dense(layer) => layer.quant_spec(),
        }
    }

    fn forward(&self, x: &[f32], rows: usize) -> Buf {
        match self {
            Self::Ternary(layer) => layer.forward(x, rows),
            Self::Dense(layer) => layer.forward(x, rows),
        }
    }

    pub(crate) fn forward_quantized(&self, q: &Quantized, frames: usize) -> Buf {
        match self {
            Self::Ternary(layer) => layer.forward_quantized(q, frames),
            Self::Dense(layer) => layer.forward_quantized(q, frames),
        }
    }
}

/// `name` as ternary (`.qweight` + `.scales`) or dense (`.weight`, any float
/// dtype, `[out, in]` or `[out, in, 1]` for a pointwise conv).
fn linear(t: &Tensors, name: &str, out: usize, inp: usize, group: usize) -> Result<Linear, String> {
    stacked(t, &[name.to_string()], (out, inp), group)
}

/// Several layers with the same input, stacked by output rows into one.
fn stacked(
    t: &Tensors,
    names: &[String],
    (out, inp): (usize, usize),
    group: usize,
) -> Result<Linear, String> {
    if t.has(&format!("{}.qweight", names[0])) {
        if group == 0 {
            return Err("config.json has no ternary_group_size for the ternary layers".into());
        }
        let total_out = names
            .len()
            .checked_mul(out)
            .ok_or("ternary row count overflows")?;
        let scale_count = out
            .checked_mul(inp / group)
            .ok_or("ternary scale count overflows")?;
        let tag = format!("ternary:{total_out}x{inp}:{group}:{}", names.join("+"));
        let all_present = names
            .iter()
            .all(|name| t.has(&format!("{name}.qweight")) && t.has(&format!("{name}.scales")));
        if all_present {
            if let Some(layer) = Ternary::load_cached(&tag, total_out, inp, group) {
                return layer.on_gpu(t.device()).map(Linear::Ternary);
            }
        }
        let mut packed = Vec::new();
        let mut scales = Vec::new();
        for name in names {
            packed.extend_from_slice(&t.u8(&format!("{name}.qweight"))?);
            scales.extend(t.f32_len(&format!("{name}.scales"), scale_count)?);
        }
        return Ternary::from_base3_named(Some(&tag), &packed, &scales, total_out, inp, group)
            .and_then(|layer| layer.on_gpu(t.device()))
            .map(Linear::Ternary);
    }
    let parts: Vec<(&str, usize)> = names.iter().map(|name| (name.as_str(), out)).collect();
    Dense::load(t, &parts, inp).map(Linear::Dense)
}

/// `name` (`.weight`, `.bias`): f32 under `Precision::Auto`, as this model's
/// accuracy was measured, else the precision the caller asked for.
fn dense(t: &Tensors, name: &str, out: usize, inp: usize) -> Result<Dense, String> {
    dense_in(t, name, out, inp, true)
}

/// `dense` with no GPU copy. The subsampler and the heads stay on the CPU.
pub(crate) fn dense_host(t: &Tensors, name: &str, out: usize, inp: usize) -> Result<Dense, String> {
    dense_in(t, name, out, inp, false)
}

fn dense_in(t: &Tensors, name: &str, out: usize, inp: usize, gpu: bool) -> Result<Dense, String> {
    if t.precision_of(&format!("{name}.weight")) != Precision::Auto {
        return if gpu {
            Dense::load(t, &[(name, out)], inp)
        } else {
            Dense::load_cpu(t, &[(name, out)], inp)
        };
    }
    let bias = t.f32_len(&format!("{name}.bias"), out)?;
    let tag = format!("dense_f32:{out}x{inp}:{name}");
    if t.has(&format!("{name}.weight")) {
        if let Some(layer) = Dense::load_f32_cached(&tag, Some(bias.clone()), out, inp) {
            return if gpu {
                layer.on_gpu(t.device())
            } else {
                Ok(layer)
            };
        }
    }
    let weight = t.f32_len(&format!("{name}.weight"), out * inp)?;
    let layer = Dense::new_named(Some(&tag), weight, Some(bias), out, inp)?;
    if gpu {
        layer.on_gpu(t.device())
    } else {
        Ok(layer)
    }
}

enum Subsampler {
    Conv2d(Subsampling),
    Conv1d(Conv1dSubsampling),
    Lasr(LasrSubsampling),
}

impl Subsampler {
    fn load(t: &Tensors, c: &Config) -> Result<Self, String> {
        Ok(match c.subsampler {
            SubsamplerKind::Conv2d => Self::Conv2d(Subsampling::load(t, c)?),
            SubsamplerKind::Lasr {
                kernel,
                stride,
                channels,
            } => Self::Lasr(LasrSubsampling::load(t, c, (kernel, stride, channels))?),
            SubsamplerKind::Conv1d { kernel } => {
                Self::Conv1d(Conv1dSubsampling::load(t, c, kernel)?)
            }
        })
    }

    /// `features` is `frames x mels`; returns `(out_frames x hidden, out_frames)`.
    fn forward(&self, features: &[f32], frames: usize, mels: usize) -> (Buf, usize) {
        match self {
            Self::Conv2d(sub) => sub.forward(features, frames, mels),
            Self::Conv1d(sub) => sub.forward(features, frames, mels),
            Self::Lasr(sub) => sub.forward(features, frames, mels),
        }
    }
}

/// LASR's subsampler (MedASR): `dense_0` from the mels to the model width,
/// two unpadded 1-D convs over time (`conv_0`, `conv_1`), and `dense_1`
/// back to the model width; ReLU after all but the last.
struct LasrSubsampling {
    kernel: usize,
    stride: usize,
    hidden: usize,
    dense0: Dense,
    convs: [Dense; 2],
    dense1: Dense,
}

impl LasrSubsampling {
    fn load(
        t: &Tensors,
        c: &Config,
        (kernel, stride, channels): (usize, usize, usize),
    ) -> Result<Self, String> {
        let p = format!("{}encoder.subsampling", c.prefix);
        let d = c.hidden;
        let load = |name: &str, out: usize, inp: usize| {
            Dense::load_cpu(t, &[(&format!("{p}.{name}"), out)], inp)
        };
        Ok(Self {
            kernel,
            stride,
            hidden: d,
            dense0: load("dense_0", d, c.mels)?,
            convs: [
                load("conv_0", d, d * kernel)?,
                load("conv_1", channels, d * kernel)?,
            ],
            dense1: load("dense_1", d, channels)?,
        })
    }

    fn forward(&self, features: &[f32], frames: usize, _mels: usize) -> (Buf, usize) {
        let (k, s) = (self.kernel, self.stride);
        let out = |n: usize| if n < k { 0 } else { (n - k) / s + 1 };
        let (t1, t2) = (out(frames), out(out(frames)));
        if t2 == 0 {
            return (Buf::scratch(0), 0);
        }
        let x = self.dense0.forward_relu(features, frames);
        let cols = conv_columns(&x, (frames, self.hidden), (k, s, 0), t1);
        let x = self.convs[0].forward_relu(&cols, t1);
        let cols = conv_columns(&x, (t1, self.hidden), (k, s, 0), t2);
        let x = self.convs[1].forward_relu(&cols, t2);
        (self.dense1.forward(&x, t2), t2)
    }
}

/// Two 1-D convs over time, stride 2, centered padding, each with ReLU:
/// 10 ms mel frames into 40 ms frames (GigaAM's `Conv1dSubsampling`).
struct Conv1dSubsampling {
    kernel: usize,
    hidden: usize,
    convs: [Dense; 2],
}

impl Conv1dSubsampling {
    fn load(t: &Tensors, c: &Config, kernel: usize) -> Result<Self, String> {
        let p = format!("{}encoder.subsampling.layers", c.prefix);
        let d = c.hidden;
        Ok(Self {
            kernel,
            hidden: d,
            convs: [
                Dense::load_cpu(t, &[(&format!("{p}.0"), d)], c.mels * kernel)?,
                Dense::load_cpu(t, &[(&format!("{p}.2"), d)], d * kernel)?,
            ],
        })
    }

    fn forward(&self, features: &[f32], frames: usize, mels: usize) -> (Buf, usize) {
        let (k, pad) = (self.kernel, self.kernel / 2);
        let out = |n: usize| {
            let p = n.saturating_add(2 * pad);
            if p < k {
                0
            } else {
                (p - k) / 2 + 1
            }
        };
        let (t1, t2) = (out(frames), out(out(frames)));
        if t1 == 0 || t2 == 0 {
            return (Buf::zeroed(0), 0);
        }
        let cols = conv_columns(features, (frames, mels), (k, 2, pad), t1);
        let x = self.convs[0].forward_relu(&cols, t1);
        let cols = conv_columns(&x, (t1, self.hidden), (k, 2, pad), t2);
        (self.convs[1].forward_relu(&cols, t2), t2)
    }
}

/// Stride-2 convolution stack that turns 10 ms mel frames into 80 ms frames.
struct Subsampling {
    channels: usize,
    /// Rows and columns of zeros before the input of each conv: 1, or 2
    /// for a causal model. One after, either way.
    pad: usize,
    /// First conv as `[tap][channel]` weights and bias.
    conv0: (Vec<f32>, Vec<f32>),
    dw1: (Vec<f32>, Vec<f32>),
    pw1: Dense,
    dw2: (Vec<f32>, Vec<f32>),
    pw2: Dense,
    linear: Dense,
}

#[cfg(test)]
#[cfg(all(
    feature = "gpu",
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
pub(crate) fn reference_subsampling(
    u: &crate::gpu::encoder::SubsamplingUpload<'_>,
    x: &[f32],
) -> Buf {
    let [pw1, pw2, linear] = u
        .dense
        .each_ref()
        .map(|(w, b)| Dense::new(w.clone(), Some(b.clone()), b.len(), w.len() / b.len()).unwrap());
    Subsampling {
        channels: u.conv[0].1.len(),
        pad: u.pad,
        conv0: u.conv[0].clone(),
        dw1: u.conv[1].clone(),
        dw2: u.conv[2].clone(),
        pw1,
        pw2,
        linear,
    }
    .forward(x, x.len() / u.mels, u.mels)
    .0
}

impl Subsampling {
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    fn attach(
        &self,
        encoder: &mut crate::gpu::cuda::fastconformer::CudaEncoder,
        t: &Tensors,
        c: &Config,
    ) -> Result<(), String> {
        use crate::gpu::encoder::SubsamplingUpload;
        let names = ["layers.3", "layers.6", "linear"]
            .map(|name| format!("{}encoder.subsampling.{name}", c.prefix));
        if names
            .iter()
            .any(|name| t.precision_of(&format!("{name}.weight")) == Precision::Int8)
        {
            return Ok(());
        }
        let matrix = |i: usize, layer: &Dense| -> Result<_, String> {
            let weight = format!("{}.weight", names[i]);
            let len = layer.out_features * layer.in_features;
            // Dense::row cannot read packed INT8 activation layers. Expand the
            // same Q8_0 blocks that Dense::load_cpu uses for these matrices.
            let weights = if t.precision_of(&weight) == Precision::Q8_0
                && layer.in_features.is_multiple_of(32)
            {
                t.q8_0(&weight, len)?.to_f32()
            } else {
                let mut weights = vec![0.; len];
                for (row, values) in weights.chunks_exact_mut(layer.in_features).enumerate() {
                    layer.row(row, values)
                }
                weights
            };
            let name = format!("{}.bias", names[i]);
            let bias = if t.has(&name) {
                t.f32_len(&name, layer.out_features)?
            } else {
                vec![0.; layer.out_features]
            };
            Ok((weights, bias))
        };
        encoder.attach(SubsamplingUpload {
            pad: self.pad,
            mels: c.mels,
            conv: [&self.conv0, &self.dw1, &self.dw2],
            dense: [
                matrix(0, &self.pw1)?,
                matrix(1, &self.pw2)?,
                matrix(2, &self.linear)?,
            ],
        })
    }

    fn load(t: &Tensors, c: &Config) -> Result<Self, String> {
        let ch = c.sub_channels;
        let conv = |index: usize| -> Result<(Vec<f32>, Vec<f32>), String> {
            Ok((
                t.f32_len(
                    &format!("{}encoder.subsampling.layers.{index}.weight", c.prefix),
                    ch * 9,
                )?,
                t.f32_len(
                    &format!("{}encoder.subsampling.layers.{index}.bias", c.prefix),
                    ch,
                )?,
            ))
        };
        let pad = if c.causal_subsampling { 2 } else { 1 };
        let bins = out_len(out_len(out_len(c.mels, pad), pad), pad);
        Ok(Self {
            channels: ch,
            pad,
            conv0: {
                let (weight, bias) = conv(0)?;
                (
                    (0..9 * ch).map(|i| weight[(i % ch) * 9 + i / ch]).collect(),
                    bias,
                )
            },
            dw1: tap_major(conv(2)?, ch),
            pw1: dense_host(
                t,
                &format!("{}encoder.subsampling.layers.3", c.prefix),
                ch,
                ch,
            )?,
            dw2: tap_major(conv(5)?, ch),
            pw2: dense_host(
                t,
                &format!("{}encoder.subsampling.layers.6", c.prefix),
                ch,
                ch,
            )?,
            linear: dense_host(
                t,
                &format!("{}encoder.subsampling.linear", c.prefix),
                c.hidden,
                ch * bins,
            )?,
        })
    }

    /// `features` is `frames x mels`; returns `(out_frames x hidden, out_frames)`.
    fn forward(&self, features: &[f32], frames: usize, mels: usize) -> (Buf, usize) {
        let ch = self.channels;
        if self.pw1.can_forward_into() && self.pw2.can_forward_into() {
            let (flat, h3) = self.fused_convs(features, frames, mels);
            return (self.linear.forward(&flat, h3), h3);
        }
        let (x, h2, w2) = self.first_two_convs(features, frames, mels);
        let x = self.pw1.forward_relu(&x, h2 * w2);
        let (x, h3, w3) = depthwise(&x, (h2, w2, ch), self.pad, &self.dw2);
        let x = self.pw2.forward_relu(&x, h3 * w3);
        let mut flat = Buf::scratch(h3 * ch * w3);
        team::chunks_mut(&mut flat, ch * w3, |h, row| {
            for w in 0..w3 {
                for c in 0..ch {
                    row[c * w3 + w] = x[(h * w3 + w) * ch + c];
                }
            }
        });
        (self.linear.forward(&flat, h3), h3)
    }
}

impl Subsampling {
    /// Streams `conv0 -> dw1 -> pw1 -> dw2 -> pw2 -> transpose` in strips of
    /// `h3` output rows with 3-row rolling rings per worker (352 KiB at
    /// `pad = 1` and 361 KiB at `pad = 2` for 128 mels and 256 channels),
    /// avoiding two `h2 * w2 * ch` buffers (98 MB for a 60 s window) and two
    /// `h3 * w3 * ch` intermediates.
    fn fused_convs(&self, features: &[f32], frames: usize, mels: usize) -> (Buf, usize) {
        let (ch, pad) = (self.channels, self.pad);
        let (h1, w1) = (out_len(frames, pad), out_len(mels, pad));
        let (h2, w2) = (out_len(h1, pad), out_len(w1, pad));
        let (h3, w3) = (out_len(h2, pad), out_len(w2, pad));
        if h3 == 0 {
            return (Buf::scratch(0), 0);
        }
        if h1 == 0 || h2 == 0 || w1 == 0 || w2 == 0 || w3 == 0 || ch == 0 {
            return (Buf::scratch(0), h3);
        }
        let mut flat = Buf::scratch(h3 * ch * w3);
        let threads = team::threads().max(1);
        let target_strips = if team::is_heterogeneous() {
            4 * threads
        } else {
            2 * threads
        };
        let strip_rows = h3.div_ceil(target_strips).clamp(1, MAX_FUSED_STRIP_ROWS);
        team::chunks_mut(&mut flat, strip_rows * ch * w3, |strip, out_rows| {
            let first_h3 = strip * strip_rows;
            let count_h3 = out_rows.len() / (ch * w3);
            let conv0_row_len = w1 * ch;
            let dw1_row_len = w2 * ch;
            let dw2_row_len = w3 * ch;
            let need = 3 * conv0_row_len + 4 * dw1_row_len + 2 * dw2_row_len;
            let mut scratch = CONV0.take();
            if scratch.len() < need {
                scratch.resize(need, 0.0);
            }
            let (conv0_ring, rest) = scratch.split_at_mut(3 * conv0_row_len);
            let (dw1_row, rest) = rest.split_at_mut(dw1_row_len);
            let (pw1_ring, rest) = rest.split_at_mut(3 * dw1_row_len);
            let (dw2_row, rest) = rest.split_at_mut(dw2_row_len);
            let pw2_row = &mut rest[..dw2_row_len];

            let mut pw1_ready = (2 * first_h3).saturating_sub(pad);
            let mut conv0_ready = (2 * pw1_ready).saturating_sub(pad);

            for local_h3 in 0..count_h3 {
                let oh3 = first_h3 + local_h3;
                if let Some(last) = (2 * oh3 + 2).checked_sub(pad) {
                    let last_h2 = last.min(h2 - 1);
                    while pw1_ready <= last_h2 {
                        let oh2 = pw1_ready;
                        if let Some(last1) = (2 * oh2 + 2).checked_sub(pad) {
                            let last_h1 = last1.min(h1 - 1);
                            while conv0_ready <= last_h1 {
                                let dst = &mut conv0_ring[(conv0_ready % 3) * conv0_row_len..]
                                    [..conv0_row_len];
                                conv0_row_simd(self, features, (frames, mels), conv0_ready, dst);
                                conv0_ready += 1;
                            }
                        }
                        depthwise_ring_row(
                            conv0_ring,
                            (h1, w1, ch, pad),
                            &self.dw1.0,
                            &self.dw1.1,
                            oh2,
                            dw1_row,
                        );
                        let pw1_dst = &mut pw1_ring[(oh2 % 3) * dw1_row_len..][..dw1_row_len];
                        self.pw1.forward_relu_into(dw1_row, w2, pw1_dst);
                        pw1_ready += 1;
                    }
                }
                depthwise_ring_row(
                    pw1_ring,
                    (h2, w2, ch, pad),
                    &self.dw2.0,
                    &self.dw2.1,
                    oh3,
                    dw2_row,
                );
                self.pw2.forward_relu_into(dw2_row, w3, pw2_row);
                let dst = &mut out_rows[local_h3 * ch * w3..][..ch * w3];
                for c in 0..ch {
                    let out_c = &mut dst[c * w3..(c + 1) * w3];
                    for (w, slot) in out_c.iter_mut().enumerate() {
                        *slot = pw2_row[w * ch + c];
                    }
                }
            }
            CONV0.set(scratch);
        });
        (flat, h3)
    }

    /// conv0 (one input channel) and the first depthwise conv, in strips of
    /// output rows. The full conv0 output is 73 MB for a 22 s take; a strip
    /// only computes the conv0 rows it needs, so that buffer never exists.
    fn first_two_convs(&self, features: &[f32], frames: usize, mels: usize) -> (Buf, usize, usize) {
        let (ch, pad) = (self.channels, self.pad);
        let (h1, w1) = (out_len(frames, pad), out_len(mels, pad));
        let (h2, w2) = (out_len(h1, pad), out_len(w1, pad));
        let mut out = Buf::scratch(h2 * w2 * ch);
        // At least four strips per thread, so a short take still spreads out.
        let strip_rows = h2.div_ceil(4 * team::threads()).clamp(1, MAX_STRIP_ROWS);
        team::chunks_mut(&mut out, strip_rows * w2 * ch, |strip, rows| {
            conv_strip(self, features, (frames, mels), strip_rows, strip, rows);
        });
        (out, h2, w2)
    }

    /// One output row of conv0, channels-last, after ReLU.
    #[inline(always)]
    fn conv0_row(&self, features: &[f32], frames: usize, mels: usize, h: usize, row: &mut [f32]) {
        let ch = self.channels;
        let (weight, bias) = &self.conv0;
        for (w, cell) in row.chunks_exact_mut(ch).enumerate() {
            cell.copy_from_slice(bias);
            for tap in 0..9 {
                let Some(v) = sample(
                    features,
                    (frames, mels, self.pad),
                    2 * h + tap / 3,
                    2 * w + tap % 3,
                ) else {
                    continue;
                };
                for (o, wt) in cell.iter_mut().zip(&weight[tap * ch..(tap + 1) * ch]) {
                    *o += wt * v;
                }
            }
            cell.iter_mut().for_each(|o| *o = o.max(0.0));
        }
    }
}

multiversion! {
    fn conv_strip(
        sub: &Subsampling,
        features: &[f32],
        frames_mels: (usize, usize),
        strip_rows: usize,
        strip: usize,
        rows: &mut [f32],
    ) {
        let (frames, mels) = frames_mels;
        let (ch, pad) = (sub.channels, sub.pad);
        let (h1, w1) = (out_len(frames, pad), out_len(mels, pad));
        let w2 = out_len(w1, pad);
        let first_out = strip * strip_rows;
        let out_rows = rows.len() / (w2 * ch);
        if out_rows == 0 || h1 == 0 {
            return;
        }
        let first_in = (2 * first_out).saturating_sub(pad);
        let last_in = (2 * (first_out + out_rows - 1) + 2)
            .saturating_sub(pad)
            .min(h1 - 1);
        let len = (last_in - first_in + 1) * w1 * ch;
        let mut conv0 = CONV0.take();
        if conv0.len() < len {
            conv0.resize(len, 0.0);
        }
        for (offset, row) in conv0[..len].chunks_exact_mut(w1 * ch).enumerate() {
            sub.conv0_row(features, frames, mels, first_in + offset, row);
        }
        for (local, row) in rows.chunks_exact_mut(w2 * ch).enumerate() {
            depthwise_row_inner(&conv0, (h1, w1, ch, pad), &sub.dw1.0, &sub.dw1.1, first_out + local, row, |src_h| src_h - first_in);
        }
        CONV0.set(conv0);
    }
}

thread_local! {
    static CONV0: std::cell::Cell<Vec<f32>> = const { std::cell::Cell::new(Vec::new()) };
}

const MAX_STRIP_ROWS: usize = 8;
const MAX_FUSED_STRIP_ROWS: usize = 16;

fn tap_major((weight, bias): (Vec<f32>, Vec<f32>), ch: usize) -> (Vec<f32>, Vec<f32>) {
    (
        (0..9 * ch).map(|i| weight[(i % ch) * 9 + i / ch]).collect(),
        bias,
    )
}

pub(crate) fn out_len(n: usize, pad: usize) -> usize {
    let padded = n.saturating_add(pad);
    if padded < 2 {
        0
    } else {
        (padded - 2) / 2 + 1
    }
}

#[inline(always)]
fn sample(
    x: &[f32],
    (rows, cols, pad): (usize, usize, usize),
    row: usize,
    col: usize,
) -> Option<f32> {
    let (r, c) = (row.checked_sub(pad)?, col.checked_sub(pad)?);
    (r < rows && c < cols).then(|| x[r * cols + c])
}

#[inline(always)]
fn depthwise_row_inner(
    src: &[f32],
    (h, w, ch, pad): (usize, usize, usize, usize),
    weight: &[f32],
    bias: &[f32],
    oh: usize,
    row: &mut [f32],
    row_idx: impl Fn(usize) -> usize,
) {
    for (ow, cell) in row.chunks_exact_mut(ch).enumerate() {
        cell.copy_from_slice(bias);
        for i in 0..3 {
            for j in 0..3 {
                let (ih, iw) = (2 * oh + i, 2 * ow + j);
                if ih < pad || iw < pad || ih - pad >= h || iw - pad >= w {
                    continue;
                }
                let input = &src[(row_idx(ih - pad) * w + (iw - pad)) * ch..][..ch];
                let taps = &weight[(i * 3 + j) * ch..][..ch];
                for ((o, wt), v) in cell.iter_mut().zip(taps).zip(input) {
                    *o += wt * v;
                }
            }
        }
    }
}

fn depthwise(
    x: &[f32],
    (h, w, ch): (usize, usize, usize),
    pad: usize,
    (weight, bias): &(Vec<f32>, Vec<f32>),
) -> (Buf, usize, usize) {
    let (ho, wo) = (out_len(h, pad), out_len(w, pad));
    let mut out = Buf::scratch(ho * wo * ch);
    team::chunks_mut(&mut out, wo * ch, |oh, row| {
        depthwise_row(x, (h, w, ch, pad), weight, bias, oh, row);
    });
    (out, ho, wo)
}

multiversion! {
    fn conv0_row_simd(sub: &Subsampling, features: &[f32], frames_mels: (usize, usize), h: usize, row: &mut [f32]) {
        sub.conv0_row(features, frames_mels.0, frames_mels.1, h, row);
    }
}

multiversion! {
    fn depthwise_ring_row(ring: &[f32], shape: (usize, usize, usize, usize), weight: &[f32], bias: &[f32], oh: usize, row: &mut [f32]) {
        depthwise_row_inner(ring, shape, weight, bias, oh, row, |src_h| src_h % 3);
    }
}

multiversion! {
    fn depthwise_row(x: &[f32], shape: (usize, usize, usize, usize), weight: &[f32], bias: &[f32], oh: usize, row: &mut [f32]) {
        depthwise_row_inner(x, shape, weight, bias, oh, row, |src_h| src_h);
    }
}

fn residual_quantize(
    norm: &Norm,
    x: &mut Buf,
    branch: &[f32],
    scales: (f32, f32),
    (frames, d): (usize, usize),
    spec: QuantSpec,
) -> Quantized {
    assert_eq!(x.len(), frames * d);
    assert_eq!(branch.len(), frames * d);
    let x_ptr = team::SendPtr::new(x);
    Quantized::from_row_fn(frames, d, spec, |row, out| {
        // SAFETY: each row of `x` belongs to one task; `x` outlives `from_row_fn`.
        let x_row = unsafe { x_ptr.slice_mut(row * d, d) };
        norm.residual_row(x_row, &branch[row * d..][..d], scales, out);
    })
}

struct Block {
    norm_ff1: Norm,
    ff1: (Linear, Linear),
    norm_att: Norm,
    /// q, k, and v stacked into one `3d x d` layer: one quantization, one
    /// product. With rotary positions, only q and k (`2d x d`).
    qkv: Linear,
    o: Linear,
    positions: Positions,
    norm_conv: Norm,
    pw1: Linear,
    /// Depthwise conv weights as `[tap][channel]`, so a tap is one contiguous row.
    dw_by_tap: Vec<f32>,
    conv_norm: ConvNorm,
    pw2: Linear,
    norm_ff2: Norm,
    ff2: (Linear, Linear),
    norm_out: Norm,
}

impl Block {
    fn load(t: &Tensors, c: &Config, index: usize) -> Result<Self, String> {
        let p = format!("{}encoder.layers.{index}", c.prefix);
        let (d, g) = (c.hidden, c.group);
        let layer =
            |name: &str, out: usize, inp: usize| linear(t, &format!("{p}.{name}"), out, inp, g);
        let weight = t.f32_len(&format!("{p}.conv.norm.weight"), d)?;
        let bias = t.f32_len(&format!("{p}.conv.norm.bias"), d)?;
        let dw_bias = match t.has(&format!("{p}.conv.depthwise_conv.bias")) {
            true => t.f32_len(&format!("{p}.conv.depthwise_conv.bias"), d)?,
            false => vec![0.0; d],
        };
        let conv_norm = match c.conv_norm {
            ConvNormKind::Batch => {
                let mean = t.f32_len(&format!("{p}.conv.norm.running_mean"), d)?;
                let var = t.f32_len(&format!("{p}.conv.norm.running_var"), d)?;
                let (scale, shift) = folded_batch_norm(&weight, &bias, &mean, &var, &dw_bias);
                ConvNorm::Batch { scale, shift }
            }
            ConvNormKind::Layer => ConvNorm::Layer {
                dw_bias,
                weight,
                bias,
            },
        };
        Ok(Self {
            norm_ff1: Norm::load(t, &format!("{p}.norm_feed_forward1"), d)?.with_eps(c.norm_eps),
            ff1: (
                layer("feed_forward1.linear1", c.ff, d)?,
                layer("feed_forward1.linear2", d, c.ff)?,
            ),
            norm_att: Norm::load(t, &format!("{p}.norm_self_att"), d)?.with_eps(c.norm_eps),
            qkv: match c.position {
                Position::Relative | Position::Rotary { .. } => stacked(
                    t,
                    &["q_proj", "k_proj", "v_proj"].map(|n| format!("{p}.self_attn.{n}")),
                    (d, d),
                    g,
                )?,
                Position::RotaryInput { .. } => stacked(
                    t,
                    &["q_proj", "k_proj"].map(|n| format!("{p}.self_attn.{n}")),
                    (d, d),
                    g,
                )?,
            },
            o: layer("self_attn.o_proj", d, d)?,
            positions: match c.position {
                Position::Relative => Positions::Relative {
                    rel_k: layer("self_attn.relative_k_proj", d, d)?,
                    rel_cache: RelCache::default(),
                    bias_u: t.f32_len(&format!("{p}.self_attn.bias_u"), d)?,
                    bias_v: t.f32_len(&format!("{p}.self_attn.bias_v"), d)?,
                },
                Position::RotaryInput { base } => Positions::RotaryInput {
                    rotary: Rotary::halves(d / c.heads, base),
                    v: layer("self_attn.v_proj", d, d)?,
                },
                Position::Rotary { base } => Positions::Rotary {
                    rotary: Rotary::halves(d / c.heads, base),
                },
            },
            norm_conv: Norm::load(t, &format!("{p}.norm_conv"), d)?.with_eps(c.norm_eps),
            pw1: layer("conv.pointwise_conv1", 2 * d, d)?,
            dw_by_tap: {
                let kernel = c.conv_kernel;
                let dw = t.f32_len(&format!("{p}.conv.depthwise_conv.weight"), d * kernel)?;
                (0..kernel * d)
                    .map(|i| dw[(i % d) * kernel + i / d])
                    .collect()
            },
            conv_norm,
            pw2: layer("conv.pointwise_conv2", d, d)?,
            norm_ff2: Norm::load(t, &format!("{p}.norm_feed_forward2"), d)?.with_eps(c.norm_eps),
            ff2: (
                layer("feed_forward2.linear1", c.ff, d)?,
                layer("feed_forward2.linear2", d, c.ff)?,
            ),
            norm_out: Norm::load(t, &format!("{p}.norm_out"), d)?.with_eps(c.norm_eps),
        })
    }

    fn feed_forward((up, down): &(Linear, Linear), x: &[f32], frames: usize) -> Buf {
        let hidden = up.forward(x, frames);
        Self::feed_forward_hidden(down, hidden, frames)
    }

    fn feed_forward_q((up, down): &(Linear, Linear), q: Quantized, frames: usize) -> Buf {
        let hidden = up.forward_quantized(&q, frames);
        drop(q);
        Self::feed_forward_hidden(down, hidden, frames)
    }

    fn feed_forward_hidden(down: &Linear, mut hidden: Buf, frames: usize) -> Buf {
        if frames == 0 {
            return Buf::scratch(0);
        }
        if let Some(spec) = down.quant_spec() {
            let ff = hidden.len() / frames;
            let q = Quantized::from_row_fn(frames, ff, spec, |row, out| {
                out.copy_from_slice(&hidden[row * ff..][..ff]);
                activation::silu(out);
            });
            drop(hidden);
            down.forward_quantized(&q, frames)
        } else {
            let chunk = team::balanced_chunk(hidden.len(), 4096);
            team::chunks_mut(&mut hidden, chunk, |_, values| activation::silu(values));
            down.forward(&hidden, frames)
        }
    }

    /// One block. The GPU encoder runs the same steps in `Encoder::record`.
    fn forward(&self, x: &mut Buf, frames: usize, c: &Config) {
        let d = c.hidden;
        let (ff_w0, ff_w1) = c.ff_residual;
        let (conv_w0, conv_w1) = c.conv_residual;
        let ff = if let Some(spec) = self.ff1.0.quant_spec() {
            assert_eq!(x.len(), frames * d);
            let q = Quantized::from_row_fn(frames, d, spec, |row, out| {
                self.norm_ff1.apply_row(&x[row * d..][..d], out);
            });
            Self::feed_forward_q(&self.ff1, q, frames)
        } else {
            let normed = self.norm_ff1.apply(x, d);
            Self::feed_forward(&self.ff1, &normed, frames)
        };
        let att = if let Some(spec) = self
            .qkv
            .quant_spec()
            .filter(|_| matches!(self.positions, Positions::Relative { .. }))
        {
            let q = residual_quantize(&self.norm_att, x, &ff, (ff_w0, ff_w1), (frames, d), spec);
            drop(ff);
            self.attention_rel_q(q, frames, c)
        } else {
            scale_all(x, ff_w0);
            let normed = self.norm_att.residual(x, &ff, ff_w1);
            drop(ff);
            self.attention(&normed, frames, c)
        };
        let conv = if let Some(spec) = self.pw1.quant_spec() {
            let q = residual_quantize(&self.norm_conv, x, &att, (1.0, 1.0), (frames, d), spec);
            drop(att);
            self.convolution_q(q, frames, c)
        } else {
            let normed = self.norm_conv.residual(x, &att, 1.0);
            drop(att);
            self.convolution(&normed, frames, c)
        };
        let ff = if let Some(spec) = self.ff2.0.quant_spec() {
            let q = residual_quantize(
                &self.norm_ff2,
                x,
                &conv,
                (conv_w0, conv_w1),
                (frames, d),
                spec,
            );
            drop(conv);
            Self::feed_forward_q(&self.ff2, q, frames)
        } else {
            scale_all(x, conv_w0);
            let normed = self.norm_ff2.residual(x, &conv, conv_w1);
            drop(conv);
            Self::feed_forward(&self.ff2, &normed, frames)
        };
        scale_all(x, ff_w0);
        *x = self.norm_out.residual(x, &ff, ff_w1);
    }

    /// Multi-head attention with Transformer-XL relative positions: one task
    /// per head and block of `ATTENTION_ROWS` queries. The products are
    /// `fgemm::matmul_into`, so every value is the one a whole-head product
    /// gives; a change in a sum's order changes the text of some clips.
    fn attention(&self, x: &[f32], t: usize, c: &Config) -> Buf {
        match &self.positions {
            Positions::Relative { .. } => {
                let qkv = self.qkv.forward(x, t);
                self.attention_rel_qkv(qkv, t, c)
            }
            Positions::RotaryInput { rotary, v } => self.rotary_input_attention(x, t, c, rotary, v),
            Positions::Rotary { rotary } => self.rotary_attention(x, t, c, rotary),
        }
    }

    fn attention_rel_q(&self, q: Quantized, t: usize, c: &Config) -> Buf {
        let qkv = self.qkv.forward_quantized(&q, t);
        drop(q);
        self.attention_rel_qkv(qkv, t, c)
    }

    fn attention_rel_qkv(&self, qkv: Buf, t: usize, c: &Config) -> Buf {
        let Positions::Relative {
            rel_k,
            rel_cache,
            bias_u: all_bias_u,
            bias_v: all_bias_v,
        } = &self.positions
        else {
            unreachable!("attention_rel_qkv called without relative positions");
        };
        let (d, heads) = (c.hidden, c.heads);
        let hd = d / heads;
        // Per head, from the pool on the calling thread: K as rows (t x hd)
        // and V transposed (hd x t), so each product reads whole rows.
        let mut keys = Buf::scratch(heads * 2 * t * hd);
        team::chunks_mut(&mut keys, 2 * t * hd, |h, head| {
            let (k, v_t) = head.split_at_mut(t * hd);
            let stride = 3 * d;
            let k_off = h * hd + d;
            let v_off = h * hd + 2 * d;
            let mut j0 = 0;
            while j0 + 8 <= t {
                for dj in 0..8 {
                    let j = j0 + dj;
                    k[j * hd..(j + 1) * hd].copy_from_slice(&qkv[j * stride + k_off..][..hd]);
                }
                let r0 = &qkv[j0 * stride + v_off..][..hd];
                let r1 = &qkv[(j0 + 1) * stride + v_off..][..hd];
                let r2 = &qkv[(j0 + 2) * stride + v_off..][..hd];
                let r3 = &qkv[(j0 + 3) * stride + v_off..][..hd];
                let r4 = &qkv[(j0 + 4) * stride + v_off..][..hd];
                let r5 = &qkv[(j0 + 5) * stride + v_off..][..hd];
                let r6 = &qkv[(j0 + 6) * stride + v_off..][..hd];
                let r7 = &qkv[(j0 + 7) * stride + v_off..][..hd];
                for e in 0..hd {
                    let dst = &mut v_t[e * t + j0..][..8];
                    dst[0] = r0[e];
                    dst[1] = r1[e];
                    dst[2] = r2[e];
                    dst[3] = r3[e];
                    dst[4] = r4[e];
                    dst[5] = r5[e];
                    dst[6] = r6[e];
                    dst[7] = r7[e];
                }
                j0 += 8;
            }
            for j in j0..t {
                k[j * hd..(j + 1) * hd].copy_from_slice(&qkv[j * stride + k_off..][..hd]);
                for (e, value) in qkv[j * stride + v_off..][..hd].iter().enumerate() {
                    v_t[e * t + j] = *value;
                }
            }
        });
        let positions = rel_cache.rows(t, (d, heads), Store::owned, |table, rows| {
            rel_k.forward(table, rows)
        });
        let scale = 1.0 / (hd as f32).sqrt();
        let chunk = ATTENTION_ROWS.min(t);
        let chunks = t.div_ceil(chunk);
        let mut context = Buf::scratch(t * d);
        let out = team::SendPtr::new(&mut context);
        team::for_each(heads * chunks, |task| {
            let (h, block) = (task / chunks, task % chunks);
            let rows = block * chunk..((block + 1) * chunk).min(t);
            let m = rows.len();
            let (k, v_t) = keys[h * 2 * t * hd..][..2 * t * hd].split_at(t * hd);
            // Query i reads relative positions i down to i-(t-1): t of the
            // take's 2t-1, from t-1-i. The block's rows read t+m-1 of them,
            // from t-rows.end.
            let width = t + m - 1;
            let first = positions.first(t) + t - rows.end;
            let band = &positions.head(h, hd)[first * hd..][..width * hd];
            let (bias_u, bias_v) = (&all_bias_u[h * hd..][..hd], &all_bias_v[h * hd..][..hd]);
            SCRATCH.with(|scratch| {
                let mut scratch = scratch.borrow_mut();
                let need = m * (3 * hd + t + width);
                if scratch.len() < need {
                    scratch.resize(need, 0.0);
                }
                let (qu, rest) = scratch.split_at_mut(m * hd);
                let (qv, rest) = rest.split_at_mut(m * hd);
                let (scores, rest) = rest.split_at_mut(m * t);
                let (shifted, rest) = rest.split_at_mut(m * width);
                let head_out = &mut rest[..m * hd];
                for ((u, v), i) in qu
                    .chunks_exact_mut(hd)
                    .zip(qv.chunks_exact_mut(hd))
                    .zip(rows.clone())
                {
                    let q = &qkv[i * 3 * d + h * hd..][..hd];
                    add_bias_uv(q, bias_u, bias_v, u, v);
                }
                fgemm::matmul_into(qu, m, hd, k, t, scores);
                fgemm::matmul_into(qv, m, hd, band, width, shifted);
                for (row, i) in scores.chunks_exact_mut(t).zip(rows.clone()) {
                    let local = i - rows.start;
                    let position = &shifted[local * width + (rows.end - 1 - i)..][..t];
                    add_pos_scale(row, position, scale);
                    let keys = c.attention.keys(i, t);
                    row[..keys.start].fill(f32::NEG_INFINITY);
                    row[keys.end..].fill(f32::NEG_INFINITY);
                }
                softmax_rows(scores, t, |_| t);
                fgemm::matmul_into(scores, m, t, v_t, hd, head_out);
                for (part, i) in head_out.chunks_exact(hd).zip(rows.clone()) {
                    // SAFETY: row i, head h belongs to this task only; `context` outlives the step.
                    unsafe { out.slice_mut(i * d + h * hd, hd) }.copy_from_slice(part);
                }
            });
        });
        drop(qkv);
        drop(keys);
        self.o.forward(&context, t)
    }

    /// Softmax attention with rotary positions (GigaAM): the input, rotated
    /// per head, gives the queries and keys; the input as it is, the values.
    fn rotary_input_attention(
        &self,
        x: &[f32],
        t: usize,
        c: &Config,
        rotary: &Rotary,
        v: &Linear,
    ) -> Buf {
        let (d, heads) = (c.hidden, c.heads);
        let mut rotated = Buf::scratch(t * d);
        rotated.copy_from_slice(x);
        team::chunks_mut(&mut rotated, d, |i, row| {
            rotary.apply(row, (1, d), (heads, d / heads), i)
        });
        let qk = self.qkv.forward(&rotated, t);
        let values = v.forward(x, t);
        let out = crate::layers::attention(
            (&qk, 2 * d),
            (&qk[d..], 2 * d),
            (&values, d),
            (t, t),
            (d, heads, heads),
            false,
        );
        self.o.forward(&out, t)
    }

    /// Softmax attention with rotary positions on the projected queries and
    /// keys (LASR).
    fn rotary_attention(&self, x: &[f32], t: usize, c: &Config, rotary: &Rotary) -> Buf {
        let (d, heads) = (c.hidden, c.heads);
        let mut qkv = self.qkv.forward(x, t);
        team::chunks_mut(&mut qkv, 3 * d, |i, row| {
            rotary.apply(&mut row[..2 * d], (1, 2 * d), (2 * heads, d / heads), i)
        });
        let out = crate::layers::attention(
            (&qkv, 3 * d),
            (&qkv[d..], 3 * d),
            (&qkv[2 * d..], 3 * d),
            (t, t),
            (d, heads, heads),
            false,
        );
        self.o.forward(&out, t)
    }

    fn convolution(&self, x: &[f32], t: usize, c: &Config) -> Buf {
        let wide = self.pw1.forward(x, t);
        self.convolution_wide(wide, t, c)
    }

    fn convolution_q(&self, q: Quantized, t: usize, c: &Config) -> Buf {
        let wide = self.pw1.forward_quantized(&q, t);
        drop(q);
        self.convolution_wide(wide, t, c)
    }

    fn convolution_wide(&self, wide: Buf, t: usize, c: &Config) -> Buf {
        let d = c.hidden;
        let kernel = c.conv_kernel;
        let rows_per_task = team::balanced_rows(t, d);
        let mut gated = Buf::scratch(t * d);
        team::chunks_mut(&mut gated, rows_per_task * d, |block, chunk| {
            let first = block * rows_per_task;
            for (r, out) in chunk.chunks_exact_mut(d).enumerate() {
                let row = &wide[(first + r) * 2 * d..(first + r + 1) * 2 * d];
                out.copy_from_slice(&row[d..]);
                activation::sigmoid(out);
                mul_slice(out, &row[..d]);
            }
        });
        drop(wide);
        if let Some(spec) = self.pw2.quant_spec() {
            let q = Quantized::from_row_fn(t, d, spec, |row, out| {
                out.fill(0.0);
                time_conv_row(self, &gated, (t, kernel, c.conv_context.0), row, out);
                activation::silu(out);
            });
            drop(gated);
            self.pw2.forward_quantized(&q, t)
        } else {
            // Zero each row inside its worker task (L1d hot) instead of a single-threaded
            // full-buffer `Buf::zeroed`, while keeping adjacent `gated` frames and `dw_by_tap` warm.
            let mut mixed = Buf::scratch(t * d);
            team::chunks_mut(&mut mixed, rows_per_task * d, |block, chunk| {
                let first = block * rows_per_task;
                for (r, out) in chunk.chunks_exact_mut(d).enumerate() {
                    out.fill(0.0);
                    time_conv_row(self, &gated, (t, kernel, c.conv_context.0), first + r, out);
                    activation::silu(out);
                }
            });
            drop(gated);
            self.pw2.forward(&mixed, t)
        }
    }
}

multiversion! {
    fn add_bias_uv(q: &[f32], bias_u: &[f32], bias_v: &[f32], u: &mut [f32], v: &mut [f32]) {
        for ((((u, v), q), bu), bv) in u
            .iter_mut()
            .zip(v.iter_mut())
            .zip(q)
            .zip(bias_u)
            .zip(bias_v)
        {
            *u = q + bu;
            *v = q + bv;
        }
    }
}

multiversion! {
    fn add_pos_scale(row: &mut [f32], position: &[f32], scale: f32) {
        for (value, p) in row.iter_mut().zip(position) {
            *value = (*value + p) * scale;
        }
    }
}

multiversion! {
    fn mul_slice(out: &mut [f32], rhs: &[f32]) {
        for (o, value) in out.iter_mut().zip(rhs) {
            *o *= value;
        }
    }
}

multiversion! {
    /// `out` starts at zero.
    fn time_conv_row(block: &Block, gated: &[f32], t_kernel: (usize, usize, usize), i: usize, out: &mut [f32]) {
        // `pad`: the frames before frame i that tap 0 reads (`conv_context.0`).
        let (t, kernel, pad) = t_kernel;
        let d = out.len();
        for k in 0..kernel {
            let src = i + k;
            if src < pad || src - pad >= t {
                continue;
            }
            let taps = &block.dw_by_tap[k * d..(k + 1) * d];
            for ((o, w), g) in out.iter_mut().zip(taps).zip(&gated[(src - pad) * d..][..d]) {
                *o += w * g;
            }
        }
        match &block.conv_norm {
            ConvNorm::Batch { scale, shift } => {
                for ((o, scale), shift) in out.iter_mut().zip(scale).zip(shift) {
                    *o = *o * scale + shift;
                }
            }
            ConvNorm::Layer { dw_bias, weight, bias } => {
                out.iter_mut().zip(dw_bias).for_each(|(o, b)| *o += b);
                let mean = out.iter().sum::<f32>() / d as f32;
                let var = out.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
                let inv = 1.0 / (var + LAYER_NORM_EPS).sqrt();
                for ((o, w), b) in out.iter_mut().zip(weight).zip(bias) {
                    *o = (*o - mean) * inv * w + b;
                }
            }
        }
    }
}

/// Frames of one tile of the persistent encoder.
const STRIP: usize = 96;
/// The most output columns of one unit of a product that a tile holds.
const MAX_UNIT: usize = 32;
/// The most values of one scale group that a tile holds.
const MAX_GROUP: usize = 128;

/// The kernel of a projection that the persistent encoder runs.
#[derive(Clone, Copy)]
enum QKernel<'a> {
    Ternary(&'a Ternary),
    Int8(&'a Int8, Option<&'a [f32]>),
    Float(&'a Dense),
}

/// The form of a product's input: f32 for float weights.
#[derive(Clone, Copy)]
enum Form {
    Quant(QuantSpec),
    Float,
}

impl Form {
    /// The scale group, 1 for floats.
    fn group(self) -> usize {
        match self {
            Self::Quant(spec) => spec.group,
            Self::Float => 1,
        }
    }
}

/// The input rows of a product.
#[derive(Clone, Copy)]
enum Input<'a> {
    Quant(QuantRef<'a>),
    Float(&'a [f32]),
}

/// A projection as the persistent encoder runs it: the kernel, the form of
/// the input that it takes, the output columns of one unit, and
/// the count of units.
#[derive(Clone, Copy)]
struct QLayer<'a> {
    kernel: QKernel<'a>,
    form: Form,
    unit: usize,
    units: usize,
}

impl<'a> QLayer<'a> {
    /// `None` for float weights, and for a unit wider than a tile.
    fn of(linear: &'a Linear) -> Option<Self> {
        let spec = linear.quant_spec()?;
        let (kernel, unit, units) = match linear {
            Linear::Ternary(layer) => (QKernel::Ternary(layer), layer.unit_rows(), layer.units()),
            Linear::Dense(layer) => {
                let (int8, bias) = layer.as_int8()?;
                (QKernel::Int8(int8, bias), int8.unit_rows(), int8.units())
            }
        };
        (unit <= MAX_UNIT).then_some(Self {
            kernel,
            form: Form::Quant(spec),
            unit,
            units,
        })
    }

    /// `of`, or a float layer: a GGUF file keeps the pointwise convolutions as
    /// f16, and Parakeet Unified ran one product at a time for them.
    fn of_any(linear: &'a Linear) -> Option<Self> {
        const UNIT: usize = 32;
        if let Some(layer) = Self::of(linear) {
            return Some(layer);
        }
        let Linear::Dense(layer) = linear else {
            return None;
        };
        let fits = layer.supports_persistent_cpu()
            && layer.quant_spec().is_none()
            && layer.as_int8().is_none()
            && layer.out_features.is_multiple_of(UNIT);
        fits.then_some(Self {
            kernel: QKernel::Float(layer),
            form: Form::Float,
            unit: UNIT,
            units: layer.out_features / UNIT,
        })
    }

    fn cut_rows(&self) -> usize {
        match self.kernel {
            QKernel::Ternary(_) => Ternary::CUT_ROWS,
            QKernel::Int8(..) | QKernel::Float(_) => Int8::CUT_ROWS,
        }
    }

    /// The product of `units` for `frames` into `out`, whose first value is
    /// frame `frames.start` and column `col_base`.
    ///
    /// # Safety
    /// As for `Ternary::forward_q_units_tiled` and `Int8::forward_q_units_tiled`.
    unsafe fn tiled(
        &self,
        input: Input<'_>,
        units: std::ops::Range<usize>,
        frames: std::ops::Range<usize>,
        out: *mut f32,
        out_stride: usize,
        col_base: usize,
    ) {
        let first = frames.start;
        match (self.kernel, input) {
            (QKernel::Ternary(layer), Input::Quant(q)) => {
                layer.forward_q_units_tiled(q, units, frames, out, out_stride, first, col_base);
            }
            (QKernel::Int8(layer, bias), Input::Quant(q)) => {
                layer.forward_q_units_tiled(
                    q, units, frames, bias, out, out_stride, first, col_base,
                );
            }
            (QKernel::Float(layer), Input::Float(x)) => {
                let cols = units.start * self.unit..units.end * self.unit;
                assert!(cols.start == col_base && cols.len() == out_stride);
                let x = &x[first * layer.in_features..frames.end * layer.in_features];
                layer.forward_cols_panel_into(x, frames.len(), cols, out);
            }
            _ => unreachable!("the input has the form of the layer"),
        }
    }

    /// `x = weights.0 * x + weights.1 * product` for the columns of `units`.
    ///
    /// # Safety
    /// As for the `forward_q_units_residual_weighted` of the two kernels.
    unsafe fn add_to(
        &self,
        input: Input<'_>,
        units: std::ops::Range<usize>,
        frames: std::ops::Range<usize>,
        weights: (f32, f32),
        x: *mut f32,
        x_stride: usize,
    ) {
        match (self.kernel, input) {
            (QKernel::Ternary(layer), Input::Quant(q)) => {
                layer.forward_q_units_residual_weighted(q, units, frames, weights, x, x_stride);
            }
            (QKernel::Int8(layer, bias), Input::Quant(q)) => {
                layer.forward_q_units_residual_weighted(
                    q, units, frames, bias, weights, x, x_stride,
                );
            }
            (QKernel::Float(layer), Input::Float(input)) => {
                layer.add_cols_weighted(input, self.unit, units, frames, weights, x, x_stride);
            }
            _ => unreachable!("the input has the form of the layer"),
        }
    }
}

/// One block as the persistent encoder runs it.
struct QBlock<'a> {
    ff1: (QLayer<'a>, QLayer<'a>),
    qkv: QLayer<'a>,
    o: QLayer<'a>,
    pw1: QLayer<'a>,
    pw2: QLayer<'a>,
    ff2: (QLayer<'a>, QLayer<'a>),
    rel_k: &'a Linear,
    rel_cache: &'a RelCache,
    bias_u: &'a [f32],
    bias_v: &'a [f32],
}

impl<'a> QBlock<'a> {
    /// `None` for a block with rotary positions or a float layer outside the
    /// convolution, or when a
    /// shape does not divide into the tiles of the persistent encoder.
    fn of(block: &'a Block, c: &Config) -> Option<Self> {
        let Positions::Relative {
            rel_k,
            rel_cache,
            bias_u,
            bias_v,
        } = &block.positions
        else {
            return None;
        };
        let q = Self {
            ff1: (QLayer::of(&block.ff1.0)?, QLayer::of(&block.ff1.1)?),
            qkv: QLayer::of(&block.qkv)?,
            o: QLayer::of(&block.o)?,
            pw1: QLayer::of_any(&block.pw1)?,
            pw2: QLayer::of_any(&block.pw2)?,
            ff2: (QLayer::of(&block.ff2.0)?, QLayer::of(&block.ff2.1)?),
            rel_k,
            rel_cache,
            bias_u,
            bias_v,
        };
        let hd = c.hidden / c.heads;
        // A feed-forward tile is one scale group of `down`, in whole units of `up`.
        let tiles = |(up, down): &(QLayer, QLayer)| {
            let group = down.form.group();
            group <= MAX_GROUP && c.ff.is_multiple_of(group) && group.is_multiple_of(up.unit)
        };
        let fits = tiles(&q.ff1)
            && tiles(&q.ff2)
            && hd.is_multiple_of(q.qkv.unit)
            && c.hidden.is_multiple_of(q.qkv.unit)
            && hd.is_multiple_of(q.o.form.group())
            && c.hidden.is_multiple_of(q.pw1.unit);
        fits.then_some(q)
    }
}

/// What follows the output norm of a block.
#[derive(Clone, Copy)]
enum After<'a> {
    /// The next block: its first norm, and the form of the input of its
    /// first product.
    Block(&'a Norm, Form),
    /// The end of the encoder, with its output norm when the model has one.
    Encoder(Option<&'a Norm>),
}

/// What the phases of one persistent encoder run share. Between two barriers
/// every participant runs the same phase; a phase writes ranges that its
/// tasks own (the rows of `Worker::range`, or the pieces of `team::Shares`)
/// and reads what earlier phases wrote.
struct Run<'a> {
    c: &'a Config,
    t: usize,
    /// The residual stream, `[t][d]`.
    x: team::SendPtr<f32>,
    /// Q as `[head][frame][hd]` for the attention, then the gated input of
    /// the convolution as `[frame][d]`.
    q_or_gated: team::SendPtr<f32>,
    /// K as `[head][frame][hd]`, then V transposed as `[head][hd][frame]`.
    keys: team::SendPtr<f32>,
    /// The input of the next product, `[t][d]`, for float weights.
    f_d: team::SendPtr<f32>,
    /// The quantized input of the next product: `d` values a row, or `ff`.
    q_d: QuantSlab<'a>,
    q_ff: QuantSlab<'a>,
}

/// The phases. Safety of each: call it from every participant of one
/// `team::persistent_run`, between the same two barriers, with the buffers
/// of `Run` alive.
impl<'a> Run<'a> {
    /// The columns from `at` on of input row `r` of the next product.
    #[inline(always)]
    unsafe fn put(&self, form: Form, values: &[f32], r: usize, at: usize) {
        let d = self.c.hidden;
        match form {
            Form::Quant(spec) => self.q_d.put(spec, values, r, d, at),
            Form::Float => self
                .f_d
                .slice_mut(r * d + at, values.len())
                .copy_from_slice(values),
        }
    }

    /// The input that the phase before wrote with `put`.
    unsafe fn input(&self, form: Form) -> Input<'a> {
        let (t, d) = (self.t, self.c.hidden);
        match form {
            Form::Quant(spec) => Input::Quant(self.q_d.view(t, d, spec.group)),
            Form::Float => Input::Float(self.f_d.slice(0, t * d)),
        }
    }

    /// The input of the next product gets the rows of `x` after `norm`.
    unsafe fn norm_quant(&self, w: &team::Worker<'_>, norm: &Norm, form: Form, row: &mut [f32]) {
        let d = self.c.hidden;
        for r in w.range(self.t) {
            norm.apply_row(self.x.slice(r * d, d), row);
            self.put(form, row, r, 0);
        }
    }

    /// `q_ff` gets `silu(up(q_d))`, quantized for `down`: one scale group of
    /// `down` at a time, in strips of frames.
    unsafe fn silu_quant(
        &self,
        shares: team::Shares<'_>,
        (up, down): (QLayer<'_>, QLayer<'_>),
        tile: &mut [f32],
    ) {
        let (t, ff) = (self.t, self.c.ff);
        let q_in = self.input(up.form);
        let Form::Quant(down) = down.form else {
            unreachable!("`QBlock::of` takes no float feed-forward");
        };
        let group = down.group;
        let ff_groups = ff / group;
        let units = group / up.unit;
        for (g, cut) in shares.pieces(ff_groups, t, up.cut_rows()) {
            let first = g * units;
            for f0 in cut.clone().step_by(STRIP) {
                let frames = f0..(f0 + STRIP).min(cut.end);
                up.tiled(
                    q_in,
                    first..first + units,
                    frames.clone(),
                    tile.as_mut_ptr(),
                    group,
                    first * up.unit,
                );
                for (frame, row) in frames.zip(tile.chunks_exact_mut(group)) {
                    activation::silu(row);
                    self.q_ff.put_group(down, row, frame, ff_groups, g);
                }
            }
        }
    }

    /// `x = weights.0 * x + weights.1 * layer(q)`, a unit of output columns
    /// at a time.
    unsafe fn add_product(
        &self,
        shares: team::Shares<'_>,
        layer: QLayer<'_>,
        q: Input<'_>,
        weights: (f32, f32),
    ) {
        for (unit, frames) in shares.pieces(layer.units, self.t, layer.cut_rows()) {
            layer.add_to(
                q,
                unit..unit + 1,
                frames,
                weights,
                self.x.as_mut_ptr(),
                self.c.hidden,
            );
        }
    }

    /// Q and K of `qkv(q_d)` by head, and V by head with its frames along a
    /// row, so the attention reads each without a copy.
    unsafe fn qkv_by_head(&self, shares: team::Shares<'_>, qkv: QLayer<'_>, tile: &mut [f32]) {
        let (t, d) = (self.t, self.c.hidden);
        let hd = d / self.c.heads;
        let q_in = self.input(qkv.form);
        let unit = qkv.unit;
        let units = d / unit;
        for u in shares.tasks(3 * units) {
            let col = (u % units) * unit;
            let (h, e) = (col / hd, col % hd);
            let part = u / units;
            if part < 2 {
                let out = if part == 0 {
                    self.q_or_gated
                } else {
                    self.keys
                };
                let at = out.as_mut_ptr().add(h * t * hd + e);
                qkv.tiled(q_in, u..u + 1, 0..t, at, hd, u * unit);
                continue;
            }
            let v_head = t * d + h * hd * t;
            for f0 in (0..t).step_by(STRIP) {
                let frames = f0..(f0 + STRIP).min(t);
                let len = frames.len();
                qkv.tiled(q_in, u..u + 1, frames, tile.as_mut_ptr(), unit, u * unit);
                for column in 0..unit {
                    let dst = self.keys.slice_mut(v_head + (e + column) * t + f0, len);
                    for (local, slot) in dst.iter_mut().enumerate() {
                        *slot = tile[local * unit + column];
                    }
                }
            }
        }
    }

    /// `q_d` gets the relative-position attention of each head, quantized
    /// for `o`: `ATTENTION_ROWS` queries of one head at a time.
    unsafe fn attention_quant(
        &self,
        shares: team::Shares<'_>,
        q: &QBlock<'_>,
        positions: &RelRows,
    ) {
        let c = self.c;
        let (t, d, heads) = (self.t, c.hidden, c.heads);
        let hd = d / heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let chunk = ATTENTION_ROWS.min(t);
        let chunks = t.div_ceil(chunk);
        SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            for task in shares.tasks(heads * chunks) {
                let (h, first) = (task / chunks, (task % chunks) * chunk);
                let rows = first..(first + chunk).min(t);
                let m = rows.len();
                let q_head = self.q_or_gated.slice(h * t * hd, t * hd);
                let k_head = self.keys.slice(h * t * hd, t * hd);
                let v_t_head = self.keys.slice(t * d + h * hd * t, hd * t);
                let width = t + m - 1;
                let band_first = positions.first(t) + t - rows.end;
                let band = &positions.head(h, hd)[band_first * hd..][..width * hd];
                let (bias_u, bias_v) = (&q.bias_u[h * hd..][..hd], &q.bias_v[h * hd..][..hd]);
                let need = m * (3 * hd + t + width);
                if scratch.len() < need {
                    scratch.resize(need, 0.0);
                }
                let (qu, rest) = scratch.split_at_mut(m * hd);
                let (qv, rest) = rest.split_at_mut(m * hd);
                let (scores, rest) = rest.split_at_mut(m * t);
                let (shifted, rest) = rest.split_at_mut(m * width);
                let head_out = &mut rest[..m * hd];
                for ((u_row, v_row), i) in qu
                    .chunks_exact_mut(hd)
                    .zip(qv.chunks_exact_mut(hd))
                    .zip(rows.clone())
                {
                    add_bias_uv(&q_head[i * hd..][..hd], bias_u, bias_v, u_row, v_row);
                }
                fgemm::matmul_into(qu, m, hd, k_head, t, scores);
                fgemm::matmul_into(qv, m, hd, band, width, shifted);
                for (row, i) in scores.chunks_exact_mut(t).zip(rows.clone()) {
                    let local = i - rows.start;
                    let position = &shifted[local * width + (rows.end - 1 - i)..][..t];
                    add_pos_scale(row, position, scale);
                    let keys = c.attention.keys(i, t);
                    row[..keys.start].fill(f32::NEG_INFINITY);
                    row[keys.end..].fill(f32::NEG_INFINITY);
                }
                softmax_rows(scores, t, |_| t);
                fgemm::matmul_into(scores, m, t, v_t_head, hd, head_out);
                for (part, i) in head_out.chunks_exact(hd).zip(rows) {
                    self.put(q.o.form, part, i, h * hd);
                }
            }
        });
    }

    /// `q_or_gated` gets the gated input of the convolution: the first half
    /// of `pw1(q_d)` times the sigmoid of the second.
    unsafe fn glu(
        &self,
        shares: team::Shares<'_>,
        pw1: QLayer<'_>,
        (a, b): (&mut [f32], &mut [f32]),
    ) {
        let (t, d) = (self.t, self.c.hidden);
        let q_in = self.input(pw1.form);
        let unit = pw1.unit;
        let units = d / unit;
        for (u, cut) in shares.pieces(units, t, pw1.cut_rows()) {
            for f0 in cut.clone().step_by(STRIP) {
                let frames = f0..(f0 + STRIP).min(cut.end);
                let n = frames.len() * unit;
                pw1.tiled(
                    q_in,
                    u..u + 1,
                    frames.clone(),
                    a.as_mut_ptr(),
                    unit,
                    u * unit,
                );
                let second = units + u;
                pw1.tiled(
                    q_in,
                    second..second + 1,
                    frames.clone(),
                    b.as_mut_ptr(),
                    unit,
                    second * unit,
                );
                activation::sigmoid(&mut b[..n]);
                mul_slice(&mut b[..n], &a[..n]);
                for (frame, gated) in frames.zip(b[..n].chunks_exact(unit)) {
                    self.q_or_gated
                        .slice_mut(frame * d + u * unit, unit)
                        .copy_from_slice(gated);
                }
            }
        }
    }

    /// `q_d` gets the depthwise convolution over time of the gated rows with
    /// its norm and SiLU, quantized for `pw2`.
    unsafe fn conv_quant(&self, w: &team::Worker<'_>, block: &Block, pw2: Form, row: &mut [f32]) {
        let (t, d) = (self.t, self.c.hidden);
        let gated = self.q_or_gated.slice(0, t * d);
        for r in w.range(t) {
            row.fill(0.0);
            time_conv_row(
                block,
                gated,
                (t, self.c.conv_kernel, self.c.conv_context.0),
                r,
                row,
            );
            activation::silu(row);
            self.put(pw2, row, r, 0);
        }
    }

    /// `x` gets its rows after `norm`. Before another block, the same pass
    /// gives `q_d` the input of that block's first product.
    unsafe fn norm_out(
        &self,
        w: &team::Worker<'_>,
        norm: &Norm,
        after: After<'_>,
        (row, row2): (&mut [f32], &mut [f32]),
    ) {
        let d = self.c.hidden;
        for r in w.range(self.t) {
            let xr = self.x.slice_mut(r * d, d);
            norm.apply_row(xr, row);
            match after {
                After::Block(norm_ff1, form) => {
                    xr.copy_from_slice(row);
                    norm_ff1.apply_row(row, row2);
                    self.put(form, row2, r, 0);
                }
                After::Encoder(Some(out_norm)) => out_norm.apply_row(row, xr),
                After::Encoder(None) => xr.copy_from_slice(row),
            }
        }
    }
}

enum Positions {
    Relative {
        rel_k: Linear,
        /// `rel_k` applied to the position table, kept between takes.
        rel_cache: RelCache,
        bias_u: Vec<f32>,
        bias_v: Vec<f32>,
    },
    /// The values' projection is apart: it reads the input unrotated.
    RotaryInput { rotary: Rotary, v: Linear },
    /// q, k, and v stacked; q and k rotated after the projection.
    Rotary { rotary: Rotary },
}

/// The conv module's norm after the depthwise conv.
enum ConvNorm {
    /// Batch norm with its statistics (and the conv bias) folded in.
    Batch { scale: Vec<f32>, shift: Vec<f32> },
    /// Layer norm over the channels of a frame, after the conv bias.
    Layer {
        dw_bias: Vec<f32>,
        weight: Vec<f32>,
        bias: Vec<f32>,
    },
}

const LAYER_NORM_EPS: f32 = 1e-5;

/// NeMo's speaker kernel at the input of layer 0 (`SpeakerKernelMixin`),
/// for one speaker: `x += W3 relu(W0 x + b0) + b3`, then the background
/// kernel of a zero input, a constant row.
struct SpeakerKernel {
    up: Dense,
    down: Dense,
    background: Vec<f32>,
}

impl SpeakerKernel {
    fn load(t: &Tensors, c: &Config) -> Result<Option<Self>, String> {
        if !c.speaker_kernel {
            return Ok(None);
        }
        let d = c.hidden;
        let p = format!("{}encoder", c.prefix);
        let up = Dense::load_cpu(t, &[(&format!("{p}.spk_kernel.0.0"), d)], d)?;
        let down = Dense::load_cpu(t, &[(&format!("{p}.spk_kernel.0.3"), d)], d)?;
        let mut hidden = t.f32_len(&format!("{p}.bg_spk_kernel.0.0.bias"), d)?;
        hidden.iter_mut().for_each(|v| *v = v.max(0.0));
        let background = Dense::load_cpu(t, &[(&format!("{p}.bg_spk_kernel.0.3"), d)], d)?
            .forward(&hidden, 1)
            .to_vec();
        Ok(Some(Self {
            up,
            down,
            background,
        }))
    }

    fn apply(&self, x: &mut Buf, t: usize) {
        let mut hidden = self.up.forward(x, t);
        relu(&mut hidden);
        let kernel = self.down.forward(&hidden, t);
        let d = self.background.len();
        team::chunks_mut(x, d, |i, row| {
            for ((o, k), b) in row
                .iter_mut()
                .zip(&kernel[i * d..][..d])
                .zip(&self.background)
            {
                *o += k + b;
            }
        });
    }
}

/// The language prompt's MLP: `W2 relu(W0 [x; one_hot] + b0) + b2`.
struct Prompt {
    config: PromptConfig,
    first: Dense,
    second: Dense,
}

impl Prompt {
    fn load(t: &Tensors, c: &Config) -> Result<Option<Self>, String> {
        let Some(config) = c.prompt.clone() else {
            return Ok(None);
        };
        let (d, hidden) = (c.hidden, config.hidden);
        Ok(Some(Self {
            first: Dense::load_cpu(t, &[("prompt_kernel.0", hidden)], d + config.count)?,
            second: Dense::load_cpu(t, &[("prompt_kernel.2", d)], hidden)?,
            config,
        }))
    }

    fn apply(&self, x: &[f32], t: usize, language: Option<&str>) -> Buf {
        let d = x.len() / t.max(1);
        let count = self.config.count;
        let index = self.config.index(language);
        let mut joined = Buf::zeroed(t * (d + count));
        team::chunks_mut(&mut joined, d + count, |i, row| {
            row[..d].copy_from_slice(&x[i * d..][..d]);
            row[d + index] = 1.0;
        });
        let mut hidden = self.first.forward(&joined, t);
        relu(&mut hidden);
        self.second.forward(&hidden, t)
    }
}

/// Positions every take reaches without growing the cache: 30 s of 80 ms frames.
pub const POSITION_REACH: usize = 375;

/// Projected relative positions for `reach` down to `-reach`, one row each.
/// A row depends only on its position, never on the take's length or on
/// other rows, so one table serves every take up to `reach + 1` frames.
/// The table of the load stays. A longer take builds a table apart, in
/// `grown`, and `release_positions` drops it: about 148 MB for a take over
/// 30 s, and most takes never need it again.
#[derive(Default)]
struct RelCache {
    table: RwLock<Option<Arc<RelRows>>>,
    grown: Arc<GrownRows>,
}

type GrownRows = RwLock<Option<Arc<RelRows>>>;

/// The tables that grew since the last `release_positions`, of every model.
static GROWN: Mutex<Vec<Weak<GrownRows>>> = Mutex::new(Vec::new());

/// Drops the position tables that long takes built. A take that needs one
/// builds it again; a row depends only on its position, so the text stays.
pub(crate) fn release_positions() {
    for grown in GROWN.lock().drain(..).filter_map(|grown| grown.upgrade()) {
        *grown.write() = None;
    }
    *SINES.lock() = None;
}

struct RelRows {
    reach: usize,
    /// Positions `reach` down to `-reach`, per head: `[head][position][hd]`,
    /// so the positions of a block of queries are consecutive rows.
    rows: Store<f32>,
}

impl RelRows {
    /// Head `h`'s rows, one per position.
    fn head(&self, h: usize, hd: usize) -> &[f32] {
        let size = (2 * self.reach + 1) * hd;
        &self.rows[h * size..][..size]
    }

    /// The table column of position t-1, the first of a take of `t` frames.
    fn first(&self, t: usize) -> usize {
        self.reach - (t - 1)
    }
}

impl RelCache {
    /// A table for `t` frames, built first when `t` frames reach past both.
    /// `keep` stores a new table: `Store::weights` at load, `Store::owned`
    /// after.
    fn rows(
        &self,
        t: usize,
        (d, heads): (usize, usize),
        keep: fn(Vec<f32>) -> Store<f32>,
        project: impl Fn(&[f32], usize) -> Buf,
    ) -> Arc<RelRows> {
        let fits = |rows: &&Arc<RelRows>| rows.reach + 1 >= t;
        if let Some(rows) = self.table.read().as_ref().filter(fits) {
            return Arc::clone(rows);
        }
        if let Some(rows) = self.grown.read().as_ref().filter(fits) {
            return Arc::clone(rows);
        }
        // One builder at a time: a second one finds the table of the first.
        let mut table = self.table.write();
        if let Some(rows) = table.as_ref().filter(fits) {
            return Arc::clone(rows);
        }
        if let Some(rows) = self.grown.read().as_ref().filter(fits) {
            return Arc::clone(rows);
        }
        let largest = self
            .grown
            .read()
            .as_ref()
            .or(table.as_ref())
            .map_or(0, |r| r.reach);
        let reach = (t - 1).max(POSITION_REACH).max(2 * largest);
        let rows = Arc::new(RelRows {
            reach,
            rows: keep(project_by_head(reach, (d, heads), project)),
        });
        if table.is_none() {
            *table = Some(Arc::clone(&rows));
        } else {
            *self.grown.write() = Some(Arc::clone(&rows));
            GROWN.lock().push(Arc::downgrade(&self.grown));
        }
        rows
    }
    /// Maps a precomputed position table for `POSITION_REACH` directly from the
    /// active read cache, or projects and stores it under `tag`.
    fn warm_cached(
        &self,
        tag: &str,
        (d, heads): (usize, usize),
        project: impl Fn(&[f32], usize) -> Buf,
    ) {
        let reach = POSITION_REACH;
        let rows = Store::<f32>::mapped(tag, (2 * reach + 1) * d)
            .unwrap_or_else(|| Store::named(tag, project_by_head(reach, (d, heads), project)));
        *self.table.write() = Some(Arc::new(RelRows { reach, rows }));
    }
}

fn project_by_head(
    reach: usize,
    (d, heads): (usize, usize),
    project: impl Fn(&[f32], usize) -> Buf,
) -> Vec<f32> {
    let count = 2 * reach + 1;
    let projected = project(&sines(reach, d), count);
    let hd = d / heads;
    let mut by_head = Buf::scratch(count * d);
    team::chunks_mut(&mut by_head, count * hd, |h, head| {
        for (row, out) in projected.chunks_exact(d).zip(head.chunks_exact_mut(hd)) {
            out.copy_from_slice(&row[h * hd..][..hd]);
        }
    });
    by_head.into_vec()
}

/// The sinusoid table of the last reach and width that a position table
/// asked for. Every layer of a model projects the same table, one after the
/// other: one table for each layer was 23 of 24 builds too many (2 million
/// `sin` and `cos` calls each at the load of a model 1,024 wide).
static SINES: Mutex<Option<Sines>> = Mutex::new(None);

/// A sinusoid table and what it was built for.
struct Sines {
    reach: usize,
    width: usize,
    table: Arc<Vec<f32>>,
}

/// `relative_positions(reach + 1, d)`, from `SINES` when it holds that one.
fn sines(reach: usize, d: usize) -> Arc<Vec<f32>> {
    let mut kept = SINES.lock();
    match kept.as_ref() {
        Some(sines) if (sines.reach, sines.width) == (reach, d) => Arc::clone(&sines.table),
        _ => {
            let table = Arc::new(relative_positions(reach + 1, d));
            *kept = Some(Sines {
                reach,
                width: d,
                table: Arc::clone(&table),
            });
            table
        }
    }
}

/// Sinusoidal table for relative positions t-1 down to -(t-1), sin and cos interleaved.
fn relative_positions(t: usize, d: usize) -> Vec<f32> {
    let rows = 2 * t - 1;
    let inv_freq: Vec<f32> = (0..d / 2)
        .map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / d as f32))
        .collect();
    let mut table = vec![0.0f32; rows * d];
    team::chunks_mut(&mut table, d, |p, row| {
        let position = (t - 1) as f32 - p as f32;
        for (i, freq) in inv_freq.iter().enumerate() {
            let angle = position * freq;
            row[2 * i] = angle.sin();
            row[2 * i + 1] = angle.cos();
        }
    });
    table
}

struct CpuParakeet {
    subsampling: Subsampler,
    blocks: Vec<Block>,
    head: Head,
    /// The speech head some checkpoints carry (Redux: `vad_head.*`).
    vad: Option<VadHead>,
    speaker_kernel: Option<SpeakerKernel>,
    prompt: Option<Prompt>,
    /// LASR's norm after the last block.
    out_norm: Option<Norm>,
}

pub struct Parakeet {
    pub config: Config,
    cpu: OnCpu<CpuParakeet>,
    /// The conformer, when this model was loaded on the GPU.
    #[cfg(feature = "gpu")]
    gpu_encoder: Option<crate::gpu::encoder::Encoder>,
}

/// Speech probability per 80 ms frame from the subsampler output, as
/// Kestrel runs it: a 1x1 conv to 128, SiLU, a width-5 conv, SiLU, a 1x1
/// conv to one logit, sigmoid. The subsampler is local, so this costs a
/// fraction of one encoder layer.
struct VadHead {
    proj: Dense,
    ctx: Dense,
    out: Dense,
}

/// Seconds per subsampled frame of the speech head.
const FRAME_SECONDS: f32 = 0.08;
/// Shorter gaps between speech join; shorter speech does not count.
const MIN_GAP_SECONDS: f32 = 0.1;
const MIN_SPEECH_SECONDS: f32 = 0.1;

impl VadHead {
    const KERNEL: usize = 5;

    fn load(t: &Tensors, c: &Config) -> Result<Option<Self>, String> {
        if !t.has("vad_head.proj.weight") {
            return Ok(None);
        }
        let hidden = 128;
        Ok(Some(Self {
            proj: Dense::load_cpu(t, &[("vad_head.proj", hidden)], c.hidden)?,
            ctx: Dense::load_cpu(t, &[("vad_head.ctx", hidden)], hidden * Self::KERNEL)?,
            out: Dense::load_cpu(t, &[("vad_head.out", 1)], hidden)?,
        }))
    }

    /// Whether `t` subsampled frames hold speech: a run of frames with a
    /// probability of 0.5 or more lasting `MIN_SPEECH_SECONDS`, after gaps
    /// under `MIN_GAP_SECONDS` are bridged (Kestrel's `speech_regions`).
    fn speech(&self, x: &[f32], t: usize) -> bool {
        let mut h = self.proj.forward(x, t);
        activation::silu(&mut h);
        let hidden = self.proj.out_features;
        let cols =
            crate::layers::conv_columns(&h, (t, hidden), (Self::KERNEL, 1, Self::KERNEL / 2), t);
        let mut h = self.ctx.forward(&cols, t);
        activation::silu(&mut h);
        let logits = self.out.forward(&h, t);
        // sigmoid(v) >= 0.5 exactly when v >= 0.
        let speaking: Vec<bool> = logits.iter().map(|v| *v >= 0.0).collect();
        let mut regions: Vec<(usize, usize)> = Vec::new();
        let mut i = 0;
        while i < t {
            if !speaking[i] {
                i += 1;
                continue;
            }
            let start = i;
            while i < t && speaking[i] {
                i += 1;
            }
            match regions.last_mut() {
                Some(last) if (start - last.1) as f32 * FRAME_SECONDS < MIN_GAP_SECONDS => {
                    last.1 = i
                }
                _ => regions.push((start, i)),
            }
        }
        regions
            .iter()
            .any(|(start, end)| (end - start) as f32 * FRAME_SECONDS >= MIN_SPEECH_SECONDS)
    }
}

enum Head {
    /// Transducer (TDT, or RNNT without durations): LSTM prediction
    /// network and joint network.
    Transducer(Box<Transducer>),
    /// One projection to token logits per frame, greedy with repeats merged.
    Ctc(Box<Dense>),
    /// No head: the encoder output is the result.
    Encoder,
}

impl CpuParakeet {
    fn load(t: &Tensors, c: &Config) -> Result<Self, String> {
        let blocks = team::map(c.layers, |index| Block::load(t, c, index))
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        let head = match c.head {
            HeadKind::Ctc => Head::Ctc(Box::new(dense(t, "ctc_head", c.vocab, c.hidden)?)),
            HeadKind::Transducer | HeadKind::Rnnt => {
                Head::Transducer(Box::new(Transducer::load(t, c)?))
            }
            HeadKind::Encoder => Head::Encoder,
        };
        let subsampling = Subsampler::load(t, c)?;
        let vad = VadHead::load(t, c)?;
        Ok(Self {
            subsampling,
            blocks,
            head,
            vad,
            speaker_kernel: SpeakerKernel::load(t, c)?,
            prompt: Prompt::load(t, c)?,
            out_norm: match c.out_norm {
                true => Some(
                    Norm::load(t, &format!("{}encoder.out_norm", c.prefix), c.hidden)?
                        .with_eps(c.norm_eps),
                ),
                false => None,
            },
        })
    }
}

#[cfg(all(
    feature = "gpu",
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
fn load_cuda_fastconformer_tdt(
    t: &Tensors,
    c: &Config,
) -> Result<crate::gpu::encoder::Encoder, String> {
    use crate::gpu::cuda::fastconformer::{CudaEncoder, TdtUpload};
    use crate::gpu::cuda::{CudaGpu, CudaLayer, HostCudaMat};
    use crate::gpu::encoder::{Cfg, LayerUpload, Mat, SubsamplingUpload};

    if !c.cuda_gpu_shape()
        || c.subsampler != SubsamplerKind::Conv2d
        || !matches!(c.head, HeadKind::Transducer | HeadKind::Rnnt)
        || c.group != 0
        || c.speaker_kernel
        || c.prompt.is_some()
        || c.out_norm
    {
        return Err("shape does not match direct CUDA FastConformer+TDT loader".into());
    }
    if t.has("vad_head.proj.weight") {
        return Err("VAD head uses standard loader".into());
    }
    if c.layers > 0
        && t.has(&format!(
            "{}encoder.layers.0.feed_forward1.linear1.qweight",
            c.prefix
        ))
    {
        return Err("ternary FastConformer uses standard loader".into());
    }
    let sub_names = ["layers.3", "layers.6", "linear"]
        .map(|name| format!("{}encoder.subsampling.{name}", c.prefix));
    if sub_names
        .iter()
        .any(|name| t.precision_of(&format!("{name}.weight")) == Precision::Int8)
    {
        return Err("Int8 subsampling stays on CPU".into());
    }
    let gpu = CudaGpu::get()?;
    if !gpu.supports_cooperative_launch()
        || c.decoder_hidden == 0
        || !c.decoder_hidden.is_multiple_of(8)
        || c.decoder_layers > 4
        || c.durations.len() > 16
    {
        return Err("TDT CUDA megakernel unsupported on this device/shape".into());
    }

    let d = c.hidden;
    let kernel = c.conv_kernel;
    struct BlockScalars {
        norms: [Norm; 5],
        bias_u: Vec<f32>,
        bias_v: Vec<f32>,
        dw_by_tap: Vec<f32>,
        conv_norm: ConvNorm,
    }
    // Flatten 2 blocks x 9 matrices = 18 parallel tasks per chunk so all CPU
    // cores run simultaneously while keeping peak host RAM to ~2 blocks (~50 MB).
    const CHUNK: usize = 2;
    let mut scalars = Vec::with_capacity(c.layers);
    let mut layer_mats: Vec<([Mat; 8], Mat)> = Vec::with_capacity(c.layers);
    for base in (0..c.layers).step_by(CHUNK) {
        let count = (c.layers - base).min(CHUNK);
        for j in 0..count {
            let p = format!("{}encoder.layers.{}", c.prefix, base + j);
            let weight = t.f32_len(&format!("{p}.conv.norm.weight"), d)?;
            let bias = t.f32_len(&format!("{p}.conv.norm.bias"), d)?;
            let dw_bias = if t.has(&format!("{p}.conv.depthwise_conv.bias")) {
                t.f32_len(&format!("{p}.conv.depthwise_conv.bias"), d)?
            } else {
                vec![0.0; d]
            };
            let conv_norm = match c.conv_norm {
                ConvNormKind::Batch => {
                    let mean = t.f32_len(&format!("{p}.conv.norm.running_mean"), d)?;
                    let var = t.f32_len(&format!("{p}.conv.norm.running_var"), d)?;
                    let (scale, shift) = folded_batch_norm(&weight, &bias, &mean, &var, &dw_bias);
                    ConvNorm::Batch { scale, shift }
                }
                ConvNormKind::Layer => ConvNorm::Layer {
                    dw_bias,
                    weight,
                    bias,
                },
            };
            let norms = [
                Norm::load(t, &format!("{p}.norm_feed_forward1"), d)?.with_eps(c.norm_eps),
                Norm::load(t, &format!("{p}.norm_self_att"), d)?.with_eps(c.norm_eps),
                Norm::load(t, &format!("{p}.norm_conv"), d)?.with_eps(c.norm_eps),
                Norm::load(t, &format!("{p}.norm_feed_forward2"), d)?.with_eps(c.norm_eps),
                Norm::load(t, &format!("{p}.norm_out"), d)?.with_eps(c.norm_eps),
            ];
            let bias_u = t.f32_len(&format!("{p}.self_attn.bias_u"), d)?;
            let bias_v = t.f32_len(&format!("{p}.self_attn.bias_v"), d)?;
            let dw = t.f32_len(&format!("{p}.conv.depthwise_conv.weight"), d * kernel)?;
            let dw_by_tap: Vec<f32> = (0..kernel * d)
                .map(|i| dw[(i % d) * kernel + i / d])
                .collect();
            scalars.push(BlockScalars {
                norms,
                bias_u,
                bias_v,
                dw_by_tap,
                conv_norm,
            });
        }
        let loaded = team::map(count * 9, |task| {
            let p = format!("{}encoder.layers.{}", c.prefix, base + task / 9);
            match task % 9 {
                0 => HostCudaMat::load(t, &[(&format!("{p}.feed_forward1.linear1"), c.ff)], d),
                1 => HostCudaMat::load(t, &[(&format!("{p}.feed_forward1.linear2"), d)], c.ff),
                2 => HostCudaMat::load(
                    t,
                    &[
                        (&format!("{p}.self_attn.q_proj"), d),
                        (&format!("{p}.self_attn.k_proj"), d),
                        (&format!("{p}.self_attn.v_proj"), d),
                    ],
                    d,
                ),
                3 => HostCudaMat::load(t, &[(&format!("{p}.self_attn.o_proj"), d)], d),
                4 => HostCudaMat::load(t, &[(&format!("{p}.conv.pointwise_conv1"), 2 * d)], d),
                5 => HostCudaMat::load(t, &[(&format!("{p}.conv.pointwise_conv2"), d)], d),
                6 => HostCudaMat::load(t, &[(&format!("{p}.feed_forward2.linear1"), c.ff)], d),
                7 => HostCudaMat::load(t, &[(&format!("{p}.feed_forward2.linear2"), d)], c.ff),
                _ => HostCudaMat::load(t, &[(&format!("{p}.self_attn.relative_k_proj"), d)], d),
            }
        });
        let mut iter = loaded.into_iter();
        for _ in 0..count {
            let m0 = iter.next().unwrap()?;
            let m1 = iter.next().unwrap()?;
            let m2 = iter.next().unwrap()?;
            let m3 = iter.next().unwrap()?;
            let m4 = iter.next().unwrap()?;
            let m5 = iter.next().unwrap()?;
            let m6 = iter.next().unwrap()?;
            let m7 = iter.next().unwrap()?;
            let rel_k = iter.next().unwrap()?;
            layer_mats.push((
                [
                    Mat::from_cuda(m0.upload()?),
                    Mat::from_cuda(m1.upload()?),
                    Mat::from_cuda(m2.upload()?),
                    Mat::from_cuda(m3.upload()?),
                    Mat::from_cuda(m4.upload()?),
                    Mat::from_cuda(m5.upload()?),
                    Mat::from_cuda(m6.upload()?),
                    Mat::from_cuda(m7.upload()?),
                ],
                Mat::from_cuda(rel_k.upload()?),
            ));
        }
    }

    let uploads = scalars
        .iter()
        .zip(layer_mats)
        .map(|(s, (mats, rel_k))| {
            let norms = [
                (s.norms[0].weight(), s.norms[0].bias()),
                (s.norms[1].weight(), s.norms[1].bias()),
                (s.norms[2].weight(), s.norms[2].bias()),
                (s.norms[3].weight(), s.norms[3].bias()),
                (s.norms[4].weight(), s.norms[4].bias()),
            ];
            let (bn_scale, bn_shift, conv_dw_bias) = match &s.conv_norm {
                ConvNorm::Batch { scale, shift } => (scale.as_slice(), shift.as_slice(), None),
                ConvNorm::Layer {
                    dw_bias,
                    weight,
                    bias,
                } => (weight.as_slice(), bias.as_slice(), Some(dw_bias.as_slice())),
            };
            LayerUpload {
                norms,
                mats: mats.into(),
                rel_k,
                bias_u: &s.bias_u,
                bias_v: &s.bias_v,
                dw: &s.dw_by_tap,
                bn_scale,
                bn_shift,
                conv_dw_bias,
            }
        })
        .collect();
    let sine = relative_positions(GPU_REACH + 1, d);
    let mut cuda = CudaEncoder::build(
        Cfg {
            d: u32::try_from(d).map_err(|_| "hidden size does not fit".to_string())?,
            f: u32::try_from(c.ff).map_err(|_| "feed-forward size does not fit".to_string())?,
            heads: u32::try_from(c.heads).map_err(|_| "head count does not fit".to_string())?,
            kernel: u32::try_from(kernel).map_err(|_| "conv kernel does not fit".to_string())?,
            input_scale: c.input_scale,
            min_reach: POSITION_REACH as u32,
            ff_w1: c.ff_residual.1,
            conv_w1: c.conv_residual.1,
            norm_eps: c.norm_eps,
            attn_chunk: match c.attention {
                Attention::Chunked { chunk, .. } => {
                    u32::try_from(chunk).map_err(|_| "attention chunk does not fit".to_string())?
                }
                _ => 0,
            },
            attn_left_chunks: match c.attention {
                Attention::Chunked { left_chunks, .. } => u32::try_from(left_chunks)
                    .map_err(|_| "attention left_chunks does not fit".to_string())?,
                _ => 0,
            },
            conv_pad: u32::try_from(c.conv_context.0)
                .map_err(|_| "conv pad does not fit".to_string())?,
        },
        uploads,
        &sine,
        GPU_REACH as u32,
    )?;
    drop(scalars);
    drop(sine);

    // Attach GPU Conv2d subsampling directly from tensors.
    let ch = c.sub_channels;
    let pad = if c.causal_subsampling { 2 } else { 1 };
    let bins = out_len(out_len(out_len(c.mels, pad), pad), pad);
    let read_conv = |index: usize| -> Result<(Vec<f32>, Vec<f32>), String> {
        let w = t.f32_len(
            &format!("{}encoder.subsampling.layers.{index}.weight", c.prefix),
            ch * 9,
        )?;
        let b = t.f32_len(
            &format!("{}encoder.subsampling.layers.{index}.bias", c.prefix),
            ch,
        )?;
        Ok(((0..9 * ch).map(|i| w[(i % ch) * 9 + i / ch]).collect(), b))
    };
    let conv0 = read_conv(0)?;
    let dw1 = read_conv(2)?;
    let dw2 = read_conv(5)?;
    let read_sub_dense =
        |name: &str, out: usize, inp: usize| -> Result<(Vec<f32>, Vec<f32>), String> {
            let wname = format!("{name}.weight");
            let len = out * inp;
            let prec = t.precision_of(&wname);
            let weights = if prec == Precision::Q8_0 && inp.is_multiple_of(32) {
                t.q8_0(&wname, len)?.to_f32()
            } else if prec == Precision::F16 {
                t.f16_bits(&wname, len)?
                    .into_iter()
                    .map(crate::cpu::tensors::f16_to_f32)
                    .collect()
            } else {
                t.f32_len(&wname, len)?
            };
            let bname = format!("{name}.bias");
            let bias = if t.has(&bname) {
                t.f32_len(&bname, out)?
            } else {
                vec![0.0; out]
            };
            Ok((weights, bias))
        };
    let pw1 = read_sub_dense(&sub_names[0], ch, ch)?;
    let pw2 = read_sub_dense(&sub_names[1], ch, ch)?;
    let linear = read_sub_dense(&sub_names[2], d, ch * bins)?;
    cuda.attach(SubsamplingUpload {
        pad,
        mels: c.mels,
        conv: [&conv0, &dw1, &dw2],
        dense: [pw1, pw2, linear],
    })?;

    // Attach GPU TDT/RNNT greedy decoder directly from tensors.
    let dh = c.decoder_hidden;
    let enc_proj_w = t.f16_bits("encoder_projector.weight", dh * d)?;
    let enc_proj_b = if t.has("encoder_projector.bias") {
        Some(t.f32_len("encoder_projector.bias", dh)?)
    } else {
        None
    };
    let enc_proj = CudaLayer::f16_bits(dh, d, &enc_proj_w, enc_proj_b.as_deref())?;
    let embed_f32 = t.f32_len("decoder.embedding.weight", c.vocab * dh)?;
    let mut lstm_storage = Vec::with_capacity(c.decoder_layers);
    for l in 0..c.decoder_layers {
        let b_ih = t.f32_len(&format!("decoder.lstm.bias_ih_l{l}"), 4 * dh)?;
        let hh_bias = format!("decoder.lstm.bias_hh_l{l}");
        let bias: Vec<f32> = if t.has(&hh_bias) {
            let b_hh = t.f32_len(&hh_bias, 4 * dh)?;
            b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect()
        } else {
            b_ih
        };
        let w_ih = t.f16_bits(&format!("decoder.lstm.weight_ih_l{l}"), 4 * dh * dh)?;
        let w_hh = t.f16_bits(&format!("decoder.lstm.weight_hh_l{l}"), 4 * dh * dh)?;
        let mut joined = Vec::with_capacity(4 * dh * 2 * dh);
        for r in 0..4 * dh {
            joined.extend_from_slice(&w_ih[r * dh..(r + 1) * dh]);
            joined.extend_from_slice(&w_hh[r * dh..(r + 1) * dh]);
        }
        lstm_storage.push((joined, bias));
    }
    let dec_proj_w = t.f16_bits("decoder.decoder_projector.weight", dh * dh)?;
    let dec_proj_b = t.f32_len("decoder.decoder_projector.bias", dh)?;
    let joint_n = c.vocab + c.durations.len();
    let joint_w = t.f16_bits("joint.head.weight", joint_n * dh)?;
    let joint_b = t.f32_len("joint.head.bias", joint_n)?;
    let lstm_refs: Vec<(&[u16], &[f32])> = lstm_storage
        .iter()
        .map(|(w, b)| (w.as_slice(), b.as_slice()))
        .collect();
    cuda.attach_tdt(TdtUpload {
        enc_proj,
        embed_f32,
        lstm: lstm_refs,
        dec_proj: (&dec_proj_w, &dec_proj_b),
        joint: (&joint_w, &joint_b),
        dh,
        vocab: c.vocab,
        blank: c.blank,
        durations: c.durations.clone(),
        max_symbols: c.max_symbols,
        start_zero: c.start_zero,
    })?;

    Ok(crate::gpu::encoder::Encoder::from_cuda(cuda))
}

#[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
fn load_wgpu_fastconformer_tdt(
    t: &Tensors,
    c: &Config,
) -> Result<crate::gpu::encoder::Encoder, String> {
    use crate::gpu::encoder::{
        Cfg, Encoder, HostWgpuMat, LayerUpload, Mat, SubsamplingUpload, WgpuTdtUpload,
    };
    use crate::gpu::{Gpu, Layer, Upload};

    if !c.gpu_shape()
        || c.subsampler != SubsamplerKind::Conv2d
        || !matches!(c.head, HeadKind::Transducer | HeadKind::Rnnt)
        || c.group != 0
        || c.speaker_kernel
        || c.prompt.is_some()
        || c.out_norm
    {
        return Err("shape does not match direct wgpu FastConformer+TDT loader".into());
    }
    if t.has("vad_head.proj.weight") {
        return Err("VAD head uses standard loader".into());
    }
    if c.layers > 0
        && t.has(&format!(
            "{}encoder.layers.0.feed_forward1.linear1.qweight",
            c.prefix
        ))
    {
        return Err("ternary FastConformer uses standard loader".into());
    }
    let sub_names = ["layers.3", "layers.6", "linear"]
        .map(|name| format!("{}encoder.subsampling.{name}", c.prefix));
    if sub_names
        .iter()
        .any(|name| t.precision_of(&format!("{name}.weight")) == Precision::Int8)
    {
        return Err("Int8 subsampling stays on CPU".into());
    }
    if c.decoder_hidden == 0
        || c.decoder_hidden > 1024
        || !c.decoder_hidden.is_multiple_of(8)
        || c.decoder_layers == 0
        || c.decoder_layers > 4
        || c.durations.len() > 16
    {
        return Err("TDT wgpu decoder shape unsupported".into());
    }
    let gpu = Gpu::get()?;
    let supports_int8 = gpu.supports_int8();

    let d = c.hidden;
    let kernel = c.conv_kernel;
    struct BlockScalars {
        norms: [Norm; 5],
        bias_u: Vec<f32>,
        bias_v: Vec<f32>,
        dw_by_tap: Vec<f32>,
        bn_scale: Vec<f32>,
        bn_shift: Vec<f32>,
    }
    const CHUNK: usize = 2;
    let mut scalars = Vec::with_capacity(c.layers);
    let mut layer_mats: Vec<([Mat; 8], Mat)> = Vec::with_capacity(c.layers);
    for base in (0..c.layers).step_by(CHUNK) {
        let count = (c.layers - base).min(CHUNK);
        for j in 0..count {
            let p = format!("{}encoder.layers.{}", c.prefix, base + j);
            let weight = t.f32_len(&format!("{p}.conv.norm.weight"), d)?;
            let bias = t.f32_len(&format!("{p}.conv.norm.bias"), d)?;
            let dw_bias = if t.has(&format!("{p}.conv.depthwise_conv.bias")) {
                t.f32_len(&format!("{p}.conv.depthwise_conv.bias"), d)?
            } else {
                vec![0.0; d]
            };
            let mean = t.f32_len(&format!("{p}.conv.norm.running_mean"), d)?;
            let var = t.f32_len(&format!("{p}.conv.norm.running_var"), d)?;
            let (bn_scale, bn_shift) = folded_batch_norm(&weight, &bias, &mean, &var, &dw_bias);
            let norms = [
                Norm::load(t, &format!("{p}.norm_feed_forward1"), d)?.with_eps(c.norm_eps),
                Norm::load(t, &format!("{p}.norm_self_att"), d)?.with_eps(c.norm_eps),
                Norm::load(t, &format!("{p}.norm_conv"), d)?.with_eps(c.norm_eps),
                Norm::load(t, &format!("{p}.norm_feed_forward2"), d)?.with_eps(c.norm_eps),
                Norm::load(t, &format!("{p}.norm_out"), d)?.with_eps(c.norm_eps),
            ];
            let bias_u = t.f32_len(&format!("{p}.self_attn.bias_u"), d)?;
            let bias_v = t.f32_len(&format!("{p}.self_attn.bias_v"), d)?;
            let dw = t.f32_len(&format!("{p}.conv.depthwise_conv.weight"), d * kernel)?;
            let dw_by_tap: Vec<f32> = (0..kernel * d)
                .map(|i| dw[(i % d) * kernel + i / d])
                .collect();
            scalars.push(BlockScalars {
                norms,
                bias_u,
                bias_v,
                dw_by_tap,
                bn_scale,
                bn_shift,
            });
        }
        let loaded = team::map(count * 9, |task| {
            let p = format!("{}encoder.layers.{}", c.prefix, base + task / 9);
            match task % 9 {
                0 => HostWgpuMat::load(
                    t,
                    &[(&format!("{p}.feed_forward1.linear1"), c.ff)],
                    d,
                    supports_int8,
                ),
                1 => HostWgpuMat::load(
                    t,
                    &[(&format!("{p}.feed_forward1.linear2"), d)],
                    c.ff,
                    supports_int8,
                ),
                2 => HostWgpuMat::load(
                    t,
                    &[
                        (&format!("{p}.self_attn.q_proj"), d),
                        (&format!("{p}.self_attn.k_proj"), d),
                        (&format!("{p}.self_attn.v_proj"), d),
                    ],
                    d,
                    supports_int8,
                ),
                3 => HostWgpuMat::load(
                    t,
                    &[(&format!("{p}.self_attn.o_proj"), d)],
                    d,
                    supports_int8,
                ),
                4 => HostWgpuMat::load(
                    t,
                    &[(&format!("{p}.conv.pointwise_conv1"), 2 * d)],
                    d,
                    supports_int8,
                ),
                5 => HostWgpuMat::load(
                    t,
                    &[(&format!("{p}.conv.pointwise_conv2"), d)],
                    d,
                    supports_int8,
                ),
                6 => HostWgpuMat::load(
                    t,
                    &[(&format!("{p}.feed_forward2.linear1"), c.ff)],
                    d,
                    supports_int8,
                ),
                7 => HostWgpuMat::load(
                    t,
                    &[(&format!("{p}.feed_forward2.linear2"), d)],
                    c.ff,
                    supports_int8,
                ),
                _ => HostWgpuMat::load(
                    t,
                    &[(&format!("{p}.self_attn.relative_k_proj"), d)],
                    d,
                    supports_int8,
                ),
            }
        });
        let mut iter = loaded.into_iter();
        for _ in 0..count {
            let m0 = iter.next().unwrap()?;
            let m1 = iter.next().unwrap()?;
            let m2 = iter.next().unwrap()?;
            let m3 = iter.next().unwrap()?;
            let m4 = iter.next().unwrap()?;
            let m5 = iter.next().unwrap()?;
            let m6 = iter.next().unwrap()?;
            let m7 = iter.next().unwrap()?;
            let rel_k = iter.next().unwrap()?;
            layer_mats.push((
                [
                    m0.upload()?,
                    m1.upload()?,
                    m2.upload()?,
                    m3.upload()?,
                    m4.upload()?,
                    m5.upload()?,
                    m6.upload()?,
                    m7.upload()?,
                ],
                rel_k.upload()?,
            ));
        }
    }

    let uploads = scalars
        .iter()
        .zip(layer_mats)
        .map(|(s, (mats, rel_k))| LayerUpload {
            norms: [
                (s.norms[0].weight(), s.norms[0].bias()),
                (s.norms[1].weight(), s.norms[1].bias()),
                (s.norms[2].weight(), s.norms[2].bias()),
                (s.norms[3].weight(), s.norms[3].bias()),
                (s.norms[4].weight(), s.norms[4].bias()),
            ],
            mats: mats.into(),
            rel_k,
            bias_u: &s.bias_u,
            bias_v: &s.bias_v,
            dw: &s.dw_by_tap,
            bn_scale: &s.bn_scale,
            bn_shift: &s.bn_shift,
            conv_dw_bias: None,
        })
        .collect();
    let sine = relative_positions(GPU_REACH + 1, d);
    let mut encoder = Encoder::build(
        Cfg {
            d: u32::try_from(d).map_err(|_| "hidden size does not fit".to_string())?,
            f: u32::try_from(c.ff).map_err(|_| "feed-forward size does not fit".to_string())?,
            heads: u32::try_from(c.heads).map_err(|_| "head count does not fit".to_string())?,
            kernel: u32::try_from(kernel).map_err(|_| "conv kernel does not fit".to_string())?,
            input_scale: c.input_scale,
            min_reach: POSITION_REACH as u32,
            ff_w1: c.ff_residual.1,
            conv_w1: c.conv_residual.1,
            norm_eps: c.norm_eps,
            attn_chunk: 0,
            attn_left_chunks: 0,
            conv_pad: u32::try_from(c.conv_context.0)
                .map_err(|_| "conv pad does not fit".to_string())?,
        },
        uploads,
        &sine,
        GPU_REACH as u32,
    )?;
    drop(scalars);
    drop(sine);

    let ch = c.sub_channels;
    let pad = if c.causal_subsampling { 2 } else { 1 };
    let bins = out_len(out_len(out_len(c.mels, pad), pad), pad);
    let read_conv = |index: usize| -> Result<(Vec<f32>, Vec<f32>), String> {
        let w = t.f32_len(
            &format!("{}encoder.subsampling.layers.{index}.weight", c.prefix),
            ch * 9,
        )?;
        let b = t.f32_len(
            &format!("{}encoder.subsampling.layers.{index}.bias", c.prefix),
            ch,
        )?;
        Ok(((0..9 * ch).map(|i| w[(i % ch) * 9 + i / ch]).collect(), b))
    };
    let conv0 = read_conv(0)?;
    let dw1 = read_conv(2)?;
    let dw2 = read_conv(5)?;
    let read_sub_dense =
        |name: &str, out: usize, inp: usize| -> Result<(Vec<f32>, Vec<f32>), String> {
            let wname = format!("{name}.weight");
            let len = out * inp;
            let prec = t.precision_of(&wname);
            let weights = if prec == Precision::Q8_0 && inp.is_multiple_of(32) {
                t.q8_0(&wname, len)?.to_f32()
            } else if prec == Precision::F16 {
                t.f16_bits(&wname, len)?
                    .into_iter()
                    .map(crate::cpu::tensors::f16_to_f32)
                    .collect()
            } else {
                t.f32_len(&wname, len)?
            };
            let bname = format!("{name}.bias");
            let bias = if t.has(&bname) {
                t.f32_len(&bname, out)?
            } else {
                vec![0.0; out]
            };
            Ok((weights, bias))
        };
    let pw1 = read_sub_dense(&sub_names[0], ch, ch)?;
    let pw2 = read_sub_dense(&sub_names[1], ch, ch)?;
    let linear = read_sub_dense(&sub_names[2], d, ch * bins)?;
    encoder.attach_wgpu_subsampling(SubsamplingUpload {
        pad,
        mels: c.mels,
        conv: [&conv0, &dw1, &dw2],
        dense: [pw1, pw2, linear],
    })?;

    let dh = c.decoder_hidden;
    let enc_proj_w = t.f16_bits("encoder_projector.weight", dh * d)?;
    let enc_proj_b = if t.has("encoder_projector.bias") {
        Some(t.f32_len("encoder_projector.bias", dh)?)
    } else {
        None
    };
    let enc_proj_layer =
        Layer::f16_bits(dh, d, &enc_proj_w, enc_proj_b.as_deref(), Upload::AtLoad)?;
    let enc_proj = Mat::from_layer(&enc_proj_layer);
    let embed_f32 = t.f32_len("decoder.embedding.weight", c.vocab * dh)?;
    let mut lstm_storage = Vec::with_capacity(c.decoder_layers);
    for l in 0..c.decoder_layers {
        let b_ih = t.f32_len(&format!("decoder.lstm.bias_ih_l{l}"), 4 * dh)?;
        let hh_bias = format!("decoder.lstm.bias_hh_l{l}");
        let bias: Vec<f32> = if t.has(&hh_bias) {
            let b_hh = t.f32_len(&hh_bias, 4 * dh)?;
            b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect()
        } else {
            b_ih
        };
        let w_ih = t.f16_bits(&format!("decoder.lstm.weight_ih_l{l}"), 4 * dh * dh)?;
        let w_hh = t.f16_bits(&format!("decoder.lstm.weight_hh_l{l}"), 4 * dh * dh)?;
        let mut joined = Vec::with_capacity(4 * dh * 2 * dh);
        for r in 0..4 * dh {
            joined.extend_from_slice(&w_ih[r * dh..(r + 1) * dh]);
            joined.extend_from_slice(&w_hh[r * dh..(r + 1) * dh]);
        }
        lstm_storage.push((joined, bias));
    }
    let dec_proj_w = t.f16_bits("decoder.decoder_projector.weight", dh * dh)?;
    let dec_proj_b = t.f32_len("decoder.decoder_projector.bias", dh)?;
    let joint_n = c.vocab + c.durations.len();
    let joint_w = t.f16_bits("joint.head.weight", joint_n * dh)?;
    let joint_b = t.f32_len("joint.head.bias", joint_n)?;
    let lstm_refs: Vec<(&[u16], &[f32])> = lstm_storage
        .iter()
        .map(|(w, b)| (w.as_slice(), b.as_slice()))
        .collect();
    encoder.attach_wgpu_tdt(WgpuTdtUpload {
        enc_proj,
        embed_f32,
        lstm: lstm_refs,
        dec_proj: (&dec_proj_w, &dec_proj_b),
        joint: (&joint_w, &joint_b),
        dh,
        vocab: c.vocab,
        blank: c.blank,
        durations: c.durations.clone(),
        max_symbols: c.max_symbols,
        start_zero: c.start_zero,
    })?;
    Ok(encoder)
}

impl Parakeet {
    pub fn load_from_files(
        files: &Files,
        config: Config,
        precision: Precision,
        device: crate::Device,
    ) -> Result<Self, String> {
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if device == crate::Device::Gpu
            && crate::gpu::is_cuda_active()
            && config.cuda_gpu_shape()
            && config.subsampler == SubsamplerKind::Conv2d
            && matches!(config.head, HeadKind::Transducer | HeadKind::Rnnt)
            && config.group == 0
            && !config.speaker_kernel
            && config.prompt.is_none()
            && !config.out_norm
        {
            let ct = files.tensors(precision, crate::Device::Cpu)?;
            match load_cuda_fastconformer_tdt(&ct, &config) {
                Ok(encoder) => {
                    drop(ct);
                    return Ok(Self {
                        config,
                        cpu: OnCpu::later(files, precision),
                        gpu_encoder: Some(encoder),
                    });
                }
                Err(error) => {
                    crate::gpu::log_fallback(&error);
                }
            }
        }
        #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
        if device == crate::Device::Gpu
            && !crate::gpu::is_cuda_active()
            && config.gpu_shape()
            && config.subsampler == SubsamplerKind::Conv2d
            && matches!(config.head, HeadKind::Transducer | HeadKind::Rnnt)
            && config.group == 0
            && !config.speaker_kernel
            && config.prompt.is_none()
            && !config.out_norm
        {
            let ct = files.tensors(precision, crate::Device::Cpu)?;
            match load_wgpu_fastconformer_tdt(&ct, &config) {
                Ok(encoder) => {
                    drop(ct);
                    return Ok(Self {
                        config,
                        cpu: OnCpu::later(files, precision),
                        gpu_encoder: Some(encoder),
                    });
                }
                Err(error) => {
                    crate::gpu::log_fallback(&error);
                }
            }
        }
        let tensors = files.tensors(precision, device)?;
        Self::load(&tensors, config)
    }

    pub fn load(t: &Tensors, config: Config) -> Result<Self, String> {
        let c = &config;
        let cpu_model = CpuParakeet::load(t, c)?;
        #[cfg(feature = "gpu")]
        let gpu_ok = t.device() == crate::Device::Gpu
            && if crate::gpu::is_cuda_active() {
                c.cuda_gpu_shape()
            } else {
                c.gpu_shape()
            };
        #[cfg(feature = "gpu")]
        let gpu_encoder = if t.device() == crate::Device::Gpu && !gpu_ok {
            crate::gpu::log_fallback(
                "this encoder shape (masked attention, a causal conv, a layer-norm conv) runs on the CPU",
            );
            None
        } else if t.device() == crate::Device::Gpu {
            match gpu_encoder(&cpu_model.blocks, c) {
                Ok(encoder) => Some(encoder),
                Err(error) => {
                    crate::gpu::log_fallback(&error);
                    None
                }
            }
        } else {
            None
        };
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        let gpu_encoder = gpu_encoder.map(|mut encoder| {
            if let Some(cuda) = encoder.cuda_mut() {
                if let Subsampler::Conv2d(sub) = &cpu_model.subsampling {
                    if let Err(err) = sub.attach(cuda, t, c) {
                        crate::gpu::log_fallback(&err);
                    }
                }
                if !c.speaker_kernel && c.prompt.is_none() && !c.out_norm {
                    if let Head::Transducer(tr) = &cpu_model.head {
                        if let Err(err) = tr.attach_cuda(cuda, t, c) {
                            crate::gpu::log_fallback(&err);
                        }
                    }
                }
            }
            encoder
        });
        Ok(Self {
            config,
            cpu: OnCpu::ready(cpu_model),
            #[cfg(feature = "gpu")]
            gpu_encoder,
        })
    }

    fn cpu(&self) -> &CpuParakeet {
        self.cpu.get(|files, precision| {
            let tensors = files.tensors(precision, crate::Device::Cpu)?;
            CpuParakeet::load(&tensors, &self.config)
        })
    }
}

/// Frames the first GPU position table fits. About 20.4 s of audio.
#[cfg(feature = "gpu")]
const GPU_REACH: usize = 255;

/// Shorter takes stay on the CPU. The GPU tile does not fill the device.
#[cfg(feature = "gpu")]
const GPU_MIN_FRAMES: usize = 48;

/// Keeps products on the CPU until dropped.
#[cfg(feature = "gpu")]
struct HostProducts(bool);

#[cfg(feature = "gpu")]
impl HostProducts {
    fn new() -> Self {
        Self(crate::gpu::use_host_products(true))
    }
}

#[cfg(feature = "gpu")]
impl Drop for HostProducts {
    fn drop(&mut self) {
        crate::gpu::use_host_products(self.0);
    }
}

#[cfg(feature = "gpu")]
fn gpu_mat(linear: &Linear) -> Result<crate::gpu::encoder::Mat, String> {
    let mat = match linear {
        Linear::Ternary(layer) => layer.gpu_layer().map(crate::gpu::encoder::Mat::from_layer),
        Linear::Dense(layer) => layer.gpu_mat(),
    };
    mat.ok_or_else(|| "encoder layer has no GPU weights".to_string())
}

#[cfg(feature = "gpu")]
fn gpu_encoder(blocks: &[Block], c: &Config) -> Result<crate::gpu::encoder::Encoder, String> {
    let mut layers = Vec::with_capacity(blocks.len());
    for block in blocks {
        let norms = [
            (block.norm_ff1.weight(), block.norm_ff1.bias()),
            (block.norm_att.weight(), block.norm_att.bias()),
            (block.norm_conv.weight(), block.norm_conv.bias()),
            (block.norm_ff2.weight(), block.norm_ff2.bias()),
            (block.norm_out.weight(), block.norm_out.bias()),
        ];
        let (rel_k, bias_u, bias_v) = match &block.positions {
            Positions::Relative {
                rel_k,
                bias_u,
                bias_v,
                ..
            } => (gpu_mat(rel_k)?, bias_u.as_slice(), bias_v.as_slice()),
            Positions::RotaryInput { .. } | Positions::Rotary { .. } => {
                return Err("rotary attention runs on the CPU".into())
            }
        };
        // The Metal encoder has only the batch norm.
        #[cfg_attr(target_vendor = "apple", allow(unused_variables))]
        let (bn_scale, bn_shift, conv_dw_bias) = match &block.conv_norm {
            ConvNorm::Batch { scale, shift } => (scale.as_slice(), shift.as_slice(), None),
            ConvNorm::Layer {
                dw_bias,
                weight,
                bias,
            } if crate::gpu::is_cuda_active() => {
                (weight.as_slice(), bias.as_slice(), Some(dw_bias.as_slice()))
            }
            ConvNorm::Layer { .. } => return Err("a layer-norm conv runs on the CPU".into()),
        };
        layers.push(crate::gpu::encoder::LayerUpload {
            norms,
            mats: vec![
                gpu_mat(&block.ff1.0)?,
                gpu_mat(&block.ff1.1)?,
                gpu_mat(&block.qkv)?,
                gpu_mat(&block.o)?,
                gpu_mat(&block.pw1)?,
                gpu_mat(&block.pw2)?,
                gpu_mat(&block.ff2.0)?,
                gpu_mat(&block.ff2.1)?,
            ],
            rel_k,
            bias_u,
            bias_v,
            dw: &block.dw_by_tap,
            bn_scale,
            bn_shift,
            #[cfg(not(target_vendor = "apple"))]
            conv_dw_bias,
        });
    }
    let sine = relative_positions(GPU_REACH + 1, c.hidden);
    crate::gpu::encoder::Encoder::build(
        crate::gpu::encoder::Cfg {
            d: u32::try_from(c.hidden).map_err(|_| "hidden size does not fit".to_string())?,
            f: u32::try_from(c.ff).map_err(|_| "feed-forward size does not fit".to_string())?,
            heads: u32::try_from(c.heads).map_err(|_| "head count does not fit".to_string())?,
            kernel: u32::try_from(c.conv_kernel)
                .map_err(|_| "conv kernel does not fit".to_string())?,
            input_scale: c.input_scale,
            min_reach: POSITION_REACH as u32,
            ff_w1: c.ff_residual.1,
            conv_w1: c.conv_residual.1,
            norm_eps: c.norm_eps,
            #[cfg(not(target_vendor = "apple"))]
            attn_chunk: match c.attention {
                Attention::Chunked { chunk, .. } => {
                    u32::try_from(chunk).map_err(|_| "attention chunk does not fit".to_string())?
                }
                _ => 0,
            },
            #[cfg(not(target_vendor = "apple"))]
            attn_left_chunks: match c.attention {
                Attention::Chunked { left_chunks, .. } => u32::try_from(left_chunks)
                    .map_err(|_| "attention left_chunks does not fit".to_string())?,
                _ => 0,
            },
            #[cfg(not(target_vendor = "apple"))]
            conv_pad: u32::try_from(c.conv_context.0)
                .map_err(|_| "conv pad does not fit".to_string())?,
        },
        layers,
        &sine,
        GPU_REACH as u32,
    )
}

impl Parakeet {
    /// Runs the CUDA encoder and gives `consume` its output in GPU memory:
    /// the stream, the address, and the count of frames. `None` without a CUDA
    /// encoder or after an error, for the CPU path.
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub fn try_encode_features_with<R>(
        &self,
        features: &[f32],
        frames: usize,
        consume: impl FnOnce(*mut std::ffi::c_void, u64, usize) -> Result<R, String>,
    ) -> Option<R> {
        let encoder = self.gpu_encoder.as_ref()?.cuda()?;
        crate::gpu::try_run(|| {
            encoder.encode_features_with(
                features,
                frames,
                self.config.mels,
                |reach| relative_positions(reach + 1, self.config.hidden),
                consume,
            )
        })?
    }

    /// True when this model loaded a resident GPU conformer encoder.
    pub fn has_gpu_encoder(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.gpu_encoder.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    fn cuda_features(
        &self,
        features: &[f32],
        frames: usize,
        check: Option<crate::gpu::cuda::fastconformer::SubsampleCheck<'_>>,
    ) -> Option<Option<(Buf, usize)>> {
        let encoder = self.gpu_encoder.as_ref()?.cuda()?;
        let t = encoder.output_frames(frames)?;
        if t < 16 {
            return None;
        }
        crate::gpu::try_run(|| {
            encoder.encode_features(
                features,
                frames,
                self.config.mels,
                |reach| relative_positions(reach + 1, self.config.hidden),
                check,
            )
        })
        .map(|encoded| encoded.map(|x| (x, t)))
    }

    #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
    fn wgpu_features(&self, features: &[f32], frames: usize) -> Option<(Buf, usize)> {
        let encoder = self.gpu_encoder.as_ref()?;
        if !encoder.has_wgpu_subsampling() {
            return None;
        }
        let t = encoder.wgpu_output_frames(frames)?;
        let loaded_cpu = self.cpu.loaded();
        if t == 0 || (loaded_cpu.is_some() && t < GPU_MIN_FRAMES) {
            return None;
        }
        crate::gpu::try_run(|| {
            encoder.encode_features_wgpu(features, frames, self.config.mels, |reach| {
                relative_positions(reach + 1, self.config.hidden)
            })
        })
    }

    /// Runs GPU subsampling, Conformer encoder, `encoder_projector`, and the
    /// resident GPU TDT greedy decoder end-to-end on VRAM when attached and
    /// no CPU-only hooks (dictionary, speaker kernel, prompt, out_norm) apply.
    /// `while_running` runs on the CPU while the GPU works; its value comes with
    /// the tokens.
    #[allow(unused_variables, clippy::type_complexity)]
    pub fn try_encode_and_decode_tdt_with<R>(
        &self,
        features: &[f32],
        frames: usize,
        banned: &[usize],
        cancel: Option<&Cancel>,
        while_running: impl FnOnce() -> R,
    ) -> Option<((Vec<usize>, Vec<usize>), Option<R>)> {
        if cancel.is_some_and(Cancel::is_cancelled) {
            return Some(((Vec::new(), Vec::new()), None));
        }
        #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
        {
            if self.config.speaker_kernel || self.config.prompt.is_some() || self.config.out_norm {
                return None;
            }
            let encoder = self.gpu_encoder.as_ref()?;
            #[cfg(all(target_pointer_width = "64", any(windows, unix)))]
            if let Some(cuda) = encoder.cuda() {
                if !cuda.has_tdt() {
                    return None;
                }
                let t = cuda.output_frames(frames)?;
                let loaded_cpu = self.cpu.loaded();
                if t == 0 || (loaded_cpu.is_some() && t < 16) {
                    return None;
                }
                let vad = loaded_cpu.and_then(|cpu| cpu.vad.as_ref());
                let guard = |subsampled: &[f32], sub_t: usize| {
                    !cancel.is_some_and(Cancel::is_cancelled)
                        && vad.is_none_or(|vad| vad.speech(subsampled, sub_t))
                };
                let check: Option<crate::gpu::cuda::fastconformer::SubsampleCheck<'_>> =
                    if vad.is_some() { Some(&guard) } else { None };
                let (result, overlap) = crate::gpu::try_run(|| {
                    cuda.encode_and_decode_tdt_with(
                        features,
                        frames,
                        self.config.mels,
                        |reach| relative_positions(reach + 1, self.config.hidden),
                        check,
                        banned,
                        while_running,
                    )
                })?;
                if cancel.is_some_and(Cancel::is_cancelled) {
                    return Some(((Vec::new(), Vec::new()), None));
                }
                return Some((result.unwrap_or_default(), overlap));
            }
            if encoder.has_wgpu_tdt() {
                let loaded_cpu = self.cpu.loaded();
                if loaded_cpu.is_some_and(|cpu| cpu.vad.is_some()) {
                    return None;
                }
                let t = encoder.wgpu_output_frames(frames)?;
                if t == 0 || (loaded_cpu.is_some() && t < GPU_MIN_FRAMES) {
                    return None;
                }
                let (result, overlap) = crate::gpu::try_run(|| {
                    encoder.encode_and_decode_tdt_wgpu(
                        features,
                        frames,
                        self.config.mels,
                        |reach| relative_positions(reach + 1, self.config.hidden),
                        banned,
                        while_running,
                    )
                })?;
                if cancel.is_some_and(Cancel::is_cancelled) {
                    return Some(((Vec::new(), Vec::new()), None));
                }
                return Some((result, Some(overlap)));
            }
            None
        }
        #[cfg(not(all(feature = "gpu", not(target_vendor = "apple"))))]
        None
    }

    /// Encoder output after the 24 blocks: `frames x hidden`.
    pub fn encode(&self, features: &[f32], frames: usize) -> (Buf, usize) {
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if let Some(Some(result)) = self.cuda_features(features, frames, None) {
            return result;
        }
        #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
        if let Some(result) = self.wgpu_features(features, frames) {
            return result;
        }
        let cpu = self.cpu();
        let (x, t) = cpu.subsampling.forward(features, frames, self.config.mels);
        self.encode_subsampled(cpu, x, t, None)
    }

    /// `encode`, or `None` when the model's speech head finds no speech
    /// (a model without one always encodes). After `cancel` the output is
    /// not valid: the caller must look at the flag.
    pub fn encode_speech(
        &self,
        features: &[f32],
        frames: usize,
        cancel: Option<&Cancel>,
    ) -> Option<(Buf, usize)> {
        if cancel.is_some_and(Cancel::is_cancelled) {
            return None;
        }
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        {
            let loaded_cpu = self.cpu.loaded();
            let vad = loaded_cpu.and_then(|cpu| cpu.vad.as_ref());
            let guard = |subsampled: &[f32], t: usize| {
                !cancel.is_some_and(Cancel::is_cancelled)
                    && vad.is_none_or(|vad| vad.speech(subsampled, t))
            };
            let check: Option<crate::gpu::cuda::fastconformer::SubsampleCheck<'_>> =
                if vad.is_some() { Some(&guard) } else { None };
            if let Some(result) = self.cuda_features(features, frames, check) {
                return result;
            }
        }
        #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
        {
            let loaded_cpu = self.cpu.loaded();
            if loaded_cpu.is_none_or(|cpu| cpu.vad.is_none()) {
                if let Some(result) = self.wgpu_features(features, frames) {
                    return Some(result);
                }
            }
        }
        let cpu = self.cpu();
        let (x, t) = cpu.subsampling.forward(features, frames, self.config.mels);
        // A take too short for one frame of this subsampler holds no speech.
        if t == 0
            || cancel.is_some_and(Cancel::is_cancelled)
            || cpu.vad.as_ref().is_some_and(|vad| !vad.speech(&x, t))
        {
            return None;
        }
        Some(self.encode_subsampled(cpu, x, t, cancel))
    }

    fn encode_subsampled(
        &self,
        cpu: &CpuParakeet,
        mut x: Buf,
        t: usize,
        cancel: Option<&Cancel>,
    ) -> (Buf, usize) {
        // No frames: the attention has no rows to split into tasks.
        if t == 0 {
            return (x, 0);
        }
        // A GPU result returns before the speaker kernel, cancel, and out_norm below.
        // `Encoder::record` does not run those steps. `gpu_shape` keeps them off.
        #[cfg(feature = "gpu")]
        if let Some(encoder) = self
            .gpu_encoder
            .as_ref()
            .filter(|_| t >= GPU_MIN_FRAMES || (t >= 16 && crate::gpu::is_cuda_active()))
        {
            let d = self.config.hidden;
            let positions = |reach| relative_positions(reach + 1, d);
            if let Some(encoded) = crate::gpu::try_run(|| encoder.encode(&x, t, positions)) {
                return (encoded, t);
            }
        }
        // A short take, or a GPU failure, uses the CPU products.
        #[cfg(feature = "gpu")]
        let _host = HostProducts::new();
        let c = &self.config;
        if c.input_scale != 1.0 {
            let scale = c.input_scale;
            team::chunks_mut(&mut x, c.hidden, |_, row| {
                row.iter_mut().for_each(|v| *v *= scale)
            });
        }
        if let Some(kernel) = &cpu.speaker_kernel {
            kernel.apply(&mut x, t);
        }
        if let Some(blocks) = self.persistent_blocks(cpu) {
            self.encode_persistent(cpu, &blocks, &mut x, t, cancel);
            return (x, t);
        }
        for block in &cpu.blocks {
            if cancel.is_some_and(Cancel::is_cancelled) {
                break;
            }
            block.forward(&mut x, t, c);
        }
        // A take that grew the position tables is done with their sinusoid table.
        *SINES.lock() = None;
        if let Some(norm) = &cpu.out_norm {
            x = norm.apply(&x, c.hidden);
        }
        (x, t)
    }

    /// The blocks as `encode_persistent` runs them. `None` (rotary positions,
    /// a float layer, or `TRIT_CPU_MEGA=0`) runs each block one product at a
    /// time.
    fn persistent_blocks<'a>(&self, cpu: &'a CpuParakeet) -> Option<Vec<QBlock<'a>>> {
        let c = &self.config;
        let usable = team::persistent_enabled()
            && !cpu.blocks.is_empty()
            && c.hidden != 0
            && c.heads != 0
            && c.hidden.is_multiple_of(c.heads);
        if !usable {
            return None;
        }
        cpu.blocks.iter().map(|b| QBlock::of(b, c)).collect()
    }

    /// The blocks in one `team::persistent_run`, with the text of
    /// `Block::forward` on the bench clips. A product writes the quantized
    /// input of the next product in tiles, a residual goes straight into
    /// `x`, and the output norm of a block gives the input of the next one in
    /// the same pass. A barrier takes the place of a job for each product,
    /// so the phases can reuse buffers between products.
    fn encode_persistent(
        &self,
        cpu: &CpuParakeet,
        blocks: &[QBlock<'_>],
        x: &mut Buf,
        t: usize,
        cancel: Option<&Cancel>,
    ) {
        let c = &self.config;
        let (d, ff, heads) = (c.hidden, c.ff, c.heads);
        assert_eq!(x.len(), t * d);
        let cancelled = || cancel.is_some_and(Cancel::is_cancelled);

        // The position rows of every block, before the run: a block that
        // has to build them starts a job of the team.
        let mut rel_tables: Vec<Arc<RelRows>> = Vec::with_capacity(blocks.len());
        for q in blocks {
            if cancelled() {
                *SINES.lock() = None;
                return;
            }
            rel_tables.push(
                q.rel_cache
                    .rows(t, (d, heads), Store::owned, |table, rows| {
                        q.rel_k.forward(table, rows)
                    }),
            );
        }
        *SINES.lock() = None;

        let (mut min_d_group, mut min_ff_group) = (d, ff);
        for q in blocks {
            for layer in [q.ff1.0, q.qkv, q.o, q.pw1, q.pw2, q.ff2.0] {
                if let Form::Quant(spec) = layer.form {
                    min_d_group = min_d_group.min(spec.group);
                }
            }
            for layer in [q.ff1.1, q.ff2.1] {
                min_ff_group = min_ff_group.min(layer.form.group());
            }
        }
        // One set of buffers for all blocks.
        let mut q_or_gated = Buf::scratch(t * d);
        let mut keys = Buf::scratch(2 * t * d);
        let float = |q: &QBlock| [q.pw1, q.pw2].iter().any(|l| matches!(l.form, Form::Float));
        let mut f_d = Buf::scratch(if blocks.iter().any(float) { t * d } else { 0 });
        let mut q_d = Quantized::workspace(t, d, d / min_d_group);
        let mut q_ff = Quantized::workspace(t, ff, ff / min_ff_group);
        let homes = team::Homes::new();
        let run = Run {
            c,
            t,
            x: team::SendPtr::new(x),
            q_or_gated: team::SendPtr::new(&mut q_or_gated),
            keys: team::SendPtr::new(&mut keys),
            f_d: team::SendPtr::new(&mut f_d),
            q_d: q_d.slab(),
            q_ff: q_ff.slab(),
        };

        team::persistent_run(|w| {
            PERSISTENT_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let need = 2 * d + STRIP * MAX_GROUP + 2 * STRIP * MAX_UNIT;
                if scratch.len() < need {
                    scratch.resize(need, 0.0);
                }
                let (row, rest) = scratch.split_at_mut(d);
                let (row2, rest) = rest.split_at_mut(d);
                let (group_tile, rest) = rest.split_at_mut(STRIP * MAX_GROUP);
                let (a, b) = rest.split_at_mut(STRIP * MAX_UNIT);
                macro_rules! barrier {
                    () => {
                        if !w.barrier() {
                            return;
                        }
                    };
                }
                // One phase, its barrier, and in a profile build its wall time.
                macro_rules! phase {
                    ($stage:ident, $work:expr) => {{
                        let _span =
                            (w.rank() == 0).then(|| crate::prof::span(crate::prof::Stage::$stage));
                        $work;
                        barrier!();
                    }};
                }
                let phase = std::cell::Cell::new(0);
                let d_rows = |layer: QLayer<'_>| {
                    // SAFETY: the phase that reads the view comes after the barrier
                    // that ends the phase which wrote `q_d`.
                    unsafe { run.input(layer.form) }
                };
                let ff_rows = |layer: QLayer<'_>| {
                    // SAFETY: as for `d_rows`, for `q_ff`.
                    unsafe { Input::Quant(run.q_ff.view(t, ff, layer.form.group())) }
                };
                // SAFETY: every participant runs these phases in this order with a
                // barrier after each (see `Run`), and the buffers outlive the run.
                unsafe {
                    run.norm_quant(w, &cpu.blocks[0].norm_ff1, blocks[0].ff1.0.form, row);
                    if w.rank() == 0 && cancelled() {
                        w.abort();
                    }
                    barrier!();
                    for (l, (block, q)) in cpu.blocks.iter().zip(blocks).enumerate() {
                        let following = cpu.blocks.get(l + 1).zip(blocks.get(l + 1));
                        let work = || homes.phase(w, &phase);

                        // x = ff_residual(x, FF1(norm_ff1(x)))
                        phase!(PhaseFeed, run.silu_quant(work(), q.ff1, group_tile));
                        phase!(
                            PhaseOutput,
                            run.add_product(work(), q.ff1.1, ff_rows(q.ff1.1), c.ff_residual)
                        );

                        // x += Attention(norm_att(x))
                        phase!(
                            PhaseNorm,
                            run.norm_quant(w, &block.norm_att, q.qkv.form, row)
                        );
                        phase!(PhaseProject, run.qkv_by_head(work(), q.qkv, a));
                        phase!(PhaseAttend, run.attention_quant(work(), q, &rel_tables[l]));
                        phase!(
                            PhaseOutput,
                            run.add_product(work(), q.o, d_rows(q.o), (1.0, 1.0))
                        );

                        // x = conv_residual(x, Conv(norm_conv(x)))
                        phase!(
                            PhaseNorm,
                            run.norm_quant(w, &block.norm_conv, q.pw1.form, row)
                        );
                        phase!(PhaseGate, run.glu(work(), q.pw1, (&mut *a, &mut *b)));
                        phase!(PhaseConv, run.conv_quant(w, block, q.pw2.form, row));
                        phase!(
                            PhaseOutput,
                            run.add_product(work(), q.pw2, d_rows(q.pw2), c.conv_residual)
                        );

                        // x = ff_residual(x, FF2(norm_ff2(x)))
                        phase!(
                            PhaseNorm,
                            run.norm_quant(w, &block.norm_ff2, q.ff2.0.form, row)
                        );
                        phase!(PhaseFeed, run.silu_quant(work(), q.ff2, group_tile));
                        phase!(
                            PhaseOutput,
                            run.add_product(work(), q.ff2.1, ff_rows(q.ff2.1), c.ff_residual)
                        );

                        // x = norm_out(x), and the input of the next block
                        let after = match following {
                            Some((block, q)) => After::Block(&block.norm_ff1, q.ff1.0.form),
                            None => After::Encoder(cpu.out_norm.as_ref()),
                        };
                        run.norm_out(w, &block.norm_out, after, (&mut *row, &mut *row2));
                        if following.is_some() {
                            if w.rank() == 0 && cancelled() {
                                w.abort();
                            }
                            barrier!();
                        }
                    }
                }
            });
        });
    }

    /// The encoder output with language `code`'s prompt, for a
    /// prompt-conditioned model (else unchanged): `None` or a code the
    /// model does not list lets it find the language.
    pub fn prompted(&self, encoded: Buf, t: usize, code: Option<&str>) -> Buf {
        if self.config.prompt.is_none() {
            return encoded;
        }
        match &self.cpu().prompt {
            Some(prompt) => prompt.apply(&encoded, t, code),
            None => encoded,
        }
    }

    /// Fills every layer's position table up front, so the first take does not wait.
    pub fn warm_positions(&self) {
        let Some(cpu) = self.cpu.loaded() else {
            return;
        };
        // Project these rows on the CPU. The GPU product changes the sum order.
        #[cfg(feature = "gpu")]
        let _host = HostProducts::new();
        let shape = (self.config.hidden, self.config.heads);
        for (index, block) in cpu.blocks.iter().enumerate() {
            if let Positions::Relative {
                rel_k, rel_cache, ..
            } = &block.positions
            {
                let tag = format!(
                    "rel_pos:{index}:{POSITION_REACH}:{}x{}",
                    self.config.hidden, self.config.heads
                );
                rel_cache.warm_cached(&tag, shape, |table, rows| rel_k.forward(table, rows));
            }
        }
        // The layers are done with the sinusoid table of the load.
        *SINES.lock() = None;
    }

    /// Tokens of the encoder output `t x hidden`, each with the encoder
    /// frame it was emitted at. `dictionary` terms replace words they sound
    /// like (TDT only); `banned` tokens are never picked. `cancel` gives no
    /// tokens (transducer heads only).
    pub fn decode(
        &self,
        encoded: &[f32],
        t: usize,
        dictionary: Option<&Dictionary>,
        banned: &[usize],
        cancel: Option<&Cancel>,
    ) -> (Vec<usize>, Vec<usize>) {
        if cancel.is_some_and(Cancel::is_cancelled) {
            return (Vec::new(), Vec::new());
        }
        let cpu = self.cpu();
        let c = &self.config;
        match &cpu.head {
            Head::Transducer(tdt) => {
                let projected = tdt.encoder_projector.forward(encoded, t);
                if cancel.is_some_and(Cancel::is_cancelled) {
                    return (Vec::new(), Vec::new());
                }
                tdt.decode(c, &projected, t, dictionary, banned, cancel)
            }
            Head::Ctc(head) => crate::models::parts::ctc::greedy(
                &head.forward(encoded, t),
                c.vocab,
                c.blank,
                banned,
            ),
            Head::Encoder => (Vec::new(), Vec::new()),
        }
    }
}

#[cfg(all(test, feature = "gpu", not(target_vendor = "apple")))]
mod tests {
    use super::*;
    use crate::models::tiny::{Agreement, Folder, Tiny};
    use crate::Device;

    const VOCAB: usize = 257;
    const MELS: usize = 80;

    /// A transducer of two layers, with the causal subsampler of the streaming
    /// models when it has no durations. `blank` is the bias of the blank token:
    /// with more of it, more frames give no token.
    fn tiny(durations: &[usize], blank: f32) -> (Folder, Config) {
        let (d, ff, kernel, ch, dh) = (128, 256, 9, 32, 64);
        let causal = durations.is_empty();
        let bins = (0..3).fold(MELS, |bins, _| out_len(bins, 1 + usize::from(causal)));
        let mut m = Tiny::new();
        let layer = |m: &mut Tiny, name: String, out: usize, input: usize| {
            m.random(format!("{name}.weight"), &[out, input], 0.2);
            m.random(format!("{name}.bias"), &[out], 0.1);
        };
        let sub = "encoder.subsampling";
        for i in [0, 2, 5] {
            m.random(format!("{sub}.layers.{i}.weight"), &[ch, 1, 3, 3], 0.5);
            m.random(format!("{sub}.layers.{i}.bias"), &[ch], 0.1);
        }
        layer(&mut m, format!("{sub}.layers.3"), ch, ch);
        layer(&mut m, format!("{sub}.layers.6"), ch, ch);
        layer(&mut m, format!("{sub}.linear"), d, ch * bins);
        for i in 0..2 {
            let p = format!("encoder.layers.{i}");
            for norm in ["feed_forward1", "self_att", "conv", "feed_forward2", "out"] {
                m.same(format!("{p}.norm_{norm}.weight"), d, 1.0);
                m.same(format!("{p}.norm_{norm}.bias"), d, 0.0);
            }
            for name in ["feed_forward1", "feed_forward2"] {
                layer(&mut m, format!("{p}.{name}.linear1"), ff, d);
                layer(&mut m, format!("{p}.{name}.linear2"), d, ff);
            }
            for part in ["q", "k", "v", "o"] {
                layer(&mut m, format!("{p}.self_attn.{part}_proj"), d, d);
            }
            let relative = format!("{p}.self_attn.relative_k_proj.weight");
            m.random(relative, &[d, d], 0.2);
            m.random(format!("{p}.self_attn.bias_u"), &[d], 0.1);
            m.random(format!("{p}.self_attn.bias_v"), &[d], 0.1);
            layer(&mut m, format!("{p}.conv.pointwise_conv1"), 2 * d, d);
            layer(&mut m, format!("{p}.conv.pointwise_conv2"), d, d);
            let taps = format!("{p}.conv.depthwise_conv.weight");
            m.random(taps, &[d, 1, kernel], 0.5);
            for (stat, value) in [
                ("weight", 1.0),
                ("bias", 0.0),
                ("running_mean", 0.0),
                ("running_var", 1.0),
            ] {
                m.same(format!("{p}.conv.norm.{stat}"), d, value);
            }
        }
        layer(&mut m, "encoder_projector".into(), dh, d);
        m.random("decoder.embedding.weight", &[VOCAB, dh], 1.0);
        for l in 0..2 {
            for part in ["ih", "hh"] {
                let name = |kind: &str| format!("decoder.lstm.{kind}_{part}_l{l}");
                m.random(name("weight"), &[4 * dh, dh], 0.3);
                m.random(name("bias"), &[4 * dh], 0.1);
            }
        }
        layer(&mut m, "decoder.decoder_projector".into(), dh, dh);
        layer(&mut m, "joint.head".into(), VOCAB + durations.len(), dh);
        m.last()[VOCAB - 1] = blank;
        let mut json = serde_json::json!({
            "vocab_size": VOCAB,
            "blank_token_id": VOCAB - 1,
            "decoder_hidden_size": dh,
            "num_decoder_layers": 2,
            "max_symbols_per_step": 10,
            "encoder_config": {
                "hidden_size": d,
                "intermediate_size": ff,
                "num_attention_heads": 2,
                "num_hidden_layers": 2,
                "num_mel_bins": MELS,
                "conv_kernel_size": kernel,
                "subsampling_conv_channels": ch,
                "subsampling_factor": 8,
                "subsampling_conv_kernel_size": 3,
                "subsampling_conv_stride": 2,
                "causal_downsampling": causal,
            },
        });
        let head = match durations {
            [] => HeadKind::Rnnt,
            _ => {
                json["durations"] = durations.into();
                HeadKind::Transducer
            }
        };
        let config = Config::parse(&Json::parse(&json.to_string()).unwrap(), head).unwrap();
        (m.write("fastconformer"), config)
    }

    fn features(frames: usize) -> Vec<f32> {
        let mut values = Tiny::new();
        (0..frames * MELS).map(|_| 2.0 * values.next()).collect()
    }

    /// The largest difference, to the largest value of `want`.
    fn apart(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len());
        let most = want.iter().fold(0f32, |a, b| a.max(b.abs()));
        let pairs = got.iter().zip(want);
        pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / most
    }

    /// The subsampler, the encoder, and the greedy decoders of the GPU, for
    /// windows that end inside, at, and after a pass of the subsampler.
    #[test]
    fn a_transducer_on_the_gpu_gives_the_tokens_of_the_cpu() {
        let _lock = crate::gpu::test_lock();
        if crate::gpu::Gpu::get().is_err() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        for durations in [&[0, 1, 2, 3, 4][..], &[]] {
            let (mut tokens, mut mixed) = (Agreement::default(), 0);
            for blank in [0.0, 2.25, 2.5, 3.0, 3.5] {
                let (dir, config) = tiny(durations, blank);
                let files = Files::open(&dir).unwrap();
                let load = |precision, device| {
                    Parakeet::load_from_files(&files, config.clone(), precision, device).unwrap()
                };
                let cpu = load(Precision::F16, Device::Cpu);
                let other = load(Precision::Q8_0, Device::Cpu);
                let gpu = load(Precision::F16, Device::Gpu);
                for frames in [8, 9, 133, 1023, 1024, 1025, 1040, 2051] {
                    let mel = features(frames);
                    let (encoded, t) = cpu.encode(&mel, frames);
                    let (encoded_by_other, _) = other.encode(&mel, frames);
                    for banned in [&[3, 64, 218][..], &[]] {
                        let both = |(ids, at): (Vec<usize>, Vec<usize>)| -> Vec<_> {
                            ids.into_iter().zip(at).collect()
                        };
                        let want = both(cpu.decode(&encoded, t, None, banned, None));
                        let near = both(other.decode(&encoded_by_other, t, None, banned, None));
                        let (got, _) = gpu
                            .try_encode_and_decode_tdt_with(&mel, frames, banned, None, || ())
                            .expect("the decoder of the GPU");
                        mixed += usize::from(!want.is_empty() && want.len() < t);
                        tokens.add(&both(got), &want, &near);
                    }
                    // A shorter one runs on the CPU here.
                    if t >= 16 {
                        let (got, gpu_t) = gpu.encode(&mel, frames);
                        assert_eq!(gpu_t, t, "{frames} frames");
                        let far = apart(&got, &encoded);
                        assert!(far < 0.01, "{frames} frames: the encoder is {far} away");
                    }
                    assert!(
                        gpu.cpu.loaded().is_none(),
                        "{frames} frames: not on the GPU"
                    );
                }
            }
            tokens.check(1000, &format!("{} durations", durations.len()));
            assert!(mixed > 4, "{mixed} windows have both blanks and tokens");
        }
        assert_eq!(crate::gpu::failures_for_test(), 0);
    }

    /// The same encoder with int8 weights, whose activations are int8 too
    /// where the GPU has the instruction.
    #[test]
    fn an_int8_encoder_on_the_gpu_is_near_that_of_the_cpu() {
        let _lock = crate::gpu::test_lock();
        if crate::gpu::Gpu::get().is_err() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        let (dir, config) = tiny(&[0, 1, 2, 3, 4], 0.0);
        let files = Files::open(&dir).unwrap();
        let load =
            |device| Parakeet::load_from_files(&files, config.clone(), Precision::Q8_0, device);
        let (cpu, gpu) = (load(Device::Cpu).unwrap(), load(Device::Gpu).unwrap());
        for frames in [40, 1031] {
            let mel = features(frames);
            let (want, _) = cpu.encode(&mel, frames);
            let (got, _) = gpu.encode(&mel, frames);
            let far = apart(&got, &want);
            assert!(far < 0.05, "{frames} frames: the encoder is {far} away");
        }
        assert_eq!(crate::gpu::failures_for_test(), 0);
    }
}
