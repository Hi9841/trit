//! The audio encoder of Whisper, which Voxtral and MOSS run too: a conv stem
//! (stride 1, then 2) with GELU, learned positions, pre-norm layers, and a
//! final norm.

use crate::config::Json;
use crate::cpu::{buf::Buf, gemm::Dense, team, tensors::Tensors};
use crate::layers::{add_into, attention, conv_columns, linear, stacked, Gelu, Norm};

/// The exact GELU, as OpenAI Whisper and Transformers compute it. With 5
/// beams it gives 768 and 479 errors (tiny, base.en) on the 456 English
/// test clips, the tanh form of whisper.cpp 766 and 480; greedy, the tanh
/// form makes 2 fewer errors each. Beam search is the default, so exact.
pub const GELU: Gelu = Gelu::Exact;

struct EncoderLayer {
    norm_attn: Norm,
    /// q, k, v stacked: one product.
    qkv: Dense,
    out: Dense,
    norm_ffn: Norm,
    fc1: Dense,
    fc2: Dense,
}

pub struct Encoder {
    d: usize,
    heads: usize,
    mels: usize,
    positions: usize,
    conv1: Dense,
    conv2: Dense,
    embed_positions: Vec<f32>,
    layers: Vec<EncoderLayer>,
    norm: Norm,
    #[cfg(feature = "gpu")]
    gpu_encoder: Option<crate::gpu::audio_encoder::AudioEncoder>,
}

/// mel bins, and positions.
pub struct EncoderShape {
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    pub mels: usize,
    pub positions: usize,
}

impl EncoderShape {
    /// The shape under `encoder_config` of a model that reuses this encoder.
    pub fn parse(json: &Json) -> Result<Self, String> {
        let e = |key: &str| json.num(&format!("encoder_config.{key}"));
        Ok(Self {
            d: e("hidden_size")?,
            layers: e("num_hidden_layers")?,
            heads: e("num_attention_heads")?,
            ffn: e("intermediate_size")?,
            mels: e("num_mel_bins")?,
            positions: e("max_source_positions")?,
        })
    }
}

impl Encoder {
    /// The encoder whose tensors are under `prefix` (`model.encoder`).
    pub fn load(t: &Tensors, prefix: &str, shape: EncoderShape) -> Result<Self, String> {
        let EncoderShape {
            d,
            layers,
            heads,
            ffn,
            mels,
            positions,
        } = shape;
        let conv1 = linear(t, &format!("{prefix}.conv1"), d, 3 * mels)?;
        let conv2 = linear(t, &format!("{prefix}.conv2"), d, 3 * d)?;
        let layers = team::map(layers, |i| -> Result<EncoderLayer, String> {
            let p = format!("{prefix}.layers.{i}");
            let attn = |n: &str| format!("{p}.self_attn.{n}");
            Ok(EncoderLayer {
                norm_attn: Norm::load(t, &format!("{p}.self_attn_layer_norm"), d)?,
                qkv: stacked(
                    t,
                    &[&attn("q_proj"), &attn("k_proj"), &attn("v_proj")],
                    d,
                    d,
                )?,
                out: linear(t, &attn("out_proj"), d, d)?,
                norm_ffn: Norm::load(t, &format!("{p}.final_layer_norm"), d)?,
                fc1: linear(t, &format!("{p}.fc1"), ffn, d)?,
                fc2: linear(t, &format!("{p}.fc2"), d, ffn)?,
            })
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
        let embed_positions =
            t.f32_len(&format!("{prefix}.embed_positions.weight"), positions * d)?;
        let norm = Norm::load(t, &format!("{prefix}.layer_norm"), d)?;
        #[cfg(feature = "gpu")]
        let gpu_encoder = if t.device() == crate::Device::Gpu {
            match gpu_encoder(&shape, &conv1, &conv2, &embed_positions, &layers, &norm) {
                Ok(encoder) => Some(encoder),
                Err(error) => {
                    crate::gpu::log_fallback(&error);
                    None
                }
            }
        } else {
            None
        };
        Ok(Self {
            conv1,
            conv2,
            embed_positions,
            layers,
            norm,
            d,
            heads,
            mels,
            positions,
            #[cfg(feature = "gpu")]
            gpu_encoder,
        })
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn has_gpu(&self) -> bool {
        self.gpu_encoder.is_some()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn attach_cross_kv(
        &self,
        mats: Vec<crate::gpu::encoder::Mat>,
    ) -> Result<(), String> {
        let Some(encoder) = &self.gpu_encoder else {
            return Err("audio encoder has no GPU instance".into());
        };
        encoder.attach_cross_kv(mats)
    }

    /// Runs the encoder and all attached decoder `cross_kv` projections in one GPU submit.
    #[cfg(feature = "gpu")]
    pub(crate) fn encode_cross_kv(&self, mel: &[f32]) -> Option<Buf> {
        self.gpu_encoder.as_ref()?.try_encode_cross_kv(mel)
    }

    #[cfg(all(feature = "gpu", target_vendor = "apple"))]
    pub(crate) fn has_cross_kv(&self) -> bool {
        self.gpu_encoder
            .as_ref()
            .is_some_and(crate::gpu::audio_encoder::AudioEncoder::has_cross_kv)
    }

    #[cfg(all(feature = "gpu", target_vendor = "apple"))]
    pub(crate) fn encode_cross_kv_device(
        &self,
        mel: &[f32],
        dst_f16: &crate::gpu::metal::MetalBuf,
    ) -> Option<()> {
        self.gpu_encoder
            .as_ref()?
            .try_encode_cross_kv_device(mel, dst_f16)
    }

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub(crate) fn has_cuda_cross_kv(&self) -> bool {
        self.gpu_encoder
            .as_ref()
            .is_some_and(crate::gpu::audio_encoder::AudioEncoder::has_cuda_cross_kv)
    }

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub(crate) fn encode_cuda_cross_kv_f16(&self, mel: &[f32]) -> Option<(u64, u32, u32, usize)> {
        self.gpu_encoder.as_ref()?.try_encode_cuda_cross_kv_f16(mel)
    }

    /// Encoder output `positions x d` for one window of `2 * positions x mels`
    /// features. Always the full 30 s: encoding only the positions the audio
    /// covers raised whisper-base.en from 3.42 % to 49 % WER on LibriSpeech.
    pub fn encode(&self, mel: &[f32]) -> Buf {
        #[cfg(feature = "gpu")]
        if let Some(encoder) = &self.gpu_encoder {
            if let Some(out) = crate::gpu::try_run(|| encoder.encode(mel)) {
                return out;
            }
        }
        #[cfg(feature = "gpu")]
        let _host = self.gpu_encoder.is_some().then(HostProducts::new);
        let (d, frames, positions) = (self.d, 2 * self.positions, self.positions);
        let mut x = {
            let mut h = {
                let cols = conv_columns(mel, (frames, self.mels), (3, 1, 1), frames);
                self.conv1.forward(&cols, frames)
            };
            GELU.apply(&mut h, d);
            let cols = conv_columns(&h, (frames, d), (3, 2, 1), positions);
            drop(h);
            self.conv2.forward(&cols, positions)
        };
        GELU.apply(&mut x, d);
        if self.layers.is_empty() {
            add_into(&mut x, &self.embed_positions);
            return self.norm.apply(&x, d);
        }
        let mut normed = self.layers[0]
            .norm_attn
            .residual(&mut x, &self.embed_positions, 1.0);
        for (i, layer) in self.layers.iter().enumerate() {
            let att_out = {
                let att = {
                    let qkv = layer.qkv.forward(&normed, positions);
                    drop(normed);
                    attention(
                        (&qkv, 3 * d),
                        (&qkv[d..], 3 * d),
                        (&qkv[2 * d..], 3 * d),
                        (positions, positions),
                        (d, self.heads, self.heads),
                        false,
                    )
                };
                layer.out.forward(&att, positions)
            };
            let normed_ffn = layer.norm_ffn.residual(&mut x, &att_out, 1.0);
            drop(att_out);
            let ffn_out = layer
                .fc1
                .forward_gelu_pair(&layer.fc2, normed_ffn, positions, GELU);
            normed = match self.layers.get(i + 1) {
                Some(next) => next.norm_attn.residual(&mut x, &ffn_out, 1.0),
                None => self.norm.residual(&mut x, &ffn_out, 1.0),
            };
        }
        normed
    }
}

/// Keeps products on the CPU until dropped.
#[cfg(feature = "gpu")]
struct HostProducts;

#[cfg(feature = "gpu")]
impl HostProducts {
    fn new() -> Self {
        crate::gpu::use_host_products(true);
        Self
    }
}

#[cfg(feature = "gpu")]
impl Drop for HostProducts {
    fn drop(&mut self) {
        crate::gpu::use_host_products(false);
    }
}

#[cfg(feature = "gpu")]
fn gpu_mat(linear: &Dense) -> Result<crate::gpu::encoder::Mat, String> {
    linear
        .gpu_mat()
        .ok_or_else(|| "audio encoder layer has no GPU weights".to_string())
}

#[cfg(feature = "gpu")]
fn gpu_encoder(
    shape: &EncoderShape,
    conv1: &Dense,
    conv2: &Dense,
    embed_positions: &[f32],
    layers: &[EncoderLayer],
    norm: &Norm,
) -> Result<crate::gpu::audio_encoder::AudioEncoder, String> {
    let mut uploads = Vec::with_capacity(layers.len());
    for layer in layers {
        uploads.push(crate::gpu::audio_encoder::LayerUpload {
            norm_attn: (
                layer.norm_attn.weight(),
                layer.norm_attn.bias(),
                layer.norm_attn.eps(),
            ),
            norm_ffn: (
                layer.norm_ffn.weight(),
                layer.norm_ffn.bias(),
                layer.norm_ffn.eps(),
            ),
            qkv: gpu_mat(&layer.qkv)?,
            out: gpu_mat(&layer.out)?,
            fc1: gpu_mat(&layer.fc1)?,
            fc2: gpu_mat(&layer.fc2)?,
        });
    }
    let dim = |value: usize, name: &str| {
        u32::try_from(value).map_err(|_| format!("audio encoder {name} does not fit in u32"))
    };
    crate::gpu::audio_encoder::AudioEncoder::build(
        crate::gpu::audio_encoder::Cfg {
            mels: dim(shape.mels, "mels")?,
            d: dim(shape.d, "d")?,
            heads: dim(shape.heads, "heads")?,
            ffn: dim(shape.ffn, "ffn")?,
            positions: dim(shape.positions, "positions")?,
        },
        gpu_mat(conv1)?,
        gpu_mat(conv2)?,
        embed_positions,
        uploads,
        (norm.weight(), norm.bias(), norm.eps()),
    )
}
