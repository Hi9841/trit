//! The weights of Cohere Transcribe 2 for an engine on the GPU, whichever
//! holds them: `N` is a row of floats there, `M` a matrix of the encoder, and
//! `D` one of the decoder.

use super::host::HostMat;
use crate::cpu::team;
use crate::cpu::tensors::Tensors;
use crate::models::families::cohere_v2::{sub_len, GpuSpec as Spec};

pub(super) struct Weights<N, M, D> {
    pub sub: Subsampler<N, M>,
    pub encoder: Vec<EncoderBlock<N, M>>,
    pub encoder_norm: N,
    /// From the width of the encoder to that of the decoder.
    pub project: M,
    pub embed: D,
    pub decoder: Vec<DecoderBlock<N, M, D>>,
    pub decoder_norm: N,
}

pub(super) struct Subsampler<N, M> {
    pub channels: usize,
    pub conv0: Conv<N>,
    /// Depthwise, then pointwise.
    pub stages: Vec<(Conv<N>, M)>,
    pub out: M,
}

/// A convolution of 3 x 3, its weights by tap and then channel.
pub(super) struct Conv<N> {
    pub w: N,
    pub b: N,
}

pub(super) struct EncoderBlock<N, M> {
    pub norm_ff1: N,
    pub ff1_gate_up: M,
    pub ff1_down: M,
    pub norm_attn: N,
    pub attn_qkv: M,
    pub attn_q_norm: N,
    pub attn_k_norm: N,
    pub attn_out: M,
    pub norm_conv: N,
    pub conv_pw1: M,
    /// By tap and then channel.
    pub conv_dw_taps: N,
    /// The batch norm and the bias of the convolution, as a scale and a shift.
    pub conv_bn_scale: N,
    pub conv_bn_shift: N,
    pub conv_pw2: M,
    pub norm_ff2: N,
    pub ff2_gate_up: M,
    pub ff2_down: M,
}

pub(super) struct DecoderBlock<N, M, D> {
    pub norm_self: N,
    pub self_qkv: D,
    pub self_q_norm: N,
    pub self_k_norm: N,
    pub self_out: D,
    pub norm_cross: N,
    pub cross_q: D,
    pub cross_q_norm: N,
    pub cross_kv: M,
    pub cross_k_norm: N,
    pub cross_out: D,
    pub norm_ff: N,
    pub ff_gate_up: D,
    pub ff_down: D,
}

/// How an engine takes each kind of weight from the host.
pub(super) struct Upload<F, G, H> {
    pub floats: F,
    pub matrix: G,
    pub decoder_matrix: H,
    /// Whether the matrices of the subsampler stay f32 when the file has that.
    pub wide_subsampler: bool,
    /// Whether the workers that read the blocks upload them too (`upload_all`).
    pub on_workers: bool,
}

impl<N: Send, M: Send, D: Send> Weights<N, M, D> {
    pub fn load<F, G, H>(t: &Tensors, s: &Spec, up: &Upload<F, G, H>) -> Result<Self, String>
    where
        F: Fn(Vec<f32>) -> Result<N, String> + Sync,
        G: Fn(HostMat) -> Result<M, String> + Sync,
        H: Fn(HostMat) -> Result<D, String> + Sync,
    {
        let norm = |name: &str, d| (up.floats)(t.f32_len(&format!("{name}.weight"), d)?);
        Ok(Self {
            sub: Subsampler::load(t, s, up)?,
            encoder: blocks(
                s.enc_layers,
                up.on_workers,
                |i| EncoderBlock::read(t, s, i),
                |b| b.upload(up),
            )?,
            encoder_norm: norm("enc.final_norm", s.enc_d)?,
            project: (up.matrix)(HostMat::stored(
                t,
                &[("enc_dec_proj", s.dec_d)],
                s.enc_d,
                false,
            )?)?,
            embed: (up.decoder_matrix)(HostMat::stored(
                t,
                &[("dec.embed.token", s.vocab)],
                s.dec_d,
                false,
            )?)?,
            decoder: blocks(
                s.dec_layers,
                up.on_workers,
                |i| DecoderBlock::read(t, s, i),
                |b| b.upload(up),
            )?,
            decoder_norm: norm("dec.final_norm", s.dec_d)?,
        })
    }
}

/// Reads `count` blocks with all cores and uploads them, as `host::upload_all`
/// does for matrices.
fn blocks<H: Send, B: Send>(
    count: usize,
    on_workers: bool,
    read: impl Fn(usize) -> Result<H, String> + Sync,
    upload: impl Fn(H) -> Result<B, String> + Sync,
) -> Result<Vec<B>, String> {
    if on_workers {
        return team::map(count, |i| upload(read(i)?)).into_iter().collect();
    }
    const CHUNK: usize = 4;
    let mut out = Vec::with_capacity(count);
    for start in (0..count).step_by(CHUNK) {
        for block in team::map(CHUNK.min(count - start), |i| read(start + i)) {
            out.push(upload(block?)?);
        }
    }
    Ok(out)
}

impl<N, M> Subsampler<N, M> {
    fn load<F, G, H>(t: &Tensors, s: &Spec, up: &Upload<F, G, H>) -> Result<Self, String>
    where
        F: Fn(Vec<f32>) -> Result<N, String>,
        G: Fn(HostMat) -> Result<M, String>,
    {
        let ch = s.sub_channels;
        let layer = |i: usize| format!("enc.pre_encode.conv.{i}");
        let conv = |i: usize| -> Result<Conv<N>, String> {
            let w = t.f32_len(&format!("{}.weight", layer(i)), ch * 9)?;
            let b = t.f32_len(&format!("{}.bias", layer(i)), ch)?;
            Ok(Conv {
                w: (up.floats)(by_tap(&w, ch, 9))?,
                b: (up.floats)(b)?,
            })
        };
        let matrix = |name: &str, rows, k| {
            (up.matrix)(HostMat::stored(t, &[(name, rows)], k, up.wide_subsampler)?)
        };
        let stages = (1..s.sub_stages)
            .map(|i| Ok((conv(3 * i - 1)?, matrix(&layer(3 * i), ch, ch)?)))
            .collect::<Result<_, String>>()?;
        let freq_out = (0..s.sub_stages).fold(s.mels, |n, _| sub_len(n));
        Ok(Self {
            channels: ch,
            conv0: conv(0)?,
            stages,
            out: matrix("enc.pre_encode.out", s.enc_d, ch * freq_out)?,
        })
    }
}

/// The weights `w`, `[channel][tap]` in the file, as `[tap][channel]`.
fn by_tap(w: &[f32], channels: usize, taps: usize) -> Vec<f32> {
    (0..taps * channels)
        .map(|i| w[(i % channels) * taps + i / channels])
        .collect()
}

impl EncoderBlock<Vec<f32>, HostMat> {
    fn read(t: &Tensors, s: &Spec, index: usize) -> Result<Self, String> {
        let (d, ff, taps) = (s.enc_d, s.enc_ffn, s.conv_kernel);
        let name = |part: &str| format!("enc.blocks.{index}.{part}");
        let floats = |part: &str, len| t.f32_len(&name(part), len);
        let norm = |part: &str, len| floats(&format!("{part}.weight"), len);
        let matrix = |parts: &[&str], rows, k| {
            let names: Vec<String> = parts.iter().map(|part| name(part)).collect();
            let parts: Vec<_> = names.iter().map(|name| (name.as_str(), rows)).collect();
            HostMat::stored(t, &parts, k, false)
        };
        let bias = match t.has(&name("conv.depthwise.bias")) {
            true => floats("conv.depthwise.bias", d)?,
            false => vec![0.0; d],
        };
        let (mean, var) = (
            floats("conv.bn.running_mean", d)?,
            floats("conv.bn.running_var", d)?,
        );
        let scale: Vec<f32> = (norm("conv.bn", d)?.iter().zip(&var))
            .map(|(w, v)| w / (v + s.conv_bn_eps).sqrt())
            .collect();
        let shift = floats("conv.bn.bias", d)?;
        let shift = (0..d).map(|i| shift[i] + (bias[i] - mean[i]) * scale[i]);
        Ok(Self {
            norm_ff1: norm("norm_ff1", d)?,
            ff1_gate_up: matrix(&["ff1.gate_proj", "ff1.up_proj"], ff, d)?,
            ff1_down: matrix(&["ff1.down_proj"], d, ff)?,
            norm_attn: norm("norm_attn", d)?,
            attn_qkv: matrix(&["attn.linear_q", "attn.linear_k", "attn.linear_v"], d, d)?,
            attn_q_norm: norm("attn.q_norm", s.enc_hd)?,
            attn_k_norm: norm("attn.k_norm", s.enc_hd)?,
            attn_out: matrix(&["attn.linear_out"], d, d)?,
            norm_conv: norm("norm_conv", d)?,
            conv_pw1: matrix(&["conv.pointwise1"], 2 * d, d)?,
            conv_dw_taps: by_tap(&norm("conv.depthwise", d * taps)?, d, taps),
            conv_bn_shift: shift.collect(),
            conv_bn_scale: scale,
            conv_pw2: matrix(&["conv.pointwise2"], d, d)?,
            norm_ff2: norm("norm_ff2", d)?,
            ff2_gate_up: matrix(&["ff2.gate_proj", "ff2.up_proj"], ff, d)?,
            ff2_down: matrix(&["ff2.down_proj"], d, ff)?,
        })
    }

    fn upload<N, M, F, G, H>(self, up: &Upload<F, G, H>) -> Result<EncoderBlock<N, M>, String>
    where
        F: Fn(Vec<f32>) -> Result<N, String>,
        G: Fn(HostMat) -> Result<M, String>,
    {
        let (floats, matrix) = (&up.floats, &up.matrix);
        Ok(EncoderBlock {
            norm_ff1: floats(self.norm_ff1)?,
            ff1_gate_up: matrix(self.ff1_gate_up)?,
            ff1_down: matrix(self.ff1_down)?,
            norm_attn: floats(self.norm_attn)?,
            attn_qkv: matrix(self.attn_qkv)?,
            attn_q_norm: floats(self.attn_q_norm)?,
            attn_k_norm: floats(self.attn_k_norm)?,
            attn_out: matrix(self.attn_out)?,
            norm_conv: floats(self.norm_conv)?,
            conv_pw1: matrix(self.conv_pw1)?,
            conv_dw_taps: floats(self.conv_dw_taps)?,
            conv_bn_scale: floats(self.conv_bn_scale)?,
            conv_bn_shift: floats(self.conv_bn_shift)?,
            conv_pw2: matrix(self.conv_pw2)?,
            norm_ff2: floats(self.norm_ff2)?,
            ff2_gate_up: matrix(self.ff2_gate_up)?,
            ff2_down: matrix(self.ff2_down)?,
        })
    }
}

impl DecoderBlock<Vec<f32>, HostMat, HostMat> {
    fn read(t: &Tensors, s: &Spec, index: usize) -> Result<Self, String> {
        let (d, ff, hd) = (s.dec_d, s.dec_ffn, s.dec_hd);
        let (q, kv) = (s.dec_heads * hd, s.dec_kv_heads * hd);
        let name = |part: &str| format!("dec.blocks.{index}.{part}");
        let norm = |part: &str, len| t.f32_len(&format!("{}.weight", name(part)), len);
        let matrix = |parts: &[(&str, usize)], k| {
            let names: Vec<_> = parts
                .iter()
                .map(|(part, rows)| (name(part), *rows))
                .collect();
            let parts: Vec<_> = names
                .iter()
                .map(|(name, rows)| (name.as_str(), *rows))
                .collect();
            HostMat::stored(t, &parts, k, false)
        };
        Ok(Self {
            norm_self: norm("norm_self", d)?,
            self_qkv: matrix(
                &[("self_attn.q", q), ("self_attn.k", kv), ("self_attn.v", kv)],
                d,
            )?,
            self_q_norm: norm("self_attn.q_norm", hd)?,
            self_k_norm: norm("self_attn.k_norm", hd)?,
            self_out: matrix(&[("self_attn.out", d)], q)?,
            norm_cross: norm("norm_cross", d)?,
            cross_q: matrix(&[("cross_attn.q", q)], d)?,
            cross_q_norm: norm("cross_attn.q_norm", hd)?,
            cross_kv: matrix(&[("cross_attn.k", q), ("cross_attn.v", q)], d)?,
            cross_k_norm: norm("cross_attn.k_norm", hd)?,
            cross_out: matrix(&[("cross_attn.out", d)], q)?,
            norm_ff: norm("norm_ff", d)?,
            ff_gate_up: matrix(&[("ffn.gate_proj", ff), ("ffn.up_proj", ff)], d)?,
            ff_down: matrix(&[("ffn.down_proj", d)], ff)?,
        })
    }

    fn upload<N, M, D, F, G, H>(self, up: &Upload<F, G, H>) -> Result<DecoderBlock<N, M, D>, String>
    where
        F: Fn(Vec<f32>) -> Result<N, String>,
        G: Fn(HostMat) -> Result<M, String>,
        H: Fn(HostMat) -> Result<D, String>,
    {
        let (floats, matrix) = (&up.floats, &up.decoder_matrix);
        Ok(DecoderBlock {
            norm_self: floats(self.norm_self)?,
            self_qkv: matrix(self.self_qkv)?,
            self_q_norm: floats(self.self_q_norm)?,
            self_k_norm: floats(self.self_k_norm)?,
            self_out: matrix(self.self_out)?,
            norm_cross: floats(self.norm_cross)?,
            cross_q: matrix(self.cross_q)?,
            cross_q_norm: floats(self.cross_q_norm)?,
            cross_kv: (up.matrix)(self.cross_kv)?,
            cross_k_norm: floats(self.cross_k_norm)?,
            cross_out: matrix(self.cross_out)?,
            norm_ff: floats(self.norm_ff)?,
            ff_gate_up: matrix(self.ff_gate_up)?,
            ff_down: matrix(self.ff_down)?,
        })
    }
}

/// Cosines and then sines of the rotary positions below `positions`.
pub(super) fn rope(positions: usize, hd: usize, theta: f32) -> Vec<f32> {
    let half = hd / 2;
    let turn = |i: usize| 1.0f32 / theta.powf((2 * i) as f32 / hd as f32);
    let turns: Vec<f32> = (0..half).map(turn).collect();
    let mut out = vec![0.0f32; positions * hd];
    for (position, row) in out.chunks_exact_mut(hd).enumerate() {
        for (i, turn) in turns.iter().enumerate() {
            let (sin, cos) = (position as f32 * turn).sin_cos();
            (row[i], row[half + i]) = (cos, sin);
        }
    }
    out
}
