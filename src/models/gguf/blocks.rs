//! The `config.json` blocks that more than one GGUF architecture writes.

use super::{Gguf, Name};
use crate::models::package::{encoder_block, EncShape};
use crate::models::parts::causal_lm::CausalLm;
use serde_json::{json, Value};

/// A Llama-plan language model (`CausalLm::parse` reads these keys).
pub(crate) struct LlmShape<'a> {
    pub model_type: &'a str,
    pub hidden: u64,
    pub intermediate: u64,
    pub layers: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub vocab: u64,
    pub rms_norm_eps: Option<f64>,
    pub rope_theta: Option<f64>,
    pub tie: bool,
}

/// The language model block of a transcribe.cpp file, from the keys under
/// `prefix` (`stt.voxtral.decoder`). `tie` is the tie of the head when the
/// file has no `tie_word_embeddings`.
pub(crate) fn llm(g: &Gguf, prefix: &str, model_type: &str, tie: bool) -> Result<Value, String> {
    let num = |key: &str| g.num(&format!("{prefix}.{key}"));
    let float = |key: &str| g.get(&format!("{prefix}.{key}")).as_f64();
    Ok(llm_block(LlmShape {
        model_type,
        hidden: num("hidden_size")?,
        intermediate: num("intermediate_size")?,
        layers: num("n_layers")?,
        heads: num("n_heads")?,
        kv_heads: num("n_kv_heads")?,
        head_dim: num("head_dim")?,
        vocab: num("vocab_size")?,
        rms_norm_eps: float("rms_norm_eps"),
        rope_theta: float("rope_theta"),
        tie: g
            .get(&format!("{prefix}.tie_word_embeddings"))
            .as_bool()
            .unwrap_or(tie),
    }))
}

/// The FastConformer encoder block of a transcribe.cpp file, from the keys
/// under `prefix` (`stt.parakeet.encoder`).
pub(crate) fn fastconformer(
    g: &Gguf,
    prefix: &str,
    mels: u64,
    scale_input: bool,
) -> Result<Value, String> {
    let num = |key: &str| g.num(&format!("{prefix}.{key}"));
    Ok(encoder_block(EncShape {
        hidden: num("d_model")?,
        intermediate: num("d_ff")?,
        heads: num("n_heads")?,
        layers: num("n_layers")?,
        mels,
        conv_kernel: num("conv_kernel")?,
        subsample: num("subsampling_factor")?,
        sub_channels: num("subsampling_channels")?,
        scale_input,
    }))
}

pub(crate) fn llm_block(shape: LlmShape<'_>) -> Value {
    json!({
        "model_type": shape.model_type,
        "hidden_size": shape.hidden,
        "intermediate_size": shape.intermediate,
        "num_hidden_layers": shape.layers,
        "num_attention_heads": shape.heads,
        "num_key_value_heads": shape.kv_heads,
        "head_dim": shape.head_dim,
        "vocab_size": shape.vocab,
        "rms_norm_eps": shape.rms_norm_eps,
        "rope_theta": shape.rope_theta,
        "tie_word_embeddings": shape.tie,
    })
}

/// The Granite Conformer encoder of a transcribe.cpp file, from the keys
/// under `prefix` (`stt.granite.encoder`), with `hidden_size` and
/// `intermediate_size`. The caller adds the keys of its own release.
pub(crate) fn granite_encoder(
    g: &Gguf,
    prefix: &str,
    hidden: u64,
    intermediate: u64,
) -> Result<Value, String> {
    let num = |key: &str| g.num(&format!("{prefix}.{key}"));
    Ok(json!({
        "hidden_size": hidden,
        "num_attention_heads": num("n_heads")?,
        "head_dim": num("head_dim")?,
        "intermediate_size": intermediate,
        "num_hidden_layers": num("n_layers")?,
        "input_dim": num("input_dim")?,
        "output_dim": num("output_dim")?,
        "conv_kernel_size": num("conv_kernel_size")?,
        "conv_expansion_factor": num("conv_expansion")?,
        "context_size": num("context_size")?,
        "max_pos_emb": num("max_pos_emb")?,
    }))
}

/// Granite Speech's mel front end.
pub(crate) fn granite_front(
    g: &Gguf,
    stack: u64,
    floor_db: f64,
    deltas: bool,
    frames: &str,
) -> Result<Value, String> {
    Ok(json!({
        "n_fft": g.num("stt.frontend.n_fft")?,
        "win_length": g.num("stt.frontend.win_length")?,
        "hop_length": g.num("stt.frontend.hop_length")?,
        "num_mel_bins": g.num("stt.frontend.num_mels")?,
        "stack_factor": stack,
        "floor_db": floor_db,
        "deltas": deltas,
        "frames": frames,
    }))
}

/// FunASR's Kaldi filterbank, from the `stt.frontend` keys. `cmvn` is
/// omitted when `None` (SenseVoice).
pub(crate) fn kaldi_front(g: &Gguf, cmvn: Option<bool>) -> Result<Value, String> {
    let num = |key: &str| g.num(&format!("stt.frontend.{key}"));
    let mut value = json!({
        "type": "kaldi_fbank",
        "sample_rate": num("sample_rate")?,
        "win_length": num("win_length")?,
        "hop_length": num("hop_length")?,
        "num_mel_bins": num("num_mels")?,
        "lfr_m": num("lfr_m")?,
        "lfr_n": num("lfr_n")?,
        "upscale_samples": g.get("stt.frontend.upscale_samples").as_bool().unwrap_or(true),
    });
    if let Some(cmvn) = cmvn {
        value["cmvn"] = json!(cmvn);
    }
    Ok(value)
}

/// Whether the file's front end is Whisper's mel (FFT of 400, hop of 160).
pub(crate) fn whisper_mel(g: &Gguf) -> Result<bool, String> {
    Ok(
        g.num("stt.frontend.sample_rate")? == u64::from(crate::SAMPLE_RATE)
            && g.num("stt.frontend.n_fft")? == 400
            && g.num("stt.frontend.hop_length")? == 160,
    )
}

/// A transcribe.cpp Qwen3 language-model name (`dec.*`) under `prefix`
/// (`llm.`, `language_model.`, or `thinker.`). `CausalLm::model_tensor` adds
/// the `model.` segment.
pub(super) fn language_model_name(name: &str, prefix: &str) -> Option<Name> {
    if let Some(mapped) = super::map_suffix(
        name,
        &[
            ("dec.token_embd.", "embed_tokens."),
            ("dec.output_norm.", "norm."),
        ],
    ) {
        return Some(Name::To(CausalLm::model_tensor(prefix, &mapped)));
    }
    const DECODER: [(&str, &str); 11] = [
        ("norm_attn.", "input_layernorm."),
        ("norm_ffn.", "post_attention_layernorm."),
        ("attn.q_norm.", "self_attn.q_norm."),
        ("attn.k_norm.", "self_attn.k_norm."),
        ("attn.q.", "self_attn.q_proj."),
        ("attn.k.", "self_attn.k_proj."),
        ("attn.v.", "self_attn.v_proj."),
        ("attn.o.", "self_attn.o_proj."),
        ("ffn.gate.", "mlp.gate_proj."),
        ("ffn.up.", "mlp.up_proj."),
        ("ffn.down.", "mlp.down_proj."),
    ];
    // Fun-ASR files say `dec.layers`, the others `dec.blocks`.
    let (layer, part) = name
        .strip_prefix("dec.blocks.")
        .or_else(|| name.strip_prefix("dec.layers."))?
        .split_once('.')?;
    let mapped = super::map_suffix(part, &DECODER)?;
    Some(Name::To(CausalLm::model_tensor(
        prefix,
        &format!("layers.{layer}.{mapped}"),
    )))
}

#[cfg(test)]
mod tests {
    use crate::models::gguf::{fun_asr, moss, qwen3_asr, Name};

    #[test]
    fn decoder_names_keep_family_prefix_and_layer_alias() {
        assert!(matches!(fun_asr::hf_name("dec.layers.3.attn.q.weight"),
            Some(Name::To(name)) if name == "llm.model.layers.3.self_attn.q_proj.weight"));
        assert!(matches!(moss::hf_name("dec.blocks.7.ffn.down.weight"),
            Some(Name::To(name)) if name == "language_model.model.layers.7.mlp.down_proj.weight"));
        assert!(matches!(qwen3_asr::hf_name("dec.output_norm.weight"),
            Some(Name::To(name)) if name == "thinker.model.norm.weight"));
        assert!(fun_asr::hf_name("dec.layers.3.unknown.weight").is_none());
    }
}
