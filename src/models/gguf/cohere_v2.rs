//! Cohere Transcribe 2 / 2 Nano GGUF files (`general.architecture` `cohere_v2`,
//! from transcribe.cpp's `scripts/convert-cohere_v2.py`): a FastConformer
//! encoder with RMSNorm, SwiGLU, RoPE (halves/NEOX), QK-norm, and SiLU
//! subsampling, paired with a GQA Transformer decoder with QK-norm, RoPE,
//! SwiGLU, and a tied output head.

use super::{Gguf, Name};
use serde_json::{json, Value};

pub fn config(g: &Gguf) -> Result<Value, String> {
    let e = |key: &str| g.num(&format!("stt.cohere_v2.encoder.{key}"));
    let d = |key: &str| g.num(&format!("stt.cohere_v2.decoder.{key}"));
    let ef = |key: &str, default: f64| {
        g.get(&format!("stt.cohere_v2.encoder.{key}"))
            .as_f64()
            .unwrap_or(default)
    };
    let df = |key: &str, default: f64| {
        g.get(&format!("stt.cohere_v2.decoder.{key}"))
            .as_f64()
            .unwrap_or(default)
    };
    let text = |key: &str| g.get(key).as_str().unwrap_or_default();
    if text("stt.frontend.type") != "mel" || text("stt.frontend.normalize") != "per_feature" {
        return Err("cohere_v2: audio features differ from NeMo log-mel".into());
    }
    let vocab = g
        .get("tokenizer.ggml.tokens")
        .as_array()
        .map_or(0, Vec::len);
    let default_style = text("stt.cohere_v2.prompt.default_transcript_style");
    let styles = g
        .get("stt.cohere_v2.prompt.transcript_styles")
        .as_array()
        .ok_or("no stt.cohere_v2.prompt.transcript_styles")?;
    let style_ids = g
        .get("stt.cohere_v2.prompt.transcript_style_token_ids")
        .as_array()
        .ok_or("no stt.cohere_v2.prompt.transcript_style_token_ids")?;
    let style_pos = styles
        .iter()
        .position(|s| s.as_str() == Some(default_style))
        .unwrap_or(0);
    let default_style_id = style_ids
        .get(style_pos)
        .and_then(Value::as_u64)
        .ok_or("missing default transcript style token id")?;

    Ok(json!({
        "model_type": "cohere_asr_v2",
        "vocab_size": vocab,
        "eos_token_id": g.num("tokenizer.ggml.eos_token_id")?,
        "pad_token_id": g.num("tokenizer.ggml.padding_token_id")?,
        "max_length": g.num("stt.cohere_v2.generation.max_length")?,
        "encoder_config": {
            "num_mel_bins": e("num_mel_bins")?,
            "hidden_size": e("d_model")?,
            "num_hidden_layers": e("n_layers")?,
            "num_attention_heads": e("n_heads")?,
            "head_dim": e("head_dim")?,
            "intermediate_size": e("d_ff")?,
            "conv_kernel_size": e("conv_kernel")?,
            "subsampling_channels": e("subsampling_channels")?,
            "subsampling_factor": e("subsampling_factor")?,
            "subsampling_kernel": e("subsampling_kernel")?,
            "subsampling_stride": e("subsampling_stride")?,
            "rms_norm_eps": ef("rms_norm_eps_f64", ef("rms_norm_eps", 2.44140625e-10)),
            "conv_bn_eps": ef("conv_bn_eps_f64", ef("conv_bn_eps", 1e-5)),
            "rope_theta": ef("rope_theta", 10000.0),
            "feed_forward_residual_scale": ef("ffn_residual_scale", 0.5),
        },
        "decoder_config": {
            "hidden_size": d("d_model")?,
            "num_hidden_layers": d("n_layers")?,
            "num_attention_heads": d("n_heads")?,
            "num_key_value_heads": d("n_kv_heads")?,
            "head_dim": d("head_dim")?,
            "intermediate_size": d("d_ff")?,
            "vocab_size": vocab,
            "max_position_embeddings": d("max_position_embeddings")?,
            "rms_norm_eps": df("rms_norm_eps_f64", df("rms_norm_eps", 2.44140625e-10)),
            "rope_theta": df("rope_theta", 10000.0),
        },
        "prompt": {
            "prefix_token_ids": g.get("stt.cohere_v2.prompt.prefix_token_ids"),
            "default_style_token_id": default_style_id,
            "languages": g.get("stt.cohere_v2.prompt.languages"),
            "language_token_ids": g.get("stt.cohere_v2.prompt.language_token_ids"),
            "auto_language_token_id": g.num("stt.cohere_v2.prompt.auto_language_token_id")?,
        },
        "chunk": {
            "max_audio_clip_s": g.get("stt.cohere_v2.chunk.max_audio_clip_s").as_f64().unwrap_or(35.0),
            "overlap_s": g.get("stt.cohere_v2.chunk.overlap_s").as_f64().unwrap_or(5.0),
            "energy_window_samples": g.num("stt.cohere_v2.chunk.energy_window_samples").unwrap_or(1600),
        },
    }))
}

/// Maps transcribe.cpp Cohere Transcribe 2 tensor names; skips frontend and
/// timestamp/CTC alignment heads which are unused for transcription.
pub fn hf_name(name: &str) -> Option<Name> {
    if name.starts_with("frontend.") || name.starts_with("ts.") {
        return Some(Name::Skip);
    }
    if name.starts_with("enc.") || name.starts_with("dec.") || name.starts_with("enc_dec_proj.") {
        return Some(Name::To(name.to_string()));
    }
    None
}
