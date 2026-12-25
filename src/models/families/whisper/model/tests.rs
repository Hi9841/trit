use super::*;
use crate::models::parts::beam::StepOut;
use crate::models::tiny::{Folder, Tiny};
use crate::{Device, Precision};

/// Heads and a vocabulary that do not fill the last workgroup.
pub(super) const TINY: Config = Config {
    d: 192,
    encoder_layers: 1,
    decoder_layers: 2,
    encoder_heads: 3,
    decoder_heads: 3,
    encoder_ffn: 384,
    decoder_ffn: 384,
    mels: 80,
    vocab: 301,
    positions: 120,
    keep: 4,
    max_tokens: 128,
};
pub(super) const EOS: usize = 290;

pub(super) fn tiny(folder: &str, c: &Config) -> Folder {
    let mut t = Tiny::new();
    let d = c.d;
    t.random("model.decoder.embed_tokens.weight", &[c.vocab, d], 0.08);
    // The token of the end is never the best one, so the texts are long.
    t.last()[EOS * d..][..d].fill(0.0);
    let mut weights = |name: &str, shape: &[usize], bias: bool| {
        t.random(format!("model.{name}.weight"), shape, 0.08);
        if bias {
            t.random(format!("model.{name}.bias"), &shape[..1], 0.02);
        }
    };
    weights("encoder.conv1", &[d, c.mels, 3], true);
    weights("encoder.conv2", &[d, d, 3], true);
    weights("encoder.embed_positions", &[c.positions, d], false);
    weights("decoder.embed_positions", &[c.max_tokens, d], false);
    let sides = [
        (
            "encoder",
            c.encoder_layers,
            c.encoder_ffn,
            &["self_attn"][..],
        ),
        (
            "decoder",
            c.decoder_layers,
            c.decoder_ffn,
            &["self_attn", "encoder_attn"],
        ),
    ];
    for (side, layers, ffn, attentions) in sides {
        for p in (0..layers).map(|i| format!("{side}.layers.{i}")) {
            for attention in attentions {
                for part in ["q", "k", "v", "out"] {
                    let name = format!("{p}.{attention}.{part}_proj");
                    weights(&name, &[d, d], part != "k");
                }
            }
            weights(&format!("{p}.fc1"), &[ffn, d], true);
            weights(&format!("{p}.fc2"), &[d, ffn], true);
        }
    }
    for (side, layers, _, attentions) in sides {
        let of_layer = |i: usize| {
            let norms = attentions.iter().chain(&["final"]);
            norms.map(move |norm| format!("model.{side}.layers.{i}.{norm}_layer_norm"))
        };
        let last = format!("model.{side}.layer_norm");
        for name in (0..layers).flat_map(of_layer).chain([last]) {
            t.same(format!("{name}.weight"), d, 1.0);
            t.same(format!("{name}.bias"), d, 0.0);
        }
    }
    t.write(folder)
}

/// Sound for a part of the window, then silence: of that, some positions
/// stand for four.
pub(super) fn window(sound: usize) -> Vec<f32> {
    let value = |i: usize| match i / TINY.mels < sound {
        true => ((i % 29) as f32 - 14.0) * 0.05,
        false => -0.6,
    };
    (0..2 * TINY.positions * TINY.mels).map(value).collect()
}

/// Greedy steps go the way of a prompt. When the windows began to share a step, they went
/// the way of the beams, which adds up in another order, and texts changed.
#[test]
fn one_row_has_the_bits_of_a_prompt() {
    let dir = tiny("whisper_one_row", &TINY);
    let files = Files::open(&dir).unwrap();
    // In turn: else its weights go into the cache file of a load in another test.
    let load = || Whisper::load_from_files(&files, TINY, Precision::Q8_0, Device::Cpu);
    let model = crate::cpu::store::in_turn(load).unwrap();
    let mel = window(60);
    let [mut steps, mut feeds] = [(); 2].map(|()| model.begin_slot(0, &mel, 1, || ()).0);
    for token in [291, 12, 45, 7, 103, 211] {
        let step = model.step_batch(&mut [StepReq {
            sessions: std::slice::from_mut(&mut steps),
            tokens: &[token],
            offered: 0,
        }]);
        let feed = model.feed_batch(&mut [PromptReq {
            session: &mut feeds,
            tokens: &[token],
            both: false,
        }]);
        #[allow(irrefutable_let_patterns)]
        let StepOut::Logits(step) = &step[0] else {
            unreachable!("the CPU gives logits")
        };
        assert!(step[..] == feed[0][..], "other logits after token {token}");
    }
}
