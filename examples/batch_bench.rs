//! cargo run --release --example batch_bench -- MODEL SIZE [SIZE...] < clips.txt
//! One WAV path per line, in measurement order. Emit one JSON object per run.
use std::io::{self, BufRead};
use std::path::Path;
use std::time::Instant;
use trit::{Device, LoadOptions, Options, Trit, SAMPLE_RATE};

#[allow(clippy::print_stdout)]
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or("expected a model path")?;
    let engine = Trit::load_with(
        Path::new(&model),
        &LoadOptions {
            device: Device::Gpu,
            ..Default::default()
        },
    )?;
    if !engine.uses_gpu() {
        return Err("expected GPU inference".into());
    }
    let options = Options {
        language: Some("en".into()),
        ..Default::default()
    };
    let mut clips = Vec::new();
    for line in io::stdin().lock().lines() {
        clips.push(trit::read_wav(Path::new(
            &line.map_err(|e| e.to_string())?,
        ))?);
    }
    if clips.is_empty() {
        return Err("no input clips".into());
    }
    let audio_s = clips.iter().map(Vec::len).sum::<usize>() as f64 / f64::from(SAMPLE_RATE);
    let inputs: Vec<_> = clips.iter().map(Vec::as_slice).collect();
    for arg in args {
        let size: usize = arg.parse().map_err(|_| "expected a batch size")?;
        if size == 0 {
            return Err("empty batch".into());
        }
        let run = |group: &[&[f32]]| {
            if size == 1 {
                vec![engine.transcribe_with(group[0], &options)]
            } else {
                engine.transcribe_batch(group, &options)
            }
        };
        // Prime every shape, including the longest serial recording.
        for group in inputs.chunks(size) {
            drop(run(group));
        }
        let start = Instant::now();
        let mut times = Vec::new();
        let mut texts = Vec::with_capacity(inputs.len());
        for group in inputs.chunks(size) {
            let t = Instant::now();
            let out = run(group);
            if out.len() != group.len() {
                return Err("wrong number of transcripts".into());
            }
            texts.extend(out);
            times.push(t.elapsed().as_secs_f64() * 1000.);
        }
        let seconds = start.elapsed().as_secs_f64();
        println!(
            "{}",
            serde_json::json!({"size":size,"seconds":seconds,"audio_s":audio_s,"rtfx":audio_s/seconds,"batch_ms":times,"texts":texts})
        );
    }
    Ok(())
}
