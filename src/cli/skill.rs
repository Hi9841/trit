//! The installable agent skill.

use super::home::{DESCRIPTION, HOME_HELP};
use super::output::toon;
use super::{error, Command, Outcome, Parsed, COMMANDS};
use std::process::ExitCode;

const HELP: &str = "\
usage: trit skill [--check <file>] [--check-docs <file>] [--catalog] [--check-catalog <file>]
  Prints the agent skill (SKILL.md) for Trit. It comes from the same text as the home view.
  --check <file>  exit 1 when <file> differs from the skill this version prints
  --check-docs <file>  exit 1 when the model table of <file> (docs/reference.md) names other models, repositories, or sizes than `trit models`
  --catalog       print the known models as JSON (site/catalog.json, read by the website)
  --check-catalog <file>  exit 1 when <file> differs from `trit skill --catalog`
examples:
  trit skill > skill/SKILL.md
  trit skill --check skill/SKILL.md
  trit skill --check-docs docs/reference.md
  trit skill --catalog > site/catalog.json";

pub(super) const COMMAND: Command = Command {
    name: "skill",
    help: HELP,
    values: &["--check", "--check-docs", "--check-catalog"],
    switches: &["--catalog"],
    in_skill: false,
    run,
};

/// The installable agent skill. Built from the home view text so the two
/// cannot drift; `--check` fails when a committed copy is stale.
fn skill_text() -> String {
    let mut text = String::new();
    text.push_str("---\nname: trit\ndescription: Offline speech-to-text, transcript cleanup, and text-to-speech engine (CPU by default, optional GPU) supporting Parakeet, Canary, Whisper, Moonshine, Qwen3-ASR, S1-mini, Kokoro-82M, and MMS-TTS. Use when transcribing WAV files or audio streams to text, cleaning raw transcripts, synthesizing speech to WAV or PCM, or integrating offline ASR or TTS via the trit CLI or Rust, C, C++, Python, C#, Node, or Bun.\n---\n\n");
    text.push_str("# Trit\n\n");
    text.push_str(DESCRIPTION);
    text.push_str(". Trit runs on the **CPU by default** (`--device cpu`, `Device::Cpu`, `device=\"cpu\"`). GPU acceleration (CUDA, Vulkan, DirectX 12, Metal) is compiled in by default so callers can opt in at runtime with `--device gpu`, `Device::Gpu`, `device=\"gpu\"`, or `TRIT_DEVICE=gpu`, or use `auto` (GPU for Parakeet when a hardware GPU is present, CPU fallback otherwise). On 64-bit Windows and Linux, GPU requests try CUDA first on NVIDIA GPUs with compute capability 8.0 or newer. Set `TRIT_GPU_BACKEND=wgpu` to skip CUDA. Pass `--no-default-features` for a smaller CPU-only build with no GPU dependencies. Converted weights cache in `<model>/.trit/` by default (`--no-cache` disables it).\n\n");
    text.push_str("## Quick decision guide\n\n");
    text.push_str("- **Device choice.** Use the default CPU path (`--device cpu`, `Device::Cpu`, `device=\"cpu\"`) for deterministic output and broad hardware compatibility. Pass `--device gpu` (`Device::Gpu`, `device=\"gpu\"`, or `TRIT_DEVICE=gpu`) to opt into GPU acceleration (fails if no hardware GPU adapter is present or built without `gpu`). Pass `auto` to run Parakeet on a hardware GPU when available and fall back to the CPU for other families or missing adapters.\n");
    text.push_str("- **Model choice.** Pick `parakeet-redux` (178 MB) by default for fast English and 25 European languages; `parakeet-unified-en-0.6b-q8_0` (731 MB) for lowest English WER; `parakeet-tdt-0.6b-v3` (2.5 GB) for highest accuracy across 25 European languages; `moonshine-tiny` (108 MB) for smallest English footprint; `whisper-tiny` (151 MB) or `whisper-large-v3-turbo` (1618 MB) for 99 languages; `s1-mini` (1503 MB) for English transcript cleanup; `kokoro-82m` (327 MB) or `mms-tts-eng` (145 MB) for text-to-speech.\n\n");
    text.push_str("## Integration contract\n\n");
    text.push_str("- **Audio format and rate.** Pass mono `f32` samples in `-1..1` at 16 kHz, or pass the input rate (`sample_rate` in the C ABI and bindings, `trit::resample` in Rust) when audio is not 16 kHz. Microphones usually produce 44100 or 48000 Hz, and omitting the rate gives wrong text with no error.\n");
    text.push_str("- **Load once and reuse.** Load `Trit`, `Cleaner`, or `Voice` once at startup and share across calls instead of loading per clip.\n");
    text.push_str("- **Pass language.** Set `language: \"en\"` (or the target ISO 639-1 code) when the spoken language is known.\n");
    text.push_str("- **C ABI cleanup and errors.** Free every returned string with `trit_free_text` and returned samples with `trit_free_samples`. Read `trit_last_error()` whenever a call returns `NULL` or `-1`.\n");
    text.push_str("- **Release idle memory.** Call `release_memory()` (`trit_release_memory()`) when the program goes idle, not between consecutive calls.\n");
    text.push_str("- **Verify parity.** Check your integration character for character against: `trit transcribe <clip.wav> --model <name> --language en --format json`\n\n## Commands\n\n");
    for line in HOME_HELP {
        text.push_str(&format!("- {}\n", line.trim_start_matches("Run ")));
    }
    text.push_str("- `trit skill --check <file>` to check a copy of this skill\n");
    text.push_str("\nOutput is TOON on stdout. Errors are on stdout too, as `error:` and `help:` lines. Exit codes: 0 success, 1 error, 2 usage error.\n\n");
    for command in COMMANDS.iter().filter(|command| command.in_skill) {
        text.push_str(&format!(
            "## {}\n\n```text\n{}\n```\n\n",
            command.name, command.help
        ));
    }
    text.push_str("## Get a model\n\n`trit models` lists the known models, where each is, and its download command. Pass a name or a folder to `--model`.\n\n| Name | Family | Languages | MB |\n|---|---|---|---:|\n");
    for entry in trit::CATALOG {
        text.push_str(&format!(
            "| {} | {} | {} | {} |\n",
            entry.name, entry.kind, entry.languages, entry.mb
        ));
    }
    if let Some(default) = trit::known(trit::MODEL_REPO) {
        text.push_str(&format!(
            "\nExample: `{}`. The default model is {}; `TRIT_MODEL=<dir>` sets another.\n\n",
            default.download_command(),
            default.name
        ));
    }
    text.push_str("## Use it from code\n\n");
    text.push_str("Every library entry point defaults to CPU (`device = \"cpu\"`, `precision = \"auto\"`, `cache = true`). Opt into GPU with `device = \"gpu\"` (`Device::Gpu`) or `\"auto\"` (`Device::Auto`).\n\n");
    text.push_str(
        "- **Rust:** `trit = { git = \"https://github.com/Hi9841/trit\" }` in `Cargo.toml`\n",
    );
    text.push_str("- **Python:** `bindings/python/trit.py` with `trit-ffi` (`cargo build --release -p trit-ffi`)\n");
    text.push_str("- **C#:** `bindings/csharp/Trit.cs` with `trit-ffi`\n");
    text.push_str("- **Node or Bun:** `bindings/node/trit.mjs` plus `koffi` with `trit-ffi`\n");
    text.push_str("- **C, C++, Go, Swift, Zig, other FFI:** `include/trit.h` with `trit-ffi`\n");
    text.push_str("- **Shell or subprocess:** `trit transcribe <file.wav> --format json`\n\n");
    text.push_str("Full API signatures, model details, and contributor steps live in `docs/reference.md` and `AGENTS.md` (https://github.com/Hi9841/trit).\n");
    text
}

/// The rows of the model table (`| Name | Repository | Family | Languages |
/// MB |`) of a reference text that differ from `CATALOG`: a name it lacks,
/// a name that is not there, or another repository or size. The family and
/// languages columns are prose and stay free.
fn docs_problems(docs: &str) -> Vec<String> {
    let rows: Vec<Vec<&str>> = docs
        .lines()
        .skip_while(|line| !line.starts_with("| Name | Repository |"))
        .skip(2)
        .take_while(|line| line.starts_with('|'))
        .map(|line| line.trim_matches('|').split('|').map(str::trim).collect())
        .collect();
    let mut problems = Vec::new();
    for entry in trit::CATALOG {
        let mb = entry.mb.to_string();
        match rows.iter().find(|row| row.first() == Some(&entry.name)) {
            None => problems.push(format!("no row for {}", entry.name)),
            Some(row) if row.get(1) != Some(&entry.repo) || row.last() != Some(&mb.as_str()) => {
                problems.push(format!("{}: want {} and {} MB", entry.name, entry.repo, mb));
            }
            Some(_) => {}
        }
    }
    for row in &rows {
        if !trit::CATALOG
            .iter()
            .any(|entry| row.first() == Some(&entry.name))
        {
            problems.push(format!(
                "{} is not in `trit models`",
                row.first().unwrap_or(&"")
            ));
        }
    }
    problems
}

fn check_docs(file: &str) -> Result<(), ExitCode> {
    let docs = std::fs::read_to_string(file).map_err(|e| {
        error(
            &format!("cannot read {file}: {e}"),
            "trit skill --check-docs docs/reference.md",
        )
    })?;
    let problems = docs_problems(&docs);
    if problems.is_empty() {
        println!("docs: the model table of {} is current", toon(file));
        return Ok(());
    }
    Err(error(
        &format!(
            "the model table of {file} differs from `trit models`: {}",
            problems.join("; ")
        ),
        "change the rows of the table to the entries of src/catalog.rs",
    ))
}

/// The catalog as JSON, for the site: each model with its family name, the
/// files Trit reads (as the download command), and the default.
fn catalog_json() -> String {
    let models: Vec<serde_json::Value> = trit::CATALOG
        .iter()
        .map(|entry| {
            serde_json::json!({
                "name": entry.name,
                "repo": entry.repo,
                "kind": entry.kind,
                "family": entry.family(),
                "speech_to_text": entry.is_speech_to_text(),
                "languages": entry.languages,
                "mb": entry.mb,
                "file": entry.file,
                "download": entry.download_command(),
            })
        })
        .collect();
    let default = trit::known(trit::MODEL_REPO).map(|entry| entry.name);
    let catalog = serde_json::json!({ "default": default, "models": models });
    format!("{catalog:#}\n")
}

/// Fails when `file` is not `text`, the output of `fix`.
fn check_generated(file: &str, text: &str, what: &str, fix: &str) -> Result<(), ExitCode> {
    match std::fs::read_to_string(file) {
        Ok(committed) if committed.replace("\r\n", "\n") == text => {
            println!("{what}: {} is current", toon(file));
            Ok(())
        }
        Ok(_) => Err(error(
            &format!("{file} is stale"),
            &format!("{fix} > {file}"),
        )),
        Err(e) => Err(error(
            &format!("cannot read {file}: {e}"),
            &format!("{fix} > {file}"),
        )),
    }
}

fn run(parsed: &Parsed) -> Outcome {
    if parsed.switch("--catalog") {
        print!("{}", catalog_json());
        return Ok(ExitCode::SUCCESS);
    }
    let mut checked = false;
    if let Some(file) = parsed.value("--check-docs") {
        check_docs(file)?;
        checked = true;
    }
    if let Some(file) = parsed.value("--check-catalog") {
        check_generated(file, &catalog_json(), "catalog", "trit skill --catalog")?;
        checked = true;
    }
    if let Some(file) = parsed.value("--check") {
        check_generated(file, &skill_text(), "skill", "trit skill")?;
        checked = true;
    }
    if !checked {
        print!("{}", skill_text());
    }
    Ok(ExitCode::SUCCESS)
}
