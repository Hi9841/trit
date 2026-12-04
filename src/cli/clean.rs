//! `trit clean`, and the cleanup flags of `trit transcribe`.

use super::output::toon;
use super::{load_found, load_options, usage_error, Command, Format, Outcome, Parsed, CLEANUP};
use std::process::ExitCode;
use std::time::Instant;

const HELP: &str = "\
usage: trit clean <text>... [--model <dir>] [--styling <s>] [--structure <s>] [--context <c>] [--precision <p>] [--device <d>] [--no-cache] [--format toon|json|text]
  Rewrites a raw transcript as written text with Superwhisper S1-mini (English): removes
  fillers, resolves self-corrections, adds punctuation and casing, writes numbers and addresses.
  <text>          the raw transcript; several arguments join with spaces
  --model <dir>   S1-mini folder (default: TRIT_CLEANUP_MODEL, models/s1-mini, the Hugging Face cache)
  --styling       casual, semi-casual, semi-formal (default), formal
  --structure     prose (default), lists
  --context       general (default), email
  --precision     auto (default), int8, f16, f32, q8_0; as for `trit transcribe`
  --device        cpu (default), gpu (use the GPU; fails if no hardware adapter), auto (GPU for Parakeet when available, CPU otherwise). TRIT_DEVICE overrides
  --no-cache      do not read or write `<model>/.trit/` mapped weight caches. TRIT_CACHE=0 overrides
  --format        toon (default), json, text
examples:
  trit clean \"so um send the report by friday no wait thursday\"
  trit clean \"hey sarah can you send the numbers thanks john\" --context email";

pub(super) const COMMAND: Command = Command {
    name: "clean",
    help: HELP,
    values: &[
        "--model",
        "--styling",
        "--structure",
        "--context",
        "--format",
        "--precision",
        "--device",
    ],
    switches: &["--no-cache"],
    in_skill: true,
    run,
};

pub(super) fn style(parsed: &Parsed) -> Result<trit::Style, ExitCode> {
    trit::Style::named(
        parsed.value("--styling"),
        parsed.value("--structure"),
        parsed.value("--context"),
    )
    .map_err(|unknown| {
        usage_error(
            &format!("unknown {} `{}`", unknown.setting, unknown.value),
            &format!(
                "valid values for --{}: {}",
                unknown.setting,
                unknown.valid.join(", ")
            ),
        )
    })
}

pub(super) fn load_cleaner(
    explicit: Option<&str>,
    options: &trit::LoadOptions,
) -> Result<trit::Cleaner, ExitCode> {
    load_found(&CLEANUP, explicit, |dir| {
        trit::Cleaner::load_with(dir, options)
    })
    .map(|(_, cleaner)| cleaner)
}

fn run(parsed: &Parsed) -> Outcome {
    let format = Format::of(parsed, &["toon", "json", "text"])?;
    let style = style(parsed)?;
    if parsed.positional.is_empty() {
        return Err(usage_error(
            "clean needs the text to clean",
            "trit clean \"<raw transcript>\" [--styling semi-formal]",
        ));
    }
    let raw = parsed.positional.join(" ");
    let options = load_options(parsed)?;
    let cleaner = load_cleaner(parsed.value("--model"), &options)?;
    let started = Instant::now();
    let text = cleaner.clean(&raw, &style);
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    match format {
        Format::Text => println!("{text}"),
        Format::Json => println!(
            "{}",
            serde_json::json!({"text": text, "ms": ms, "styling": style.styling.name(),
                "structure": style.structure.name(), "context": style.context.name()})
        ),
        Format::Toon => {
            println!("ms: {ms:.0}");
            println!(
                "style: {} {} {}",
                style.styling.name(),
                style.structure.name(),
                style.context.name()
            );
            if text.is_empty() {
                println!("text: \"\" (the input was only fillers or noise)");
            } else {
                println!("text: {}", toon(&text));
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}
