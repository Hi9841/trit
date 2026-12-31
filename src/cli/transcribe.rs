//! `trit transcribe`.

use super::clean::{load_cleaner, style};
use super::output::{print_help, slashes, tilde, toon};
use super::{
    error, load_found, load_options, usage_error, Command, Format, Outcome, Parsed, SPEECH,
};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

/// Longer transcripts in a list of several files are cut here; `--full` keeps them.
const PREVIEW_CHARS: usize = 500;

pub(super) const HELP: &str = "\
usage: trit transcribe <path>... [--model <dir>] [--language <code>] [--dictionary <file>] [--task <t>] [--timestamps] [--cleanup] [--precision <p>] [--device <d>] [--no-cache] [--beam <n>] [--format toon|json|text] [--full] [--stream]
  <path>          a WAV file (16 kHz, or another rate: Trit resamples it), or a folder: every .wav file in it and its subfolders
  --model <dir>   speech model folder or `trit models` name: Parakeet, Canary, Whisper, Moonshine (default: TRIT_MODEL, then the places `trit doctor` lists)
  --language <code>  spoken language, ISO 639-1 (en, de, ...); default: the model detects it
  --dictionary <file>  terms to favor, one per line (names, product words)
  --task <t>      transcribe (default), or translate into English (multilingual Whisper, Canary)
  --timestamps    timed segments too: sentences for Parakeet, windows of up to 30 s (40 s Canary) for the others
  --cleanup       clean each transcript with S1-mini (see `trit clean --help`); ms then includes it
  --cleanup-model <dir>, --styling, --structure, --context  as for `trit clean`
  --precision     auto (default: int8 for layers 384 wide and more, f16 below; a GGUF file keeps its stored types), int8 (least memory), f16, f32 (as the reference runtimes), q8_0 (ggml's Q8_0, as llama.cpp and transcribe.cpp run it)
  --device        cpu (default), gpu (use the GPU; fails if no hardware adapter), auto (GPU for Parakeet, Whisper on CUDA, Cohere Transcribe 2 on CUDA or Metal; CPU otherwise). TRIT_DEVICE overrides
  --no-cache      do not read or write `<model>/.trit/` mapped weight caches. TRIT_CACHE=0 overrides
  --beam <n>      beams for Whisper, Moonshine, and Canary (default: 5 for Whisper and Moonshine, 1 (greedy) for Canary; at most 16)
  --format        toon (default), json (full text, for programs), text (one transcript per line)
  --full          do not cut transcripts longer than 500 characters in a list of several files
  --stream        with --format text only, print each file's transcript as it finishes (WAV read errors still come last)
examples:
  trit transcribe meeting.wav
  trit transcribe clips/ --format json
  trit transcribe take.wav --dictionary terms.txt --cleanup
  trit transcribe interview.wav --model models/whisper-large-v3-turbo --language de
  trit transcribe meeting.wav --device gpu";

pub(super) const COMMAND: Command = Command {
    name: "transcribe",
    help: HELP,
    values: &[
        "--model",
        "--language",
        "--dictionary",
        "--format",
        "--cleanup-model",
        "--styling",
        "--structure",
        "--context",
        "--precision",
        "--device",
        "--beam",
        "--task",
    ],
    switches: &[
        "--full",
        "--cleanup",
        "--timestamps",
        "--no-cache",
        "--stream",
    ],
    in_skill: true,
    run,
};

struct Row {
    file: String,
    seconds: f64,
    ms: f64,
    text: String,
    /// With `--timestamps` only.
    segments: Vec<trit::Segment>,
}

impl Row {
    /// The lines of `--format text`.
    fn text_lines(&self) -> Vec<String> {
        if self.segments.is_empty() {
            return vec![self.text.clone()];
        }
        self.segments
            .iter()
            .map(|s| format!("[{:.2}-{:.2}] {}", s.start, s.end, s.text))
            .collect()
    }

    fn print_text(&self) {
        for line in self.text_lines() {
            println!("{line}");
        }
    }
}

/// The format, and whether to print each transcript as its file finishes.
fn output_mode(parsed: &Parsed) -> Result<(Format, bool), ExitCode> {
    let format = Format::of(parsed, &["toon", "json", "text"])?;
    let stream = parsed.switch("--stream");
    if stream && format != Format::Text {
        return Err(usage_error(
            "--stream needs --format text",
            "trit transcribe <path> --format text --stream",
        ));
    }
    Ok((format, stream))
}

fn run(parsed: &Parsed) -> Outcome {
    let (format, stream) = output_mode(parsed)?;
    if parsed.positional.is_empty() {
        return Err(usage_error(
            "transcribe needs a WAV file or a folder",
            "trit transcribe <file.wav> [--format json]",
        ));
    }
    let mut files = Vec::new();
    let mut visited = std::collections::HashSet::new();
    for path in &parsed.positional {
        let path = PathBuf::from(path);
        if path.is_dir() {
            wav_files(&path, &mut files, &mut visited);
        } else if path.is_file() {
            files.push(path);
        } else {
            return Err(error(
                &format!("{} does not exist", path.display()),
                "give a .wav file or a folder of them: trit transcribe <path>",
            ));
        }
    }
    if files.is_empty() {
        println!(
            "files: 0 WAV files found in {}",
            toon(&parsed.positional.join(" "))
        );
        return Ok(ExitCode::SUCCESS);
    }
    let terms = parsed
        .value("--dictionary")
        .map(|file| {
            std::fs::read_to_string(file).map_err(|e| {
                error(
                    &format!("cannot read dictionary {file}: {e}"),
                    "give a text file with one term per line: --dictionary <file>",
                )
            })
        })
        .transpose()?
        .map(|text| text.lines().map(str::to_string).collect::<Vec<_>>());
    let options = trit::Options {
        language: parsed.value("--language").and_then(trit::language_code),
        beam: match parsed.value("--beam").map(str::parse::<usize>) {
            None => 0,
            Some(Ok(beam)) if beam >= 1 => beam,
            Some(_) => {
                return Err(usage_error(
                    "--beam needs a whole number of 1 or more",
                    "--beam 5",
                ))
            }
        },
        task: match parsed.value("--task").map(trit::Task::parse) {
            None => trit::Task::Transcribe,
            Some(Some(task)) => task,
            Some(None) => {
                return Err(usage_error(
                    "unknown task",
                    &format!("valid tasks: {}", trit::Task::NAMES.join(", ")),
                ))
            }
        },
        ..trit::Options::default()
    };
    let style = style(parsed)?;
    let load = load_options(parsed)?;
    let cleaner = (parsed.switch("--cleanup") || parsed.value("--cleanup-model").is_some())
        .then(|| load_cleaner(parsed.value("--cleanup-model"), &load))
        .transpose()?;
    let (model_dir, engine) = load_found(&SPEECH, parsed.value("--model"), |dir| {
        trit::Trit::load_with(dir, &load)
    })?;
    engine
        .check(&options)
        .map_err(|e| usage_error(&e, "--language en; without --language the model detects it"))?;
    let skipped = terms
        .map(|terms| engine.set_dictionary(&terms, trit::BiasWeights::default()))
        .unwrap_or_default();

    let mut rows = Vec::new();
    let mut failed = Vec::new();
    #[cfg(feature = "profile")]
    let mut busy_ms = -0.0; // As `sum` gives for no rows.
    for file in &files {
        let samples = match trit::read_wav(file) {
            Ok(samples) => samples,
            Err(e) => {
                failed.push((slashes(file), e));
                continue;
            }
        };
        #[cfg(feature = "profile")]
        let before = profile::Marks::now();
        let started = Instant::now();
        let (mut text, segments) =
            engine.transcript(&samples, &options, parsed.switch("--timestamps"));
        #[cfg(feature = "profile")]
        before.line(samples.len(), started);
        if let Some(cleaner) = &cleaner {
            text = cleaner.clean(&text, &style);
        }
        let row = Row {
            file: slashes(file),
            seconds: samples.len() as f64 / f64::from(trit::SAMPLE_RATE),
            ms: started.elapsed().as_secs_f64() * 1000.0,
            text,
            segments,
        };
        #[cfg(feature = "profile")]
        {
            busy_ms += row.ms;
        }
        if stream {
            row.print_text();
        } else {
            rows.push(row);
        }
    }

    #[cfg(feature = "profile")]
    profile::table(files.len() - failed.len(), busy_ms);
    match format {
        Format::Text => {
            for row in &rows {
                row.print_text();
            }
            for (file, e) in &failed {
                println!("error: {file}: {e}");
            }
        }
        Format::Json => print_json(&model_dir, &rows, &failed, &skipped),
        Format::Toon => print_toon(
            &model_dir,
            &rows,
            &failed,
            &skipped,
            parsed.switch("--full"),
        ),
    }
    engine.leave();
    std::mem::forget(cleaner);
    if failed.is_empty() {
        Ok(ExitCode::SUCCESS)
    } else {
        Err(ExitCode::FAILURE)
    }
}

/// The lines of a profile build, on stderr: stdout stays the result.
#[cfg(feature = "profile")]
#[allow(clippy::print_stderr)]
mod profile {
    use std::sync::atomic::Ordering::Relaxed;
    use trit::prof::{counted, Stage, ALLOCATED_BYTES, ALLOCATIONS};

    /// The counters before one call.
    pub struct Marks(u64, u64, u64, u64);

    impl Marks {
        pub fn now() -> Self {
            Self(
                ALLOCATIONS.load(Relaxed),
                ALLOCATED_BYTES.load(Relaxed),
                counted(Stage::Moves),
                counted(Stage::Jobs),
            )
        }

        /// One line for the call that ran since `now`.
        pub fn line(&self, samples: usize, started: std::time::Instant) {
            let after = Self::now();
            eprintln!(
                "call {:.2} s {:.2} ms allocations {} bytes {} moves {} jobs {} here {} away {} home {}",
                samples as f64 / f64::from(trit::SAMPLE_RATE),
                started.elapsed().as_secs_f64() * 1000.0,
                after.0 - self.0,
                after.1 - self.1,
                after.2 - self.2,
                after.3 - self.3,
                counted(Stage::BusyHere),
                counted(Stage::BusyAway),
                counted(Stage::Home)
            );
        }
    }

    pub fn table(calls: usize, busy_ms: f64) {
        eprint!(
            "profile: {calls} calls, {busy_ms:.1} ms\n{}{}",
            trit::prof::report(),
            trit::prof::products()
        );
    }
}

fn wav_files(
    dir: &Path,
    files: &mut Vec<PathBuf>,
    visited: &mut std::collections::HashSet<PathBuf>,
) {
    if let Ok(canon) = dir.canonicalize() {
        if !visited.insert(canon) {
            return;
        }
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        // The entry already names its type, so only what may be a folder needs
        // a lookup. A folder that cannot be opened is not one to `is_dir`, and
        // with the name of a WAV file it must still give a read error.
        let may_be_dir = entry.file_type().map_or(true, |file_type| {
            file_type.is_dir() || file_type.is_symlink()
        });
        let is_dir = may_be_dir && path.is_dir();
        if is_dir
            || path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
        {
            paths.push((path, is_dir));
        }
    }
    paths.sort();
    for (path, is_dir) in paths {
        if is_dir {
            wav_files(&path, files, visited);
        } else {
            files.push(path);
        }
    }
}

fn summary(rows: &[Row]) -> (f64, f64) {
    // fold from 0.0: a float `sum` of nothing is -0.0.
    let audio = rows.iter().fold(0.0, |total, row| total + row.seconds);
    let busy = rows.iter().fold(0.0, |total, row| total + row.ms) / 1000.0;
    (audio, busy)
}

fn print_toon(
    model: &Path,
    rows: &[Row],
    failed: &[(String, String)],
    skipped: &[String],
    full: bool,
) {
    let (audio, busy) = summary(rows);
    println!("model: {}", toon(&tilde(model)));
    println!(
        "files: {} transcribed, {} failed, {audio:.1} s of audio in {busy:.2} s ({:.0}x realtime)",
        rows.len(),
        failed.len(),
        if busy > 0.0 { audio / busy } else { 0.0 }
    );
    if !skipped.is_empty() {
        println!(
            "dictionary_skipped[{}]: {}",
            skipped.len(),
            skipped
                .iter()
                .map(|t| toon(t))
                .collect::<Vec<_>>()
                .join(",")
        );
    }
    let mut cut = 0;
    if !rows.is_empty() {
        println!("results[{}]{{file,seconds,ms,text}}:", rows.len());
        for row in rows {
            let mut text = row.text.clone();
            if rows.len() > 1 && !full && text.chars().count() > PREVIEW_CHARS {
                let total = text.chars().count();
                text = text.chars().take(PREVIEW_CHARS).collect::<String>()
                    + &format!("... (cut, {total} chars)");
                cut += 1;
            }
            println!(
                "  {},{:.1},{:.0},{}",
                toon(&row.file),
                row.seconds,
                row.ms,
                toon(&text)
            );
        }
    }
    let segments: Vec<(&str, &trit::Segment)> = rows
        .iter()
        .flat_map(|row| row.segments.iter().map(|s| (row.file.as_str(), s)))
        .collect();
    if !segments.is_empty() {
        println!("segments[{}]{{file,start,end,text}}:", segments.len());
        for (file, s) in segments {
            println!(
                "  {},{:.2},{:.2},{}",
                toon(file),
                s.start,
                s.end,
                toon(&s.text)
            );
        }
    }
    if !failed.is_empty() {
        println!("errors[{}]{{file,error}}:", failed.len());
        for (file, e) in failed {
            println!("  {},{}", toon(file), toon(e));
        }
    }
    if cut > 0 {
        print_help(&[format!(
            "{cut} transcripts were cut; add --full or --format json for the whole text"
        )]);
    }
}

fn print_json(model: &Path, rows: &[Row], failed: &[(String, String)], skipped: &[String]) {
    let (audio, busy) = summary(rows);
    let value = serde_json::json!({
        "model": model.display().to_string(),
        "audio_seconds": audio,
        "busy_seconds": busy,
        "results": rows.iter().map(|row| serde_json::json!({
            "file": row.file,
            "seconds": row.seconds,
            "ms": row.ms,
            "text": row.text,
            "segments": row.segments.iter().map(trit::Segment::json).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "errors": failed.iter().map(|(file, e)| serde_json::json!({"file": file, "error": e})).collect::<Vec<_>>(),
        "dictionary_skipped": skipped,
    });
    println!("{value}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mode(args: &[&str]) -> Result<(Format, bool), ExitCode> {
        let args: Vec<_> = args.iter().map(|arg| arg.to_string()).collect();
        output_mode(&super::super::parse(&COMMAND, &args).unwrap())
    }

    #[test]
    fn output_mode_without_flags() {
        assert_eq!(mode(&[]), Ok((Format::Toon, false)));
    }

    #[test]
    fn output_mode_with_text() {
        assert_eq!(mode(&["--format", "text"]), Ok((Format::Text, false)));
    }

    #[test]
    fn output_mode_with_text_and_stream() {
        assert_eq!(
            mode(&["--format", "text", "--stream"]),
            Ok((Format::Text, true))
        );
    }

    #[test]
    fn output_mode_with_stream_alone() {
        assert_eq!(mode(&["--stream"]), Err(ExitCode::from(2)));
    }

    #[test]
    fn output_mode_with_json_and_stream() {
        assert_eq!(
            mode(&["--format", "json", "--stream"]),
            Err(ExitCode::from(2))
        );
    }

    #[test]
    fn output_mode_with_an_unknown_format() {
        assert_eq!(mode(&["--format", "xml"]), Err(ExitCode::from(2)));
    }

    fn row(segments: Vec<trit::Segment>) -> Row {
        Row {
            file: "take.wav".into(),
            seconds: 3.0,
            ms: 20.0,
            text: "Hello. Goodbye.".into(),
            segments,
        }
    }

    #[test]
    fn text_lines_without_segments() {
        assert_eq!(row(vec![]).text_lines(), ["Hello. Goodbye."]);
    }

    #[test]
    fn text_lines_with_segments() {
        let segment = |start, end, text: &str| trit::Segment {
            start,
            end,
            text: text.into(),
        };
        let segments = vec![segment(0.0, 1.5, "Hello."), segment(1.5, 3.0, "Goodbye.")];
        assert_eq!(
            row(segments).text_lines(),
            ["[0.00-1.50] Hello.", "[1.50-3.00] Goodbye."]
        );
    }

    /// The WAV files in a new folder of `files` that is given `times` times.
    fn wav_files_in(name: &str, files: &[&str], times: usize) -> Vec<String> {
        let dir =
            std::env::temp_dir().join(format!("trit-wav-files-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for file in files {
            let path = dir.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "").unwrap();
        }
        let mut found = Vec::new();
        let mut visited = std::collections::HashSet::new();
        for _ in 0..times {
            wav_files(&dir, &mut found, &mut visited);
        }
        std::fs::remove_dir_all(&dir).unwrap();
        found
            .iter()
            .map(|path| slashes(path.strip_prefix(&dir).unwrap()))
            .collect()
    }

    #[test]
    fn wav_files_among_other_files() {
        assert_eq!(
            wav_files_in("other", &["b.WAV", "a.wav", "notes.txt", "wav"], 1),
            ["a.wav", "b.WAV"]
        );
    }

    #[test]
    fn wav_files_of_subfolders_in_name_order() {
        assert_eq!(
            wav_files_in("nested", &["c.wav", "b/z.wav", "a.wav"], 1),
            ["a.wav", "b/z.wav", "c.wav"]
        );
    }

    #[test]
    fn wav_files_of_a_folder_named_like_a_file() {
        assert_eq!(
            wav_files_in("named", &["take.wav/1.wav"], 1),
            ["take.wav/1.wav"]
        );
    }

    #[test]
    fn wav_files_of_an_empty_folder() {
        assert_eq!(wav_files_in("empty", &[], 1), [""; 0]);
    }

    #[test]
    fn wav_files_of_a_missing_folder() {
        let mut files = Vec::new();
        wav_files(
            Path::new("no-such-folder"),
            &mut files,
            &mut Default::default(),
        );
        assert_eq!(files, [""; 0].map(PathBuf::from));
    }

    /// Windows lets only some users make a link.
    #[cfg(unix)]
    #[test]
    fn wav_files_behind_links() {
        let dir = std::env::temp_dir().join(format!("trit-wav-links-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("music")).unwrap();
        std::fs::write(dir.join("music/a.wav"), "").unwrap();
        // To the folder around it, to a file, and to nothing.
        std::os::unix::fs::symlink(&dir, dir.join("music/around")).unwrap();
        std::os::unix::fs::symlink("a.wav", dir.join("music/b.wav")).unwrap();
        std::os::unix::fs::symlink("gone.wav", dir.join("music/c.wav")).unwrap();
        let mut files = Vec::new();
        wav_files(&dir, &mut files, &mut Default::default());
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            files,
            ["a.wav", "b.wav", "c.wav"].map(|name| dir.join("music").join(name))
        );
    }

    #[test]
    fn wav_files_of_a_folder_given_twice() {
        assert_eq!(wav_files_in("twice", &["a.wav"], 2), ["a.wav"]);
    }
}
