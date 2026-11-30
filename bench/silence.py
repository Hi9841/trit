# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "soundfile"]
# ///
"""Check quiet speech and silence through the CLI.

usage: uv run bench/silence.py <trit> <multilingual Whisper model folder>
       <Moonshine model folder> <English 16 kHz mono WAV> [--fleurs <fr_fr test WAV folder>]
       [--device cpu|gpu]
"""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf


FLEURS_QUIET = (
    "10043298898524273336", "1342051868789643204", "14348895125714870649",
    "161027952606316846", "16106836482408969060", "16238108457719488387",
    "7247907611588271766",
)


def transcribe(trit, model, language, device, files):
    result = subprocess.run(
        [str(trit), "transcribe", *map(str, files), "--model", str(model),
         "--language", language, "--device", device, "--format", "json"],
        check=True, capture_output=True, encoding="utf-8",
    )
    rows = json.loads(result.stdout)["results"]
    return {Path(row["file"]).stem: row["text"] for row in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trit", type=Path)
    parser.add_argument("whisper", type=Path)
    parser.add_argument("moonshine", type=Path)
    parser.add_argument("speech", type=Path)
    parser.add_argument("--fleurs", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()

    samples, rate = sf.read(args.speech)
    if rate != 16000 or samples.ndim != 1 or not np.any(samples):
        parser.error("speech must be a nonempty 16 kHz mono WAV with audible English speech")
    noise = np.random.default_rng(47).standard_normal(len(samples))
    noise_tail1 = np.random.default_rng(48).standard_normal(len(samples) + 1)
    noise_tail137 = np.random.default_rng(49).standard_normal(len(samples) + 137)
    time = np.arange(len(samples)) / rate
    quiet = samples * (0.0007 / np.sqrt(np.mean(samples**2)))
    # Pad with leading silence to a non-multiple-of-320 sample count so the
    # speech energy sits across the trailing partial 20 ms frame boundary too.
    pad_len = (320 - ((len(samples) - 137) % 320)) % 320
    tail_quiet = np.concatenate([np.zeros(len(samples) * 3 + pad_len, dtype=samples.dtype), quiet])
    tail_quiet *= min(1.0, 0.0007 / np.sqrt(np.mean(tail_quiet**2)))
    assert len(tail_quiet) % 320 != 0
    cases = {
        "speech": samples,
        "quiet-speech": quiet,
        "tail-quiet-speech": tail_quiet,
        "digital-silence": np.zeros_like(samples),
        "quiet-noise": noise * (0.0007 / np.sqrt(np.mean(noise**2))),
        "near-cutoff-noise": noise * (0.00098 / np.sqrt(np.mean(noise**2))),
        "tail-noise-1": noise_tail1 * (0.00098 / np.sqrt(np.mean(noise_tail1**2))),
        "tail-noise-137": noise_tail137 * (0.00098 / np.sqrt(np.mean(noise_tail137**2))),
        "quiet-hum": 0.00099 * np.sin(2 * np.pi * 60 * time),
    }
    speech_cases = {"speech", "quiet-speech", "tail-quiet-speech"}
    norm_words = lambda s: "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in s).split()
    failures = []
    with TemporaryDirectory() as tmp:
        files = []
        for name, audio in cases.items():
            path = Path(tmp) / f"{name}.wav"
            sf.write(path, audio, rate, subtype="FLOAT")
            files.append(path)
        for model in (args.whisper, args.moonshine):
            texts = transcribe(args.trit, model, "en", args.device, files)
            ref_words = set(norm_words(texts["speech"]))
            for name in cases:
                expected_speech = name in speech_cases
                if bool(texts[name].strip()) != expected_speech:
                    failures.append(f"{model.name}: {name} returned {texts[name]!r}")
                elif name == "quiet-speech" and ref_words:
                    got_words = set(norm_words(texts[name]))
                    if len(ref_words & got_words) * 2 < len(ref_words):
                        failures.append(
                            f"{model.name}: quiet-speech {texts[name]!r} diverges from {texts['speech']!r}"
                        )
    if args.fleurs:
        files = [args.fleurs / f"{stem}.wav" for stem in FLEURS_QUIET]
        texts = transcribe(args.trit, args.whisper, "fr", args.device, files)
        failures.extend(f"Whisper: {stem} returned no text" for stem in FLEURS_QUIET
                        if not texts[stem].strip())
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"{args.device}: quiet speech produces text; digital silence and steady quiet noise do not")


if __name__ == "__main__":
    main()
