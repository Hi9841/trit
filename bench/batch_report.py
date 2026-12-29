"""Recompute trial results from batch_bench output and the prepared WAV list."""

import csv
import json
import statistics
import sys
from pathlib import Path

from whisper_normalizer.english import EnglishTextNormalizer
from words import edits


def lines(path):
    data = path.read_bytes()
    # Windows PowerShell redirection may write UTF-16.
    encoding = "utf-16" if data.startswith(b"\xff\xfe") else "utf-8-sig"
    return data.decode(encoding).splitlines()


def report(folder):
    inputs = [Path(line) for line in lines(folder / "inputs.txt")]
    normalizer = EnglishTextNormalizer()
    refs = []
    for clip in inputs:
        path = Path("bench/clips") / clip.parent.name / clip.with_suffix(".txt").name
        refs.append(normalizer(path.read_text(encoding="utf-8-sig")).split())
    words = sum(map(len, refs))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["vulkan_mode", "trial", "clips", "audio_seconds", "elapsed_seconds",
                     "rtfx", "changed_texts", "word_errors", "reference_words"])
    baseline = None
    for mode in ("serial", "std", "int8", "mixed"):
        rates = []
        for trial, line in enumerate(lines(folder / (mode + ".jsonl")), 1):
            run = json.loads(line)
            texts = run["texts"]
            if len(texts) != len(refs) or run["size"] != (1 if mode == "serial" else len(inputs)):
                raise ValueError(f"Unexpected batch or corpus size in {mode}")
            if baseline is None:
                baseline = texts
            changed = sum(a != b for a, b in zip(baseline, texts, strict=True))
            errors = sum(edits(ref, normalizer(hyp).split()) for ref, hyp in zip(refs, texts, strict=True))
            rate = run["audio_s"] / run["seconds"]
            rates.append(rate)
            writer.writerow([mode, trial, len(inputs), run["audio_s"], run["seconds"],
                             round(rate, 4), changed, errors, words])
        print(f"{mode} median {statistics.median(rates):.2f}x", file=sys.stderr)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
