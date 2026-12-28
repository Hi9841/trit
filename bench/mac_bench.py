"""Run the six Q8_0 checkpoints on identical CPU and Metal inputs.

    uv run --no-project --with numpy --with whisper-normalizer==0.1.12 \
        python bench/mac_bench.py --clips 20 --rounds 3 --out target/mac-speed

Use --clips 456 --rounds 1 for accuracy. Build trit-ffi in release mode first.
Each model/device pair gets a new process. TRIT_LIB can select a different build.

To compare with a saved release, add --with scipy to uv and pass
--before /path/to/old/libtrit_ffi.dylib --rounds 6 to this script.
The candidate is TRIT_LIB or the current release. Runs alternate which build
goes first. comparison.json records throughput and process CPU seconds per
pass, summed across threads. The CPU time includes host work on Metal.
"""
import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import wave
from importlib.metadata import version
from pathlib import Path

from comparison_report import COUNTS

ROOT = Path(__file__).resolve().parents[1]
NORMALIZER_VERSION = "0.1.12"

sys.path.insert(0, str(ROOT / "oploop"))
from paired_outputs import gpu_fallback, paired_latency, validate_outputs

MODELS = {
    "parakeet-v3": "models/gguf-v3-q8_0",
    "parakeet-unified": "models/gguf-unified-q8_0",
    "cohere-2b": "models/cohere-transcribe-2.0-q8_0",
    "cohere-nano": "target/arena/cohere/trit-nano",
    "whisper-turbo": "models/whisper-large-v3-turbo-q8_0",
    "moonshine-base": "models/moonshine-base-q8_0",
}
CLIPS = ROOT / "bench/clips"


def panel(count):
    """Use the midpoints of equal-size bins in the duration-sorted corpus."""
    rows = []
    for name, expected in COUNTS.items():
        paths = sorted((CLIPS / name).glob("*.wav"))
        if len(paths) != expected:
            raise ValueError(f"Expected {expected} recordings in {name}, found {len(paths)}")
        for path in paths:
            with wave.open(str(path)) as wav:
                rows.append((wav.getnframes() / wav.getframerate(), path))
    rows.sort()
    if not 1 <= count <= len(rows):
        raise ValueError(f"Choose between 1 and {len(rows)} clips")
    return [rows[(2 * i + 1) * len(rows) // (2 * count)][1] for i in range(count)]


def panel_fingerprint(paths):
    if version("whisper-normalizer") != NORMALIZER_VERSION:
        raise ValueError(f"Use whisper-normalizer=={NORMALIZER_VERSION}")
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(json.dumps([path.parent.name, path.name], separators=(",", ":")).encode())
        for source in (path, path.with_suffix(".txt")):
            with source.open("rb") as f:
                digest.update(hashlib.file_digest(f, "sha256").digest())
    return digest.hexdigest()


def paired_speed(runs, digest):
    """Throughput uses whole passes. The paired test uses one median per clip."""
    validate_outputs(runs)
    if len(runs["A"]) % 2:
        raise ValueError("Alternating order needs an even number of rounds")
    seconds = runs["A"][0][0]["audio_s"]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid audio duration")
    times = {}
    cpu = {}
    for key, side in (("before", "A"), ("after", "B")):
        times[key] = []
        cpu[key] = []
        for rows in runs[side]:
            if rows[0]["left_gpu"]:
                raise ValueError("GPU fallback during comparison")
            if rows[0]["corpus_sha256"] != digest or rows[0]["audio_s"] != seconds:
                raise ValueError("Different audio or references during comparison")
            if any(not math.isfinite(r["ms"]) or r["ms"] <= 0 for r in rows):
                raise ValueError("Invalid clip timing")
            if any(not math.isfinite(r["cpu"]) or r["cpu"] < 0 for r in rows):
                raise ValueError("Invalid process CPU time")
            times[key].append(sum(r["ms"] for r in rows) / 1000)
            cpu[key].append(sum(r["cpu"] for r in rows) / 1000)

    before, after = (seconds / statistics.median(times[k]) for k in ("before", "after"))
    cpu_before, cpu_after = (statistics.median(cpu[k]) for k in ("before", "after"))
    if min(cpu_before, cpu_after) <= 0:
        raise ValueError("Missing process CPU time")
    ratio, p = paired_latency(runs)
    verdict = "inconclusive"
    if p < 0.01:
        if ratio < 0.99 and after > before * 1.01:
            verdict = "faster"
        elif ratio > 1.01 and after < before * 0.99:
            verdict = "slower"
    return dict(before_xrt=before, after_xrt=after, change_pct=100 * (after / before - 1),
                process_cpu_s=cpu, process_cpu_pct=100 * (cpu_after / cpu_before - 1),
                audio_s=seconds, wall_s=times, latency_ratio=ratio, paired_p=p, verdict=verdict,
                errors=sum(r["errors"] for r in runs["A"][0]))


def overall(results):
    """Weight each job equally, then measure all the jobs run in sequence."""
    rates = {}
    for key in ("before", "after"):
        rates[key] = statistics.geometric_mean(r[f"{key}_xrt"] for r in results)
    serial = {k: sum(r["audio_s"] for r in results) / sum(statistics.median(r["wall_s"][k]) for r in results)
              for k in rates}
    for row in (rates, serial):
        row["change_pct"] = 100 * (row["after"] / row["before"] - 1)
    return dict(geometric_mean_xrt=rates, sequential_xrt=serial)


def environment(device):
    env = dict(os.environ, TRIT_DEVICE="gpu" if device == "metal" else "cpu")
    env.pop("TRIT_THREADS", None)
    if device == "cpu":
        env["TRIT_THREADS"] = str(os.cpu_count())
    return env


def compare(args, lib, digest):
    before = args.before.resolve(strict=True)
    libraries = {"before": before, "after": lib}

    def hashes():
        return {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in libraries.items()}

    builds = hashes()
    results = []
    for model in args.models:
        for device in args.devices:
            path = args.out / f"{model}-{device}.json"
            cmd = [sys.executable, str(ROOT / "oploop/ab.py"), str(ROOT / MODELS[model]),
                   str(before), str(lib), "--mac-clips", str(args.clips), "--alternate-order",
                   "--rounds", str(args.rounds), "--save", str(path)]
            with path.with_suffix(".log").open("w", encoding="utf-8") as log:
                subprocess.run(cmd, env=environment(device), check=True, stdout=log)
            result = paired_speed(json.loads(path.read_text(encoding="utf-8")), digest)
            results.append(dict(model=model, device=device, **result))
            cpu = result["process_cpu_s"]
            print(f"{model:18} {device:6} {result['before_xrt']:6.1f}x -> {result['after_xrt']:6.1f}x "
                  f"{result['change_pct']:+6.1f}%  {result['verdict']:12}  "
                  f"CPU {statistics.median(cpu['before']):.3f}s -> {statistics.median(cpu['after']):.3f}s "
                  f"{result['process_cpu_pct']:+6.1f}%", flush=True)
    if builds != hashes():
        raise ValueError("A library changed during comparison")
    totals = overall(results)
    for label, row in totals.items():
        print(f"{label:25} {row['before']:6.1f}x -> {row['after']:6.1f}x {row['change_pct']:+6.1f}%")
    report = dict(library_sha256=builds, corpus_sha256=digest, whisper_normalizer=NORMALIZER_VERSION,
                  clips=args.clips, rounds=args.rounds, beam=1, cpu_threads=os.cpu_count(),
                  results=results, overall=totals)
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def measure(model, device, paths, rounds):
    from clip_audio import read_clip
    from whisper_normalizer.english import EnglishTextNormalizer
    from words import edits

    sys.path.insert(0, str(ROOT / "bindings/python"))
    import trit

    messages = []
    trit.set_log(messages.append)
    audio = [read_clip(p) for p in paths]
    seconds = sum(map(len, audio)) / 16000
    with trit.Trit(str(ROOT / MODELS[model]), device="gpu" if device == "metal" else "cpu") as engine:
        def run(samples):
            return engine.transcribe(samples, language="en", beam=1)

        run(read_clip(CLIPS / "tech/tech-01.wav"))
        times = []
        for i in range(rounds):
            start = time.perf_counter()
            texts = [run(x) for x in audio]
            times.append(time.perf_counter() - start)
            if i and texts != first:
                raise ValueError(f"Different transcripts on round {i + 1}")
            first = texts
        if any(gpu_fallback(m) for m in messages):
            raise RuntimeError(f"GPU fallback in {model}: {messages}")

    normalize = EnglishTextNormalizer()
    words = errors = 0
    for p, hyp in zip(paths, first, strict=True):
        ref = normalize(p.with_suffix(".txt").read_text(encoding="utf-8-sig")).split()
        words += len(ref)
        errors += edits(ref, normalize(hyp).split())
    return dict(model=model, device=device, beam=1, engine=trit.version(),
                adapter=trit.gpu_info() if device == "metal" else os.environ["TRIT_THREADS"] + " CPU threads",
                clips=[p.relative_to(CLIPS).with_suffix("").as_posix() for p in paths], texts=first,
                audio_s=seconds, wall_s=times, xrt=seconds / statistics.median(times),
                errors=errors, words=words, wer=100 * errors / words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=int, default=20)
    parser.add_argument("--rounds", type=int, help="Passes per build (3 alone, 6 with --before)")
    parser.add_argument("--before", type=Path, help="Compare a saved library to TRIT_LIB or the release build")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--devices", nargs="+", choices=["cpu", "metal"], default=["cpu", "metal"])
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rounds is None:
        args.rounds = 6 if args.before else 3
    if args.rounds < 1 or (args.before and args.rounds % 2):
        parser.error("Use positive rounds and an even count with --before")
    paths = panel(args.clips)
    digest = panel_fingerprint(paths)
    lib = Path(os.environ.get("TRIT_LIB", ROOT / "target/release/libtrit_ffi.dylib")).resolve(strict=True)
    if args.child:
        row = measure(args.models[0], args.devices[0], paths, args.rounds)
        if digest != panel_fingerprint(paths):
            raise ValueError("Recordings changed during the run")
        row.update(corpus_sha256=digest, whisper_normalizer=NORMALIZER_VERSION,
                   library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest())
        print(json.dumps(row))
        return

    args.out.mkdir(parents=True, exist_ok=True)
    if args.before:
        compare(args, lib, digest)
        return
    for model in args.models:
        for device in args.devices:
            env = dict(environment(device), TRIT_LIB=str(lib))
            cmd = [sys.executable, __file__, "--child", "--out", str(args.out), "--models", model,
                   "--devices", device, "--clips", str(args.clips), "--rounds", str(args.rounds)]
            result = subprocess.check_output(cmd, text=True, env=env)
            row = json.loads(result)
            if row["corpus_sha256"] != digest:
                raise ValueError("Recordings changed between runs")
            (args.out / f"{model}-{device}.json").write_text(result, encoding="utf-8")
            print(f"{model:18} {device:6} {row['xrt']:6.1f}x  {row['errors']}/{row['words']} errors", flush=True)


if __name__ == "__main__":
    main()
