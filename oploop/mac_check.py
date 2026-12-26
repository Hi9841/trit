# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy", "scipy", "whisper-normalizer==0.1.12", "soundfile", "pyarrow"]
# ///
"""Apple Silicon verification. Run with uv run oploop/mac_check.py on an idle Mac on AC power.
Requires git, Rust stable and the Xcode command line tools. Uses a new directory per run.
Compare pinned Trit builds only. Do not compare these totals with a different clip set.
"""

import argparse
import hashlib
import json
import os
import platform
import statistics as stats
import subprocess
import sys
import time
import wave
from functools import partial
from pathlib import Path

BASE = "43a6477c73870a1733e245fa97093c1aeb666117"
REPO = Path(__file__).resolve().parents[1]
WHISPER = "whisper-turbo"
MOON = "moonshine-base"
CASES = {
    "whisper-cpu": (WHISPER, "cpu", [1, 5]),
    "whisper-metal": (WHISPER, "gpu", [1, 5]),
    "moonshine-metal": (MOON, "gpu", [1, 5]),
    "parakeet-cpu": ("parakeet-v3", "cpu", [1]),
    "unified-cpu": ("parakeet-unified", "cpu", [1]),
    "parakeet-metal": ("parakeet-v3", "gpu", [1]),
    "unified-metal": ("parakeet-unified", "gpu", [1]),
    "moonshine-cpu": (MOON, "cpu", [1, 5]),
}


def output(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def build(root, sha):
    if len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("Expected full commit SHA")
    src = root / sha
    subprocess.run(["git", "init", "-q", src], check=True)
    # A shallow checkout may lack the original report revision.
    source = REPO
    if subprocess.run(["git", "cat-file", "-e", sha], cwd=REPO, check=False).returncode:
        source = "https://github.com/Hi9841/trit.git"
    subprocess.run(
        ["git", "fetch", "-q", "--depth=1", source, sha], cwd=src, check=True
    )
    subprocess.run(["git", "checkout", "--detach", "-q", sha], cwd=src, check=True)
    if output("git", "rev-parse", "HEAD", cwd=src) != sha:
        raise RuntimeError("Wrong revision")
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--workspace"], cwd=src, check=True
    )
    return src


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise RuntimeError(f"Unexpected data in {path}")


def download(url, path):
    part = path.with_suffix(".part")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "1200", url, "-o", part],
        check=True,
    )
    part.replace(path)


def inputs(base, root, names, accuracy):
    sys.path.insert(0, str(base / "bench"))
    import librispeech

    lock = json.loads((REPO / "bench/benchmark.lock.json").read_text())
    for name in sorted(names):
        (info,) = lock["models"]["trit/" + name]
        path = root / "models" / name / Path(info["file"]).name
        path.parent.mkdir(parents=True, exist_ok=True)
        local = next(
            (
                f
                for f in (REPO / "models").rglob(path.name)
                if digest(f) == info["sha256"]
            ),
            None,
        )
        if local:
            path.symlink_to(local)
        else:
            download(
                "https://huggingface.co/" + info["from"].replace("@", "/resolve/"), path
            )
        verify(path, info["sha256"])
    for subset in ["clean", "other"] if accuracy else ["clean"]:
        parquet = root / (subset + ".parquet")
        folder = base / "bench/clips" / subset
        local = REPO / "bench/clips" / subset
        prefix = f"trit/bench/clips/{subset}/"
        files = {
            k.removeprefix(prefix): v
            for k, v in lock["clips"].items()
            if k.startswith(prefix)
        }
        if len(files) != 400:
            raise ValueError("Expected 200 locked WAV and transcript pairs")
        if all(
            (local / f).is_file() and digest(local / f) == h for f, h in files.items()
        ):
            folder.mkdir(parents=True, exist_ok=True)
            for f in files:
                (folder / f).symlink_to(local / f)
        else:
            download(librispeech.URL.format(subset=subset), parquet)
            librispeech.extract(parquet, folder, 200)
        for f, h in files.items():
            verify(folder / f, h)


def clips(base, n, accuracy=False):
    def length(path):
        with wave.open(str(path)) as w:
            return w.getnframes(), path.name

    files = sorted((base / "bench/clips/clean").glob("*.wav"), key=length)
    if len(files) != 200:
        raise RuntimeError("Expected 200 clean clips")
    if accuracy:
        other = sorted((base / "bench/clips/other").glob("*.wav"), key=length)
        if len(other) != 200:
            raise RuntimeError("Expected 200 other clips")
        return files + other
    return [files[(2 * i + 1) * len(files) // (2 * n)] for i in range(n)]


def side(base, model, device, beam, n, accuracy):
    sys.path[:0] = [str(base / p) for p in ("bench", "bindings/python", "oploop")]
    import trit
    from clip_audio import read_clip
    from whisper_normalizer.english import EnglishTextNormalizer
    from words import edits

    norm = EnglishTextNormalizer()
    messages = []
    trit.set_log(messages.append)
    gpu = trit.gpu_info() if device == "gpu" else ""
    if device == "gpu" and "Metal" not in gpu:
        raise RuntimeError(f"Expected Metal, found {gpu!r}")
    paths = clips(base, int(n), accuracy == "True")
    engine = trit.Trit(str(model), device=device)

    def call(samples):
        return engine.transcribe(samples, language="en", beam=int(beam))

    call(read_clip(paths[0]))
    rows = []
    for path in paths:
        audio = read_clip(path)
        cpu = time.process_time()
        start = time.perf_counter()
        text = call(audio)
        elapsed = time.perf_counter() - start
        paid = time.process_time() - cpu
        time.sleep(0.005)
        ref = norm(path.with_suffix(".txt").read_text()).split()
        rows.append(
            {
                "clip": path.parent.name + "/" + path.stem,
                "ms": 1000 * elapsed,
                "cpu_ms": 1000 * paid,
                "hyp": text,
                "words": len(ref),
                "errors": edits(ref, norm(text).split()),
            }
        )
    if any(
        "failed" in m.lower() or "the cpu" in m.lower() or "falling back" in m.lower()
        for m in messages
    ):
        raise RuntimeError(messages)
    if not all(x["hyp"].strip() for x in rows):
        raise RuntimeError("Empty transcript")
    print(json.dumps({"gpu": gpu, "messages": messages, "rows": rows}))


def compare(base, candidate, root, case, beam, rounds, control=False, accuracy=False):
    from paired_outputs import validate_outputs
    from scipy.stats import wilcoxon

    name, device, _ = CASES[case]
    n = 12 if case == "whisper-cpu" else 20
    tag = "accuracy" if accuracy else "control" if control else "speed"
    stem = f"{case}-b{beam}-{tag}"
    runs = {"A": [], "B": []}
    adapters = set()
    for r in range(rounds):
        for label in "AB" if r % 2 == 0 else "BA":
            src = base if label == "A" or control else candidate
            lib = src / "target/release/libtrit_ffi.dylib"
            if not lib.is_file():
                raise FileNotFoundError(lib)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--side",
                str(base),
                str(root / "models" / name),
                device,
                str(beam),
                str(n),
                str(accuracy),
            ]
            data = json.loads(
                subprocess.check_output(
                    cmd,
                    text=True,
                    cwd=base,
                    timeout=7200,
                    env=dict(os.environ, TRIT_LIB=str(lib)),
                )
            )
            adapters.add(data["gpu"])
            (root / f"{stem}-{r + 1}-{label}.json").write_text(json.dumps(data))
            rows = data["rows"]
            runs[label].append(rows)
            print(
                stem, r + 1, label, round(sum(x["ms"] for x in rows)), "ms", flush=True
            )
    if len(adapters) != 1:
        raise RuntimeError("Device changed between runs")
    try:
        validate_outputs(runs)
    except ValueError as e:
        # A mismatch invalidates the cell. Keep the raw rows for diagnosis.
        return {"name": stem, "exact": False, "reason": str(e), "passes": False}
    ref = runs["A"][0]
    result = {
        "name": stem,
        "adapter": adapters.pop(),
        "clips": len(ref),
        "rounds": rounds,
        "exact": True,
        "errors": sum(x["errors"] for x in ref),
        "words": sum(x["words"] for x in ref),
    }
    if not accuracy:
        totals = {
            s: [sum(x["ms"] for x in rows) for rows in v] for s, v in runs.items()
        }
        med = {
            s: [stats.median(row[i]["ms"] for row in v) for i in range(len(ref))]
            for s, v in runs.items()
        }
        ratios = [b / a for a, b in zip(med["A"], med["B"])]
        result.update(
            total_ms=totals,
            median_ms={s: stats.median(v) for s, v in totals.items()},
            ratio=stats.median(ratios),
            p=float(wilcoxon(med["A"], med["B"]).pvalue)
            if med["A"] != med["B"]
            else 1.0,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES)
    parser.add_argument(
        "--accuracy",
        action="store_true",
        help="Also compare all 400 real speech transcripts per case",
    )
    parser.add_argument(
        "--threads", type=int, help="Run both sides with this thread count"
    )
    args = parser.parse_args()
    cases = args.cases or list(CASES)
    head = output("git", "rev-parse", "HEAD", cwd=REPO)
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("Native Apple Silicon required")
    for k in list(os.environ):
        if k.startswith("TRIT_") or k in (
            "CARGO_TARGET_DIR",
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
        ):
            del os.environ[k]
    if args.threads is not None:
        if args.threads <= 0:
            parser.error("--threads must be positive")
        os.environ["TRIT_THREADS"] = str(args.threads)
    root = REPO / "target" / time.strftime("mac-check-%Y%m%d-%H%M%S")
    root.mkdir(parents=True)
    print(root, flush=True)
    info = {
        "base": BASE,
        "candidate": head,
        "cpu": output("sysctl", "-n", "machdep.cpu.brand_string"),
        "macos": platform.mac_ver()[0],
        "threads": args.threads or "default",
        "rust": output("rustc", "-V"),
        "cores": output("sysctl", "-n", "hw.physicalcpu"),
    }
    (root / "machine.json").write_text(json.dumps(info, indent=2))
    candidate = build(root, head)
    subprocess.run(
        [
            "cargo",
            "test",
            "--release",
            "--locked",
            "-p",
            "trit",
            "--lib",
            "--",
            "gpu::metal",
            "whole_products_only",
            "q8_encoder_skips",
        ],
        cwd=candidate,
        env=dict(os.environ, TRIT_TEST_REQUIRE_GPU="1"),
        check=True,
    )
    base = build(root, BASE)
    inputs(base, root, {CASES[c][0] for c in cases}, args.accuracy)
    sys.path.insert(0, str(base / "oploop"))
    for case in cases:
        for beam in CASES[case][2]:
            run = partial(compare, base, candidate, root, case, beam)

            control = run(4, control=True)
            test = run(6)
            rows = [control, test]
            if args.accuracy:
                rows.append(run(1, accuracy=True))
            test["passes"] = False
            if all(r["exact"] for r in rows):
                noise = max(
                    0.01,
                    abs(control["ratio"] - 1),
                    abs(control["median_ms"]["B"] / control["median_ms"]["A"] - 1),
                )
                test["stable_control"] = noise <= 0.03
                test["passes"] = (
                    test["stable_control"]
                    and test["ratio"] < 1 - noise
                    and test["p"] < 0.01
                    and test["median_ms"]["B"] < test["median_ms"]["A"] * (1 - noise)
                    and head != BASE
                )
            with (root / "summary.jsonl").open("a") as f:
                for row in rows:
                    print(json.dumps(row), file=f)
                    print(json.dumps(row), flush=True)
    summary = root / "summary.jsonl"
    rows = [json.loads(line) for line in summary.read_text().splitlines()]
    report = root / "comparison.json"
    report.write_text(json.dumps({"machine": info, "results": rows}, indent=2))
    print("Results", report)
    if not all(row["exact"] for row in rows):
        raise SystemExit("Transcript mismatch. See the raw per-round JSON files.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--side"]:
        side(Path(sys.argv[2]), *sys.argv[3:])
    else:
        main()
