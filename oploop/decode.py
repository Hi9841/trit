"""Compare audio-to-text latency and decoder profiles on the same English clips.

Run from the repository root. Save the CLI after each build. On Windows use
    forge build --llvm --release --workspace
    forge build --llvm --release -p trit --features profile
Use the same backend for both revisions when testing a code change. For example,
    uv run --no-project python oploop/decode.py --release A.exe B.exe --profile A-prof.exe B-prof.exe --output run.jsonl models/parakeet-redux

Each invocation loads one model and processes a sorted folder. The first
panel warms the release build. Profile totals include that
panel because Trit reports cumulative stage times. CUDA event times measure
device work only. Host spans include any waits inside the decoder.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile

CLIPS = (
    "tech/tech-28", "clean/4970-29095-0013", "other/3528-168669-0103",
    "clean/7127-75947-0016", "other/3997-182399-0013", "tech/tech-11",
)


def decoder(log, count):
    """Use device events for fused encoder/decoder paths without a host span."""
    events = re.findall(r"gpu profile (tdt_greedy|tdt_enc_proj|decoder_mega) ([\d.]+) ms", log)
    host = re.search(r"decoder, wall\s+([\d.]+) ms\s+(\d+)", log)
    if events and not host and sum(k != "tdt_enc_proj" for k, _ in events) == count:
        return "CUDA events", sum(float(ms) for _, ms in events) / count
    if host and not events and int(host[2]) == count:
        return "wall", float(host[1]) / count
    return "mixed or unavailable", None


def measure(binary, folder, model, device, profile, rounds):
    command = [binary, "transcribe", folder, "--model", model, "--language", "en",
               "--device", device, "--format", "json"]
    env = dict(os.environ, TRIT_DEVICE=device, TRIT_GPU_PROFILE=str(int(profile and device == "gpu")))
    result = subprocess.run(command, capture_output=True, encoding="utf-8", env=env, timeout=600)
    if result.returncode:
        raise ValueError(result.stdout + result.stderr)
    data = json.loads(result.stdout)
    rows = data["results"]
    n = len(CLIPS)
    if data["errors"] or len(rows) != n * (rounds + 1):
        raise ValueError(f"got {len(rows)} rows, errors {data['errors']}")
    for i, row in enumerate(rows):
        if Path(row["file"]).name != f"{i:05}.wav":
            raise ValueError(f"unexpected clip {row['file']}")
    record = {"log": result.stderr, "texts": [row["text"] for row in rows]}
    if profile:
        record["stage"], record["decode_ms"] = decoder(result.stderr, len(rows))
    else:
        times = [r["ms"] for r in rows[n:]]
        record["times_ms"] = times
        record["means_ms"] = [statistics.mean(times[i:i+n]) for i in range(0, len(times), n)]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", nargs=2, required=True)
    parser.add_argument("--profile", nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--device", choices=["cpu", "gpu"], action="append")
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    failed = False
    with tempfile.TemporaryDirectory() as folder, args.output.open("x", encoding="utf-8") as out:
        for i in range((args.rounds + 1) * len(CLIPS)):
            clip = CLIPS[i % len(CLIPS)]
            shutil.copyfile(f"bench/clips/{clip}.wav", Path(folder) / f"{i:05}.wav")
        for model in args.models:
            for device in args.device or ("cpu", "gpu"):
                reference = None
                for profile, binaries in [(False, args.release), (True, args.profile)]:
                    for side, index in [("before", 0), ("after", 1), ("control", 0)]:
                        row = dict(model=model, device=device, side=side, profile=profile,
                                   binary=binaries[index], clips=CLIPS)
                        try:
                            row.update(measure(binaries[index], folder, model, device, profile, args.rounds))
                            if reference is None:
                                reference = row["texts"][:len(CLIPS)]
                            row["changed"] = [i for i, text in enumerate(row["texts"])
                                              if text != reference[i % len(CLIPS)]]
                            row["empty"] = [i for i, text in enumerate(row["texts"]) if not text.strip()]
                            row["fallback"] = "GPU failed" in row["log"]
                            failed |= bool(row["changed"] or row["empty"] or row["fallback"])
                            failed |= profile and row["decode_ms"] is None
                        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
                            row["error"] = str(exc)
                            failed = True
                        print(json.dumps(row), file=out, flush=True)
                        if "error" in row:
                            print(model, device, side, row["error"], flush=True)
                            continue
                        if profile:
                            metric = f"decode {row['decode_ms']} ms ({row['stage']})"
                        else:
                            metric = f"audio to text {statistics.median(row['means_ms']):.3f} ms"
                        print(model, device, side, metric, "changed", len(row["changed"]),
                              "empty", len(row["empty"]), "fallback", row["fallback"], flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
