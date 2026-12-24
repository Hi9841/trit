"""Interleaved A/B of two Trit libraries on one model: time per clip and errors.

usage (from the repository root):
  uv run --no-project --python 3.12 --with numpy --with whisper-normalizer==0.1.12 --with scipy \\
      python oploop/ab.py <model> <A trit_ffi.dll> <B trit_ffi.dll> [--rounds 3] [--sets clean]
      [--cleanup | --burst] [--alternate-order]

Each round runs side A, then side B, each in a fresh process (TRIT_LIB picks the
library). Use --alternate-order with an even number of rounds to balance A-first
and B-first runs. A side loads the model, runs one
warm-up clip, then transcribes every clip of the sets, one call each, timed.
Each call is also charged its process CPU time (user and kernel, all threads,
including work in the next 5 ms). A side reports its private
memory after the run and its peak working set (Windows).
Prints per round: the median ms, the total errors, and the texts. Then the
verdict: median of the per-round medians, their range, the median of the
per-clip B/A ratios, a rank-sum test on the per-clip times of all rounds, a
paired signed-rank test on the per-clip medians (the stronger test: clips of
very different lengths do not hide the change), and the errors per set.
A changed clip, raw transcript, or error count in any round prevents a timing
verdict. So does a side B that leaves the GPU for the CPU where A does not: its
time would be that of the CPU. --save FILE preserves all rows even if the outputs differ.

--cleanup: <model> is ignored; times S1-mini on the cleanup harness's cases.
--burst: preload the selected audio, transcribe without sleeps, then score text.
Memory for this mode includes all preloaded audio; compare only like modes.
"""

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from paired_outputs import validate_outputs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))


def allow_old_libraries() -> None:
    """Lets the binding load a trit_ffi build that is older than it (side A
    of an A/B is often an old build): a function the build does not export
    is a stub that fails when called, and `trit_load_json` loads through
    `trit_load_ex`, without the cache option."""
    import ctypes

    class Missing:
        def __init__(self, name: str):
            self.name = name

        def __call__(self, *_):
            raise RuntimeError(f"this trit_ffi build has no {self.name}")

    class OldLibrary(ctypes.CDLL):
        def __getattr__(self, name: str):
            try:
                return super().__getattr__(name)
            except AttributeError:
                if name != "trit_load_json":
                    stub = Missing(name)
                    setattr(self, name, stub)
                    return stub

            def load_json(model, options):
                asked = json.loads(options or b"{}")
                arg = lambda key: asked[key].encode() if asked.get(key) is not None else None
                return self.trit_load_ex(model, arg("precision"), arg("device"))

            self.trit_load_json = load_json
            return load_json

    ctypes.CDLL = OldLibrary


def side(model: str, sets: list[str], cleanup: bool, burst: bool = False) -> None:
    """One side, in its own process: prints one JSON line."""
    sys.path.insert(0, str(ROOT / "bindings" / "python"))
    allow_old_libraries()
    import trit

    if cleanup:
        from cleanup_runtimes import cases

        cleaner = trit.Cleaner(str(ROOT / "models" / "s1-mini"))
        items = cases()
        cleaner.clean(items[0][0])
        out = []
        for number, (raw, target) in enumerate(items, 1):
            t0 = time.perf_counter()
            text = cleaner.clean(raw)
            out.append({"clip": f"cleanup/{number}:{raw}", "ms": (time.perf_counter() - t0) * 1000, "hyp": text,
                        "errors": int(text.strip() != target.strip())})
        print(json.dumps(out))
        return

    from clip_audio import read_clip
    from words import edits
    from whisper_normalizer.english import EnglishTextNormalizer

    normalize = EnglishTextNormalizer()
    left_gpu = watch_gpu(trit)
    engine = trit.Trit(model)
    clips = []
    for name in sets:
        paths = sorted((ROOT / "bench" / "clips" / name).glob("*.wav"))
        if not paths:
            sys.exit(f"no WAV clips for requested set: {name}")
        clips.extend(paths)
    engine.transcribe(read_clip(clips[0]), language="en")
    out = []
    audio = map(read_clip, clips)
    inputs = list(audio) if burst else audio
    for path, samples in zip(clips, inputs):
        c0 = time.process_time()
        t0 = time.perf_counter()
        text = engine.transcribe(samples, language="en")
        ms = (time.perf_counter() - t0) * 1000
        if not burst:
            time.sleep(0.005)
        cpu = (time.process_time() - c0) * 1000
        row = {"clip": f"{path.parent.name}/{path.stem}", "ms": ms, "cpu": cpu, "hyp": text}
        out.append(row)
        if not burst:
            ref = path.with_suffix(".txt").read_text(encoding="utf-8-sig")
            row["errors"] = edits(normalize(ref).split(), normalize(text).split())
    if burst:
        for row, path in zip(out, clips):
            ref = path.with_suffix(".txt").read_text(encoding="utf-8-sig")
            row["errors"] = edits(normalize(ref).split(), normalize(row["hyp"]).split())
    out[0]["private_mb"], out[0]["peak_mb"] = memory()
    out[0]["left_gpu"] = left_gpu
    print(json.dumps(out))


def watch_gpu(trit) -> list[str]:
    """The engine's messages that work for the GPU runs on the CPU, as they come."""
    left = []

    def log(message: str) -> None:
        print(message, file=sys.stderr)
        if "on the CPU" in message or "the CPU." in message:
            left.append(message)

    try:
        trit.set_log(log)
    except RuntimeError:
        pass  # a library from before `trit_set_log`
    return left


def memory() -> tuple[float, float]:
    """Private bytes now and the peak working set of this process, in MB (0, 0 off Windows)."""
    if os.name != "nt":
        return 0.0, 0.0
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "peak_paged", "paged", "peak_nonpaged", "nonpaged",
                "pagefile", "peak_pagefile", "private")]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo(
        wintypes.HANDLE(kernel32.GetCurrentProcess()), ctypes.byref(counters), counters.cb)
    return counters.private / 2**20, counters.peak_working_set / 2**20


def run(lib: str, model: str, sets: list[str], cleanup: bool, extra: dict[str, str],
        burst: bool = False) -> list[dict]:
    env = dict(os.environ, TRIT_LIB=lib, **extra)
    command = [sys.executable, __file__, "--side", model, ",".join(sets)] + (["--cleanup"] if cleanup else [])
    if burst:
        command.append("--burst")
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
    if result.returncode:
        sys.exit(f"side failed ({lib}):\n{result.stderr[-2000:]}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def main() -> None:
    args = sys.argv[1:]
    if args[0] == "--side":
        side(args[1], args[2].split(","), "--cleanup" in args, "--burst" in args)
        return
    model, a, b = args[:3]
    rounds = int(args[args.index("--rounds") + 1]) if "--rounds" in args else 3
    sets = args[args.index("--sets") + 1].split(",") if "--sets" in args else ["clean"]
    cleanup = "--cleanup" in args
    burst = "--burst" in args
    if burst and cleanup:
        sys.exit("--burst measures speech input and cannot be used with --cleanup")
    # --env-a NAME=VALUE and --env-b NAME=VALUE (each can repeat): the environment of one side.
    extra = {side: dict(args[i + 1].split("=", 1) for i, arg in enumerate(args) if arg == f"--env-{side.lower()}")
             for side in ("A", "B")}
    runs = {"A": [], "B": []}
    sides = (("A", a), ("B", b))
    for r in range(rounds):
        order = reversed(sides) if "--alternate-order" in args and r % 2 else sides
        for name, lib in order:
            rows = run(lib, model, sets, cleanup, extra[name], burst)
            runs[name].append(rows)
            print(f"round {r + 1} {name}: median {statistics.median(x['ms'] for x in rows):7.1f} ms, "
                  f"errors {sum(x['errors'] for x in rows)}", flush=True)
            for message in rows[0].get("left_gpu", []):
                print(f"  {name} left the GPU: {message}", flush=True)
    if "--save" in args:
        Path(args[args.index("--save") + 1]).write_text(json.dumps(runs), encoding="utf-8")
    left = {k: any(rows[0].get("left_gpu") for rows in v) for k, v in runs.items()}
    if left["B"] and not left["A"]:
        sys.exit("No performance verdict: B left the GPU for the CPU, and A did not")
    try:
        validate_outputs(runs)
    except ValueError as exc:
        sys.exit(f"No performance verdict: {exc}")
    med = {k: [statistics.median(x["ms"] for x in rows) for rows in v] for k, v in runs.items()}
    # Per clip: the median over rounds, then B/A.
    clips = len(runs["A"][0])
    per_clip = {k: [statistics.median(rows[i]["ms"] for rows in v) for i in range(clips)] for k, v in runs.items()}
    ratio = statistics.median(b / a for a, b in zip(per_clip["A"], per_clip["B"]))
    from scipy.stats import mannwhitneyu, wilcoxon

    pooled = {k: [x["ms"] for rows in v for x in rows] for k, v in runs.items()}
    p = mannwhitneyu(pooled["A"], pooled["B"]).pvalue
    paired = wilcoxon(per_clip["A"], per_clip["B"]).pvalue
    err = {k: sum(x["errors"] for x in v[0]) for k, v in runs.items()}
    print(f"A: median {statistics.median(med['A']):.1f} ms (rounds {min(med['A']):.1f}-{max(med['A']):.1f})")
    print(f"B: median {statistics.median(med['B']):.1f} ms (rounds {min(med['B']):.1f}-{max(med['B']):.1f})")
    print(f"per-clip B/A median ratio {ratio:.3f}; rank-sum p = {p:.2g}; paired signed-rank p = {paired:.2g}; "
          f"{'significant' if paired < 0.01 else 'not significant'}")
    if all("cpu" in rows[0] for v in runs.values() for rows in v):
        # The clock of the CPU time has steps of 15.6 ms on Windows: sum each round.
        cpu = {k: [sum(x["cpu"] for x in rows) / 1000 for rows in v] for k, v in runs.items()}
        wall = {k: [sum(x["ms"] for x in rows) / 1000 for rows in v] for k, v in runs.items()}
        print("CPU time of a round, s (rounds): " + ", ".join(
            f"{k} {statistics.median(v):.1f} ({min(v):.1f}-{max(v):.1f})" for k, v in cpu.items())
            + f"; B/A {statistics.median(cpu['B']) / statistics.median(cpu['A']):.3f}")
        print("time of a round, s: " + ", ".join(f"{k} {statistics.median(v):.2f}" for k, v in wall.items())
              + f"; B/A {statistics.median(wall['B']) / statistics.median(wall['A']):.3f}")
        mem = {k: [(rows[0]["private_mb"], rows[0]["peak_mb"]) for rows in v] for k, v in runs.items()}
        print("memory after the run, private / peak working set, median MB: " + ", ".join(
            f"{k} {statistics.median(x[0] for x in v):.0f} / {statistics.median(x[1] for x in v):.0f}"
            for k, v in mem.items()))
    print(f"errors A {err['A']}, B {err['B']}; exact outputs matched on {clips} clips in all {rounds} rounds")
    for name in dict.fromkeys(x["clip"].split("/")[0] for x in runs["A"][0]):
        e = {k: sum(x["errors"] for x in v[0] if x["clip"].startswith(name + "/")) for k, v in runs.items()}
        print(f"  {name}: errors A {e['A']}, B {e['B']}")


if __name__ == "__main__":
    main()
