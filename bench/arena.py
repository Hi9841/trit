"""Trit against other engines where bench/comparison.py does not look: one long recording, a folder
of clips, and several callers at once. The engines and their settings: bench/arena_engines.py.

    python bench/arena.py run <long|folder|callers> <cpu|cuda> <out> <engine>... [--clip very-long/05-minutes] [--every 5]
    python bench/arena.py report <out>

An engine is a name of ENGINES, or "v3/" for all engines of a model. Each engine and each number of
callers runs in its own process, alone. `run` appends to <out>/results.jsonl with the texts; `report`
counts the word errors and prints the tables. Run it with the environment of bench/comparison.md."""
import argparse
import ctypes as c
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
from arena_engines import ENGINES, FILES, MORE, ROOT  # noqa: E402

CLIPS = ROOT / "bench/clips"
SETS = ["clean", "other", "tech", "tts16"]
SECONDS = 8  # how long the rounds of one engine go on, and how long the callers start new clips


def clips_of(case, clip, every):
    if case == "long":
        return sorted((CLIPS / clip).glob("*.wav")) if (CLIPS / clip).is_dir() else [CLIPS / f"{clip}.wav"]
    return [path for s in SETS for path in sorted((CLIPS / s).glob("*.wav"))][::every]


def worker(args):
    started = time.perf_counter()
    engine = ENGINES[args.engine][2](args.device, args.callers)
    load_s = time.perf_counter() - started
    from clip_audio import read_clip
    warm = read_clip(CLIPS / "tech/tech-01.wav")
    begun = time.perf_counter()
    engine.one(warm)
    first_s = time.perf_counter() - begun
    paths = clips_of(args.case, args.clip, args.every)
    clips = [read_clip(p) for p in paths]
    row = {"engine": args.engine, "device": args.device, "case": args.case, "clip": args.clip, "every": args.every,
           "callers": args.callers, "version": engine.version, "settings": engine.settings, "load_s": load_s, "first_s": first_s,
           "audio_s": sum(map(len, clips)) / 16000, "clips": [p.stem for p in paths]}

    if args.case == "callers":
        row |= callers(engine, clips, args.callers, warm)
    else:
        long = engine.long or engine.one
        work = (lambda: [long(x) for x in clips]) if args.case == "long" else \
               (lambda: engine.many(clips)) if engine.many else (lambda: [engine.one(x) for x in clips])
        times, texts = [], None
        while not times or (len(times) < 5 and sum(times) + times[-1] < SECONDS):
            begun = time.perf_counter()
            again = work()
            times.append(time.perf_counter() - begun)
            row["changed"] = 0 if texts is None else max(row["changed"], sum(a != b for a, b in zip(again, texts)))
            texts = texts or again
        row |= {"times": times, "texts": texts}

    import psutil
    memory = psutil.Process(engine.pid).memory_info()
    row |= {"ram_mb": memory.peak_wset / 2**20, "commit_mb": memory.peak_pagefile / 2**20}
    args.result.write_text(json.dumps(row), encoding="utf8")
    engine.close()
    os._exit(0)  # some libraries hang or crash when they unload


def callers(engine, clips, count, warm):
    """`count` threads take the next clip as soon as they have a text."""
    order = random.Random(0).sample(range(len(clips)), len(clips))
    lanes = [engine.caller(i) if engine.caller else engine.one for i in range(count)]
    texts, waits, failed = [None] * len(clips), [], []
    gate, lock, ready = threading.Event(), threading.Lock(), threading.Barrier(count + 1)

    def lane(run):
        try:
            run(warm)
            ready.wait()
            gate.wait()
            while time.perf_counter() - begun < SECONDS:
                with lock:
                    if not order:
                        return
                    i = order.pop()
                start = time.perf_counter()
                texts[i] = run(clips[i])
                waits.append(time.perf_counter() - start)
        except Exception as e:
            failed.append(repr(e))
            ready.abort()

    threads = [threading.Thread(target=lane, args=(run,)) for run in lanes]
    for t in threads:
        t.start()
    ready.wait()
    begun = time.perf_counter()
    gate.set()
    for t in threads:
        t.join()
    wall = time.perf_counter() - begun
    if failed:
        raise RuntimeError(failed[0])
    done = sum(len(x) for x, text in zip(clips, texts) if text is not None) / 16000
    return {"times": [wall], "texts": texts, "done_s": done, "waits": sorted(waits)}


class VideoMemory:
    """The video memory that a run took: the most that the driver had in use, less what was in use before.
    Windows' counter of one process adds memory that is not resident, so it cannot tell. Alone on the
    computer the total is the engine's."""

    class Info(c.Structure):
        _fields_ = [("total", c.c_ulonglong), ("free", c.c_ulonglong), ("used", c.c_ulonglong)]

    def __init__(self):
        self.nvml, self.device = c.WinDLL("nvml.dll"), c.c_void_p()
        if self.nvml.nvmlInit_v2() or self.nvml.nvmlDeviceGetHandleByIndex_v2(0, c.byref(self.device)):
            raise RuntimeError("no NVIDIA driver")

    def used(self):
        info = self.Info()
        self.nvml.nvmlDeviceGetMemoryInfo(self.device, c.byref(info))
        return info.used / 2**20


def environment(kind, device):
    """The Python and the variables of an engine."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRIT_") or k in ("TRIT_LIB", "TRIT_ROOT")}
    env |= {"HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1", "TOKENIZERS_PARALLELISM": "false"}
    python = FILES / "env/Scripts/python.exe"
    if kind in ("ort", "torch", "whisperx"):
        python = MORE / f"envs/{kind}/Scripts/python.exe"
    if kind == "tcpp":
        build = "cuda/transcribe-native-windows-x86_64-cuda" if device == "cuda" else "cpu/transcribe-native-windows-x86_64-cpu-vulkan"
        env |= {"TRANSCRIBE_LIBRARY": str(FILES / "cohere/tcpp" / build / "transcribe.dll"), "PYTHONPATH": str(FILES / "cohere/tcpp/py")}
    return str(python), env


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    names = [n for want in args.engines for n in ENGINES if n == want or want.endswith("/") and n.startswith(want)]
    video = VideoMemory() if args.device == "cuda" else None
    for name in names:
        kind, devices, _ = ENGINES[name]
        if args.device not in devices:
            continue
        for count in args.callers if args.case == "callers" else [1]:
            label = f"{args.case}-{args.device}-{name.replace('/', '-').replace(':', '-')}-{count}"
            result = args.out / f"{label}.json"
            result.unlink(missing_ok=True)
            python, env = environment(kind, args.device)
            command = [python, __file__, "worker", args.case, args.device, name, str(result), "--clip", args.clip,
                       "--every", str(args.every), "--callers", str(count)]
            begun, before = time.time(), video.used() if video else 0.0
            peak = before
            with (args.out / f"{label}.log").open("w", encoding="utf8") as log:
                child = subprocess.Popen(command, env=env, stdout=log, stderr=log)
                while child.poll() is None and time.time() - begun < args.limit:
                    if video:
                        peak = max(peak, video.used())
                    time.sleep(0.1)
                if child.poll() is None:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(child.pid)], capture_output=True)
            peak -= before
            if not result.exists():
                tail = [line for line in (args.out / f"{label}.log").read_text(encoding="utf8", errors="replace").splitlines() if line.strip()][-1:]
                print(f"FAILED {label} after {time.time() - begun:.0f} s: {tail}", flush=True)
                continue
            row = json.loads(result.read_text(encoding="utf8")) | {"video_mb": peak, "at": time.strftime("%Y-%m-%d %H:%M"), "library": env.get("TRIT_LIB", "") if "/trit" in name else ""}
            if args.device == "cuda" and peak < 300:
                print(f"FAILED {label}: {peak:.0f} MB of video memory is no GPU run", flush=True)
                continue
            with (args.out / "results.jsonl").open("a", encoding="utf8") as out:
                out.write(json.dumps(row) + "\n")
            wall, audio = middle(row["times"]), row.get("done_s", row["audio_s"])
            print(f"{label:52} {wall:8.3f} s {audio / wall:7.0f} x  load {row['load_s']:5.1f} s  first {row['first_s']:5.2f} s  "
                  f"RAM {row['ram_mb']:6.0f}  video {peak:6.0f} MB  ({time.time() - begun:.0f} s in all)", flush=True)


def middle(times):
    """The median without the first round, which also builds graphs and buffers."""
    rest = sorted(times[1:] or times)
    return rest[len(rest) // 2]


def report(args):
    from words import edits
    from whisper_normalizer.english import EnglishTextNormalizer
    normalize = EnglishTextNormalizer()
    kept = args.out / "errors.json"  # counting takes longer than anything else here
    counted = json.loads(kept.read_text(encoding="utf8")) if kept.exists() else {}

    def errors(row):
        paths = {p.stem: p for p in clips_of(row["case"], row["clip"], row["every"])}
        wrong = words = 0
        for stem, text in zip(row["clips"], row["texts"]):
            if text is None:
                continue
            key = f"{stem}\n{text}"
            if key not in counted:
                reference = normalize(paths[stem].with_suffix(".txt").read_text(encoding="utf-8-sig")).split()
                counted[key] = edits(reference, normalize(text).split()), len(reference)
            wrong, words = wrong + counted[key][0], words + counted[key][1]
        return wrong, words

    tables = {}
    for line in (args.out / "results.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        model, engine = row["engine"].split("/")
        what = {"long": f"Long, {row['clip']}", "folder": f"A folder of {len(row['clips'])} clips",
                "callers": f"{row['callers']} caller(s)"}[row["case"]]
        tables.setdefault((row["case"], what, row["device"], model), {}).setdefault((engine, row.get("library", "")), []).append(row)
    for (case, what, device, model), engines in sorted(tables.items()):
        print(f"\n### {what}: {model} on {'CUDA' if device == 'cuda' else 'the CPU'}\n")
        late = " 95th percentile |" if case == "callers" else ""
        print(f"| Engine | Version | Settings | Time | Times real time |{late} Word errors | Load | First text | RAM | Video memory |")
        print("|---|---|---|---:|---:|" + ("---:|" if late else "") + "---:|---:|---:|---:|---:|")
        lines = []
        for (engine, library), rows in engines.items():
            row = sorted(rows, key=lambda r: middle(r["times"]) / r.get("done_s", r["audio_s"]))[(len(rows) - 1) // 2]
            wall, audio = middle(row["times"]), row.get("done_s", row["audio_s"])
            wrong, words = errors(row)
            p95 = f" {row['waits'][max(0, -(-95 * len(row['waits']) // 100) - 1)] * 1000:.0f} ms |" if late else ""
            mark = f" ({Path(library).parent.name}{'' if len(rows) == 1 else f', the middle of {len(rows)} runs'})" if library else ""
            lines.append((audio / wall, f"| {engine}{mark} | {row['version']} | {row['settings']} | {wall:.3f} s | {audio / wall:.0f} |{p95} "
                          f"{wrong} ({100 * wrong / words:.2f} %) | {row['load_s']:.1f} s | {row['first_s'] * 1000:.0f} ms | {row['ram_mb']:.0f} MB | "
                          + (f"{row['video_mb']:.0f} MB |" if device == "cuda" else "- |")))
        for _, line in sorted(lines, reverse=True):
            print(line)
    kept.write_text(json.dumps(counted), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = parser.add_subparsers(dest="part", required=True)
    for part in ("run", "worker"):
        p = parts.add_parser(part)
        p.add_argument("case", choices=["long", "folder", "callers"])
        p.add_argument("device", choices=["cpu", "cuda"])
        if part == "run":
            p.add_argument("out", type=Path)
            p.add_argument("engines", nargs="+")
            p.add_argument("--callers", type=int, nargs="+", default=[1, 2, 4, 8])
            p.add_argument("--limit", type=float, default=150, help="seconds for one process")
        else:
            p.add_argument("engine")
            p.add_argument("result", type=Path)
            p.add_argument("--callers", type=int, default=1)
        p.add_argument("--clip", default="very-long/05-minutes")
        p.add_argument("--every", type=int, default=1)
    parts.add_parser("report").add_argument("out", type=Path)
    args = parser.parse_args()
    {"run": run, "worker": worker, "report": report}[args.part](args)


if __name__ == "__main__":
    main()
