"""The benchmark of speech engines: every engine on every model, on the CPU and the GPU, under one set of rules.

    python bench/arena.py support <out> [--only trit,wavo] [--models moonshine-base] [--devices cpu,cuda]
    python bench/arena.py plan <out>            the runs that are left, with an estimate in hours
    python bench/arena.py run <out> [--hours 1] works the plan off; it can be stopped and started again
    python bench/arena_report.py <out>          the tables and the data of the site

bench/arena_matrix.py says which engine reads which model, bench/arena_plan.py what is measured, and
bench/arena_measure.py how. Each run is a process of its own, alone on the computer. Use the environment
of bench/comparison.md. A run writes one line to <out>/results.jsonl, with its texts."""
import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
from arena_engines import CORES, FILES, MORE, ROOT, Setting  # noqa: E402

CLIPS = ROOT / "bench/clips"
SHORT = ["clean", "other", "tech", "tts16"]  # the 456 clips
LONG = ["long-clean", "long-other"]  # the 80 long recordings that count words
WARM = CLIPS / "tech/tech-01.wav"


def clips_of(sets):
    """The files of sets of clips, or one file."""
    return [path for name in sets for path in
            (sorted((CLIPS / name).glob("*.wav")) if (CLIPS / name).is_dir() else [CLIPS / f"{name}.wav"])]


def environment(python, device, threads):
    """The Python and the variables of an engine. Only what a user has, and the number of threads for libraries
    that read it from the environment."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRIT_", "OMP_", "MKL_")) or k in ("TRIT_LIB", "TRIT_ROOT")}
    env |= {"HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1", "TOKENIZERS_PARALLELISM": "false"}
    if device == "cpu":
        env |= {"OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    if device in ("vulkan", "dx12"):
        env |= {"TRIT_GPU_BACKEND": "wgpu", "WGPU_BACKEND": device}
    exe = FILES / "env/Scripts/python.exe"
    if python in ("ort", "torch", "whisperx") or python == "sherpa" and device != "cpu":  # its CPU wheel is in the first one
        exe = MORE / f"envs/{python}/Scripts/python.exe"
    if python == "tcpp":
        build = "cuda/transcribe-native-windows-x86_64-cuda" if device != "cpu" else "cpu/transcribe-native-windows-x86_64-cpu-vulkan"
        env |= {"TRANSCRIBE_LIBRARY": str(FILES / "cohere/tcpp" / build / "transcribe.dll"), "PYTHONPATH": str(FILES / "cohere/tcpp/py")}
    return str(exe), env


def worker(path):
    """One run: `path` is a job in JSON; its row goes next to it."""
    job, row = json.loads(path.read_text(encoding="utf8")), {}
    try:
        measure(job, row)
    except BaseException as e:  # noqa: BLE001  the message is the result of a cell that does not work
        row["error"] = f"{type(e).__name__}: {e}"[:1500]
        traceback.print_exc()
    path.with_suffix(".row").write_text(json.dumps(row), encoding="utf8")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # some libraries hang or crash when they unload


def measure(job, row):
    from arena_matrix import CELLS
    from arena_measure import Gpu, Sampler, Work
    from clip_audio import read_clip
    warm = read_clip(WARM)  # NumPy is in memory before the first look: the harness needs it, not the engine
    gpu = Gpu() if job["device"] != "cpu" else None
    sampler = Sampler(os.getpid(), gpu)
    before = sampler.memory.now() | ({"video": gpu.used()} if gpu else {})
    sampler.start()
    cell = CELLS[job["engine"], job["model"]]
    begun = time.perf_counter()
    engine = cell.load(Setting(job["device"], job["threads"], job["callers"], job["beam"], job.get("batch", 16), job.get("pinned", True)))
    row["load_s"] = time.perf_counter() - begun
    if engine.pid != os.getpid():  # an engine with a process of its own: that one counts, from zero
        sampler.over.set()
        sampler, before = Sampler(engine.pid, gpu), {k: v for k, v in before.items() if k == "video"}
        sampler.start()
    begun = time.perf_counter()
    row["first"] = engine.one(warm)
    row["first_s"] = time.perf_counter() - begun
    row |= {"version": engine.version, "settings": engine.settings, "file": cell.file.name, "precision": cell.precision, "note": cell.note}
    if job["case"] in CASES:
        CASES[job["case"]](job, row, engine, warm, Work(engine.pid), gpu)
    time.sleep(0.25)
    sampler.over.set()
    less = lambda now: {k: max(0.0, round(v - before.get(k, 0.0), 1)) for k, v in now.items()}
    row |= {"memory_peak": less(sampler.peak), "memory_after": less(sampler.last)}
    engine.close()


def timed(row, work, gpu, job, run):
    """Runs `run` and adds what it cost to the row."""
    work.start()
    begun = gpu.joules() if gpu else 0.0
    out = run()
    spent = gpu.joules() - begun if gpu else 0.0
    cost = work.stop()
    row.setdefault("rounds", []).append(cost | ({"joules": max(0.0, spent - job["idle_w"] * cost["wall"])} if gpu else {}))
    return out


def one_by_one(job, row, engine, warm, work, gpu, run=None):
    """The clips one after the other, each when the text of the last one is there."""
    from clip_audio import read_clip
    paths = clips_of(job["sets"])[::job.get("every", 1)]
    clips, run = [read_clip(p) for p in paths], run or engine.one
    row |= {"clips": [p.stem for p in paths], "seconds": [round(len(x) / 16000, 3) for x in clips],
            "audio_s": sum(map(len, clips)) / 16000, "waits": [], "texts": []}

    def go():
        for clip in clips:
            begun = time.perf_counter()
            row["texts"].append(run(clip))
            row["waits"].append(time.perf_counter() - begun)
    timed(row, work, gpu, job, go)


def words(job, row, engine, warm, work, gpu):
    one_by_one(job, row, engine, warm, work, gpu, engine.long or engine.one)


def long(job, row, engine, warm, work, gpu):
    """One long recording, several times: the first pass also builds graphs and buffers."""
    from clip_audio import read_clip
    clip, run, texts = read_clip(clips_of(job["sets"])[0]), engine.long or engine.one, []
    row |= {"clips": job["sets"], "audio_s": len(clip) / 16000}
    while not texts or len(texts) < 5 and sum(r["wall"] for r in row["rounds"]) + row["rounds"][-1]["wall"] < job.get("seconds", 20):
        texts.append(timed(row, work, gpu, job, lambda: run(clip)))
    row |= {"texts": texts[:1], "changed": len(set(texts)) - 1}


def folder(job, row, engine, warm, work, gpu):
    """All the clips at once, the way that the engine has for many files. Its first pass, as a user runs it."""
    from clip_audio import read_clip
    paths = clips_of(job["sets"])[::job.get("every", 1)]
    clips = [read_clip(p) for p in paths]
    row |= {"clips": [p.stem for p in paths], "audio_s": sum(map(len, clips)) / 16000, "batches": bool(engine.many)}
    many = engine.many or (lambda clips: [engine.one(x) for x in clips])
    row["texts"] = timed(row, work, gpu, job, lambda: many(clips))


def files(job, row, engine, warm, work, gpu):
    """From WAV files at the rate of a microphone, silence and all, with reading and resampling inside the timer."""
    import wave
    from arena_engines import read_wav
    read = engine.file
    if read is None:  # it takes samples at 16 kHz only
        sys.path.append(str(MORE / "envs/extra"))
        import soxr

        def read(path):
            samples, rate = read_wav(path)
            return engine.one(soxr.resample(samples, rate, 16000).astype("float32", copy=False))
    paths = [p for name in job["sets"] for p in sorted((MORE / "clips" / name).glob("*.wav"))][::job.get("every", 1)]
    row |= {"clips": [p.stem for p in paths], "resampler": "its own" if engine.file else "soxr, the same for every engine without one",
            "audio_s": sum((w := wave.open(str(p))).getnframes() / w.getframerate() for p in paths), "waits": [], "texts": []}
    read(paths[0])

    def go():
        for path in paths:
            begun = time.perf_counter()
            row["texts"].append(read(path))
            row["waits"].append(time.perf_counter() - begun)
    timed(row, work, gpu, job, go)


def callers(job, row, engine, warm, work, gpu):
    """Several threads; each takes the next clip as soon as it has a text."""
    from clip_audio import read_clip
    paths = clips_of(job["sets"])[::job.get("every", 1)]
    row["clips"] = [p.stem for p in paths]
    row |= timed(row, work, gpu, job, lambda: at_once(engine, [read_clip(p) for p in paths], job["callers"], warm, job.get("seconds", 10)))


def at_once(engine, clips, count, warm, seconds):
    order = random.Random(0).sample(range(len(clips)), len(clips))
    lanes = [engine.caller(i) if engine.caller else engine.one for i in range(count)]
    texts, waits, failed = [None] * len(clips), [], []
    gate, lock, ready = threading.Event(), threading.Lock(), threading.Barrier(count + 1)

    def lane(run):
        try:
            run(warm)
            ready.wait()
            gate.wait()
            while time.perf_counter() - begun < seconds:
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
    try:
        ready.wait()
    except threading.BrokenBarrierError:
        raise RuntimeError(failed[0] if failed else "a caller did not start") from None
    begun = time.perf_counter()
    gate.set()
    for t in threads:
        t.join()
    wall = time.perf_counter() - begun
    if failed:
        raise RuntimeError(failed[0])
    return {"texts": texts, "waits": sorted(waits), "calls_wall": wall,
            "audio_s": sum(len(x) for x, text in zip(clips, texts) if text is not None) / 16000}


CASES = {"clips": one_by_one, "long": long, "words": words, "folder": folder, "callers": callers, "files": files}


def execute(job, out, limit):
    """Runs one job in a process of its own and returns its row."""
    from arena_matrix import CELLS
    label = "-".join(str(job[k]) for k in ("case", "device", "model", "engine", "threads", "callers", "beam", "round")).replace(".", "_")
    path = out / "jobs" / f"{label}.job"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".row").unlink(missing_ok=True)
    cell = CELLS[job["engine"], job["model"]]
    if job.get("cold"):
        from arena_measure import files_of, forget
        for file in files_of(cell.file):
            forget(file)
    path.write_text(json.dumps(job), encoding="utf8")
    exe, env = environment(cell.python, job["device"], job["threads"])
    begun = time.time()
    with path.with_suffix(".log").open("w", encoding="utf8") as log:
        child = subprocess.Popen([exe, str(BENCH / "arena.py"), "worker", str(path)], env=env, stdout=log, stderr=log)
        try:
            child.wait(limit)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(child.pid)], capture_output=True)
    file = path.with_suffix(".row")
    if file.exists():
        row = json.loads(file.read_text(encoding="utf8"))
    elif time.time() - begun >= limit:
        row = {"error": f"no answer in {limit:.0f} s"}
    else:
        tail = [x for x in path.with_suffix(".log").read_text(encoding="utf8", errors="replace").splitlines() if x.strip()][-1:]
        row = {"error": f"the process ended (exit {child.returncode & 0xFFFFFFFF:#x}): {''.join(tail)[:300]}"}
    row = job | row | {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "took_s": round(time.time() - begun, 1)}
    if job["device"] != "cpu" and "error" not in row and row["memory_peak"].get("own", 0) < 100:
        row["error"] = f"{row['memory_peak'].get('own', 0):.0f} MB of video memory: it did not run on the GPU"
    if job["device"] != "cpu":
        from arena_measure import driver_resets
        time.sleep(1)  # the event comes a moment after the reset
        resets = driver_resets(begun)
        if resets:  # neither its number nor its error counts
            row |= {"void": resets, "error": f"the GPU driver was reset during the run ({resets[0]})"}
    return row


def counted(job, out, limit, tries=3):
    """`execute`, again when the driver was reset, which another program can cause."""
    for _ in range(tries):
        row = execute(job, out, limit)
        if "void" not in row:
            break
        time.sleep(10)
    return row


def support(args):
    """One clip through every cell. The answer is a text, or the engine's own message."""
    from arena_matrix import CELLS, ENGINES, MODELS, No
    from words import edits
    from whisper_normalizer.english import EnglishTextNormalizer
    normalize = EnglishTextNormalizer()
    want = normalize(WARM.with_suffix(".txt").read_text(encoding="utf-8-sig")).split()
    args.out.mkdir(parents=True, exist_ok=True)
    book = args.out / "support.json"
    for model in args.models.split(",") if args.models else MODELS:
        for engine in args.only.split(",") if args.only else ENGINES:
            for device in args.devices.split(","):
                if device in ("vulkan", "dx12") and engine != "trit":
                    continue
                cell, key, found = CELLS[engine, model], f"{engine}/{model}/{device}", {}
                if args.again and json.loads(book.read_text(encoding="utf8")).get(key, {}).get("state") in ("runs", "unsupported"):
                    continue
                if isinstance(cell, No):
                    found = {"state": "unsupported", "why": cell.reason, "source": cell.source, "version": cell.version}
                for beam in () if found else cell.beams:
                    row = counted({"case": "support", "engine": engine, "model": model, "device": device, "threads": CORES, "callers": 1,
                                   "beam": beam, "round": 0, "idle_w": 0.0}, args.out, args.limit)
                    if "error" in row:
                        found = {"state": "not measured" if "void" in row else "failed", "why": row["error"], "beam": beam}
                        break
                    wrong = edits(want, normalize(row["first"]).split())
                    found = {"state": "runs", "text": row["first"], "version": row["version"], "settings": row["settings"],
                             "load_s": round(row["load_s"], 2), "first_s": round(row["first_s"], 3), "memory": row["memory_peak"]}
                    if wrong > 3:
                        found |= {"state": "failed", "why": f"{wrong} of {len(want)} words of the test clip are wrong", "beam": beam}
                        break
                known = json.loads(book.read_text(encoding="utf8")) if book.exists() else {}
                book.write_text(json.dumps(known | {key: found | {"at": time.strftime("%Y-%m-%d %H:%M")}}, indent=1), encoding="utf8")
                print(f"{key:44} {found['state']:12} {found.get('why') or found.get('text', '')}"[:230], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = parser.add_subparsers(dest="part", required=True)
    p = parts.add_parser("support")
    p.add_argument("out", type=Path)
    p.add_argument("--only")
    p.add_argument("--models")
    p.add_argument("--devices", default="cpu,cuda")
    p.add_argument("--limit", type=float, default=300)
    p.add_argument("--again", action="store_true", help="only the cells that have no text and no reason yet")
    parts.add_parser("worker").add_argument("path", type=Path)
    for name in ("plan", "run"):
        p = parts.add_parser(name)
        p.add_argument("out", type=Path)
        p.add_argument("--hours", type=float, default=24)
        p.add_argument("--only", default="", help="a part of the plan, for example cpu/parakeet-v3")
    args = parser.parse_args()
    if args.part == "worker":
        worker(args.path)
    elif args.part == "support":
        support(args)
    else:
        import arena_plan
        (arena_plan.show if args.part == "plan" else arena_plan.run)(args.out, args.only, args.hours)


if __name__ == "__main__":
    main()
