"""The benchmark of speech engines: every engine on every model, on the CPU and the GPU, under one set of rules.

    bench/run.ps1                               the whole benchmark, for a person: check, run, report

    python bench/arena.py support <out> [--only trit,wavo] [--models moonshine-base] [--devices cpu,cuda]
    python bench/arena.py lock <out> --trit <trit_ffi.dll> --commit <sha>    bench/benchmark.lock.json: all that goes in
    python bench/arena.py check                 is all here, as the lock says, and does every environment start?
    python bench/arena.py plan <out>            the runs that are left, with an estimate in hours
    python bench/arena.py run <out> [--suite 2] works the plan off; it can be stopped and started again
    python bench/arena_report.py <out>          the tables and the data of the site

bench/arena_matrix.py says which engine reads which model, bench/arena_plan.py what is measured, and
bench/arena_measure.py how. Each run is a process of its own, alone on the computer. Use the environment
of bench/comparison.md. A run writes one line to <out>/results.jsonl, with its texts."""
import argparse
import json
import os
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
WARM = CLIPS / "tech/tech-01.wav"


def clips_of(sets, every=1, most=None, root=CLIPS):
    """The files of sets of clips, or one file; each `every`-th of them, and `most` in a dry run."""
    return [path for name in sets for path in
            (sorted((root / name).glob("*.wav")) if (root / name).is_dir() else [root / f"{name}.wav"])][::every][:most]


KEPT = """SystemRoot SystemDrive windir ComSpec PATHEXT TEMP TMP USERPROFILE HOMEDRIVE HOMEPATH APPDATA LOCALAPPDATA ProgramData ProgramFiles
ALLUSERSPROFILE PUBLIC USERNAME COMPUTERNAME NUMBER_OF_PROCESSORS PROCESSOR_ARCHITECTURE PROCESSOR_IDENTIFIER OS""".upper().split()


def environment(python, device, threads):
    """The Python and the variables of an engine: those of Windows, the same few for every engine, and the number of
    threads for libraries that read it from there. Nothing else that is set on this computer reaches an engine, and a
    library that asks the network gets no answer at once."""
    windows = os.environ["SystemRoot"]
    env = {k: v for k, v in os.environ.items() if k.upper() in KEPT}
    env |= {"PATH": rf"{windows}\System32;{windows};{windows}\System32\Wbem", "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1",
            "TOKENIZERS_PARALLELISM": "false", "TRIT_ROOT": str(ROOT), "ARENA_FILES": str(MORE), "TRIT_LIB": os.environ.get("TRIT_LIB", ""),
            "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9", "NO_PROXY": "127.0.0.1,localhost"}
    if device == "cpu":
        env |= {"OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    if device in ("vulkan", "dx12"):
        env |= {"TRIT_GPU_BACKEND": "wgpu", "WGPU_BACKEND": device}
    if python == "tcpp":
        build = "cuda/transcribe-native-windows-x86_64-cuda" if device != "cpu" else "cpu/transcribe-native-windows-x86_64-cpu-vulkan"
        env |= {"TRANSCRIBE_LIBRARY": str(FILES / "cohere/tcpp" / build / "transcribe.dll"), "PYTHONPATH": str(FILES / "cohere/tcpp/py")}
    if python in ("ort", "torch", "whisperx") or python == "sherpa" and device != "cpu":  # its CPU wheel is in the first one
        return str(MORE / f"envs/{python}/Scripts/python.exe"), env
    return str(FILES / "env/Scripts/python.exe"), env


def worker(path):
    """One process: `path` is a job in JSON, its rows go next to it. The engine is loaded once and does all the cases."""
    job, rows = json.loads(path.read_text(encoding="utf8")), []
    try:
        measure(job, rows)
    except BaseException as e:  # noqa: BLE001  the message is the result of a cell that does not work
        rows.append({"error": f"{type(e).__name__}: {e}"[:1500], "in": job["cases"][max(0, len(rows) - 1)]["case"] if job["cases"] else "start"})
        traceback.print_exc()
    path.with_suffix(".rows").write_text(json.dumps(rows), encoding="utf8")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # some libraries hang or crash when they unload


AWAKE = 2  # s of calls before the measured ones: a GPU that had nothing to do for 7 s runs at a tenth of its clock


def measure(job, rows):
    from arena_measure import Gpu, Sampler, Work, place
    cores = place(job["engine"], job["model"], job["device"])  # before a library counts them
    from arena_matrix import CELLS
    from clip_audio import read_clip
    warm = read_clip(WARM)  # NumPy is in memory before the first look: the harness needs it, not the engine
    gpu = Gpu() if job["device"] != "cpu" else None
    sampler = Sampler(os.getpid(), gpu)
    before = sampler.memory.now() | ({"video": gpu.used()} if gpu else {})
    sampler.start()
    cell = CELLS[job["engine"], job["model"]]
    begun = time.perf_counter()
    engine = cell.load(Setting(job["device"], job["threads"], job["callers"], job["beam"], job.get("batch", 16), job.get("pinned", True)))
    base = {"load_s": time.perf_counter() - begun, "logical_cores": cores}
    if engine.pid != os.getpid():  # an engine with a process of its own: that one counts, from zero
        sampler.over.set()
        sampler, before = Sampler(engine.pid, gpu), {k: v for k, v in before.items() if k == "video"}
        sampler.start()
    begun = time.perf_counter()
    first = engine.one(warm)
    base |= {"first_s": time.perf_counter() - begun, "version": engine.version, "settings": engine.settings, "file": cell.reads(job["device"]).name,
             "precision": cell.precision, "note": cell.note}

    def memory():
        time.sleep(0.25)
        less = lambda now: {k: max(0.0, round(v - before.get(k, 0.0), 1)) for k, v in now.items()}
        return {"memory_peak": less(sampler.peak), "memory_after": less(sampler.last)}

    second = {"second": engine.one(warm)} if job["part"] == "support" else {}  # some engines give no text for one call
    rows.append(base | {"case": "start", "first": first} | second | memory())
    if job.get("rest"):
        time.sleep(job["rest"])
        begun = time.perf_counter()
        engine.one(warm)
        base["after_pause_s"] = time.perf_counter() - begun
        while time.perf_counter() - begun < AWAKE:
            engine.one(warm)
    work = Work(engine.pid)
    for turn in range(job.get("passes", 1)):
        for case in job["cases"]:  # the short clips come first, so that their memory is not that of a long recording
            row = base | case | {"round": job["round"] + turn}
            if case["case"] == "folder" and not engine.many and job["device"] == "cpu":
                # No batch mode: on the CPU a folder is the same calls as in the part `speed`, on the same clips.
                rows.append(row | {"batches": False} | memory())
                continue
            passes, seen = [], len(sampler.clocks)
            for _ in range(job.get("repeat", {}).get(case["case"], 1)):
                passes.append(dict(row))
                CASES[case["case"]](job | case, passes[-1], engine, warm, work, gpu)
            empty = sum(not t.strip() for t in passes[0]["texts"])
            if empty > len(passes[0]["texts"]) / 3:  # an engine that writes nothing is fast
                raise RuntimeError(f"{empty} of {len(passes[0]['texts'])} texts are empty")
            during = [round(sum(x) / len(x)) for x in zip(*sampler.clocks[seen:])]
            rows.append(middle_pass(passes) | dict(zip(("gpu_mhz", "gpu_memory_mhz"), during)) | memory())
    sampler.over.set()
    engine.close()


def middle_pass(passes):
    """The pass with the median time stands for all passes of this process. The others leave their time, and how many texts
    were not the same in all of them. CPU time, energy, and the load of other programs are means of all passes: their counters
    are too coarse for one short pass."""
    walls = [r.get("wall_s") or r["rounds"][0]["wall"] for r in passes]
    row = passes[sorted(range(len(walls)), key=walls.__getitem__)[len(walls) // 2]]
    row |= {"walls": [round(w, 4) for w in walls], "texts_differ": sum(len(set(t)) > 1 for t in zip(*(r["texts"] for r in passes)))}
    costs = [r["rounds"][0] for r in passes]
    row["rounds"][0] |= {k: sum(c[k] for c in costs) / len(costs) for k in ("cpu", "joules", "others", "others_gpu", "interrupts") if k in costs[0]}
    return row | ({"first_wall": passes[0]["first_wall"]} if "first_wall" in row else {})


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
    paths = clips_of(job["sets"], job.get("every", 1), job.get("most"))
    clips, run = [read_clip(p) for p in paths], run or engine.one
    row |= {"clips": [p.stem for p in paths], "seconds": [round(len(x) / 16000, 3) for x in clips],
            "audio_s": sum(map(len, clips)) / 16000, "waits": [], "texts": []}

    def go():
        for clip in clips:
            begun = time.perf_counter()
            row["texts"].append(run(clip))
            row["waits"].append(time.perf_counter() - begun)
    timed(row, work, gpu, job, go)


def long(job, row, engine, warm, work, gpu):
    """One long recording. On the GPU twice: the first call also builds graphs and buffers for its length, so it is a number
    of its own, and the second one counts."""
    from clip_audio import read_clip
    clip, run = read_clip(clips_of(job["sets"])[0]), engine.long or engine.one
    row |= {"clips": [Path(n).name for n in job["sets"]], "audio_s": len(clip) / 16000}
    row["texts"] = [timed(row, work, gpu, job, lambda: run(clip)) for _ in range(job.get("calls", 1))][:1]
    row |= {"first_wall": row["rounds"][0]["wall"], "rounds": row["rounds"][-1:]}


def folder(job, row, engine, warm, work, gpu):
    """All the clips at once, the way that the engine has for many files. Its first pass, as a user runs it."""
    from clip_audio import read_clip
    paths = clips_of(job["sets"], job.get("every", 1), job.get("most"))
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
    paths = clips_of(job["sets"], job.get("every", 1), job.get("most"), MORE / "clips")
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
    """Several callers at once, each with its own fixed list. What counts is the time until all of them have all their texts."""
    from clip_audio import read_clip
    paths = clips_of(job["sets"], job.get("every", 1), job.get("most"))
    clips = [read_clip(p) for p in paths]
    row |= {"clips": [p.stem for p in paths], "audio_s": sum(map(len, clips)) / 16000}
    row |= timed(row, work, gpu, job, lambda: at_once(engine, clips, job["callers"], warm))


def at_once(engine, clips, count, warm):
    lanes = [engine.caller(i) if engine.caller else engine.one for i in range(count)]
    texts, waits, failed = [None] * len(clips), [None] * len(clips), []
    ready = threading.Barrier(count + 1)

    def lane(number):
        try:
            lanes[number](warm)
            ready.wait()
            ready.wait()
            for i in range(number, len(clips), count):  # caller 1 of 4 has the clips 1, 5, 9, ...
                start = time.perf_counter()
                texts[i] = lanes[number](clips[i])
                waits[i] = time.perf_counter() - start
        except threading.BrokenBarrierError:
            pass  # another caller failed
        except Exception as e:
            failed.append(repr(e))
            ready.abort()

    threads = [threading.Thread(target=lane, args=(i,)) for i in range(count)]
    for t in threads:
        t.start()
    begun = 0.0
    try:
        ready.wait()  # every caller has its warm-up behind it
        begun = time.perf_counter()
        ready.wait()
    except threading.BrokenBarrierError:
        pass
    for t in threads:
        t.join()
    if failed:
        raise RuntimeError(failed[0])
    return {"texts": texts, "waits": waits, "wall_s": time.perf_counter() - begun}


CASES = {"clips": one_by_one, "words": one_by_one, "threads": one_by_one, "long": long, "folder": folder, "callers": callers, "files": files}


def execute(job, out, limit):
    """Runs one job in a process of its own and returns its rows, one for the start and one for each case."""
    from arena_matrix import CELLS
    label = "-".join(str(job[k]) for k in ("part", "device", "model", "engine", "threads", "callers", "beam", "round")).replace(".", "_")
    path = out / "jobs" / f"{label}.job"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".rows").unlink(missing_ok=True)
    cell = CELLS[job["engine"], job["model"]]
    if job.get("cold"):
        from arena_measure import files_of, forget
        for file in files_of(cell.reads(job["device"])):
            forget(file)
    path.write_text(json.dumps(job), encoding="utf8")
    exe, env = environment(cell.python, job["device"], job["threads"])
    begun = time.time()
    with path.with_suffix(".log").open("w", encoding="utf8") as log:
        child = subprocess.Popen([exe, str(BENCH / "arena.py"), "worker", str(path)], env=env, stdout=log, stderr=log)
        try:
            child.wait(limit)
        except BaseException as e:  # too late, or Ctrl+C: nothing of an engine stays behind
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(child.pid)], capture_output=True)
            if not isinstance(e, subprocess.TimeoutExpired):
                raise
    file = path.with_suffix(".rows")
    if file.exists():
        rows = json.loads(file.read_text(encoding="utf8"))
    elif time.time() - begun >= limit:
        rows = [{"error": f"no answer in {limit:.0f} s"}]
    else:
        tail = [x for x in path.with_suffix(".log").read_text(encoding="utf8", errors="replace").splitlines() if x.strip()][-1:]
        rows = [{"error": f"the process ended (exit {child.returncode & 0xFFFFFFFF:#x}): {''.join(tail)[:300]}"}]
    if job["device"] != "cpu":
        from arena_measure import driver_resets
        time.sleep(1)  # the event comes a moment after the reset
        resets = driver_resets(begun)
        if resets:  # neither its number nor its error counts
            rows = [{"void": resets, "error": f"the GPU driver was reset during the run ({resets[0]})"}]
        elif "error" not in rows[-1] and rows[-1]["memory_peak"].get("own", 0) < 100:
            rows = [{"error": f"{rows[-1]['memory_peak'].get('own', 0):.0f} MB of video memory: it did not run on the GPU"}]
    if "error" in rows[-1]:  # every case that has no row gets the message, none is left out
        wrong, have = rows.pop(), len(rows)
        rows += [case | wrong for case in [{"case": "start"}, *job["cases"]][have:]]
    same = {k: v for k, v in job.items() if k != "cases"} | {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "took_s": round(time.time() - begun, 1)}
    return [same | r for r in rows]


def counted(job, out, limit, tries=3):
    """`execute`, again when the driver was reset, which another program can cause."""
    for _ in range(tries):
        rows = execute(job, out, limit)
        if not any("void" in r for r in rows):
            break
        time.sleep(10)
    return rows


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
                    row = counted({"cases": [], "engine": engine, "model": model, "device": device, "threads": CORES, "callers": 1,
                                   "beam": beam, "part": "support", "round": 0, "idle_w": 0.0}, args.out, args.limit)[0]
                    if "error" in row:
                        found = {"state": "not measured" if "void" in row else "failed", "why": row["error"], "beam": beam}
                        break
                    wrong = min(edits(want, normalize(row["first"]).split()), edits(want, normalize(row["second"]).split()))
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
    p = parts.add_parser("lock")
    p.add_argument("out", type=Path, help="the folder of `support`")
    p.add_argument("--trit", type=Path, required=True, help="the trit_ffi library of this benchmark")
    p.add_argument("--commit", required=True, help="the commit that it was built from")
    p = parts.add_parser("check")
    p.add_argument("--library", type=Path, help="another trit_ffi than that of the lock, only for a dry run")
    for name in ("plan", "run"):
        p = parts.add_parser(name)
        p.add_argument("out", type=Path)
        p.add_argument("--library", type=Path, help="another trit_ffi than that of the lock, only for a dry run")
        p.add_argument("--only", default="", help="parts of the plan, for example speed/cpu/parakeet-v3,words")
        p.add_argument("--suite", type=int, choices=[1, 2], default=1, help="the first or the second run of the whole suite")
        p.add_argument("--dry", type=int, default=0, help="this many clips for each case, one round: a test of the whole run")
    args = parser.parse_args()
    if args.part == "worker":
        return worker(args.path)
    if args.part == "support":
        return support(args)
    import arena_lock
    if args.part == "lock":
        return arena_lock.write(args.out, args.trit, args.commit)
    lock = arena_lock.load(args.library)
    if args.library and args.part == "run" and not args.dry:
        raise SystemExit("another library than that of the lock is for a dry run only: `arena.py lock` takes it into the lock")
    if args.part == "check":
        return arena_lock.check_all(lock)
    import arena_plan
    plan = (args.only, args.suite, args.dry)
    if args.part == "plan":
        return arena_plan.show(args.out, lock, arena_lock.speeds(), *plan)
    arena_lock.stay_awake()
    errors = arena_plan.run(args.out, lock, arena_lock.speeds(), *plan)
    print(f"the end: {errors} errors", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("stopped. The same command goes on with the session that was cut.")
