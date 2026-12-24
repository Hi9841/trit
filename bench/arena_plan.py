"""What bench/arena.py measures, in which order, and how long it takes.

A session is one model on one device: all its engines run in it, in turns, round after round, on one day and on
one build of Trit, with Trit as the first and the last engine. The two Trit runs are the control: when they differ
by more than 3 %, the session does not count. A run is skipped when results.jsonl has it, so a stopped plan goes on."""
import json
import os
import platform
import subprocess
import time

from arena import LONG, SHORT, execute
from arena_engines import CORES, ROOT
from arena_matrix import CELLS, ENGINES, MODELS, Cell

ROUNDS = 3
THREADS = (1, 4, 8)  # besides all cores
CALLERS = (1, 4, 16)
LOUD = 10  # a run counts only when other programs take at most this share of the CPU, in %
AUDIO = {"clips": 3093, "words": 6496, "long": 367, "files": 390}  # seconds of audio in each case


def engines_of(model, device, works):
    """The engines that ran in the support matrix. Trit first."""
    return [name for name in ENGINES if works.get(f"{name}/{model}/{device}", {}).get("state") == "runs"]


def turns(names, turn):
    """Another start in each round, Trit at both ends."""
    rest = [n for n in names if n != "trit"]
    cut = turn * len(rest) // ROUNDS
    return ["trit", *rest[cut:], *rest[:cut], "trit"]


def session(model, device, works):
    """The jobs of one session, in order."""
    names, jobs = engines_of(model, device, works), []
    beams = sorted({b for n in names for b in CELLS[n, model].beams})

    def job(engine, case, turn=0, **more):
        jobs.append({"engine": engine, "model": model, "device": device, "case": case, "threads": CORES, "callers": 1, "beam": 1, "round": turn} | more)

    for beam in beams:  # greedy against greedy, five beams against five
        able = [n for n in names if beam in CELLS[n, model].beams]
        for turn in range(ROUNDS):
            order = turns(able, turn)
            for place, engine in enumerate(order):
                job(engine, "clips", turn, beam=beam, sets=SHORT, control=place == len(order) - 1)
        for engine in able:
            job(engine, "long", beam=beam, sets=["very-long/05-minutes"])
            job(engine, "words", beam=beam, sets=LONG)
    for engine in names:
        for cold in (True, False):
            job(engine, "start", turn=int(cold), cold=cold)
    for turn in range(ROUNDS):
        for engine in turns(names, turn)[:-1]:
            job(engine, "folder", turn, sets=SHORT, batch=32)
    for count in CALLERS:
        for engine in names:
            job(engine, "callers", callers=count, sets=SHORT)
    for rate in ("48000", "44100"):
        for engine in names:
            job(engine, "files", turn=int(rate), sets=[rate])
    if device == "cpu":
        for threads in THREADS:
            for engine in names:
                if CELLS[engine, model].threads:
                    job(engine, "clips", threads=threads, sets=SHORT, every=10)
        job("trit", "clips", sets=SHORT, every=10, pinned=False)  # what `TRIT_THREADS` costs by itself
    return jobs


def key(job):
    return tuple(json.dumps(job.get(k)) for k in ("engine", "model", "device", "case", "threads", "callers", "beam", "round", "control", "cold", "pinned"))


def read(out):
    file = out / "results.jsonl"
    return [json.loads(line) for line in file.read_text(encoding="utf8").splitlines()] if file.exists() else []


def library():
    import hashlib
    path = os.environ["TRIT_LIB"]
    with open(path, "rb") as f:
        return {"path": path, "sha256": hashlib.file_digest(f, "sha256").hexdigest(), "commit": os.environ.get("TRIT_COMMIT", "")}


def left(out, only=""):
    works = json.loads((out / "support.json").read_text(encoding="utf8"))
    done = {key(r) for r in read(out)}
    for device in ("cuda", "cpu"):
        for model in MODELS:
            if f"{device}/{model}".startswith(only) or not only:
                jobs = [j for j in session(model, device, works) if key(j) not in done]
                if jobs:
                    yield f"{device}/{model}", jobs


def seconds(job, speed):
    """An estimate: the start of the process and the engine, and the audio at the speed that was measured before."""
    works = speed["support"].get(f"{job['engine']}/{job['model']}/{job['device']}", {})
    start = 3 + 2 * works.get("load_s", 5) + works.get("first_s", 1)
    rate = speed["rate"].get(f"{job['engine']}/{job['model']}/{job['device']}", 100 if job["device"] != "cpu" else 15)
    rate *= {1: 0.12, 4: 0.42, 8: 0.7}.get(job["threads"], 1) * (0.6 if job["beam"] > 1 else 1)
    audio = AUDIO["clips"] if job["case"] == "folder" else AUDIO.get(job["case"], 0) / job.get("every", 1)
    work = 12 if job["case"] == "callers" else 3 * audio / rate if job["case"] == "long" else audio / rate
    return start + work


def show(out, only="", hours=0):
    speed = {"support": json.loads((out / "support.json").read_text(encoding="utf8")),
             "rate": json.loads((out / "speeds.json").read_text(encoding="utf8")) if (out / "speeds.json").exists() else {}}
    total = 0.0
    for name, jobs in left(out, only):
        parts = {}
        for job in jobs:
            what = job["case"] if job["threads"] == CORES else "fewer threads"
            parts[what] = parts.get(what, 0) + seconds(job, speed)
        total += sum(parts.values())
        print(f"{name:26} {len(jobs):4} runs {sum(parts.values()) / 3600:5.2f} h  " + ", ".join(f"{k} {v / 60:.0f} min" for k, v in parts.items()))
    print(f"{'all':26} {total / 3600:15.2f} h")


def limit_of(job):
    return 1800 if job["device"] == "cpu" else 900


def run(out, only="", hours=24.0):
    """Works the plan off, session after session. Needs the computer for itself."""
    from arena_measure import Gpu
    gpu, end, trit = Gpu(), time.time() + 3600 * hours, library()
    cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout.strip()
    for name, jobs in left(out, only):
        idle = gpu.idle_watts()
        for job in jobs:
            if time.time() > end:
                print("stopped: the hours are over", flush=True)
                return
            for attempt in range(3):
                row = execute(job | {"idle_w": idle}, out, limit_of(job))
                loud = max((r["others"] for r in row.get("rounds", [])), default=0.0)
                if loud <= LOUD:
                    break
                time.sleep(20)  # another program is busy; the row that counts is one without it
            row |= {"session": name, "day": time.strftime("%Y-%m-%d"), "machine": f"{cpu}, {platform.system()} {platform.version()}",
                    "trit": trit if job["engine"] == "trit" else None, "loud": round(loud, 1)}
            with (out / "results.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(row) + "\n")
            rounds = row.get("rounds") or [{}]
            print(f"{name:24} {job['case']:8} {job['engine']:16} t{job['threads']:<2} n{job['callers']:<2} b{job['beam']} r{job['round']} "
                  + (row["error"][:90] if "error" in row else f"{row.get('audio_s', 0) / max(rounds[-1].get('wall', 1), 1e-9):7.0f} x  load {row['load_s']:.2f} s")
                  + (f"  LOUD {loud:.0f} %" if loud > LOUD else ""), flush=True)
