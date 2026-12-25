"""What bench/arena.py measures, in which order, and how long it takes. The rules (D, C, F) are in
docs/benchmark-methodology.md, and nothing here depends on a clock or on who is fast.

A session is one part of the benchmark for one model, one device, and one search: all engines take turns in it, with
Trit first and last as if it were two engines. A session that was cut starts again from its first engine. The parts
stand in the order of their weight, so that a night that ends too early has whole tables."""
import json
import os
import statistics
import subprocess
import time

from arena import BENCH, SHORT, clips_of, counted
from arena_engines import CORES
from arena_matrix import CELLS, ENGINES, MODELS

ROUNDS = 3
REST = 10  # s between the warm-up and the measured calls
QUIET, QUIET_FOR = 10, 30  # % of the CPU and of the GPU for other programs, and for how many seconds
TRIES = 8  # how often a run that another program disturbed is made before its place says `not measured`
SPREAD = 0.05  # a cell whose rounds are further apart runs once more
CONTROL = {"clips": 0.03, "long": 0.03, "folder": 0.03, "callers": 0.03, "threads": 0.03}  # Trit against itself in one session
THREADS, CALLERS = (1, 4, 8), (4, 16)  # besides all cores, and besides one caller


def sets():
    """The clip sets of D9, the same for every engine and model. Words: all 456 clips. Speed: 60 of them. All clips stand in
    a row by length (then by name); each of 60 equal parts of the row gives the clip in its middle. Threads: of these 60, in
    the same row, the third and then every fifth. Batch: every third clip of the whole row, 152, for a folder and several
    callers on the GPU, where the speed set is over in a moment. No result of an engine is looked at."""
    import wave

    def length(path):
        with wave.open(str(path)) as w:
            return w.getnframes() / w.getframerate()
    row = sorted((length(p), f"{p.parent.name}/{p.stem}") for p in clips_of(SHORT))
    speed = [row[(2 * i + 1) * len(row) // 120][1] for i in range(60)]
    return {"words": [n for _, n in row], "speed": speed, "threads": speed[2::5], "batch": [n for _, n in row[1::3]]}


# The parts, in their order: (name, device, beams, models). Whisper large on the CPU takes about half of all the hours, so
# after its speed its other parts come last. Beam search on the CPU has a speed, and its words are those of the GPU's table.
LAST = "whisper-turbo"
OTHERS = tuple(m for m in MODELS if m != LAST)
THREAD_PARTS = [f"threads-{n}" for n in (CORES, *sorted(THREADS, reverse=True))]
PARTS = [("speed", "cuda", (1, 5), tuple(MODELS)), ("speed", "cpu", (1, 5), (*OTHERS, LAST)), ("words", "cuda", (1, 5), tuple(MODELS)), ("words", "cpu", (1,), OTHERS),
         ("long", "cuda", (1,), tuple(MODELS)), ("long", "cpu", (1,), OTHERS), ("callers", "cuda", (1,), tuple(MODELS)), ("callers", "cpu", (1,), OTHERS),
         ("files", "cuda", (1,), tuple(MODELS)), ("files", "cpu", (1,), OTHERS), *((n, "cpu", (1,), OTHERS) for n in THREAD_PARTS),
         *((n, "cpu", (1,), (LAST,)) for n in ("words", "long", "callers", "files", *THREAD_PARTS))]
IN_ONE = ("callers", "files", "threads")  # one process does the three rounds; `speed` and `long` have a new process for each


def engines_of(model, device, beam, works):
    """The engines that ran in the support matrix and have this search. Trit first."""
    return [n for n in ENGINES if works.get(f"{n}/{model}/{device}", {}).get("state") == "runs" and beam in CELLS[n, model].beams]


def turns(names, turn):
    """Trit, the others from another start in each round, and Trit again as its own control."""
    rest = [n for n in names if n != "trit"]
    cut = turn * max(1, len(rest) // ROUNDS) % max(1, len(rest))
    return ["trit", *rest[cut:], *rest[:cut], "trit"]


def session(part, device, model, beam, works, lists, dry=0):
    """The jobs of one session, in order. Each job is one process with a fixed list of cases."""
    names, jobs, kind = engines_of(model, device, beam, works), [], part.partition("-")[0]
    rounds, passes = (1, 1) if dry or kind == "words" else (1, ROUNDS) if kind in IN_ONE else (ROUNDS, 1)
    many = lists["batch" if device != "cpu" else "speed"]

    def short(case):  # a dry run: a few clips, and a long recording of 45 s
        return dict(case, sets=["long-clean/1089-134686-0000-7"] if case["case"] == "long" else case["sets"][:dry] if case["case"] != "files" else case["sets"],
                    **{"most": dry} if case["case"] == "files" else {})

    def add(cases, only=lambda name: True, **more):
        for turn in range(rounds):
            order = [n for n in turns(names, turn) if only(n)]
            for place, engine in enumerate(order if kind != "words" else order[:-1]):  # words are not timed, so they need no control
                last = place == len(order) - 1
                jobs.append({"engine": engine, "model": model, "device": device, "beam": beam, "threads": CORES, "callers": 1, "round": turn, "part": part,
                             "passes": passes, "rest": 0 if dry else REST, "batch": 32, "control": last, "cold": kind == "speed" and turn == 0 and not last,
                             "cases": [short(c) for c in cases] if dry else cases} | more)

    if kind == "speed":
        add([{"case": "clips", "sets": lists["speed"]}])
    elif kind == "words":
        add([{"case": "words", "sets": lists["words"]}])
    elif kind == "long":
        add([{"case": "long", "sets": ["very-long/05-minutes"], "calls": 1 if device == "cpu" else 2}, {"case": "folder", "sets": many}])
    elif kind == "callers":
        for count in CALLERS:
            add([{"case": "callers", "sets": many}], callers=count)
    elif kind == "files":
        add([{"case": "files", "sets": [rate], "every": 5} for rate in ("48000", "44100")])
    else:
        few, count = [{"case": "threads", "sets": lists["threads"]}], int(part.partition("-")[2])
        add(few, lambda n: CELLS[n, model].threads, threads=count)
        if count == CORES:  # what `TRIT_THREADS` costs by itself: it turns the pinning off
            jobs.append(jobs[0] | {"pinned": False})
    return [j | {"repeat": {} if dry else repeat(j)} for j in jobs]


def sessions(works, lists, only="", dry=0):
    for part, device, beams, models in PARTS:
        for beam in beams:
            for model in models:
                name = f"{part}/{device}/{model}/{beam}"
                if (not only or any(name.startswith(o) for o in only.split(","))) and engines_of(model, device, beam, works):
                    yield name, session(part, device, model, beam, works, lists, dry)


def read(out):
    """The rows of the result file. A line that a power cut broke is left out."""
    rows, file = [], out / "results.jsonl"
    for line in file.read_text(encoding="utf8").splitlines() if file.exists() else []:
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def finished(rows, suite):
    """{session: how often it ran to its end, and whether its last control was good}"""
    out = {}
    for r in rows:
        if r.get("suite") == suite and r.get("end"):
            out[r["session"]] = out.get(r["session"], (0, ""))[0] + 1, r["control_off"]
    return out


def middle(values):
    """The median. Of an even number of values it is between the two in the middle, not the slower one."""
    return statistics.median(values)


def wall(row):
    return row.get("wall_s") or row["rounds"][0]["wall"]


def control_off(rows):
    """"" when Trit's first and last turns agree (C2), else what they were. `rows`: those of one session that count."""
    first, last = {}, {}
    for r in rows:
        if r["engine"] == "trit" and r.get("rounds") and r["case"] in CONTROL and r.get("pinned", True):
            (last if r.get("control") else first).setdefault((r["case"], r["threads"], r["callers"]), []).append(wall(r))
    if not last:
        return "Trit has no second turn"
    for key in sorted(last):
        ratio = middle(last[key]) / middle(first[key]) if key in first else 0
        if abs(ratio - 1) > CONTROL[key[0]]:
            return f"{key[0]} with {key[1]} threads and {key[2]} callers: Trit against itself is {ratio:.3f}, and {CONTROL[key[0]]:.0%} is allowed"
    return ""


AUDIO = 3201 / 456  # s of a clip in the mean
SPEEDS = json.loads((BENCH / "arena_speeds.json").read_text(encoding="utf8"))  # in the lock: it fixes how often a pass is made
LONG_ENOUGH, MOST_PASSES = 10, 31  # s of measured calls in a process, and the most passes for it


def seconds_of(case, job, speed):
    """An estimate for one pass of a case, at a speed (x real time) that was measured before."""
    known = speed.get(f"{job['engine']}/{job['model']}/{job['device']}", {})
    x = known.get("x", 60 if job["device"] != "cpu" else 4) / (1.6 if job["beam"] > 1 else 1) / {1: 9.0, 4: 2.6, 8: 1.5}.get(job["threads"], 1.0)
    return ({"long": 367 * case.get("calls", 1), "files": 84}.get(case["case"]) or AUDIO * len(case["sets"])) / x


def repeat(job):
    """{case: passes in one process} (D4): so many that they take LONG_ENOUGH by the table of speeds, and an odd number, so that
    the median is one of them. Words need one pass, and a folder counts as its user sees it, once."""
    many = lambda c: min(MOST_PASSES, int(LONG_ENOUGH / seconds_of(c, job, SPEEDS)) | 1)
    return {c["case"]: 1 if c["case"] in ("words", "folder") else many(c) for c in job["cases"]}


def seconds(job, speed):
    """An estimate for one process: its start, and each case at a speed (x real time) that was measured before."""
    known = speed.get(f"{job['engine']}/{job['model']}/{job['device']}", {})
    cases = 0 if job.get("nothing") else sum(seconds_of(c, job, speed) * job["repeat"].get(c["case"], 1) + 0.6 for c in job["cases"])
    return known.get("start", 15) + job["rest"] + 5 + job.get("passes", 1) * cases


def show(out, lock, speed, only="", suite=1, dry=0):
    done, table = finished(read(out), suite), {}
    for name, jobs in sessions(lock["support"], lock["sets"], only, dry):
        if name not in done:
            part, device, model, _ = name.split("/")
            row = table.setdefault((part, device, "Whisper large" if model == LAST and device == "cpu" else ""), [0, 0.0, 0.0, {}])
            row[0] += len(jobs)
            for j in jobs:
                s = seconds(j, speed)
                row[1] += s
                row[2] += seconds(dict(j, nothing=True), speed)
                row[3][j["engine"], j["model"]] = row[3].get((j["engine"], j["model"]), 0) + s
    total = 0.0
    for (part, device, which), (count, s, start, who) in table.items():
        total += s
        most = ", ".join(f"{e} {m} {v / 60:.0f} min" for (e, m), v in sorted(who.items(), key=lambda x: -x[1])[:2])
        print(f"{part:11} {device:5} {which:14} {count:4} processes {s / 3600:6.2f} h, of it {start / 3600:5.2f} h for start and rest; all so far {total / 3600:5.2f} h; most: {most}")


def machine():
    """What the hardware and the system did (C5). Clocks and temperature come from the driver and from Windows."""
    ask = ("$c = Get-CimInstance Win32_Processor; $o = Get-CimInstance Win32_OperatingSystem; "
           "\"$($c.Name.Trim())|$($c.CurrentClockSpeed)|$($o.Version)|$($o.LastBootUpTime.ToString('s'))|$((powercfg /getactivescheme) -replace '.*\\((.*)\\).*','$1')\"")
    cpu, clock, build, boot, plan = subprocess.run(["powershell", "-NoProfile", "-Command", ask], capture_output=True, text=True).stdout.strip().split("|")
    return {"cpu": cpu, "cpu_mhz": int(clock), "windows": build, "boot": boot, "power_plan": plan} | card()


def card():
    asked = ["name", "driver_version", "clocks.sm", "clocks.mem", "temperature.gpu", "power.draw"]
    found = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(asked)}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return dict(zip(("gpu", "driver", "gpu_mhz", "gpu_memory_mhz", "gpu_celsius", "gpu_watts"), found.strip().split(", ")))


def programs(seconds):
    """The load of all programs together in % of the CPU and in % of the GPU for some seconds, and the five that took
    the most of the CPU."""
    import psutil
    from arena_measure import GpuTime
    gpu = GpuTime()

    def times():
        out = {}
        for p in psutil.process_iter(["pid", "name", "cpu_times"]):
            if p.info["pid"] and p.info["cpu_times"]:
                out[p.info["pid"], p.info["name"]] = sum(p.info["cpu_times"][:2])
        return out
    before, gpu_before = times(), gpu.now()
    load, after, card = psutil.cpu_percent(seconds), times(), 100 * gpu.between(gpu_before, gpu.now()) / seconds
    used = {}
    for key, value in after.items():
        used[key[1]] = used.get(key[1], 0) + value - before.get(key, 0)
    most = sorted(used.items(), key=lambda x: -x[1])[:5]
    return load, card, ", ".join(f"{name} {100 * s / seconds / psutil.cpu_count():.1f} %" for name, s in most if s > 0)


def wait_until_quiet():
    """Other programs take at most QUIET % of the CPU and of the GPU for QUIET_FOR seconds (C1). It waits as
    long as that takes: a run beside another program does not count, so it would only cost time."""
    said = 0
    while True:
        load, card, names = programs(QUIET_FOR)
        if max(load, card) <= QUIET:
            return
        if time.time() - said > 600:
            said = time.time()
            print(f"  waiting for a quiet computer: other programs take {load:.0f} % of the CPU and {card:.0f} % of the GPU ({names})", flush=True)


def disturbed(rows):
    """The most that other programs took of the CPU or of the GPU during a round, in %."""
    return max((max(c["others"], c["others_gpu"]) for r in rows for c in r.get("rounds", [])), default=0.0)


def unstable(rows):
    """The processes of a session with a case whose rounds are more than SPREAD apart (C3)."""
    walls = {}
    for r in rows:
        if r.get("rounds") and not r.get("control"):
            key = r["engine"], (r["threads"], r["callers"], r.get("pinned", True)), r["case"], str(r["sets"])
            walls.setdefault(key, []).append(wall(r))
    return sorted({key[:2] for key, w in walls.items() if len(w) > 1 and max(w) / min(w) - 1 > SPREAD}, key=str)


def references():
    return {p.stem: p.with_suffix(".txt").read_text(encoding="utf-8-sig") for p in clips_of([*SHORT, "very-long/05-minutes"])}


class Progress:
    """How much is done, and how long the rest takes at the pace of this run."""

    def __init__(self, speed):
        self.speed, self.begun, self.expected, self.left, self.count, self.number = speed, time.time(), 0.0, 0.0, 0, 0

    def add(self, jobs):
        self.left += sum(seconds(j, self.speed) for j in jobs)
        self.count += len(jobs)

    def did(self, job):
        s = seconds(job, self.speed)
        self.expected, self.left, self.number = self.expected + s, self.left - s, self.number + 1

    def text(self):
        spent = time.time() - self.begun
        rest = self.left * (spent / self.expected if self.expected > 600 else 1)
        return f"[{self.number}/{self.count}] {spent / 3600:.1f} h done, about {rest / 3600:.1f} h left, until {time.strftime('%a %H:%M', time.localtime(time.time() + rest))}"


def run(out, lock, speed, only="", suite=1, dry=0):
    """Works the plan off, session after session, alone on the computer. Returns the number of errors."""
    import arena_lock
    from arena_measure import Gpu
    out.mkdir(parents=True, exist_ok=True)
    file, gpu, errors, progress = out / "results.jsonl", Gpu(), 0, Progress(speed)
    works, lists = lock["support"], lock["sets"]
    same = {"suite": suite, "dry": bool(dry), "lock": arena_lock.sha256(arena_lock.LOCK), "trit_commit": lock["trit_commit"]}

    def write(*rows):
        with file.open("a", encoding="utf8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
            f.flush()
            os.fsync(f.fileno())

    def one(name, jobs):
        """One session. True when its control was good."""
        nonlocal errors
        arena_lock.check(lock, {j["engine"] for j in jobs}, jobs[0]["model"])
        mine = same | {"session": name, "machine": machine(), "day": time.strftime("%Y-%m-%d"), "began": time.strftime("%Y-%m-%d %H:%M:%S")}
        idle, good = gpu.idle_watts(), []

        def do(job, again=False):
            nonlocal errors
            for attempt in range(1 if dry else TRIES):
                if not dry and (attempt or not good):
                    wait_until_quiet()
                rows = counted(job | {"idle_w": idle}, out, 7200)
                loud = disturbed(rows)
                bad = f"other programs took {loud:.0f} % of the CPU or the GPU" if loud > QUIET and not dry else next((r["error"] for r in rows if "void" in r), "")
                rows = [row | mine | {"again": again, "after": card(), "thrown": bad} for row in rows]
                write(*rows)
                word = next((r["error"] for r in rows if "error" in r), "ok")
                errors += word != "ok"
                if not bad or attempt == (0 if dry else TRIES - 1):
                    progress.did(job)
                print(f"{progress.text()}\n  {name}: {job['engine']}, {job['threads']} threads, {job['callers']} callers, round {job['round'] + 1}: "
                      f"{rows[-1]['took_s']:.0f} s, {word[:200]}" + (f". Does not count: {bad}" if bad else ""), flush=True)
                if not bad:
                    good.extend(rows)
                    return

        for job in jobs:
            do(job)
        for engine, key in () if dry else unstable(good):
            print(f"  {engine}: its rounds are more than {SPREAD:.0%} apart, once more", flush=True)
            more = [j for j in jobs if j["engine"] == engine and not j.get("control") and (j["threads"], j["callers"], j.get("pinned", True)) == key]
            progress.add(more)
            for job in more:
                do(job, again=True)
        off = "" if dry or name.startswith("words") else control_off([r for r in good if not r["again"]])
        write(mine | {"end": True, "control_off": off, "ended": time.strftime("%Y-%m-%d %H:%M:%S")})
        print(f"  {name}: " + (f"the control is off, so the session does not count ({off})" if off else "done, the control is good"), flush=True)
        return not off

    if not any(r.get("plan") and r["suite"] == suite and r["lock"] == same["lock"] for r in read(out)):
        write(same | {"plan": True, "support": works, "references": references(), "scorer": lock["scorer"], "settings": lock["settings"]})
    done, todo = finished(read(out), suite), list(sessions(works, lists, only, dry))
    fresh = [(n, jobs) for n, jobs in todo if n not in done]
    for _, jobs in fresh:
        progress.add(jobs)
    print(f"{len(todo)} sessions, {len(todo) - len(fresh)} of them done before. {progress.text()}", flush=True)
    for name, jobs in fresh:
        one(name, jobs)
    # C2: a session whose control was off runs once more, after all others, whoever was faster in it.
    late = [(n, jobs) for n, jobs in todo if (state := finished(read(out), suite).get(n)) and state[0] == 1 and state[1]]
    for _, jobs in late:
        progress.add(jobs)
    for name, jobs in late:
        print(f"{name}: once more, because its control was off", flush=True)
        one(name, jobs)
    return errors
