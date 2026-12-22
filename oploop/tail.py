"""The load test: p50, p95, and p99 of the hot calls at a fixed arrival rate.

usage (from the repository root):
  uv run --no-project --python 3.12 --with numpy python oploop/tail.py <A library> [<B library>]
      [--loads redux,clean,all,...] [--rounds 2] [--seconds 12] [--save FILE] [--busy 0.5] [--gate 1.5]

One process for each load, side, and round, in turns (A B, B A, ...). Calls start on a
schedule with a fixed mean rate and seeded random gaps, the same for both sides, and they
do not wait for the calls before them. The time of a call runs from its place in the
schedule to its answer, so the wait of a call behind a slow one counts. Each call takes
another clip or sentence. A text that is not the same as the text of the same call with
no load is an error, and errors fail the run.

RATES fits a 7950X3D. --busy 0.5 fits the rates of one load to this computer: A's calls,
alone, would take half of the time. --gate 1.5 fails when the p99 of B is more than 1.5
times the p99 of A in the median round.
"""

import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from queue import SimpleQueue
from threading import Thread

import contract

# Calls per second. Each load keeps the engine busy for about half of the time on a 7950X3D.
RATES = {"redux": 22.0, "whisper": 18.0, "moonshine": 26.0, "clean": 5.0, "speak": 1.4}
LOADS = {name: {name: rate} for name, rate in RATES.items()}
# A second of dictation and then nothing: the cost of the first call after a pause.
LOADS["dictation"] = {"redux": 2.5}
# Dictation while a long recording is transcribed on the same engine.
LOADS["with-long"] = {"redux": 6.0, "long": 0.5}
LOADS["two-teams"] = {"redux": 11.0, "whisper": 9.0}
# Enough of the slow calls for a p99, with short calls between them.
LOADS["slow-calls"] = {"clean": 2.0, "speak": 0.4, "moonshine": 6.0}
LOADS["all"] = {name: rate / 5 for name, rate in RATES.items()} | {"long": 0.1}


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def requests(name, engines):
    """The calls of one endpoint."""
    import trit
    from clip_audio import read_clip

    models = contract.MODELS
    if name in ("clean", "speak"):
        engine = trit.Cleaner(models / "s1-mini") if name == "clean" else trit.Voice(models / "kokoro-82m")
        if name == "clean":
            return [lambda t=t: engine.clean(t) for t in contract.RAW]
        return [lambda t=t: contract.digest(engine.speak(t)) for t in contract.SENTENCES[::4]]
    model = contract.SPEECH["redux" if name == "long" else name]
    engine = engines.setdefault(model, None) or engines.update({model: trit.Trit(models / model)}) or engines[model]
    sets = ["long-clean"] if name == "long" else ["clean", "other", "tech"]
    paths = [p for s in sets for p in sorted((contract.CLIPS / s).glob("*.wav"))]
    if not paths:
        sys.exit(f"no clips in {contract.CLIPS}")
    audio = [read_clip(p) for p in paths[:: 5 if name == "long" else max(1, len(paths) // 63)]]
    return [lambda a=a: engine.transcribe(a, language="en") for a in audio]


def side(load: str, seconds: float, seed: int, scale: float) -> None:
    engines, calls, alone, expected = {}, {}, {}, {}
    for name in LOADS[load]:
        calls[name] = requests(name, engines)
        calls[name][0]()
        expected[name], alone[name] = [], []
        for call in calls[name]:
            start = time.perf_counter()
            expected[name].append(call())
            alone[name].append((time.perf_counter() - start) * 1000)

    rng = random.Random(seed)
    plan = []
    for name, rate in LOADS[load].items():
        rate *= scale
        order = list(range(len(calls[name])))
        rng.shuffle(order)
        due, n = rng.expovariate(rate), 0
        while due < seconds:
            plan.append((due, name, order[n % len(order)]))
            due, n = due + rng.expovariate(rate), n + 1
    plan.sort()

    queue, rows = SimpleQueue(), []

    def client():
        while (item := queue.get()) is not None:
            due, name, index = item
            begin = time.perf_counter()
            answer = calls[name][index]()
            end = time.perf_counter()
            rows.append((name, (end - due) * 1000, (begin - due) * 1000, alone[name][index],
                         answer == expected[name][index]))

    clients = [Thread(target=client) for _ in range(64)]
    for thread in clients:
        thread.start()
    cpu, start = time.process_time(), time.perf_counter() + 0.2
    for due, name, index in plan:
        time.sleep(max(0.0, start + due - time.perf_counter()))
        queue.put((start + due, name, index))
    for _ in clients:
        queue.put(None)
    for thread in clients:
        thread.join()
    cpu = time.process_time() - cpu
    print(json.dumps({"rows": rows, "cpu": cpu, "alone": alone}))


def run(library: str, load: str, seconds: float, seed: int, scale: float) -> dict:
    env = dict(os.environ, TRIT_LIB=str(Path(library).resolve()), TRIT_DEVICE="cpu")
    done = subprocess.run([sys.executable, __file__, "--side", load, str(seconds), str(seed), str(scale)], env=env,
                          cwd=contract.ROOT, capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        sys.exit(f"{load} failed ({library}):\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def main() -> None:
    args = sys.argv[1:]
    if args[0] == "--side":
        side(args[1], float(args[2]), int(args[3]), float(args[4]))
        return
    option = lambda name, default: args[args.index(name) + 1] if name in args else default
    libraries = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or not args[i - 1].startswith("--"))][:2]
    loads = option("--loads", ",".join(LOADS)).split(",")
    rounds, seconds = int(option("--rounds", "2")), float(option("--seconds", "12"))
    names = ["A", "B"][: len(libraries)]
    saved, failed = {}, 0
    print(f"{'load':<11}{'call':<11}{'side':<5}{'calls':>6}{'p50':>8}{'p95':>8}{'p99':>8}{'max':>8}"
          f"{'alone99':>9}{'slow99':>8}{'cpu/call':>9}{'wrong':>6}   p99 of each round")
    for load in loads:
        got, scale = {name: [] for name in names}, 1.0
        if "--busy" in args:
            alone = run(libraries[0], load, 0, 1, 1.0)["alone"]
            busy = sum(rate * statistics.mean(alone[name]) / 1000 for name, rate in LOADS[load].items())
            scale = float(option("--busy", "")) / busy
        for r in range(rounds):
            for name in names if r % 2 == 0 else reversed(names):
                got[name].append(run(libraries[names.index(name)], load, seconds, r + 1, scale))
        saved[load] = got
        if "--gate" in args:
            tails = {n: [percentile([r[1] for r in g["rows"]], 0.99) for g in got[n]] for n in names}
            ratio = statistics.median(b / a for a, b in zip(tails["A"], tails["B"]))
            print(f"{load}: p99 of B / p99 of A, median round: {ratio:.2f}")
            failed += ratio > float(option("--gate", ""))
        for call in [*LOADS[load], *(["together"] if len(LOADS[load]) > 1 else [])]:
            for name in names:
                pick = [[r for r in g["rows"] if call in (r[0], "together")] for g in got[name]]
                rows = [r for part in pick for r in part]
                if not rows:
                    continue
                ms = [r[1] for r in rows]
                wrong = sum(not r[4] for r in rows)
                failed += wrong
                alone = [r[3] for r in rows]
                cpu = sum(g["cpu"] for g in got[name]) * 1000 / sum(len(g["rows"]) for g in got[name])
                each = " ".join(f"{percentile([r[1] for r in part], 0.99):.1f}" for part in pick if part)
                print(f"{load:<11}{call:<11}{name:<5}{len(ms):>6}{percentile(ms, .5):>8.1f}{percentile(ms, .95):>8.1f}"
                      f"{percentile(ms, .99):>8.1f}{max(ms):>8.1f}{percentile(alone, .99):>9.1f}"
                      f"{percentile([r[1] / r[3] for r in rows], .99):>8.2f}{cpu:>9.0f}{wrong:>6}   {each}", flush=True)
    if "--save" in args:
        Path(option("--save", "")).write_text(json.dumps(saved), encoding="utf-8")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
