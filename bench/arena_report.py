"""The tables of bench/arena.py, and the gate before them. usage: python bench/arena_report.py <out> [--draft]

`faults` checks the rows against the rules of the benchmark (docs in the function). With one fault there is no
table: `--draft` prints it anyway, with the faults at the top, and must never be published."""
import json
import math
import sys
from pathlib import Path

CASES = ("clips", "long", "words", "folder", "callers", "files", "start")
STATES = ("runs", "unsupported", "failed", "not measured")
CORES, THREADS, CALLERS, ROUNDS, RATES = 16, (1, 4, 8), (1, 4, 16), 3, (48000, 44100)


def sign_test(better, worse):
    """The chance of a split at least as uneven as this when neither side is better."""
    n, few = better + worse, min(better, worse)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(few + 1)) / 2**n)


def late(waits, percent):
    """The nearest-rank percentile, in ms."""
    waits = sorted(waits)
    return waits[-(-percent * len(waits) // 100) - 1] * 1000


def middle(values):
    values = sorted(values)
    return values[len(values) // 2]


def good(rows):
    return [r for r in rows if "error" not in r]


def faults(rows, support, cells, engines, models, devices=("cpu", "cuda")):
    """Every way in which these rows would mislead a reader. `cells`: (engine, model) -> an entry of arena_matrix.

    1 the cost of each row: CPU seconds, and joules on the GPU     6 the load, cold and warm, and the first call
    2 rows with 1, 4, 8, and all threads on the CPU               7 file, precision, and search named; one search in a table
    3 the same number of threads in a table, and really used      8 one day, one build of Trit, a control in each session
    4 private memory, mapped files, video and shared memory       9 all 456 clips, three times
    5 long recordings, a folder, and callers                     10 WAV files at 48 and 44.1 kHz with the resampler named
    and a state for every engine, model, and device."""
    out, by = [], {}
    for r in rows:
        by.setdefault((r["model"], r["device"], r["engine"]), []).append(r)
    for model in models:
        for device in devices:
            table = [r for (m, d, _), rs in by.items() if (m, d) == (model, device) for r in good(rs)]
            for engine in engines:
                state = support.get(f"{engine}/{model}/{device}", {})
                name = f"{engine}, {model}, {device}"
                if state.get("state") not in STATES:
                    out.append((0, f"{name}: no state"))
                    continue
                if state["state"] != "runs":
                    if not state.get("why") or state["state"] == "unsupported" and not (state.get("source") and state.get("version")):
                        out.append((0, f"{name}: {state['state']} without a reason, a source, or a version"))
                    continue
                mine = by.get((model, device, engine), [])
                if any("void" in r for r in mine):
                    out.append((8, f"{name}: the GPU driver was reset during a run that is in the results"))
                if any("error" in r for r in mine):
                    continue  # the report shows the message in the place of the number
                cell, has = cells[engine, model], lambda **want: [r for r in mine if all(r.get(k) == v for k, v in want.items())]
                for r in mine:
                    for cost in r.get("rounds", []):
                        if not cost.get("cpu", 0) > 0 or not cost.get("threads") or device != "cpu" and "joules" not in cost:
                            out.append((1, f"{name}: {r['case']} without its CPU time, its threads, or its energy"))
                    want = {"private", "mapped"} | ({"video", "shared"} if device != "cpu" else set())
                    if not want <= set(r.get("memory_peak", {})) or not want <= set(r.get("memory_after", {})):
                        out.append((4, f"{name}: {r['case']} without {', '.join(sorted(want))}"))
                    if not (r.get("file") and r.get("precision") and r.get("beam")):
                        out.append((7, f"{name}: {r['case']} without its file, precision, or search"))
                    if r["case"] == "files" and not r.get("resampler"):
                        out.append((10, f"{name}: the resampler is not named"))
                    if r["case"] == "clips" and device == "cpu" and cell.threads and max(c["threads"] for c in r["rounds"]) > r["threads"] + 1:
                        out.append((3, f"{name}: asked for {r['threads']} threads, {max(c['threads'] for c in r['rounds'])} worked"))
                if device == "cpu" and cell.threads and {r["threads"] for r in has(case="clips")} != {*THREADS, CORES}:
                    out.append((2, f"{name}: not measured with {', '.join(map(str, THREADS))}, and {CORES} threads"))
                if not has(case="long") or not has(case="words") or not has(case="folder") or {r["callers"] for r in has(case="callers")} != set(CALLERS):
                    out.append((5, f"{name}: no long recording, words, folder, or callers"))
                if {bool(r.get("cold")) for r in has(case="start")} != {True, False}:
                    out.append((6, f"{name}: no load with a cold and a warm file cache"))
                for beam in cell.beams:
                    full = [r for r in has(case="clips", threads=CORES, beam=beam) if not r.get("control")]
                    if len(full) < ROUNDS or any(len(r["clips"]) != 456 for r in full):
                        out.append((9, f"{name}, {beam} beam(s): {len(full)} rounds of {', '.join(str(len(r['clips'])) for r in full) or 'no'} clips"))
                if {int(r["sets"][0]) for r in has(case="files")} != set(RATES):
                    out.append((10, f"{name}: no WAV files at 48 and 44.1 kHz"))
            if not table:
                continue
            if len({r["day"] for r in table}) > 1:
                out.append((8, f"{model}, {device}: rows of {len({r['day'] for r in table})} days in one table"))
            builds = {(r["trit"] or {}).get("sha256") for r in table if r["engine"] == "trit"}
            if len(builds) != 1 or None in builds or any(not r["trit"].get("commit") for r in table if r["engine"] == "trit"):
                out.append((8, f"{model}, {device}: {len(builds)} builds of Trit, or one without its commit"))
            for beam in {r["beam"] for r in table if r["case"] == "clips"}:
                ends = {c: [r["rounds"][0]["wall"] for r in table if r["engine"] == "trit" and r["case"] == "clips" and r["beam"] == beam
                            and r["threads"] == CORES and bool(r.get("control")) == c] for c in (False, True)}
                if not ends[False] or not ends[True]:
                    out.append((8, f"{model}, {device}, {beam} beam(s): no control"))
                elif abs(middle(ends[True]) / middle(ends[False]) - 1) > 0.03:
                    out.append((8, f"{model}, {device}, {beam} beam(s): Trit against itself is {middle(ends[True]) / middle(ends[False]):.3f}"))
            if any(r.get("loud", 0) > 10 for r in table):
                out.append((8, f"{model}, {device}: other programs disturbed {sum(r.get('loud', 0) > 10 for r in table)} rows"))
    return out


class Errors:
    """(errors, words) of each clip of a row. The counts are kept in a file: counting takes longest."""

    def __init__(self, path):
        from whisper_normalizer.english import EnglishTextNormalizer
        self.normalize, self.path = EnglishTextNormalizer(), path
        self.known = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
        self.files = {}

    def reference(self, row, stem):
        if not self.files:
            from arena import CLIPS
            self.files = {p.stem: p for p in CLIPS.glob("*/*.txt")}
        return self.normalize(self.files[stem].read_text(encoding="utf-8-sig")).split()

    def of(self, row):
        from words import edits
        out = {}
        for stem, text in zip(row["clips"], row["texts"]):
            if text is not None:
                key = f"{stem}\n{text}"
                if key not in self.known:
                    reference = self.reference(row, stem)
                    self.known[key] = edits(reference, self.normalize(text).split()), len(reference)
                out[stem] = self.known[key]
        return out

    def save(self):
        self.path.write_text(json.dumps(self.known), encoding="utf8")


def threads_table(rows, model):
    """{engine: {threads: x real time}} on the CPU, greedy, over the clips that ran at every number of threads."""
    mine = [r for r in good(rows) if (r["model"], r["device"], r["case"], r["beam"]) == (model, "cpu", "clips", 1) and not r.get("control")]
    same = set.intersection(*(set(r["clips"]) for r in mine)) if mine else set()
    out = {}
    for r in mine:
        name = r["engine"] if r.get("pinned", True) else f"{r['engine']}, not pinned"
        took = [(a, w) for c, a, w in zip(r["clips"], r["seconds"], r["waits"]) if c in same]
        out.setdefault(name, {}).setdefault(r["threads"], []).append(sum(a for a, _ in took) / sum(w for _, w in took))
    return {name: {n: middle(v) for n, v in sorted(by.items())} for name, by in out.items()}


def share(counts):
    wrong, total = (sum(c[i] for c in counts.values()) for i in (0, 1))
    return {"errors": wrong, "words": total, "wer": round(100 * wrong / total, 3)}


def numbers(rows, errors):
    """The numbers of one engine in one case, from its rows (the rounds): the middle round of each."""
    rows = [r for r in rows if not r.get("control")]
    first = rows[0]
    cost = [r["rounds"][0] if r["case"] != "long" else sorted(r["rounds"][1:] or r["rounds"], key=lambda c: c["wall"])[len(r["rounds"][1:] or r["rounds"]) // 2]
            for r in rows if r.get("rounds")]
    minutes = first.get("audio_s", 0) / 60
    out = {k: first[k] for k in ("engine", "version", "settings", "file", "precision", "beam", "threads", "callers") if k in first}
    out |= {"memory_peak": first["memory_peak"], "memory_after": first["memory_after"], "load_s": middle([r["load_s"] for r in rows]),
            "first_s": middle([r["first_s"] for r in rows])}
    if cost:
        out |= {"wall_s": middle([c["wall"] for c in cost]), "cpu_s_per_minute": middle([c["cpu"] for c in cost]) / minutes,
                "busy_cores": middle([c["cpu"] / c["wall"] for c in cost]), "threads_worked": middle([c["threads"] for c in cost]), "rounds": len(cost)}
        out["speed"] = first["audio_s"] / out["wall_s"]
        if "joules" in cost[0]:
            out["joules_per_minute"] = middle([c["joules"] for c in cost]) / minutes
    if first.get("waits"):
        out |= {"p50_ms": middle([late(r["waits"], 50) for r in rows]), "p95_ms": middle([late(r["waits"], 95) for r in rows]), "calls": len(first["waits"])}
    if first.get("texts") and first["case"] != "long":  # one recording says nothing about words
        out |= share(errors.of(first))
    return out


def tables(rows, support, errors, models, engines):
    """{(model, device, case, threads, callers, beam): {engine: numbers, or its state}}: one search, one number of
    threads, and one number of callers in each table, and every engine in it."""
    groups = {}
    for r in rows:
        if r["case"] == "clips" and r.get("every", 1) > 1:
            continue  # threads_table has them: a part of the clips never stands next to all of them
        extra = r["sets"][0] if r["case"] == "files" else "cold" if r.get("cold") else ""
        groups.setdefault((r["model"], r["device"], r["case"], r["threads"], r["callers"], r["beam"], extra), {}).setdefault(r["engine"], []).append(r)
    out = {}
    for place, found in groups.items():
        model, device = place[:2]
        out[place] = {}
        for engine in engines:
            state = support.get(f"{engine}/{model}/{device}", {"state": "not measured", "why": "no run"})
            if engine in found and good(found[engine]):
                out[place][engine] = numbers(good(found[engine]), errors)
            elif engine in found:
                out[place][engine] = {"state": "failed", "why": found[engine][0]["error"]}
            elif state["state"] == "runs":
                out[place][engine] = {"state": "not measured", "why": "the engine has no such setting for this model"}
            else:
                out[place][engine] = state
    return out


def show(place, table, models):
    """One table in Markdown: the best first, then the cells without a number, each with its reason."""
    model, device, case, threads, callers, beam, extra = place
    where = "GPU (CUDA)" if device != "cpu" else f"CPU, {threads} threads"
    print(f"\n### {models[model][0]}, {where}: {case}{f' {extra}' if extra else ''}{f', {callers} callers' if case == 'callers' else ''}, "
          f"{'greedy' if beam == 1 else f'{beam} beams'}\n")
    columns = [("speed", "x real time", "{:.0f}"), ("p50_ms", "p50 ms", "{:.0f}"), ("p95_ms", "p95 ms", "{:.0f}"), ("wer", "WER %", "{:.2f}"),
               ("cpu_s_per_minute", "CPU s per min", "{:.2f}"), ("busy_cores", "cores", "{:.1f}"), ("threads_worked", "threads", "{}"),
               ("joules_per_minute", "J per min", "{:.0f}"), ("load_s", "load s", "{:.2f}"), ("first_s", "first s", "{:.3f}")]
    columns = [c for c in columns if any(c[0] in x for x in table.values())]
    memory = [k for k in ("private", "mapped", "video", "shared") if any(k in x.get("memory_peak", {}) for x in table.values())]
    head = ["Engine", "File, precision", *(c[1] for c in columns), *(f"{k} MB (after)" for k in memory)]
    print(f"| {' | '.join(head)} |\n|---|---|{'---:|' * (len(head) - 2)}")
    best = "load_s" if case == "start" else "speed"
    ran = sorted((e for e, x in table.items() if "state" not in x), key=lambda e: table[e][best] * (1 if case == "start" else -1))
    for engine in ran:
        x = table[engine]
        cells = [engine + " " + x["version"].split(",")[0], f"{x['file']}, {x['precision']}", *(c[2].format(x[c[0]]) if c[0] in x else "" for c in columns),
                 *(f"{x['memory_peak'].get(k, 0):.0f} ({x['memory_after'].get(k, 0):.0f})" for k in memory)]
        print(f"| {' | '.join(cells)} |")
    for engine in table:
        if engine not in ran:
            x = table[engine]
            link = f" ([source]({x['source']}))" if x.get("source") else ""
            print(f"| {engine} | {x['state']}: {x['why'][:160]}{link} |{' |' * (len(head) - 2)}")


def main():
    from arena_matrix import CELLS, ENGINES, MODELS
    from arena_plan import read
    out, draft = Path(sys.argv[1]), "--draft" in sys.argv
    rows, support = read(out), json.loads((out / "support.json").read_text(encoding="utf8"))
    wrong = faults(rows, support, CELLS, ENGINES, MODELS)
    for point, text in wrong[:40 if draft else None]:
        print(f"fault {point}: {text}", file=sys.stderr if not draft else sys.stdout)
    if wrong and not draft:
        raise SystemExit(f"{len(wrong)} faults: no table")
    errors = Errors(out / "errors.json")
    done = tables(rows, support, errors, MODELS, ENGINES)
    errors.save()
    order = {c: i for i, c in enumerate(CASES)}
    for place in sorted(done, key=lambda p: (list(MODELS).index(p[0]), p[1], order[p[2]], *map(str, p[3:]))):
        show(place, done[place], MODELS)
    for model in MODELS:
        by = threads_table(rows, model)
        if by:
            print(f"\n### {MODELS[model][0]}, CPU: x real time by the number of threads, the same clips\n\n| Engine | 1 | 4 | 8 | {CORES} | best |\n|---|---:|---:|---:|---:|---:|")
            for name, x in sorted(by.items(), key=lambda i: -max(i[1].values())):
                print(f"| {name} | " + " | ".join(f"{x[n]:.1f}" if n in x else "" for n in (*THREADS, CORES)) + f" | {max(x, key=x.get)} threads |")
    (out / "report.json").write_text(json.dumps([dict(zip(("model", "device", "case", "threads", "callers", "beam", "extra"), p)) | {"engines": t}
                                                 for p, t in done.items()], indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
