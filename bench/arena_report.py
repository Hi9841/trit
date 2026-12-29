"""The tables of bench/arena.py: a pure function of its result file (rule D7 of benchmarking.md).

    python bench/arena_report.py <out> [--publish]     <out>/report.md and <out>/report.json

`faults` checks the result against the rules of that document. They stand at the top of the report, and with `--publish`
one fault is enough for no report at all. A number that breaks a rule is not in a table: its place says `not measured`."""
import json
import math
import re
import sys
from pathlib import Path

from arena_plan import disturbed, middle, read

STATES = ("runs", "unsupported", "failed", "not measured")
CORES, THREADS, CALLERS, ROUNDS, REST, RATES = 16, (4,), (4,), 3, 2, ("48000",)
ONE_PASS = ("words", "long", "folder", "callers", "files")
QUIET, SPREAD, AGREE, SAME = 10, 0.05, 0.05, 0.03
TIMED = ("clips", "long", "folder", "callers", "threads", "files")


def late(waits, percent):
    """The nearest-rank percentile, in ms."""
    waits = sorted(waits)
    return waits[-(-percent * len(waits) // 100) - 1] * 1000


def sign_test(better, worse):
    """The chance of a split at least as uneven as this when neither side is better."""
    n, few = better + worse, min(better, worse)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(few + 1)) / 2**n)


def attempts(rows):
    """{(suite, session): the `end` row of its last run}. A session that was cut has none."""
    return {(r["suite"], r["session"]): r for r in rows if r.get("end")}


def counts(rows):
    """The rows that count: of the last run of each session, when its control was good, and not thrown away. The second
    try of an unstable cell stands in the place of the first."""
    ends = attempts(rows)
    rows = [r for r in rows if "case" in r and not r["thrown"] and (e := ends.get((r["suite"], r["session"]))) and e["began"] == r["began"]
            and not e["control_off"]]
    again = {process(r) for r in rows if r.get("again")}
    return [r for r in rows if r.get("again") or process(r) not in again]


def process(r):
    return r["suite"], r["session"], r["engine"], r["threads"], r["callers"], r.get("pinned", True), bool(r.get("control"))


def cell_of(r):
    """What a table compares: one model, device, search, case, number of threads and of callers."""
    extra = r["sets"][0] if r["case"] == "files" else "not pinned" if not r.get("pinned", True) else "cold" if r["case"] == "start" and r.get("cold") else ""
    return r["model"], r["device"], r["beam"], r["case"], r["threads"], r["callers"], extra


def enough(rs):
    """Three rounds for speed and threads, one for single-pass cases and cold starts, at least one for warm starts."""
    case = rs[0]["case"]
    if case == "start":
        return len(rs) == 1 if rs[0].get("cold") else len(rs) >= 1
    return len(rs) == (1 if case in ONE_PASS else ROUNDS)


def wall(r):
    return r["load_s"] if r["case"] == "start" else r.get("wall_s") or r["rounds"][0]["wall"]


def grouped(rows):
    """{(suite, cell): {(engine, control): rows}}"""
    out = {}
    for r in rows:
        out.setdefault((r["suite"], cell_of(r)), {}).setdefault((r["engine"], bool(r.get("control"))), []).append(r)
    return out


def faults(rows, support, cells, engines, models, devices=("cpu", "cuda")):
    """[(rule, text)]: every way in which this result breaks the methodology. `cells`: (engine, model) -> its entry in arena_matrix."""
    out, ends = [], attempts(rows)
    thrown = [r for r in rows if r.get("thrown")]
    planned = {r["suite"] for r in rows if r.get("plan")}
    out += [("C2", f"suite {suite}, {name}: {r['control_off']}") for (suite, name), r in sorted(ends.items()) if r["control_off"]]
    rows = counts(rows)
    if not rows:
        return [*out, ("D4", "no session ran to its end")]
    groups = grouped(rows)
    if len({r["lock"] for r in rows}) != 1:
        out.append(("D8", f"{len({r['lock'] for r in rows})} locks in one result"))
    if any(not r.get("lock") or r.get("dry") for r in rows):
        out.append(("D1", "rows without a lock, or of a dry run"))
    for r in rows:
        name = f"{r['engine']}, {r['model']}, {r['device']}, {r['case']}"
        if r.get("rest") != REST:
            out.append(("D5", f"{name}: {r.get('rest')} s of rest"))
        if not all(k in r for k in ("threads", "beam", "batch", "callers")) or r["case"] != "start" and "error" not in r and "settings" not in r:
            out.append(("D6", f"{name}: a setting is missing"))
        if (loud := disturbed([r])) > QUIET:
            out.append(("C1", f"{name}: other programs took {loud:.0f} % of the CPU or the GPU, and the run counts"))
        if "void" in r or not {"cpu", "cpu_mhz", "gpu", "gpu_mhz", "gpu_celsius", "driver", "windows", "power_plan", "boot",
                                "cores", "logical", "ram_gib", "ram_speed", "storage", "os", "architecture", "vram_mib"} <= set(r.get("machine", {})):
            out.append(("C5", f"{name}: a driver reset, or no record of the hardware"))
        if "error" in r or r["case"] == "start" or r.get("batches") is False and "rounds" not in r:
            continue
        if any(not c.get("cpu", 0) > 0 or not c.get("threads") or r["device"] != "cpu" and "joules" not in c for c in r["rounds"]):
            out.append(("F1", f"{name}: no CPU time, no threads, or no energy"))
        want = {"private", "mapped"} | ({"video", "shared"} if r["device"] != "cpu" else set())
        if not want <= set(r["memory_peak"]) or not want <= set(r["memory_after"]):
            out.append(("F4", f"{name}: not all of {', '.join(sorted(want))}"))
        if not (r.get("file") and r.get("precision")):
            out.append(("F7", f"{name}: no file or precision"))
        if r["case"] == "clips" and r["device"] == "cpu" and cells[r["engine"], r["model"]].threads and r["rounds"][0]["threads"] > r["threads"] + 1:
            out.append(("F3", f"{name}: asked for {r['threads']} threads, {r['rounds'][0]['threads']} worked"))
        if r["case"] == "files" and not r.get("resampler"):
            out.append(("F10", f"{name}: the resampler is not named"))
    for (suite, cell), found in groups.items():
        name = f"suite {suite}, {', '.join(map(str, cell))}"
        if cell[3] not in TIMED or any("rounds" not in r and "error" not in r for rs in found.values() for r in rs):
            continue
        sets = {tuple(r["clips"]) for rs in found.values() for r in rs if "error" not in r}
        if len(sets) > 1:
            out.append(("D9", f"{name}: the engines did not get the same clips"))
        for (engine, _), rs in found.items():
            if not enough(rs) and not any("error" in r for r in rs):
                out.append(("D4", f"{name}, {engine}: {len(rs)} rounds"))
        if len({r["trit_commit"] for rs in found.values() for r in rs}) != 1 or not all(r["trit_commit"] for rs in found.values() for r in rs):
            out.append(("F8", f"{name}: no commit of Trit, or more than one"))
    for model in models:
        for device in devices:
            for engine in engines:
                state, name = support.get(f"{engine}/{model}/{device}", {}), f"{engine}, {model}, {device}"
                if state.get("state") not in STATES or state["state"] != "runs" and not state.get("why") or state["state"] == "unsupported" and not (
                        state.get("source") and state.get("version")):
                    out.append(("STATE", f"{name}: no state, or one without its reason, source, or version"))
                if state.get("state") != "runs":
                    continue
                mine = [r for r in rows if (r["engine"], r["model"], r["device"]) == (engine, model, device) and not r.get("control")]
                if any("error" in r for r in mine):
                    continue  # the table shows the message in the place of the number
                has = lambda case: [r for r in mine if r["case"] == case]
                cell = cells[engine, model]
                if device == "cpu" and cell.threads and model != "whisper-turbo" and not ({*THREADS} <= {r["threads"] for r in has("threads")}):
                    out.append(("F2", f"{name}: not with {', '.join(map(str, THREADS))} threads"))
                if model != "whisper-turbo" or device != "cpu":
                    if not has("long") or not has("folder") or (device != "cpu" and {r["callers"] for r in has("callers")} != set(CALLERS)):
                        out.append(("F5", f"{name}: no long recordings, folder, or callers"))
                    want_words = 456 if device != "cpu" else 200
                    if not any(len(r["clips"]) == want_words for r in has("words")):
                        out.append(("F9", f"{name}: not all {want_words} clips"))
                if {bool(r.get("cold")) for r in has("start") if r["threads"] == CORES and r["callers"] == 1} != {True, False}:
                    out.append(("F6", f"{name}: no load with a cold and a warm file cache"))
                if device != "cpu" and {r["sets"][0] for r in has("files")} != set(RATES):
                    out.append(("F10", f"{name}: no WAV files at 48 kHz"))
    if not planned or (len(planned) > 1 and ({r["machine"]["boot"] for r in rows if r["suite"] == 1} & {r["machine"]["boot"] for r in rows if r["suite"] == 2})):
        out.append(("C6", "two suites must have a restart of the computer between them"))
    for engine, cell, difference in apart(groups):
        if difference > AGREE:
            out.append(("C6", f"{engine}, {', '.join(map(str, cell))}: the two suites are {100 * difference:.1f} % apart"))
    if any(not r["thrown"] for r in thrown):
        out.append(("C5", "a run was thrown away without a reason"))
    return out


def apart(groups):
    """How far the medians of the two suites are from each other, for each engine and timed cell."""
    for (suite, cell), found in groups.items():
        if suite == 1 and cell[3] in TIMED and (2, cell) in groups:
            for who, rs in found.items():
                other = groups[2, cell].get(who)
                if other and not any("error" in r for r in rs + other):
                    a, b = middle([wall(r) for r in rs]), middle([wall(r) for r in other])
                    yield who[0], cell, max(a, b) / min(a, b) - 1


class Errors:
    """(errors, words) of each text against its reference, which the result file has."""

    def __init__(self, references):
        from whisper_normalizer.english import EnglishTextNormalizer
        self.normalize, self.references, self.known = EnglishTextNormalizer(), references, {}

    def of(self, row):
        from words import edits
        out = {}
        for stem, text in zip(row["clips"], row["texts"]):
            if (stem, text) not in self.known:
                reference = self.normalize(self.references[stem]).split()
                self.known[stem, text] = edits(reference, self.normalize(text).split()), len(reference)
            out[stem] = self.known[stem, text]
        return out


def numbers(rows, errors):
    """The numbers of one engine in one cell: the median of the rounds, with the lowest and the highest."""
    first, times = rows[0], sorted(wall(r) for r in rows)
    out = {k: first[k] for k in ("version", "settings", "file", "precision", "note", "resampler") if first.get(k)}
    out |= {"wall_s": middle(times), "low_s": times[0], "high_s": times[-1], "rounds": len(rows), "unstable": times[-1] / times[0] - 1 > SPREAD,
            "first_call_s": middle([r["first_s"] for r in rows]), "memory_peak": first["memory_peak"], "memory_after": first["memory_after"]}
    if first["case"] == "start":
        return out
    if "gpu_mhz" in first:
        out |= {k: sorted(r[k] for r in rows if k in r) for k in ("gpu_mhz", "gpu_memory_mhz")}
    if "after_pause_s" in first:
        out["after_pause_s"] = middle([r["after_pause_s"] for r in rows])
    cost, minutes = [r["rounds"][0] for r in rows], first["audio_s"] / 60
    out |= {"speed": first["audio_s"] / out["wall_s"], "cpu_s_per_minute": middle([c["cpu"] for c in cost]) / minutes,
            "busy_cores": middle([c["cpu"] / c["wall"] for c in cost]), "threads_worked": middle([c["threads"] for c in cost]),
            "other_programs_percent": disturbed(rows), "changed_texts": max(sum(len(set(t)) > 1 for t in zip(*(r["texts"] for r in rows))), *(r.get("texts_differ", 0) for r in rows))}
    if "joules" in cost[0]:
        out["joules_per_minute"] = middle([c["joules"] for c in cost]) / minutes
    if first.get("waits"):
        out |= {"p50_ms": middle([late(r["waits"], 50) for r in rows]), "p95_ms": middle([late(r["waits"], 95) for r in rows])}
    if first["case"] == "words":  # words are never counted on a part of the clips
        found = errors.of(first)
        wrong, words = (sum(c[i] for c in found.values()) for i in (0, 1))
        out |= {"errors": wrong, "words": words, "wer": 100 * wrong / words, "empty_texts": sum(not t.strip() for t in first["texts"])}
    return out


def build(rows, support, engines, models, errors):
    """The whole report as data: one search, one number of threads and callers in each table, every engine in it."""
    good, tables, ends = counts(rows), [], attempts(rows)
    groups = grouped(good)
    for suite, cell in sorted(groups, key=str):
        model, device, beam, case, threads, callers, extra = cell
        found, table, trit = groups[suite, cell], {}, None
        for engine in engines:
            rs = found.get((engine, False), [])
            if rs and rs[0].get("batches") is False and "rounds" not in rs[0]:
                table[engine] = {"state": "not measured", "why": "no batch mode on CPU"}
            elif rs and enough(rs) and not any("error" in r for r in rs):
                table[engine] = numbers(rs, errors)
                trit = errors.of(rs[0]) if engine == "trit" and case == "words" else trit
                if trit and engine != "trit":
                    mine = errors.of(rs[0])
                    better, worse = (sum(s * (mine[k][0] - trit[k][0]) > 0 for k in mine if k in trit) for s in (-1, 1))
                    table[engine] |= {"clips_better_than_trit": better, "clips_worse_than_trit": worse, "sign_test": sign_test(better, worse)}
            elif rs and not any("error" in r for r in rs):
                table[engine] = {"state": "not measured", "why": f"{len(rs)} rounds counted, the others were disturbed"}
            elif rs:
                table[engine] = {"state": "failed", "why": next(r["error"] for r in rs if "error" in r)}
            else:
                state = support.get(f"{engine}/{model}/{device}", {"state": "not measured", "why": "no run"})
                table[engine] = {"state": "not measured", "why": "the engine has no such setting for this model"} if state["state"] == "runs" else {
                    k: state[k] for k in ("state", "why", "source", "version") if state.get(k)}
        ran = sorted((e for e in table if "state" not in table[e]), key=lambda e: (table[e]["wall_s"], e))
        # C4: an engine shares the place of the one before it when their ranges overlap or they are less than SAME apart.
        place = 0
        for i, engine in enumerate(ran):
            if i == 0 or table[engine]["low_s"] > max(table[e]["high_s"] for e in ran[:i]) and table[engine]["wall_s"] > (1 + SAME) * table[ran[i - 1]]["wall_s"]:
                place = i + 1
            table[engine]["place"] = place
        tables.append({"suite": suite, "model": model, "device": device, "beam": beam, "case": case, "threads": threads, "callers": callers, "extra": extra,
                       "order": [*ran, *(e for e in table if e not in ran)], "engines": table})
    thrown = {}
    for r in rows:
        if r.get("thrown") and r.get("case") == "start":
            thrown[r["engine"], r["thrown"]] = thrown.get((r["engine"], r["thrown"]), 0) + 1
    void = [{"suite": suite, "session": name, "control": r["control_off"]} for (suite, name), r in sorted(ends.items()) if r["control_off"]]
    most = max(apart(groups), key=lambda x: x[2], default=None)
    return {"machine": good[0]["machine"] if good else {}, "lock": good[0]["lock"] if good else "", "trit_commit": good[0]["trit_commit"] if good else "",
            "days": sorted({r["day"] for r in good}), "names": {m: models[m][0] for m in models}, "tables": tables,
            "sessions_without_a_good_control": void,
            "thrown_away": [{"engine": e, "reason": why, "runs": n} for (e, why), n in sorted(thrown.items())],
            "largest_difference_between_suites": {"engine": most[0], "cell": list(most[1]), "percent": 100 * most[2]} if most else None}


COLUMNS = [("speed", "x real time", "{:.1f}"), ("p50_ms", "p50 ms", "{:.0f}"), ("p95_ms", "p95 ms", "{:.0f}"), ("wer", "WER %", "{:.2f}"),
           ("cpu_s_per_minute", "CPU s per min", "{:.2f}"), ("busy_cores", "cores", "{:.1f}"), ("threads_worked", "threads", "{}"),
           ("joules_per_minute", "J per min", "{:.0f}"), ("first_call_s", "first call s", "{:.3f}"), ("after_pause_s", "after a pause s", "{:.3f}")]


def markdown(report, faults_found):
    out = [f"Trit {report['trit_commit']}, lock {report['lock'][:12]}, {', '.join(report['days'])}, {report['machine'].get('cpu')}, {report['machine'].get('gpu')}"]
    out += [f"**{len(faults_found)} faults: a draft, not to be published**", *(f"- {rule}: {text}" for rule, text in faults_found[:60]),
            *([f"- and {len(faults_found) - 60} more"] if len(faults_found) > 60 else [])] if faults_found else []
    for t in report["tables"]:
        where = "GPU" if t["device"] != "cpu" else f"CPU, {t['threads']} threads"
        out += ["", f"### {report['names'][t['model']]}, {where}, {'greedy' if t['beam'] == 1 else str(t['beam']) + ' beams'}: {t['case']} {t['extra']}"
                    f"{', ' + str(t['callers']) + ' callers' if t['callers'] > 1 else ''} (suite {t['suite']})", ""]
        ran = [e for e in t["order"] if "state" not in t["engines"][e]]
        columns = [c for c in COLUMNS if any(c[0] in t["engines"][e] for e in ran)]
        memory = [k for k in ("private", "mapped", "video", "shared") if any(k in t["engines"][e]["memory_peak"] for e in ran)]
        head = ["Place", "Engine", "File, precision", "s (low to high)", *(c[1] for c in columns), *(f"{k} MB (after)" for k in memory)]
        out += [f"| {' | '.join(head)} |", f"|---:|---|---|{'---:|' * (len(head) - 3)}"]
        for e in t["order"]:
            x = t["engines"][e]
            if "state" in x:
                out.append(f"| | {e} | {x['state']}: {x['why'][:160]}{' ([source](' + x['source'] + '))' if x.get('source') else ''} |{' |' * (len(head) - 3)}")
            else:
                cells = [str(x["place"]), f"{e} {x['version'].split(',')[0]}", f"{x['file']}, {x['precision']}",
                         f"{x['wall_s']:.3f} ({x['low_s']:.3f} to {x['high_s']:.3f}){' unstable' if x['unstable'] else ''}",
                         *(c[2].format(x[c[0]]) if c[0] in x else "" for c in columns),
                         *(f"{x['memory_peak'].get(k, 0):.0f} ({x['memory_after'].get(k, 0):.0f})" for k in memory)]
                out.append(f"| {' | '.join(cells)} |")
    out += ["", "### Sessions that do not count, because Trit did not agree with itself", "",
            *([f"- suite {x['suite']}, {x['session']}: {x['control']}" for x in report["sessions_without_a_good_control"]] or ["None."])]
    out += ["", "### Runs that were thrown away", "", *([f"- {x['engine']}: {x['runs']} times, {x['reason']}" for x in report["thrown_away"]] or ["None."])]
    return "\n".join(out) + "\n"


def public_text(text):
    """Remove home directories from diagnostic messages before export."""
    return re.sub(r"(?i)(?:[a-z]:[\\/]+users|/users|/home)[\\/]+[^\\/\r\n\"]+(?=[\\/])", "~", text)


def write(out, publish=False):
    from arena_matrix import CELLS, ENGINES, MODELS
    rows = read(out)
    plan = next((r for r in rows if r.get("plan")), None)
    if plan is None:
        raise SystemExit(f"nothing in {out / 'results.jsonl'}")
    wrong = faults(rows, plan["support"], CELLS, ENGINES, MODELS)
    if wrong and publish:
        raise SystemExit("\n".join(f"{rule}: {text}" for rule, text in wrong) + f"\n{len(wrong)} faults: no report")
    report = build(rows, plan["support"], ENGINES, MODELS, Errors(plan["references"]))
    report["publication"] = "verified" if publish else "draft"
    (out / "report.json").write_text(public_text(json.dumps(report, indent=1)) + "\n", encoding="utf8", newline="\n")
    (out / "report.md").write_text(public_text(markdown(report, wrong)), encoding="utf8", newline="\n")
    print(f"{len(report['tables'])} tables, {len(wrong)} faults that stand in the way of publishing")


if __name__ == "__main__":
    write(Path(sys.argv[1]), "--publish" in sys.argv)
