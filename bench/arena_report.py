"""The tables of bench/arena.py. usage: python bench/arena_report.py <out>

Speed comes from one recording (`very-long`), words from many (`WORDS`), folders, and callers: one
recording says nothing about words, because a change that nobody hears moves its count by half."""
import json
import math
import sys
from pathlib import Path

from arena import WORDS, clips_of, middle
from words import edits


def sign_test(better, worse):
    """The chance of a split at least as uneven as this when neither side is better."""
    n, few = better + worse, min(better, worse)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(few + 1)) / 2**n)


def late(waits, percent):
    """The nearest-rank percentile of sorted waits, in ms."""
    return waits[-(-percent * len(waits) // 100) - 1] * 1000


def wall_of(row):
    """A user runs a folder once, so its first pass counts. Of the rounds of one recording, the first does not."""
    return row["times"][0] if row["case"] == "folder" else middle(row["times"])


def rate(row):
    return row.get("done_s", row["audio_s"]) / wall_of(row)


def share(counts):
    wrong, words = (sum(c[i] for c in counts.values()) for i in (0, 1))
    return f"{wrong} of {words} ({100 * wrong / words:.2f} %)"


class Errors:
    """(errors, words) of each clip of a row. The counts are kept in a file: counting takes longest."""

    def __init__(self, path):
        from whisper_normalizer.english import EnglishTextNormalizer
        self.normalize, self.path = EnglishTextNormalizer(), path
        self.known = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}

    def of(self, row):
        out = {}
        for path, text in zip(clips_of(row["case"], row["clip"], row["every"]), row["texts"]):
            if text is None:
                continue
            key = f"{path.stem}\n{text}"
            if key not in self.known:
                reference = self.normalize(path.with_suffix(".txt").read_text(encoding="utf-8-sig")).split()
                self.known[key] = edits(reference, self.normalize(text).split()), len(reference)
            out[path.stem] = self.known[key]
        return out


HEADS = {"long": [], "folder": ["Word errors"], "callers": ["Calls", "Median wait", "95th percentile", "Word errors"]}


def table(kind, device, engines, errors):
    """The lines of one table, the best first."""
    trit = next((errors.of(rows[-1]) for (engine, _), rows in engines.items() if engine == "trit"), {})
    lines = []
    for (engine, library), rows in engines.items():
        row = sorted(rows, key=rate)[len(rows) // 2]
        runs = f", the middle of {len(rows)} runs" if len(rows) > 1 else ""
        name = f"{engine} ({library}{runs})" if library else engine
        if kind == "words":
            counts = errors.of(row)
            better, worse = (sum(s * (counts[k][0] - trit[k][0]) > 0 for k in counts if k in trit) for s in (-1, 1))
            against = ["", ""] if engine == "trit" or not trit else [f"{better} / {worse}", f"{sign_test(better, worse):.2g}"]
            lines.append((-sum(c[0] for c in counts.values()), [name, row["settings"], share(counts), *against]))
            continue
        cells = [name, row["version"], row["settings"], f"{wall_of(row):.3f} s", f"{rate(row):.0f}"]
        if kind == "callers":
            cells += [str(len(row["waits"])), f"{late(row['waits'], 50):.0f} ms", f"{late(row['waits'], 95):.0f} ms"]
        if kind != "long":
            cells.append(share(errors.of(row)))
        cells += [f"{row['load_s']:.1f} s", f"{row['first_s'] * 1000:.0f} ms", f"{row['ram_mb']:.0f} MB",
                  f"{row['video_mb']:.0f} MB" if device == "cuda" else "-"]
        lines.append((rate(row), cells))
    if kind == "words":
        head, left = ["Engine", "Settings", "Word errors", "Recordings better / worse than Trit", "Sign test"], 2
    else:
        head, left = ["Engine", "Version", "Settings", "Time", "Times real time", *HEADS[kind], "Load", "First text", "RAM", "Video memory"], 3
    rows = [head, ["---"] * left + ["---:"] * (len(head) - left), *(cells for _, cells in sorted(lines, key=lambda x: -x[0]))]
    return [f"| {' | '.join(cells)} |" for cells in rows]


def main(out):
    errors, tables = Errors(out / "errors.json"), {}
    for line in (out / "results.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        kind = "words" if row["case"] == "long" and row["clip"] == WORDS else row["case"]
        what = {"long": f"One recording, {row['clip']}", "words": f"Words, {len(row['clips'])} long recordings",
                "folder": f"A folder of {len(row['clips'])} clips", "callers": f"{row['callers']} caller(s)"}[kind]
        model, engine = row["engine"].split("/")
        library = Path(row["library"]).parent.name if row.get("library") else ""
        tables.setdefault((kind, model, row["device"], what), {}).setdefault((engine, library), []).append(row)
    for (kind, model, device, what), engines in sorted(tables.items()):
        print(f"\n### {what}: {model} on {'CUDA' if device == 'cuda' else 'the CPU'}\n")
        print("\n".join(table(kind, device, engines, errors)))
    errors.path.write_text(json.dumps(errors.known), encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
