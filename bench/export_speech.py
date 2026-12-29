"""Package desktop audit JSON rows and the machine snapshot for the site."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("rows", type=Path, nargs="+")
    for key in ("date", "tdt", "trit", "build", "cpu-cores"):
        parser.add_argument("--" + key, required=True, type=int if key == "cpu-cores" else str)
    args = vars(parser.parse_args())
    machine = json.loads(args.pop("snapshot").read_text(encoding="utf-8-sig"))
    results = []
    for path in args.pop("rows"):
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list):
            parser.error(f"{path}: expected a JSON array of aggregate rows")
        for row in rows:
            row["backend"] = row["backend"].lower()
            results.append(row)
    dest = Path(__file__).with_name("arena-english.json")
    previous = json.loads(dest.read_text(encoding="utf8"))["results"]
    fields = set(previous[0])
    keys = [(r["model"], r["backend"], r["subset"]) for r in results]
    expected = {(r["model"], r["backend"], r["subset"]) for r in previous}
    if len(keys) != len(expected) or set(keys) != expected or any(set(r) != fields for r in results):
        parser.error("Expected one aggregate row per model, device and set with the published fields")
    report = dict(args, machine=machine, results=results, provenance="Captured at measurement time.")
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
