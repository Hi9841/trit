"""Report efficiency and verify every call in an oploop/ab.py --save file."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from paired_outputs import validate_outputs


def summarize(data):
    validate_outputs(data)
    control, candidate = data["A"], data["B"]
    metrics = {}
    for side, rounds in (("A", control), ("B", candidate)):
        metrics[side] = []
        for rows in rounds:
            times = np.array([row["ms"] for row in rows])
            cpu = np.array([row["cpu"] for row in rows])
            if not (np.isfinite(times).all() and np.isfinite(cpu).all()
                    and (times > 0).all() and (cpu >= 0).all() and cpu.sum() > 0):
                raise ValueError("invalid timing sample")
            metrics[side].append((float(cpu.sum()) / 1000, float(np.median(times)),
                                  float(np.percentile(times, 95))))
    summary = {}
    for column, metric in enumerate(("cpu_s", "p50_ms", "p95_ms")):
        first = [row[column] for row in metrics["A"]]
        second = [row[column] for row in metrics["B"]]
        ratios = [right / left for left, right in zip(first, second)]
        summary[metric] = {"A": median(first), "B": median(second),
                           "B/A": median(ratios), "ratio_range": [min(ratios), max(ratios)]}
    return {"rounds": len(control), "clips": len(control[0]), "errors": sum(row["errors"] for row in control[0]),
            "metrics": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    for path in parser.parse_args().results:
        print(path.name, json.dumps(summarize(json.loads(path.read_text(encoding="utf-8")))))
