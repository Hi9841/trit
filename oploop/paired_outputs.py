import statistics


def gpu_fallback(message):
    lower = message.lower()
    return "on the CPU" in message or "the CPU." in message or ("cpu" in lower and "fall" in lower)


def validate_outputs(runs):
    control = runs["A"]
    if not control or not control[0] or len(runs["B"]) != len(control):
        raise ValueError("empty or unequal rounds")
    reference = control[0]
    if len({row["clip"] for row in reference}) != len(reference):
        raise ValueError("duplicate clip identity in reference round")
    for side in ("A", "B"):
        for number, rows in enumerate(runs[side], 1):
            if any(row.get("left_gpu") for row in rows):
                raise ValueError(f"{side} round {number}: GPU fallback to CPU")
            if len(rows) != len(reference):
                raise ValueError(f"{side} round {number}: expected {len(reference)} clips, got {len(rows)}")
            for expected, actual in zip(reference, rows):
                for field in ("clip", "hyp", "errors"):
                    if actual[field] != expected[field]:
                        raise ValueError(f"{side} round {number}, {expected['clip']!r}: {field} differs from A round 1")


def paired_latency(runs):
    """Compare the median latency of each clip across rounds, after validate_outputs."""
    from scipy.stats import wilcoxon

    medians = {k: [statistics.median(row["ms"] for row in clip) for clip in zip(*rounds, strict=True)]
               for k, rounds in runs.items()}
    a, b = medians["A"], medians["B"]
    ratio = statistics.median(y / x for x, y in zip(a, b, strict=True))
    return ratio, 1.0 if a == b else float(wilcoxon(a, b).pvalue)
