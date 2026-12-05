def validate_outputs(runs):
    control = runs["A"]
    if not control or not control[0] or len(runs["B"]) != len(control):
        raise ValueError("empty or unequal rounds")
    reference = control[0]
    if len({row["clip"] for row in reference}) != len(reference):
        raise ValueError("duplicate clip identity in reference round")
    for side in ("A", "B"):
        for number, rows in enumerate(runs[side], 1):
            if len(rows) != len(reference):
                raise ValueError(f"{side} round {number}: expected {len(reference)} clips, got {len(rows)}")
            for expected, actual in zip(reference, rows):
                for field in ("clip", "hyp", "errors"):
                    if actual[field] != expected[field]:
                        raise ValueError(f"{side} round {number}, {expected['clip']!r}: {field} differs from A round 1")
