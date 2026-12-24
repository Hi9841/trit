"""Emit Lean checks for the literal declarations used by the encoder dispatch."""

import re


def source(text):
    """`text` without its comments."""
    return re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)


def literal(text, pattern):
    matches = re.findall(pattern, text)
    if len(matches) != 1:
        raise ValueError(f"expected exactly one declaration matching {pattern}")
    return matches[0]


def geometry_checks(host, shader):
    host, shader = source(host), source(shader)
    checks = ["import FlashAttn", "open Trit.FlashAttn"]

    def equal(model, actual):
        checks.append(f"example : {model} = {actual} := by decide")

    for name in ("QUERIES", "KEYS", "QUADS"):
        equal(name, literal(shader, rf"\bconst\s+{name}\s*:\s*u32\s*=\s*(\d+)u\s*;"))
    for name, model in (("HEAD_DIM", "HD"), ("FLASH_BR", "QUERIES")):
        equal(model, literal(host, rf"\bconst\s+{name}\s*:\s*u32\s*=\s*(\d+)\s*;"))
    # One lane for each query: the size has to be the constant itself.
    literal(shader, r"@workgroup_size\(\s*(QUERIES)\s*\)\s*fn\s+flash_attn\b")
    arrays = {"keys": "TILE_LEN4", "values": "TILE_LEN4"}
    names = re.findall(r"\bvar\s*<\s*workgroup\s*>\s*(\w+)", shader)
    if sorted(names) != sorted(arrays):
        raise ValueError(f"unexpected workgroup storage: {names}")
    size = 0
    for name, model in arrays.items():
        count = literal(shader, rf"\bvar\s*<\s*workgroup\s*>\s*{name}\s*:\s*array\s*<\s*vec4<f32>\s*,\s*(\d+)\s*>\s*;")
        equal(model, count)
        size += int(count) * 16
    equal("KEYS", literal(shader, r"\bvar\s+score\s*:\s*array\s*<\s*f32\s*,\s*(\d+)\s*>\s*;"))
    equal(f"({size} : Nat)", literal(host, r"\bconst\s+FLASH_SHARED_BYTES\s*:\s*u64\s*=\s*(\d+)\s*;"))
    return "\n".join(checks) + "\n"
