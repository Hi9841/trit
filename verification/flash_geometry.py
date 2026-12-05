"""Emit Lean checks for the literal declarations used by the encoder dispatch."""

import re


def geometry_checks(host, shader):
    def source(text):
        return re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)

    def literal(text, pattern):
        matches = re.findall(pattern, text)
        if len(matches) != 1:
            raise ValueError(f"expected exactly one declaration matching {pattern}")
        return matches[0]

    host, shader = source(host), source(shader)
    checks = ["import FlashAttn", "open Trit.FlashAttn"]

    def equal(model, actual):
        checks.append(f"example : {model} = {actual} := by decide")

    for name in ("BR", "BC", "HD", "HD4", "STRIDE4", "WG"):
        equal(name, literal(shader, rf"\bconst\s+{name}\s*:\s*u32\s*=\s*(\d+)u\s*;"))
    for name, model in (("HEAD_DIM", "HD"), ("FLASH_BR", "BR")):
        equal(model, literal(host, rf"\bconst\s+{name}\s*:\s*u32\s*=\s*(\d+)\s*;"))
    lanes, height, depth = literal(shader, r"@workgroup_size\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*fn\s+flash_attn\b")
    equal("WG", lanes)
    equal("(1 : Nat)", height)
    equal("(1 : Nat)", depth)
    arrays = {"q_tile": ("vec4<f32>", "Q_TILE_LEN4"), "kv_tile": ("vec4<f32>", "KV_TILE_LEN4"),
              "s_tile": ("f32", "S_TILE_LEN"), "red_max": ("f32", "RED_LEN"), "red_sum": ("f32", "RED_LEN")}
    names = re.findall(r"\bvar\s*<\s*workgroup\s*>\s*(\w+)", shader)
    if sorted(names) != sorted(arrays):
        raise ValueError(f"unexpected workgroup storage: {names}")
    size = 0
    for name, (kind, model) in arrays.items():
        count = literal(shader, rf"\bvar\s*<\s*workgroup\s*>\s*{name}\s*:\s*array\s*<\s*{kind}\s*,\s*(\d+)\s*>\s*;")
        equal(model, count)
        size += int(count) * (16 if kind == "vec4<f32>" else 4)
    equal(f"({size} : Nat)", literal(host, r"\bconst\s+FLASH_SHARED_BYTES\s*:\s*u64\s*=\s*(\d+)\s*;"))
    return "\n".join(checks) + "\n"
