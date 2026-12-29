"""Emit Lean checks for the sizes that the int8 product and its quantizer have in the code."""

import re

from flash_geometry import literal, source


def int8_checks(host, product, quantizer, arc):
    """Check the generic and Arc product tiles and their shared quantizer."""
    host, product, quantizer = source(host).split("mod tests {")[0], source(product), source(quantizer)
    checks = ["import Int8Gpu", "open Trit.Int8Gpu"]

    def equal(model, actual):
        checks.append(f"example : {model} = {actual} := by decide")

    # The sizes that follow from SIDE have the formulas of the model.
    literal(product, r"\bconst ROWS: u32 = (4u \* SIDE);")
    literal(product, r"\bconst LINES: u32 = (SIDE \* SIDE / 4u);")
    literal(product, r"@workgroup_size\((SIDE, SIDE)\)\s*fn gemm_int8\b")
    literal(product, r"\bk = k \+ (64)u\b")
    for name in ("sx", "sw"):
        literal(product, rf"\bvar<workgroup> {name}: array<f32, (2)u \* ROWS>;")
    strides = {literal(product, rf"\bvar<workgroup> {name}: array<vec4<u32>, (\d+)u \* ROWS>;") for name in ("tx", "tw")}
    strides |= set(re.findall(r"\bt[xw]\[(\d+)u \* ", product))
    if len(strides) != 1 or re.search(r"\bt[xw]\[(?!\d+u \* )", product):
        raise ValueError(f"places of tx and tw with more than one stride: {sorted(strides)}")

    arc = source(arc)
    literal(arc, r"const ROWS: u32 = (TILE_SIDE)u;")
    literal(arc, r"const COLS: u32 = ROWS / (2)u;")
    literal(arc, r"@workgroup_size\(COLS, (8)\)\s*fn gemm_int8\b")
    literal(arc, r"let r\$ = lid\.y \+ (8)u \* \$u;")
    literal(arc, r"let c = vec2<u32>\(lid\.x, lid\.x \+ (COLS)\);")
    literal(arc, r"let line = lane >> (2)u;")
    literal(arc, r"let part = lane & (3)u;")
    literal(arc, r"k \+= (64)u")
    for name in ("tx", "tw"):
        literal(arc, rf"{name}\[(5)u \* line \+ part\] =")
        literal(arc, rf"var<workgroup> {name}: array<vec4<u32>, (5)u \* ROWS>;")
    for name in ("sx", "sw"):
        literal(arc, rf"var<workgroup> {name}: array<f32, (2)u \* ROWS>;")
    literal(host, r'\.replace\("PER_LANE", &\(side / (8)\)')
    per_lane = int(literal(host, r'let lanes = format!\("\{\}u", side / (\d+)\);'))
    for tile, field in (("LARGE", "gemm"), ("SMALL", "small")):
        rows = int(literal(host, rf"\b{field}: Tile \{{\s*op: \w+,\s*side: (\d+),?\s*\}}"))
        if rows not in (32, 64):
            raise ValueError(f"Arc tile outside arc_output and arc_stage: {rows}")
        side = rows // per_lane
        lines = side * side // 4
        equal(f"{tile}.side", side)
        equal(f"{tile}.lines", lines)
        # `if (LINES < ROWS)`: a second load.
        equal(f"{tile}.turns", 2 if lines < rows else 1)
        equal(f"{tile}.stride", *strides)

    equal("QUANT_LANES", literal(quantizer, r"@workgroup_size\((\d+)\)\s*fn quantize_int8\b"))
    equal("QUANT_LANES", literal(quantizer, r"\bvar<workgroup> smem: array<f32, (\d+)>;"))
    equal("GROUP_LANES", literal(quantizer, r"\blet idx = group \* (\d+)u \+ sub;"))
    literal(quantizer, r"clamp\(round\(v / scale\), vec4<f32>\((-127)\.0\), vec4<f32>\(127\.0\)\)")
    groups = literal(quantizer, r"\blet group = wid\.x \* (\d+)u \+ g_local;")
    equal("QUANT_GROUPS", groups)
    literal(host, rf"\(rows \* self\.scales\)\.div_ceil\(({groups})\)")
    return "\n".join(checks) + "\n"
