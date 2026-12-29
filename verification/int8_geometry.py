"""Emit Lean checks for the sizes that the int8 product and its quantizer have in the code."""

import re

from flash_geometry import literal, source


def int8_checks(host, product, quantizer):
    """The checks for `int8_dot.rs`, `gemm_int8.wgsl` and `quantize_int8.wgsl`."""
    host, product, quantizer = source(host).split("mod tests {")[0], source(product), source(quantizer)
    checks = ["import Int8Gpu", "open Trit.Int8Gpu"]

    def equal(model, actual):
        checks.append(f"example : {model} = {actual} := by decide")

    literal(product, r"\bconst ROWS: u32 = (TILE_SIDEu);")
    literal(product, r"\bconst COLS: u32 = (ROWS / 2u);")
    literal(product, r"@workgroup_size\((COLS, 8)\)\s*fn gemm_int8\b")
    literal(product, r"\bk \+= (64)u\b")
    literal(product, r"let line = lane >> (2)u;")
    literal(product, r"let part = lane & (3)u;")
    literal(product, r"let r\$ = lid.y \+ (8)u \* \$u;")
    literal(product, r"let c = vec2<u32>\(lid.x, lid.x \+ (COLS)\);")
    for name in ("sx", "sw"):
        literal(product, rf"\bvar<workgroup> {name}: array<f32, (2)u \* ROWS>;")
    strides = {literal(product, rf"\bvar<workgroup> {name}: array<vec4<u32>, (\d+)u \* ROWS>;") for name in ("tx", "tw")}
    strides |= set(re.findall(r"\bt[xw]\[(\d+)u \* ", product))
    if len(strides) != 1 or re.search(r"\bt[xw]\[(?!\d+u \* )", product):
        raise ValueError(f"places of tx and tw with more than one stride: {sorted(strides)}")

    literal(host, r'\.replace\("TILE_SIDE", &(side)\.to_string\(\)\)')
    height = int(literal(host, r'\.replace\("PER_LANE", &\(side / (\d+)\)\.to_string\(\)\)'))
    for tile, field in (("LARGE", "gemm"), ("SMALL", "small")):
        rows = int(literal(host, rf"\b{field}: Tile \{{\s*op: \w+,\s*side: (\d+),?\s*\}}"))
        equal(f"{tile}.rows", rows)
        equal(f"{tile}.width false", height)
        equal(f"{tile}.width true", rows // 2)
        equal(f"{tile}.each false", rows // height)
        equal(f"{tile}.each true", 2)
        equal(f"{tile}.stride", *strides)

    # storeIndex guards each axis before forming the output address.
    store = product.partition("fn store(")[2]
    literal(store, r"\{\s*if \(row >= p\.m\) \{ return; \}\s*let at = row \* p\.n;")
    literal(store, r"if \(col\[\$\] < p\.n\) \{ y\[at \+ col\[\$\]\] = v\[\$\]; \}")
    literal(product, r"\by\s*\[")

    equal("QUANT_LANES", literal(quantizer, r"@workgroup_size\((\d+)\)\s*fn quantize_int8\b"))
    equal("QUANT_LANES", literal(quantizer, r"\bvar<workgroup> smem: array<f32, (\d+)>;"))
    equal("GROUP_LANES", literal(quantizer, r"\blet idx = group \* (\d+)u \+ sub;"))
    literal(quantizer, r"clamp\(round\(v / scale\), vec4<f32>\((-127)\.0\), vec4<f32>\(127\.0\)\)")
    groups = literal(quantizer, r"\blet group = wid\.x \* (\d+)u \+ g_local;")
    equal("QUANT_GROUPS", groups)
    literal(host, rf"\(rows \* self\.scales\)\.div_ceil\(({groups})\)")
    return "\n".join(checks) + "\n"
