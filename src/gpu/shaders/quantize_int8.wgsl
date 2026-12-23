// Activations to int8 with one scale for each group of 32 or 128 values, as
// `Quantized::grouped` makes them on the CPU: scale = max / 127 (1 for zeros),
// code = round(x / scale), ties to even. For groups of 32 (ggml's Q8_0) the
// scale is then rounded to f16.
//
//   binding 0  storage read        x       [m, k]
//   binding 1  storage read_write  codes   [m, k] int8, 16 in each vec4<u32>
//   binding 2  storage read_write  scales  [m, k >> shift]
//   binding 3  uniform             Params; flags: shift << 2
//
// Dispatch: (ceil(m * (k >> shift) / 256), 1, 1)

struct Params { m: u32, n: u32, k: u32, flags: u32 }

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> codes: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> scales: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

fn pack(v: vec4<f32>, scale: f32) -> u32 {
    return pack4xI8(vec4<i32>(clamp(round(v / scale), vec4<f32>(-127.0), vec4<f32>(127.0))));
}

@compute @workgroup_size(256)
fn quantize_int8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let shift = (p.flags >> 2u) & 15u;
    let group = gid.x;
    if (group >= p.m * (p.k >> shift)) { return; }
    let quads = 1u << (shift - 2u);
    let first = group * quads;
    var top = 0.0;
    for (var i = 0u; i < quads; i = i + 1u) {
        let v = abs(x[first + i]);
        top = max(top, max(max(v.x, v.y), max(v.z, v.w)));
    }
    let scale = select(1.0, top / 127.0, top > 0.0);
    for (var i = 0u; i < quads; i = i + 4u) {
        let at = first + i;
        codes[at >> 2u] = vec4<u32>(
            pack(x[at], scale), pack(x[at + 1u], scale), pack(x[at + 2u], scale), pack(x[at + 3u], scale),
        );
    }
    scales[group] = select(scale, unpack2x16float(pack2x16float(vec2<f32>(scale, 0.0))).x, shift == 5u);
}
