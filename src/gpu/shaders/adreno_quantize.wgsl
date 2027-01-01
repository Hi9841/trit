// Adreno 750 returned empty Unified transcripts with pack4xI8.
// Pack signed bytes explicitly. Each workgroup quantizes 512 values.
// Int8 uses 32-value activation groups. Ternary shares a scale across four.
struct Params { m: u32, n: u32, k: u32, flags: u32 }

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> codes: array<u32>;
@group(0) @binding(2) var<storage, read_write> scales: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> smem: array<f32, 128>;

fn pack(v: vec4<f32>, scale: f32) -> u32 {
    let rounded = clamp(round(v / scale), vec4<f32>(-127.0), vec4<f32>(127.0));
    let b = bitcast<vec4<u32>>(vec4<i32>(rounded)) & vec4<u32>(255u);
    return b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
}

fn max4(v: vec4<f32>) -> f32 {
    let a = abs(v);
    return max(max(a.x, a.y), max(a.z, a.w));
}

@compute @workgroup_size(128)
fn quantize_int8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let shift = (p.flags >> 2u) & 15u;
    let g_local = lid.x >> 3u;
    let sub = lid.x & 7u;
    let group = wid.x * 16u + g_local;
    let valid = group < p.m * (p.k >> 5u);
    let idx = group * 8u + sub;

    var v0 = vec4<f32>(0.0);
    var top = 0.0;
    if (valid) {
        v0 = x[idx];
        top = max4(v0);
    }
    smem[lid.x] = top;
    workgroupBarrier();

    let base = g_local << 3u;
    let gtop = max(
        max(max(smem[base], smem[base + 1u]), max(smem[base + 2u], smem[base + 3u])),
        max(max(smem[base + 4u], smem[base + 5u]), max(smem[base + 6u], smem[base + 7u])),
    );
    var peak = gtop;
    if (shift == 0u) {
        workgroupBarrier();
        smem[lid.x] = gtop;
        workgroupBarrier();
        let start = lid.x & ~31u;
        peak = max(max(smem[start], smem[start + 8u]), max(smem[start + 16u], smem[start + 24u]));
    }
    let scale = select(1.0, peak / 127.0, peak > 0.0);
    if (valid) {
        codes[idx] = pack(v0, scale);
        if (sub == 0u) {
            scales[group] = select(
                scale,
                unpack2x16float(pack2x16float(vec2<f32>(scale, 0.0))).x,
                shift == 5u,
            );
        }
    }
}
