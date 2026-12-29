// Coalesced single-pass activation quantization to int8 in groups of 32.
// 128 threads = 16 groups of 8 threads each.
// Every thread loads one coalesced vec4<f32> into registers, reduces group max
// via workgroup memory (one barrier), and writes one coalesced packed u32.
// Group-32 activations are used for both Q8_0 (group-32) and group-128 weights,
// matching the 32-element accumulation granularity of `gemm_int8*.wgsl`.
//
//   binding 0  storage read        x       [m, k] as vec4<f32>
//   binding 1  storage read_write  codes   [m, k] int8, 4 in each u32
//   binding 2  storage read_write  scales  [m, k >> 5]
//   binding 3  uniform             Params; flags: shift << 2 (weight group shift)
//
// Dispatch: (ceil(m * (k >> 5) / 16), 1, 1)

struct Params { m: u32, n: u32, k: u32, flags: u32 }

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> codes: array<u32>;
@group(0) @binding(2) var<storage, read_write> scales: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> smem: array<f32, 128>;

fn pack(v: vec4<f32>, scale: f32) -> u32 {
    return pack4xI8(vec4<i32>(clamp(round(v / scale), vec4<f32>(-127.0), vec4<f32>(127.0))));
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
        // Bit 8 folds the preceding feed-forward activation into this load.
        if ((p.flags & 256u) != 0u) {
            v0 = v0 / (vec4<f32>(1.0) + exp(-v0));
        }
        top = max4(v0);
    }
    smem[lid.x] = top;
    workgroupBarrier();

    let base = g_local << 3u;
    let gtop = max(
        max(max(smem[base], smem[base + 1u]), max(smem[base + 2u], smem[base + 3u])),
        max(max(smem[base + 4u], smem[base + 5u]), max(smem[base + 6u], smem[base + 7u])),
    );
    let scale = select(1.0, gtop / 127.0, gtop > 0.0);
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
