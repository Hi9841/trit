// Batched GLU + per-window heard masking: wide [total_rows, 2 * d] -> gated [total_rows, d].
// Dispatch: (ceil(max_rows * d / 256), windows, 1)

struct Params {
    total_rows: u32,
    max_rows: u32,
    d: u32,
    pad0: u32,
}

@group(0) @binding(0) var<storage, read> wide: array<f32>;
@group(0) @binding(1) var<storage, read> win_meta: array<u32>;
@group(0) @binding(2) var<storage, read_write> gated: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn glu_mask(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let w = wid.y;
    let start = win_meta[w * 4u];
    let rows = win_meta[w * 4u + 1u];
    let heard = win_meta[w * 4u + 2u];
    let idx = wid.x * 256u + lid.x;
    if (idx >= rows * p.d) {
        return;
    }
    let local_r = idx / p.d;
    let c = idx % p.d;
    let g_idx = (start + local_r) * p.d + c;
    if (local_r >= heard) {
        gated[g_idx] = 0.0;
        return;
    }
    let base = (start + local_r) * (2u * p.d);
    let a = wide[base + c];
    let b = wide[base + p.d + c];
    gated[g_idx] = a / (1.0 + exp(-b));
}
