// GLU + t_valid row masking: wide [t_full, 2 * d] -> gated [t_full, d].
// Rows r < t_valid: gated[r, c] = wide[r, c] * sigmoid(wide[r, d + c]).
// Rows r >= t_valid: gated[r, c] = 0.0.
// Dispatch: (ceil(t_full * d / 256), 1, 1)

struct Params {
    t_full: u32,
    t_valid: u32,
    d: u32,
    pad0: u32,
}

@group(0) @binding(0) var<storage, read> wide: array<f32>;
@group(0) @binding(1) var<storage, read_write> gated: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn glu_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = p.t_full * p.d;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let r = idx / p.d;
    if (r >= p.t_valid) {
        gated[idx] = 0.0;
        return;
    }
    let c = idx % p.d;
    let base = r * (2u * p.d);
    let a = wide[base + c];
    let b = wide[base + p.d + c];
    gated[idx] = a / (1.0 + exp(-b));
}
