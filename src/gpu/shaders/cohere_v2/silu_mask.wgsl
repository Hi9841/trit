// In-place SiLU on valid elements [0..valid_elems), zero on [valid_elems..total).
// Dispatch: (ceil(total / 256), 1, 1)

struct Params {
    total: u32,
    valid_elems: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn silu_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.total) {
        return;
    }
    if (idx < p.valid_elems) {
        let v = x[idx];
        x[idx] = v / (1.0 + exp(-v));
    } else {
        x[idx] = 0.0;
    }
}
