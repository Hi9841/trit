// SwiGLU activation: wide [rows, 2 * ffn] -> out [rows, ffn] = silu(gate) * up.
// Dispatch: (ceil(rows * ffn / 256), 1, 1)

struct Params {
    rows: u32,
    ffn: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> wide: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = p.rows * p.ffn;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let r = idx / p.ffn;
    let c = idx % p.ffn;
    let base = r * (2u * p.ffn);
    let g = wide[base + c];
    let u = wide[base + p.ffn + c];
    out[idx] = (g / (1.0 + exp(-g))) * u;
}
