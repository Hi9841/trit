// Optional fused residual scale-add (`x += scale * branch`) + RMSNorm (`y = rmsnorm(x) * w`).
// Single global read of `x` and `branch` for d <= 1280 (Cohere Nano 768, 2B 1280, decoder 1024).
// Workgroup storage: 1,024 bytes.
// Dispatch: (rows, 1, 1)

struct Params {
    rows: u32,
    d: u32,
    eps: f32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> branch: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn rmsnorm_res(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    if (row >= p.rows) {
        return;
    }
    let lid = lid_v.x;
    let base = row * p.d;
    let has_res = p.scale != 0.0;

    var ss: f32 = 0.0;
    for (var c = lid; c < p.d; c = c + 256u) {
        var v = x[base + c];
        if (has_res) {
            v = fma(p.scale, branch[base + c], v);
            x[base + c] = v;
        }
        ss = fma(v, v, ss);
    }
    red[lid] = ss;
    workgroupBarrier();
    if (lid < $u) { red[lid] += red[lid + $u]; } workgroupBarrier();  //for 128 64 32 16 8 4 2
    let inv = inverseSqrt((red[0] + red[1]) / f32(p.d) + p.eps);

    for (var c = lid; c < p.d; c = c + 256u) {
        y[base + c] = x[base + c] * inv * weight[c];
    }
}
