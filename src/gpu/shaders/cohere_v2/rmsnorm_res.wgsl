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

    var v0: f32 = 0.0;
    var v1: f32 = 0.0;
    var v2: f32 = 0.0;
    var v3: f32 = 0.0;
    var v4: f32 = 0.0;
    var ss: f32 = 0.0;
    if (p.d <= 1280u) {
        if (lid < p.d) {
            v0 = x[base + lid];
            if (has_res) { v0 = fma(p.scale, branch[base + lid], v0); x[base + lid] = v0; }
            ss = fma(v0, v0, ss);
        }
        if (lid + 256u < p.d) {
            v1 = x[base + lid + 256u];
            if (has_res) { v1 = fma(p.scale, branch[base + lid + 256u], v1); x[base + lid + 256u] = v1; }
            ss = fma(v1, v1, ss);
        }
        if (lid + 512u < p.d) {
            v2 = x[base + lid + 512u];
            if (has_res) { v2 = fma(p.scale, branch[base + lid + 512u], v2); x[base + lid + 512u] = v2; }
            ss = fma(v2, v2, ss);
        }
        if (lid + 768u < p.d) {
            v3 = x[base + lid + 768u];
            if (has_res) { v3 = fma(p.scale, branch[base + lid + 768u], v3); x[base + lid + 768u] = v3; }
            ss = fma(v3, v3, ss);
        }
        if (lid + 1024u < p.d) {
            v4 = x[base + lid + 1024u];
            if (has_res) { v4 = fma(p.scale, branch[base + lid + 1024u], v4); x[base + lid + 1024u] = v4; }
            ss = fma(v4, v4, ss);
        }
    } else {
        for (var c = lid; c < p.d; c = c + 256u) {
            var v = x[base + c];
            if (has_res) {
                v = fma(p.scale, branch[base + c], v);
                x[base + c] = v;
            }
            ss = fma(v, v, ss);
        }
    }

    red[lid] = ss;
    workgroupBarrier();
    if (lid < 128u) { red[lid] = red[lid] + red[lid + 128u]; }
    workgroupBarrier();
    if (lid < 64u) { red[lid] = red[lid] + red[lid + 64u]; }
    workgroupBarrier();
    if (lid < 32u) { red[lid] = red[lid] + red[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { red[lid] = red[lid] + red[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u) { red[lid] = red[lid] + red[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u) { red[lid] = red[lid] + red[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u) { red[lid] = red[lid] + red[lid + 2u]; }
    workgroupBarrier();
    let inv = inverseSqrt((red[0] + red[1]) / f32(p.d) + p.eps);

    if (p.d <= 1280u) {
        if (lid < p.d) { y[base + lid] = v0 * inv * weight[lid]; }
        if (lid + 256u < p.d) { y[base + lid + 256u] = v1 * inv * weight[lid + 256u]; }
        if (lid + 512u < p.d) { y[base + lid + 512u] = v2 * inv * weight[lid + 512u]; }
        if (lid + 768u < p.d) { y[base + lid + 768u] = v3 * inv * weight[lid + 768u]; }
        if (lid + 1024u < p.d) { y[base + lid + 1024u] = v4 * inv * weight[lid + 1024u]; }
    } else {
        for (var c = lid; c < p.d; c = c + 256u) {
            y[base + c] = x[base + c] * inv * weight[c];
        }
    }
}
