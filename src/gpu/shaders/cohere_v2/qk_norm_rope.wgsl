// Per-head RMSNorm + Halves/NEOX RoPE in-place on encoder packed QKV [t_full, 3 * d].
// Normalizes + rotates Q for all t < t_full, and K for all t < t_valid.
// Workgroup storage: 1,280 bytes.
// Dispatch: (t_full, heads, 1)

struct Params {
    t_full: u32,
    t_valid: u32,
    d: u32,
    heads: u32,
    hd: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read_write> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> q_w: array<f32>;
@group(0) @binding(2) var<storage, read> k_w: array<f32>;
@group(0) @binding(3) var<storage, read> rope_cs: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> buf: array<f32, 256>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn qk_norm_rope(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let head = wid.y;
    if (row >= p.t_full || head >= p.heads) {
        return;
    }
    let lid = lid_v.x;
    let hd = p.hd;
    let half = hd >> 1u;
    let rope_base = row * hd;
    let q_base = row * (3u * p.d) + head * hd;

    // 1. Q RMSNorm + Halves RoPE
    var ss_q: f32 = 0.0;
    for (var i = lid; i < hd; i = i + 64u) {
        let v = qkv[q_base + i];
        buf[i] = v;
        ss_q = fma(v, v, ss_q);
    }
    red[lid] = ss_q;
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
    let inv_q = inverseSqrt((red[0] + red[1]) / f32(hd) + p.eps);
    for (var i = lid; i < hd; i = i + 64u) {
        buf[i] = buf[i] * inv_q * q_w[i];
    }
    workgroupBarrier();
    for (var i = lid; i < half; i = i + 64u) {
        let lo = buf[i];
        let hi = buf[i + half];
        let c = rope_cs[rope_base + i];
        let s = rope_cs[rope_base + half + i];
        qkv[q_base + i] = fma(lo, c, -hi * s);
        qkv[q_base + half + i] = fma(hi, c, lo * s);
    }

    // 2. K RMSNorm + Halves RoPE (valid frames only; uniform across workgroup)
    if (row < p.t_valid) {
        workgroupBarrier();
        let k_base = row * (3u * p.d) + p.d + head * hd;
        var ss_k: f32 = 0.0;
        for (var i = lid; i < hd; i = i + 64u) {
            let v = qkv[k_base + i];
            buf[i] = v;
            ss_k = fma(v, v, ss_k);
        }
        red[lid] = ss_k;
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
        let inv_k = inverseSqrt((red[0] + red[1]) / f32(hd) + p.eps);
        for (var i = lid; i < hd; i = i + 64u) {
            buf[i] = buf[i] * inv_k * k_w[i];
        }
        workgroupBarrier();
        for (var i = lid; i < half; i = i + 64u) {
            let lo = buf[i];
            let hi = buf[i + half];
            let c = rope_cs[rope_base + i];
            let s = rope_cs[rope_base + half + i];
            qkv[k_base + i] = fma(lo, c, -hi * s);
            qkv[k_base + half + i] = fma(hi, c, lo * s);
        }
    }
}
