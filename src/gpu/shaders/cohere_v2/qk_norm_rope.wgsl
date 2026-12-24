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

/// Scales the row at `base` by its root mean square and its weights, and turns
/// it to position `row`.
fn normalize(lid: u32, base: u32, row: u32, key: bool) {
    let hd = p.hd;
    let half = hd >> 1u;
    var ss: f32 = 0.0;
    for (var i = lid; i < hd; i = i + 64u) {
        let v = qkv[base + i];
        buf[i] = v;
        ss = fma(v, v, ss);
    }
    red[lid] = ss;
    workgroupBarrier();
    if (lid < $u) { red[lid] += red[lid + $u]; } workgroupBarrier();  //for 32 16 8 4 2
    let inv = inverseSqrt((red[0] + red[1]) / f32(hd) + p.eps);
    for (var i = lid; i < hd; i = i + 64u) {
        var w = q_w[i];
        if (key) { w = k_w[i]; }
        buf[i] = buf[i] * inv * w;
    }
    workgroupBarrier();
    for (var i = lid; i < half; i = i + 64u) {
        let c = rope_cs[row * hd + i];
        let s = rope_cs[row * hd + half + i];
        qkv[base + i] = fma(buf[i], c, -buf[i + half] * s);
        qkv[base + half + i] = fma(buf[i + half], c, buf[i] * s);
    }
    workgroupBarrier();
}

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
    let base = row * (3u * p.d) + head * p.hd;
    normalize(lid_v.x, base, row, false);
    if (row < p.t_valid) {
        normalize(lid_v.x, base + p.d, row, true);
    }
}
