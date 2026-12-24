// Per-head RMSNorm + Halves/NEOX RoPE in-place on batched encoder packed QKV [total_rows, 3 * d].
// Normalizes + rotates Q for local_t < rows_w, and K for local_t < heard_w, per window wid.z.
// Workgroup storage: 1,288 bytes.
// Dispatch: (max_rows, heads, windows)

struct Params {
    total_rows: u32,
    max_rows: u32,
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
@group(0) @binding(4) var<storage, read> win_meta: array<u32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> buf: array<f32, 256>;
var<workgroup> red: array<f32, 64>;
var<workgroup> wg_rows: u32;
var<workgroup> wg_heard: u32;

/// Scales the row at `base` by its root mean square and its weights, and turns
/// it to local position `local_t`.
fn normalize(lid: u32, base: u32, local_t: u32, key: bool) {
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
        let c = rope_cs[local_t * hd + i];
        let s = rope_cs[local_t * hd + half + i];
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
    let local_t = wid.x;
    let head = wid.y;
    let w = wid.z;
    if (lid_v.x == 0u) {
        wg_rows = win_meta[w * 4u + 1u];
        wg_heard = win_meta[w * 4u + 2u];
    }
    let rows = workgroupUniformLoad(&wg_rows);
    let heard = workgroupUniformLoad(&wg_heard);
    if (local_t >= rows || head >= p.heads) {
        return;
    }
    let row = win_meta[w * 4u] + local_t;
    let base = row * (3u * p.d) + head * p.hd;
    normalize(lid_v.x, base, local_t, false);
    if (local_t < heard) {
        normalize(lid_v.x, base + p.d, local_t, true);
    }
}
