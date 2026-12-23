// Fused cross-attention K per-head RMSNorm + pack into head-major interleaved f16 u32 pairs
// [L][H][stride_t][2][hd / 2] (K then V contiguous per frame).
// Uses core WGSL pack2x16float (no shader_f16 extension required).
// Workgroup storage: 1,280 bytes.
// Dispatch: (t_valid, heads, 1)

struct Params {
    t_valid: u32,
    stride_t: u32,
    layer_idx: u32,
    heads: u32,
    hd: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> kn_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> buf: array<f32, 256>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn cross_kv_knorm(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let t = wid.x;
    let head = wid.y;
    if (t >= p.t_valid || head >= p.heads) {
        return;
    }
    let lid = lid_v.x;
    let hd = p.hd;
    let hd2 = hd >> 1u;
    let qd = p.heads * hd;
    let k_src = t * (2u * qd) + head * hd;
    let v_src = t * (2u * qd) + qd + head * hd;

    var ss: f32 = 0.0;
    for (var i = lid; i < hd; i = i + 64u) {
        let v = src[k_src + i];
        buf[i] = v;
        ss = fma(v, v, ss);
    }
    red[lid] = ss;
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
    let inv = inverseSqrt((red[0] + red[1]) / f32(hd) + p.eps);
    for (var i = lid; i < hd; i = i + 64u) {
        buf[i] = buf[i] * inv * kn_w[i];
    }
    workgroupBarrier();

    let dst_base = (((p.layer_idx * p.heads + head) * p.stride_t + t) * 2u) * hd2;
    for (var i = lid; i < hd2; i = i + 64u) {
        let k_pair = vec2<f32>(buf[2u * i], buf[2u * i + 1u]);
        let v_pair = vec2<f32>(src[v_src + 2u * i], src[v_src + 2u * i + 1u]);
        dst[dst_base + i] = pack2x16float(k_pair);
        dst[dst_base + hd2 + i] = pack2x16float(v_pair);
    }
}
