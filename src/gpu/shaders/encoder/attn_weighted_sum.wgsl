// Tiled attention-weighted sum of values.
// out[i, h, e] = sum_j scores[h, i, j] * v[j, h, e]
// scores is [heads, t, stride], after softmax_rows.
// V is the final third of each packed QKV row. Output rows have width heads * hd.
//
// One 16x16 workgroup computes a 32-query x 64-dim tile for one head,
// tiling the key dimension in chunks of BK = 32 in shared memory so each
// scores tile is reused across 64 dims and each v tile across 32 queries.
// Workgroup storage: (32 * 9 + 32 * 17) * 16 = 13,312 bytes.
//
// Entry point: attn_weighted_sum
// Workgroup: (16, 16, 1)
// Dispatch: (ceil(hd / 64), ceil(t / 32), heads)

const BM: u32 = 32u;
const BN: u32 = 64u;
const BK: u32 = 32u;
const SPAD: u32 = 9u;
const VPAD: u32 = 17u;

struct Params {
    t: u32,
    hd: u32,
    heads: u32,
    batch_stride: u32,
    tiles: array<vec4<u32>, 14>,
}

@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

// ss[local_q * 9 + k4] = 4 consecutive attention weights for one query.
var<workgroup> ss: array<vec4<f32>, 288>;
// vs[local_k * 17 + d4] = 4 consecutive value dims for one key.
var<workgroup> vs: array<vec4<f32>, 544>;

fn load_s4(head: u32, query: u32, k: u32, bounds: vec2<u32>, stride: u32) -> vec4<f32> {
    let len = bounds.y - bounds.x;
    if (head >= p.heads || query >= bounds.y || k >= len) {
        return vec4<f32>(0.0);
    }
    let base = (head * p.t + query) * stride + k;
    if (k + 3u < len) {
        return vec4<f32>(scores[base], scores[base + 1u], scores[base + 2u], scores[base + 3u]);
    }
    var r = vec4<f32>(0.0);
    r.x = scores[base];
    if (k + 1u < len) { r.y = scores[base + 1u]; }
    if (k + 2u < len) { r.z = scores[base + 2u]; }
    return r;
}

fn load_v4(head: u32, key: u32, e: u32, d: u32, end: u32) -> vec4<f32> {
    if (head >= p.heads || key >= end || e >= p.hd) {
        return vec4<f32>(0.0);
    }
    let base = key * (3u * d) + 2u * d + head * p.hd + e;
    if (e + 3u < p.hd) {
        return vec4<f32>(qkv[base], qkv[base + 1u], qkv[base + 2u], qkv[base + 3u]);
    }
    var r = vec4<f32>(0.0);
    r.x = qkv[base];
    if (e + 1u < p.hd) { r.y = qkv[base + 1u]; }
    if (e + 2u < p.hd) { r.z = qkv[base + 2u]; }
    return r;
}

@compute @workgroup_size(16, 16, 1)
fn attn_weighted_sum(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) linear: u32,
) {
    let d_base = wid.x * BN;
    // Keep all barrier decisions uniform. Single windows may have more
    // tiles than the batch table, so always use entry zero for those.
    let batched = p.batch_stride != 0u;
    let tile_id = select(0u, wid.y / p.heads, batched);
    let info = p.tiles[tile_id >> 4u][(tile_id >> 2u) & 3u];
    // Two 12-bit endpoints and a clip-local 128-query tile index.
    let clip = vec2<u32>(info & 4095u, ((info >> 12u) & 4095u) + 1u);
    let bounds = select(vec2<u32>(0u, p.t), clip, batched);
    let head = select(wid.z, wid.y % p.heads, batched);
    let q_base = select(wid.y * BM, bounds.x + (info >> 24u) * 128u + (tile_id & 3u) * 32u, batched);
    if (q_base >= bounds.y) { return; }
    let stride = select(p.t, p.batch_stride, batched);
    let tx = lid.x;
    let ty = lid.y;
    let d = p.heads * p.hd;

    let r0 = ty;
    let r1 = ty + 16u;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);

    let s_q = linear >> 3u;
    let s_k4 = linear & 7u;
    let v_k0 = linear >> 4u;
    let v_k1 = v_k0 + 16u;
    let v_d4 = linear & 15u;

    // Uniform clip bounds let every lane stop after this clip's last key.
    let tiles = (bounds.y - bounds.x + BK - 1u) / BK;
    for (var tile = 0u; tile < tiles; tile = tile + 1u) {
        let k0 = tile * BK;
        ss[s_q * SPAD + s_k4] = load_s4(head, q_base + s_q, k0 + s_k4 * 4u, bounds, stride);
        vs[v_k0 * VPAD + v_d4] = load_v4(head, bounds.x + k0 + v_k0, d_base + v_d4 * 4u, d, bounds.y);
        vs[v_k1 * VPAD + v_d4] = load_v4(head, bounds.x + k0 + v_k1, d_base + v_d4 * 4u, d, bounds.y);
        workgroupBarrier();

        for (var step = 0u; step < 8u; step = step + 1u) {
            let w0 = ss[r0 * SPAD + step];
            let w1 = ss[r1 * SPAD + step];
            let kb = step * 4u;
            let vv0 = vs[(kb + 0u) * VPAD + tx];
            let vv1 = vs[(kb + 1u) * VPAD + tx];
            let vv2 = vs[(kb + 2u) * VPAD + tx];
            let vv3 = vs[(kb + 3u) * VPAD + tx];
            acc0 = acc0 + w0.x * vv0 + w0.y * vv1 + w0.z * vv2 + w0.w * vv3;
            acc1 = acc1 + w1.x * vv0 + w1.y * vv1 + w1.z * vv2 + w1.w * vv3;
        }
        workgroupBarrier();
    }

    let e0 = d_base + tx * 4u;
    if (head < p.heads && e0 < p.hd) {
        let g_r0 = q_base + r0;
        if (g_r0 < bounds.y) {
            let base = g_r0 * d + head * p.hd + e0;
            out[base] = acc0.x;
            if (e0 + 1u < p.hd) { out[base + 1u] = acc0.y; }
            if (e0 + 2u < p.hd) { out[base + 2u] = acc0.z; }
            if (e0 + 3u < p.hd) { out[base + 3u] = acc0.w; }
        }
        let g_r1 = q_base + r1;
        if (g_r1 < bounds.y) {
            let base = g_r1 * d + head * p.hd + e0;
            out[base] = acc1.x;
            if (e0 + 1u < p.hd) { out[base + 1u] = acc1.y; }
            if (e0 + 2u < p.hd) { out[base + 2u] = acc1.z; }
            if (e0 + 3u < p.hd) { out[base + 3u] = acc1.w; }
        }
    }
}
