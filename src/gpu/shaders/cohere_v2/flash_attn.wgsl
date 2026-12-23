// Portable non-causal FlashAttention for Cohere V2 encoder supporting head_dim in {64, 96, 128, 160}.
// Reads packed qkv [t_full, 3 * d / 4] vec4<f32>, attends keys [0..t_valid), writes out [t_full, d / 4].
// Workgroup storage: 320*16 + 640*16 + 128*4 + 64*4 = 16,128 bytes (< 16 KB).
// Dispatch: (ceil(t_full / 8), heads, 1)

const BR: u32 = 8u;
const BC: u32 = 16u;

struct Params {
    t_full: u32,
    t_valid: u32,
    d: u32,
    heads: u32,
    hd: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: Params;

var<workgroup> q_tile: array<vec4<f32>, 320>;
var<workgroup> kv_tile: array<vec4<f32>, 640>;
var<workgroup> s_tile: array<f32, 128>;
var<workgroup> red: array<f32, 64>;

fn mad4(acc: f32, a: vec4<f32>, b: vec4<f32>) -> f32 {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, acc))));
}

@compute @workgroup_size(64, 1, 1)
fn flash_attn(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let ty = lid >> 3u;
    let tx = lid & 7u;
    let head = wid.y;
    let q_row = wid.x * BR + ty;

    let d4 = p.d >> 2u;
    let hd4 = p.hd >> 2u;
    let chunks = hd4 >> 3u;
    let qkv_stride4 = 3u * d4;
    let head_off4 = head * hd4;
    let k_off4 = d4 + head_off4;
    let v_off4 = 2u * d4 + head_off4;

    // Cooperative load of Q tile [8][hd4] pre-scaled by 1/sqrt(hd).
    let q_tile_row = ty * hd4;
    let q_valid = q_row < p.t_full;
    let q_src = select(0u, q_row * qkv_stride4 + head_off4, q_valid);
    let q_sc = select(0.0, p.scale, q_valid);
    q_tile[q_tile_row + tx + 0u] = qkv[q_src + tx + 0u] * q_sc;
    q_tile[q_tile_row + tx + 8u] = qkv[q_src + tx + 8u] * q_sc;
    if (chunks > 2u) { q_tile[q_tile_row + tx + 16u] = qkv[q_src + tx + 16u] * q_sc; }
    if (chunks > 3u) { q_tile[q_tile_row + tx + 24u] = qkv[q_src + tx + 24u] * q_sc; }
    if (chunks > 4u) { q_tile[q_tile_row + tx + 32u] = qkv[q_src + tx + 32u] * q_sc; }
    workgroupBarrier();

    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);
    var o2 = vec4<f32>(0.0);
    var o3 = vec4<f32>(0.0);
    var o4 = vec4<f32>(0.0);
    var m: f32 = -1e30;
    var l: f32 = 0.0;

    let k_row0 = (tx * 2u) * hd4;
    let k_row1 = (tx * 2u + 1u) * hd4;
    let rb = ty * 8u;
    let s_row = ty * BC;

    for (var k_tile = 0u; k_tile < p.t_valid; k_tile = k_tile + BC) {
        // 1. Load K tile [16][hd4] into kv_tile.
        let k_idx0 = k_tile + ty;
        let k_idx1 = k_tile + ty + 8u;
        let dst0 = ty * hd4;
        let dst1 = (ty + 8u) * hd4;
        let ok_k0 = k_idx0 < p.t_valid;
        let ok_k1 = k_idx1 < p.t_valid;
        let src_k0 = select(0u, k_idx0 * qkv_stride4 + k_off4, ok_k0);
        let src_k1 = select(0u, k_idx1 * qkv_stride4 + k_off4, ok_k1);
        kv_tile[dst0 + tx + 0u] = select(vec4<f32>(0.0), qkv[src_k0 + tx + 0u], ok_k0);
        kv_tile[dst0 + tx + 8u] = select(vec4<f32>(0.0), qkv[src_k0 + tx + 8u], ok_k0);
        kv_tile[dst1 + tx + 0u] = select(vec4<f32>(0.0), qkv[src_k1 + tx + 0u], ok_k1);
        kv_tile[dst1 + tx + 8u] = select(vec4<f32>(0.0), qkv[src_k1 + tx + 8u], ok_k1);
        if (chunks > 2u) {
            kv_tile[dst0 + tx + 16u] = select(vec4<f32>(0.0), qkv[src_k0 + tx + 16u], ok_k0);
            kv_tile[dst1 + tx + 16u] = select(vec4<f32>(0.0), qkv[src_k1 + tx + 16u], ok_k1);
        }
        if (chunks > 3u) {
            kv_tile[dst0 + tx + 24u] = select(vec4<f32>(0.0), qkv[src_k0 + tx + 24u], ok_k0);
            kv_tile[dst1 + tx + 24u] = select(vec4<f32>(0.0), qkv[src_k1 + tx + 24u], ok_k1);
        }
        if (chunks > 4u) {
            kv_tile[dst0 + tx + 32u] = select(vec4<f32>(0.0), qkv[src_k0 + tx + 32u], ok_k0);
            kv_tile[dst1 + tx + 32u] = select(vec4<f32>(0.0), qkv[src_k1 + tx + 32u], ok_k1);
        }
        workgroupBarrier();

        // 2. Scores for 2 keys per thread (tx*2, tx*2+1).
        var d0: f32 = 0.0;
        var d1: f32 = 0.0;
        for (var k4 = 0u; k4 < hd4; k4 = k4 + 1u) {
            let qv = q_tile[q_tile_row + k4];
            d0 = mad4(d0, qv, kv_tile[k_row0 + k4]);
            d1 = mad4(d1, qv, kv_tile[k_row1 + k4]);
        }
        let j0_ok = (k_tile + tx * 2u) < p.t_valid;
        let j1_ok = (k_tile + tx * 2u + 1u) < p.t_valid;
        if (!j0_ok) { d0 = -1e30; }
        if (!j1_ok) { d1 = -1e30; }
        red[rb + tx] = max(d0, d1);
        workgroupBarrier();

        // 3. Online softmax max + exp, store P into s_tile.
        let tmax0 = max(max(red[rb + 0u], red[rb + 1u]), max(red[rb + 2u], red[rb + 3u]));
        let tmax1 = max(max(red[rb + 4u], red[rb + 5u]), max(red[rb + 6u], red[rb + 7u]));
        let tile_max = max(tmax0, tmax1);
        let new_m = max(m, tile_max);
        let corr = select(exp(m - new_m), 0.0, l == 0.0);
        let p0 = select(0.0, exp(d0 - new_m), j0_ok);
        let p1 = select(0.0, exp(d1 - new_m), j1_ok);
        s_tile[s_row + tx * 2u] = p0;
        s_tile[s_row + tx * 2u + 1u] = p1;
        workgroupBarrier();

        // 4. Write lane sum to red[] and load V tile into kv_tile concurrently.
        red[rb + tx] = p0 + p1;
        let src_v0 = select(0u, k_idx0 * qkv_stride4 + v_off4, ok_k0);
        let src_v1 = select(0u, k_idx1 * qkv_stride4 + v_off4, ok_k1);
        kv_tile[dst0 + tx + 0u] = select(vec4<f32>(0.0), qkv[src_v0 + tx + 0u], ok_k0);
        kv_tile[dst0 + tx + 8u] = select(vec4<f32>(0.0), qkv[src_v0 + tx + 8u], ok_k0);
        kv_tile[dst1 + tx + 0u] = select(vec4<f32>(0.0), qkv[src_v1 + tx + 0u], ok_k1);
        kv_tile[dst1 + tx + 8u] = select(vec4<f32>(0.0), qkv[src_v1 + tx + 8u], ok_k1);
        if (chunks > 2u) {
            kv_tile[dst0 + tx + 16u] = select(vec4<f32>(0.0), qkv[src_v0 + tx + 16u], ok_k0);
            kv_tile[dst1 + tx + 16u] = select(vec4<f32>(0.0), qkv[src_v1 + tx + 16u], ok_k1);
        }
        if (chunks > 3u) {
            kv_tile[dst0 + tx + 24u] = select(vec4<f32>(0.0), qkv[src_v0 + tx + 24u], ok_k0);
            kv_tile[dst1 + tx + 24u] = select(vec4<f32>(0.0), qkv[src_v1 + tx + 24u], ok_k1);
        }
        if (chunks > 4u) {
            kv_tile[dst0 + tx + 32u] = select(vec4<f32>(0.0), qkv[src_v0 + tx + 32u], ok_k0);
            kv_tile[dst1 + tx + 32u] = select(vec4<f32>(0.0), qkv[src_v1 + tx + 32u], ok_k1);
        }
        workgroupBarrier();

        // 5. Update l, rescale O, accumulate P @ V (branch-free inner loops for FXC).
        let tsum = ((red[rb + 0u] + red[rb + 1u]) + (red[rb + 2u] + red[rb + 3u]))
                 + ((red[rb + 4u] + red[rb + 5u]) + (red[rb + 6u] + red[rb + 7u]));
        l = fma(l, corr, tsum);
        m = new_m;
        o0 = o0 * corr;
        o1 = o1 * corr;
        o2 = o2 * corr;
        o3 = o3 * corr;
        o4 = o4 * corr;

        for (var j = 0u; j < BC; j = j + 1u) {
            let pj = vec4<f32>(s_tile[s_row + j]);
            let vr = j * hd4 + tx;
            o0 = fma(pj, kv_tile[vr + 0u], o0);
            o1 = fma(pj, kv_tile[vr + 8u], o1);
        }
        if (chunks > 2u) {
            for (var j = 0u; j < BC; j = j + 1u) {
                let pj = vec4<f32>(s_tile[s_row + j]);
                o2 = fma(pj, kv_tile[j * hd4 + tx + 16u], o2);
            }
        }
        if (chunks > 3u) {
            for (var j = 0u; j < BC; j = j + 1u) {
                let pj = vec4<f32>(s_tile[s_row + j]);
                o3 = fma(pj, kv_tile[j * hd4 + tx + 24u], o3);
            }
        }
        if (chunks > 4u) {
            for (var j = 0u; j < BC; j = j + 1u) {
                let pj = vec4<f32>(s_tile[s_row + j]);
                o4 = fma(pj, kv_tile[j * hd4 + tx + 32u], o4);
            }
        }
        workgroupBarrier();
    }

    if (q_row < p.t_full) {
        let inv_l = select(1.0 / l, 0.0, l == 0.0);
        let out_base = q_row * d4 + head_off4 + tx;
        out[out_base + 0u] = o0 * inv_l;
        out[out_base + 8u] = o1 * inv_l;
        if (chunks > 2u) { out[out_base + 16u] = o2 * inv_l; }
        if (chunks > 3u) { out[out_base + 24u] = o3 * inv_l; }
        if (chunks > 4u) { out[out_base + 32u] = o4 * inv_l; }
    }
}
