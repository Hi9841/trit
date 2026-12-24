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

/// Row `row` of `kv_tile` gets the vec4 from `col` on of row `key` of `qkv`.
fn load(row: u32, key: u32, col: u32, tx: u32) {
    let ok = key < p.t_valid;
    let src = select(0u, key * 3u * (p.d >> 2u) + col, ok);
    let dst = row * (p.hd >> 2u);
    if ((p.hd >> 5u) > $u) { let at = tx + 8u * $u; kv_tile[dst + at] = select(vec4<f32>(0.0), qkv[src + at], ok); }  //for 0..5
}

@compute @workgroup_size(64, 1, 1)
fn flash_attn(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let ty = lid_v.x >> 3u;
    let tx = lid_v.x & 7u;
    let q_row = wid.x * BR + ty;

    let d4 = p.d >> 2u;
    let hd4 = p.hd >> 2u;
    let chunks = hd4 >> 3u;
    let head = wid.y * hd4;

    // The queries, scaled.
    let q_tile_row = ty * hd4;
    let q_valid = q_row < p.t_full;
    let q_src = select(0u, q_row * 3u * d4 + head, q_valid);
    let q_sc = select(0.0, p.scale, q_valid);
    if (chunks > $u) { let at = tx + 8u * $u; q_tile[q_tile_row + at] = qkv[q_src + at] * q_sc; }  //for 0..5
    workgroupBarrier();

    var o$ = vec4<f32>(0.0);  //for 0..5
    var m: f32 = -1e30;
    var l: f32 = 0.0;
    let rb = ty * 8u;
    let s_row = ty * BC;

    for (var k_tile = 0u; k_tile < p.t_valid; k_tile = k_tile + BC) {
        load(ty + $u, k_tile + ty + $u, d4 + head, tx);  //for 0 8
        workgroupBarrier();

        // The scores of two keys for each thread, and the largest of the tile.
        var score = vec2<f32>(0.0);
        let k_row = tx * 2u * hd4;
        for (var k4 = 0u; k4 < hd4; k4 = k4 + 1u) {
            let qv = q_tile[q_tile_row + k4];
            score.x = mad4(score.x, qv, kv_tile[k_row + k4]);
            score.y = mad4(score.y, qv, kv_tile[k_row + hd4 + k4]);
        }
        let ok = vec2<u32>(0u, 1u) + (k_tile + tx * 2u) < vec2<u32>(p.t_valid);
        score = select(vec2<f32>(-1e30), score, ok);
        red[rb + tx] = max(score.x, score.y);
        workgroupBarrier();
        var new_m = m;
        new_m = max(new_m, red[rb + $u]);  //for 0..8
        let corr = select(exp(m - new_m), 0.0, l == 0.0);
        let e = select(vec2<f32>(0.0), exp(score - new_m), ok);
        s_tile[s_row + tx * 2u] = e.x;
        s_tile[s_row + tx * 2u + 1u] = e.y;
        workgroupBarrier();

        red[rb + tx] = e.x + e.y;
        load(ty + $u, k_tile + ty + $u, 2u * d4 + head, tx);  //for 0 8
        workgroupBarrier();

        // The loops have no branch, for FXC.
        let tsum = ((red[rb + 0u] + red[rb + 1u]) + (red[rb + 2u] + red[rb + 3u]))
                 + ((red[rb + 4u] + red[rb + 5u]) + (red[rb + 6u] + red[rb + 7u]));
        l = fma(l, corr, tsum);
        m = new_m;
        o$ = o$ * corr;  //for 0..5
        if (chunks > $u) { for (var j = 0u; j < BC; j = j + 1u) { o$ = fma(vec4<f32>(s_tile[s_row + j]), kv_tile[j * hd4 + tx + 8u * $u], o$); } }  //for 0..5
        workgroupBarrier();
    }

    if (q_row < p.t_full) {
        let inv_l = select(1.0 / l, 0.0, l == 0.0);
        let out_base = q_row * d4 + head + tx;
        if (chunks > $u) { out[out_base + 8u * $u] = o$ * inv_l; }  //for 0..5
    }
}
