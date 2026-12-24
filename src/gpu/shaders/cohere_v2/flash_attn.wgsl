// Portable batched non-causal FlashAttention for Cohere V2 encoder (head_dim in {64, 96, 128, 160}).
// Reads packed qkv [total_rows, 3 * d / 4] vec4<f32>, attends keys [row_start..row_start + heard)
// independently for each window wid.z, writes out [total_rows, d / 4].
// Workgroup storage: 16,140 bytes (< 16 KB).
// Dispatch: (ceil(max_rows / 8), heads, windows)

const BR: u32 = 8u;
const BC: u32 = 16u;

struct Params {
    total_rows: u32,
    max_rows: u32,
    d: u32,
    heads: u32,
    hd: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> win_meta: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> q_tile: array<vec4<f32>, 320>;
var<workgroup> kv_tile: array<vec4<f32>, 640>;
var<workgroup> s_tile: array<f32, 128>;
var<workgroup> red: array<f32, 64>;
var<workgroup> wg_start: u32;
var<workgroup> wg_rows: u32;
var<workgroup> wg_heard: u32;

fn mad4(acc: f32, a: vec4<f32>, b: vec4<f32>) -> f32 {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, acc))));
}

/// Row `row` of `kv_tile` gets the vec4 from `col` on of row `key` (relative to window start).
fn load(row: u32, key: u32, start: u32, heard: u32, col: u32, tx: u32) {
    let ok = key < heard;
    let src = select(0u, (start + key) * 3u * (p.d >> 2u) + col, ok);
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
    let w = wid.z;
    if (lid_v.x == 0u) {
        wg_start = win_meta[w * 4u];
        wg_rows = win_meta[w * 4u + 1u];
        wg_heard = win_meta[w * 4u + 2u];
    }
    let start = workgroupUniformLoad(&wg_start);
    let rows = workgroupUniformLoad(&wg_rows);
    let heard = workgroupUniformLoad(&wg_heard);
    let local_q = wid.x * BR + ty;

    let d4 = p.d >> 2u;
    let hd4 = p.hd >> 2u;
    let chunks = hd4 >> 3u;
    let head = wid.y * hd4;

    let q_tile_row = ty * hd4;
    let q_valid = local_q < rows;
    let q_src = select(0u, (start + local_q) * 3u * d4 + head, q_valid);
    let q_sc = select(0.0, p.scale, q_valid);
    if (chunks > $u) { let at = tx + 8u * $u; q_tile[q_tile_row + at] = qkv[q_src + at] * q_sc; }  //for 0..5
    workgroupBarrier();

    var o$ = vec4<f32>(0.0);  //for 0..5
    var m: f32 = -1e30;
    var l: f32 = 0.0;
    let rb = ty * 8u;
    let s_row = ty * BC;

    for (var k_tile = 0u; k_tile < heard; k_tile = k_tile + BC) {
        load(ty + $u, k_tile + ty + $u, start, heard, d4 + head, tx);  //for 0 8
        workgroupBarrier();

        var score = vec2<f32>(0.0);
        let k_row = tx * 2u * hd4;
        for (var k4 = 0u; k4 < hd4; k4 = k4 + 1u) {
            let qv = q_tile[q_tile_row + k4];
            score.x = mad4(score.x, qv, kv_tile[k_row + k4]);
            score.y = mad4(score.y, qv, kv_tile[k_row + hd4 + k4]);
        }
        let ok = vec2<u32>(0u, 1u) + (k_tile + tx * 2u) < vec2<u32>(heard);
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
        load(ty + $u, k_tile + ty + $u, start, heard, 2u * d4 + head, tx);  //for 0 8
        workgroupBarrier();

        let tsum = ((red[rb + 0u] + red[rb + 1u]) + (red[rb + 2u] + red[rb + 3u]))
                 + ((red[rb + 4u] + red[rb + 5u]) + (red[rb + 6u] + red[rb + 7u]));
        l = fma(l, corr, tsum);
        m = new_m;
        o$ = o$ * corr;  //for 0..5
        if (chunks > $u) { for (var j = 0u; j < BC; j = j + 1u) { o$ = fma(vec4<f32>(s_tile[s_row + j]), kv_tile[j * hd4 + tx + 8u * $u], o$); } }  //for 0..5
        workgroupBarrier();
    }

    if (q_valid) {
        let inv_l = select(1.0 / l, 0.0, l == 0.0);
        let out_base = (start + local_q) * d4 + head + tx;
        if (chunks > $u) { out[out_base + 8u * $u] = o$ * inv_l; }  //for 0..5
    }
}
