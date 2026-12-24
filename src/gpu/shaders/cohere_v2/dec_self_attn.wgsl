// Fused batched GQA decoder self-attention for Cohere V2 (head_dim in {64, 128}).
// Window index is wid.y; state stride is 12 u32 per window.
// Workgroup storage: 6,208 bytes (< 16 KB).
// Dispatch: (dec_heads, windows, 1)

const GROUPS: u32 = 8u;
const STATE_STRIDE: u32 = 12u;

struct Params {
    layer_idx: u32,
    heads: u32,
    kv_heads: u32,
    hd: u32,
    max_len: u32,
    qd: u32,
    kvd: u32,
    eps: f32,
}

@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> q_norm_w: array<f32>;
@group(0) @binding(2) var<storage, read> k_norm_w: array<f32>;
@group(0) @binding(3) var<storage, read> rope_cs: array<f32>;
@group(0) @binding(4) var<storage, read_write> keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> values: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<storage, read> st: array<u32>;
@group(0) @binding(8) var<uniform> p: Params;

var<workgroup> row: array<f32, 256>;
var<workgroup> v_cur: array<f32, 128>;
var<workgroup> red_s: array<f32, 128>;
var<workgroup> wg_done: u32;
var<workgroup> wg_pos: u32;

fn normalize(lid: u32, at: u32, scale: f32) {
    let hd = p.hd;
    let half = hd >> 1u;
    let x = select(0.0, row[at + min(lid, hd - 1u)], lid < hd);
    red_s[lid] = x * x;
    workgroupBarrier();
    if (lid < $u) { red_s[lid] += red_s[lid + $u]; } workgroupBarrier();  //for 64 32 16 8 4 2
    let inv = inverseSqrt((red_s[0] + red_s[1]) / f32(hd) + p.eps);
    if (lid < hd) {
        var w = q_norm_w[lid];
        if (at > 0u) { w = k_norm_w[lid]; }
        row[at + lid] = x * inv * w;
    }
    workgroupBarrier();
    if (lid < half) {
        let lo = row[at + lid];
        let hi = row[at + half + lid];
        let c = rope_cs[wg_pos * hd + lid];
        let s = rope_cs[wg_pos * hd + half + lid];
        row[at + lid] = fma(lo, c, -hi * s) * scale;
        row[at + half + lid] = fma(hi, c, lo * s) * scale;
    }
    workgroupBarrier();
}

fn key_pair(at: u32) -> vec2<f32> {
    return vec2<f32>(row[128u + 2u * at], row[129u + 2u * at]);
}

fn value_pair(at: u32) -> vec2<f32> {
    return vec2<f32>(v_cur[2u * at], v_cur[2u * at + 1u]);
}

@compute @workgroup_size(128, 1, 1)
fn dec_self_attn(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let head = wid.x;
    let w = wid.y;
    if (head >= p.heads) {
        return;
    }
    let lid = lid_v.x;
    let sbase = w * STATE_STRIDE;
    if (lid == 0u) {
        wg_done = st[sbase + 1u];
        wg_pos = st[sbase];
    }
    if (workgroupUniformLoad(&wg_done) != 0u) {
        return;
    }
    let pos = workgroupUniformLoad(&wg_pos);
    let hd = p.hd;
    let hd2 = hd >> 1u;
    let group = p.heads / p.kv_heads;
    let kvh = head / group;
    let is_writer = (head % group) == 0u;
    let scale = inverseSqrt(f32(hd));
    let qkv_base = w * (p.qd + 2u * p.kvd);

    if (lid < hd) {
        row[lid] = qkv[qkv_base + head * hd + lid];
        row[128u + lid] = qkv[qkv_base + p.qd + kvh * hd + lid];
        v_cur[lid] = qkv[qkv_base + p.qd + p.kvd + kvh * hd + lid];
    }
    workgroupBarrier();
    normalize(lid, 0u, scale);
    normalize(lid, 128u, 1.0);

    let kv_win = st[sbase + 11u];
    let cache = w * kv_win + (p.layer_idx * p.kv_heads + kvh) * p.max_len * hd2;
    if (is_writer && lid < hd2) {
        keys[cache + pos * hd2 + lid] = pack2x16float(key_pair(lid));
        values[cache + pos * hd2 + lid] = pack2x16float(value_pair(lid));
    }

    let sg = lid >> 4u;
    let lane = lid & 15u;
    let pairs = hd2 >> 4u;
    var q$ = vec2<f32>(0.0);  //for 0..4
    if (pairs > $u) { let at = 2u * (lane + 16u * $u); q$ = vec2<f32>(row[at], row[at + 1u]); }  //for 0..4
    var o$ = vec2<f32>(0.0);  //for 0..4

    var m: f32 = -1e30;
    var l: f32 = 0.0;

    for (var r = 0u; r * 8u < pos; r = r + 1u) {
        let j = r * 8u + sg;
        let at = cache + j * hd2 + lane;
        var s_part = 0.0;
        if (j < pos) { s_part = part(at, pairs, q0, q1, q2, q3); }
        red_s[lid] = s_part;
        workgroupBarrier();
        if (lane < $u) { red_s[lid] += red_s[lid + $u]; } workgroupBarrier();  //for 8 4 2
        if (j < pos) {
            let score = red_s[sg * 16u] + red_s[sg * 16u + 1u];
            let new_m = max(m, score);
            let corr = select(exp(m - new_m), 0.0, l == 0.0);
            let w_e = exp(score - new_m);
            l = fma(l, corr, w_e);
            m = new_m;
            if (pairs > $u) { o$ = fma(vec2<f32>(w_e), unpack2x16float(values[at + 16u * $u]), o$ * corr); }  //for 0..4
        }
        workgroupBarrier();
    }

    var s_cur = 0.0;
    if (sg == 0u) {
        let k0 = key_pair(lane);
        let k1 = key_pair(lane + 16u);
        s_cur = fma(k0.x, q0.x, k0.y * q0.y) + fma(k1.x, q1.x, k1.y * q1.y);
        if (pairs > $u) { let k = key_pair(lane + 16u * $u); s_cur = fma(k.x, q$.x, fma(k.y, q$.y, s_cur)); }  //for 2..4
    }
    red_s[lid] = s_cur;
    workgroupBarrier();
    if (lane < $u) { red_s[lid] += red_s[lid + $u]; } workgroupBarrier();  //for 8 4 2
    if (sg == 0u) {
        let score = red_s[0] + red_s[1];
        let new_m = max(m, score);
        let corr = select(exp(m - new_m), 0.0, l == 0.0);
        let w_e = exp(score - new_m);
        l = fma(l, corr, w_e);
        m = new_m;
        if (pairs > $u) { o$ = fma(vec2<f32>(w_e), value_pair(lane + 16u * $u), o$ * corr); }  //for 0..4
    }

    if (pairs > $u) { let at = sg * hd + 2u * (lane + 16u * $u); red_o[at] = o$.x; red_o[at + 1u] = o$.y; }  //for 0..4
    if (lane == 0u) {
        red_m[sg] = m;
        red_l[sg] = l;
    }
    workgroupBarrier();

    merge(lid, (w * p.heads + head) * hd);
}
