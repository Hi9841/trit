// Fused batched decoder cross-attention for Cohere V2 (head_dim in {64, 128}).
// Window index is wid.y; state stride is 12 u32 per window, with cross_start at st[sbase + 8].
// Workgroup storage: 12,928 bytes (< 16 KB).
// Dispatch: (dec_heads, windows, 1)

const GROUPS: u32 = 16u;
const STATE_STRIDE: u32 = 12u;

struct Params {
    layer_idx: u32,
    heads: u32,
    hd: u32,
    eps: f32,
}

@group(0) @binding(0) var<storage, read> q_in: array<f32>;
@group(0) @binding(1) var<storage, read> q_norm_w: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> st: array<u32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> q_sh: array<f32, 128>;
var<workgroup> red_s: array<vec4<f32>, 256>;
var<workgroup> wg_done: u32;
var<workgroup> wg_nkeys: u32;

fn weigh(sum: vec2<f32>, at: u32, hd: u32, w: vec4<f32>, ok: vec4<bool>) -> vec2<f32> {
    var o = fma(vec2<f32>(w.x), unpack2x16float(keys[at]), sum);
    if (ok[$]) { o = fma(vec2<f32>(w[$]), unpack2x16float(keys[at + $u * hd]), o); }  //for 1..4
    return o;
}

@compute @workgroup_size(256, 1, 1)
fn dec_cross_attn(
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
        wg_nkeys = st[sbase + 6u];
    }
    if (workgroupUniformLoad(&wg_done) != 0u) {
        return;
    }
    let n_keys = workgroupUniformLoad(&wg_nkeys);
    let hd = p.hd;
    let hd2 = hd >> 1u;
    let stride_t = st[sbase + 7u];
    let cross_start = st[sbase + 8u];
    let scale = inverseSqrt(f32(hd));
    let q_base = (w * p.heads + head) * hd;

    var qv: f32 = 0.0;
    if (lid < hd) {
        qv = q_in[q_base + lid];
        q_sh[lid] = qv;
    }
    red_s[lid] = vec4<f32>(qv * qv, 0.0, 0.0, 0.0);
    workgroupBarrier();
    if (lid < $u) { red_s[lid].x += red_s[lid + $u].x; } workgroupBarrier();  //for 128 64 32 16 8 4 2
    let inv_q = inverseSqrt((red_s[0].x + red_s[1].x) / f32(hd) + p.eps) * scale;
    if (lid < hd) {
        q_sh[lid] = q_sh[lid] * inv_q * q_norm_w[lid];
    }
    workgroupBarrier();

    let sg = lid >> 4u;
    let lane = lid & 15u;
    let pairs = hd2 >> 4u;
    var q$ = vec2<f32>(0.0);  //for 0..4
    if (pairs > $u) { let at = 2u * (lane + 16u * $u); q$ = vec2<f32>(q_sh[at], q_sh[at + 1u]); }  //for 0..4
    var o$ = vec2<f32>(0.0);  //for 0..4

    var m: f32 = -1e30;
    var l: f32 = 0.0;
    let head_base = ((p.layer_idx * p.heads + head) * stride_t + cross_start) * (2u * hd2);
    let rounds = (n_keys + 63u) >> 6u;

    for (var r = 0u; r < rounds; r = r + 1u) {
        let j = r * 64u + sg * 4u;
        let ok = vec4<u32>(0u, 1u, 2u, 3u) + j < vec4<u32>(n_keys);
        let at = head_base + j * hd + lane;
        var s4 = vec4<f32>(0.0);
        if (ok[$]) { s4[$] = part(at + $u * hd, pairs, q0, q1, q2, q3); }  //for 0..4
        red_s[lid] = s4;
        workgroupBarrier();
        if (lane < $u) { red_s[lid] += red_s[lid + $u]; } workgroupBarrier();  //for 8 4 2

        if (ok.x) {
            let score = red_s[sg * 16u] + red_s[sg * 16u + 1u];
            var new_m = max(m, score.x);
            if (ok[$]) { new_m = max(new_m, score[$]); }  //for 1..4
            let corr = select(exp(m - new_m), 0.0, l == 0.0);
            let w_e = select(vec4<f32>(0.0), exp(score - new_m), ok);
            l = fma(l, corr, (w_e.x + w_e.y) + (w_e.z + w_e.w));
            m = new_m;
            if (pairs > $u) { o$ = weigh(o$ * corr, at + hd2 + 16u * $u, hd, w_e, ok); }  //for 0..4
        }
        workgroupBarrier();
    }

    if (pairs > $u) { let at = sg * hd + 2u * (lane + 16u * $u); red_o[at] = o$.x; red_o[at + 1u] = o$.y; }  //for 0..4
    if (lane == 0u) {
        red_m[sg] = m;
        red_l[sg] = l;
    }
    workgroupBarrier();

    merge(lid, q_base);
}
