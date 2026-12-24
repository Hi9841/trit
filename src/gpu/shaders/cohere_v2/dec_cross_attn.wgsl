// Fused single-token decoder cross-attention for Cohere V2 (head_dim in {64, 128}).
// Applies cross_q RMSNorm, then attends head-major interleaved packed-f16 keys
// [L][H][stride_t][2][hd / 2] with 16 groups x 16 lanes x 4-key vec4 batching (64 keys/round).
// Workgroup storage: 512 + 4096 + 8192 + 128 = 12,928 bytes (< 16 KB).
// Dispatch: (dec_heads, 1, 1)

const GROUPS: u32 = 16u;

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

/// `sum` plus the values of four keys, `hd` apart, times their weights.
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
    if (head >= p.heads) {
        return;
    }
    let lid = lid_v.x;
    if (lid == 0u) {
        wg_done = st[1];
        wg_nkeys = st[6];
    }
    if (workgroupUniformLoad(&wg_done) != 0u) {
        return;
    }
    let n_keys = workgroupUniformLoad(&wg_nkeys);
    let hd = p.hd;
    let hd2 = hd >> 1u;
    let stride_t = st[7];
    let scale = inverseSqrt(f32(hd));

    // 1. Q RMSNorm (pre-scaled by 1/sqrt(hd)) -> q_sh
    var qv: f32 = 0.0;
    if (lid < hd) {
        qv = q_in[head * hd + lid];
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

    // 2. 16-group x 16-lane x 4-key batched online softmax over [0..n_keys).
    let sg = lid >> 4u;
    let lane = lid & 15u;
    // Pairs of values that a lane has: 4 for a head of 128, 2 for one of 64.
    let pairs = hd2 >> 4u;
    var q$ = vec2<f32>(0.0);  //for 0..4
    if (pairs > $u) { let at = 2u * (lane + 16u * $u); q$ = vec2<f32>(q_sh[at], q_sh[at + 1u]); }  //for 0..4
    var o$ = vec2<f32>(0.0);  //for 0..4

    var m: f32 = -1e30;
    var l: f32 = 0.0;
    let head_base = (p.layer_idx * p.heads + head) * stride_t * (2u * hd2);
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
            let w = select(vec4<f32>(0.0), exp(score - new_m), ok);
            l = fma(l, corr, (w.x + w.y) + (w.z + w.w));
            m = new_m;
            if (pairs > $u) { o$ = weigh(o$ * corr, at + hd2 + 16u * $u, hd, w, ok); }  //for 0..4
        }
        workgroupBarrier();
    }

    // 3. Merge the 16 partial online-softmax accumulators.
    if (pairs > $u) { let at = sg * hd + 2u * (lane + 16u * $u); red_o[at] = o$.x; red_o[at + 1u] = o$.y; }  //for 0..4
    if (lane == 0u) {
        red_m[sg] = m;
        red_l[sg] = l;
    }
    workgroupBarrier();

    merge(lid, head);
}
