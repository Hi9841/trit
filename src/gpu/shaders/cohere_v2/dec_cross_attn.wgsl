// Fused single-token decoder cross-attention for Cohere V2 (head_dim in {64, 128}).
// Applies cross_q RMSNorm, then attends head-major interleaved packed-f16 cross_kv
// [L][H][stride_t][2][hd / 2] with 16 groups x 16 lanes x 4-key vec4 batching (64 keys/round).
// Workgroup storage: 512 + 4096 + 8192 + 128 = 12,928 bytes (< 16 KB).
// Dispatch: (dec_heads, 1, 1)

struct Params {
    layer_idx: u32,
    heads: u32,
    hd: u32,
    eps: f32,
}

@group(0) @binding(0) var<storage, read> q_in: array<f32>;
@group(0) @binding(1) var<storage, read> q_norm_w: array<f32>;
@group(0) @binding(2) var<storage, read> cross_kv: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> st: array<u32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> q_sh: array<f32, 128>;
var<workgroup> red_s: array<vec4<f32>, 256>;
var<workgroup> red_o: array<f32, 2048>;
var<workgroup> red_m: array<f32, 16>;
var<workgroup> red_l: array<f32, 16>;
var<workgroup> wg_done: u32;
var<workgroup> wg_nkeys: u32;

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
    if (lid < 128u) { red_s[lid].x = red_s[lid].x + red_s[lid + 128u].x; }
    workgroupBarrier();
    if (lid < 64u) { red_s[lid].x = red_s[lid].x + red_s[lid + 64u].x; }
    workgroupBarrier();
    if (lid < 32u) { red_s[lid].x = red_s[lid].x + red_s[lid + 32u].x; }
    workgroupBarrier();
    if (lid < 16u) { red_s[lid].x = red_s[lid].x + red_s[lid + 16u].x; }
    workgroupBarrier();
    if (lid < 8u) { red_s[lid].x = red_s[lid].x + red_s[lid + 8u].x; }
    workgroupBarrier();
    if (lid < 4u) { red_s[lid].x = red_s[lid].x + red_s[lid + 4u].x; }
    workgroupBarrier();
    if (lid < 2u) { red_s[lid].x = red_s[lid].x + red_s[lid + 2u].x; }
    workgroupBarrier();
    let inv_q = inverseSqrt((red_s[0].x + red_s[1].x) / f32(hd) + p.eps) * scale;
    if (lid < hd) {
        q_sh[lid] = q_sh[lid] * inv_q * q_norm_w[lid];
    }
    workgroupBarrier();

    // 2. 16-group x 16-lane x 4-key batched online softmax over [0..n_keys).
    let sg = lid >> 4u;
    let lane = lid & 15u;
    let pairs_per_lane = hd2 >> 4u; // 4 for hd=128, 2 for hd=64
    let has2 = pairs_per_lane > 2u;
    let has3 = pairs_per_lane > 3u;

    let p0_idx = lane;
    let p1_idx = lane + 16u;
    let p2_idx = lane + 32u;
    let p3_idx = lane + 48u;
    let q0 = vec2<f32>(q_sh[2u * p0_idx], q_sh[2u * p0_idx + 1u]);
    let q1 = vec2<f32>(q_sh[2u * p1_idx], q_sh[2u * p1_idx + 1u]);
    var q2 = vec2<f32>(0.0);
    var q3 = vec2<f32>(0.0);
    if (has2) { q2 = vec2<f32>(q_sh[2u * p2_idx], q_sh[2u * p2_idx + 1u]); }
    if (has3) { q3 = vec2<f32>(q_sh[2u * p3_idx], q_sh[2u * p3_idx + 1u]); }
    var o0 = vec2<f32>(0.0);
    var o1 = vec2<f32>(0.0);
    var o2 = vec2<f32>(0.0);
    var o3 = vec2<f32>(0.0);

    var m: f32 = -1e30;
    var l: f32 = 0.0;
    let head_base = (p.layer_idx * p.heads + head) * stride_t * (2u * hd2);
    let rounds = (n_keys + 63u) >> 6u;

    for (var r = 0u; r < rounds; r = r + 1u) {
        let j0 = r * 64u + sg * 4u;
        var s4 = vec4<f32>(0.0);
        if (j0 < n_keys) {
            let b0 = head_base + j0 * (2u * hd2);
            let kv0 = unpack2x16float(cross_kv[b0 + p0_idx]);
            let kv1 = unpack2x16float(cross_kv[b0 + p1_idx]);
            var d0 = fma(kv0.x, q0.x, kv0.y * q0.y) + fma(kv1.x, q1.x, kv1.y * q1.y);
            if (has2) { let kv2 = unpack2x16float(cross_kv[b0 + p2_idx]); d0 = fma(kv2.x, q2.x, fma(kv2.y, q2.y, d0)); }
            if (has3) { let kv3 = unpack2x16float(cross_kv[b0 + p3_idx]); d0 = fma(kv3.x, q3.x, fma(kv3.y, q3.y, d0)); }
            s4.x = d0;
        }
        if (j0 + 1u < n_keys) {
            let b1 = head_base + (j0 + 1u) * (2u * hd2);
            let kv0 = unpack2x16float(cross_kv[b1 + p0_idx]);
            let kv1 = unpack2x16float(cross_kv[b1 + p1_idx]);
            var d1 = fma(kv0.x, q0.x, kv0.y * q0.y) + fma(kv1.x, q1.x, kv1.y * q1.y);
            if (has2) { let kv2 = unpack2x16float(cross_kv[b1 + p2_idx]); d1 = fma(kv2.x, q2.x, fma(kv2.y, q2.y, d1)); }
            if (has3) { let kv3 = unpack2x16float(cross_kv[b1 + p3_idx]); d1 = fma(kv3.x, q3.x, fma(kv3.y, q3.y, d1)); }
            s4.y = d1;
        }
        if (j0 + 2u < n_keys) {
            let b2 = head_base + (j0 + 2u) * (2u * hd2);
            let kv0 = unpack2x16float(cross_kv[b2 + p0_idx]);
            let kv1 = unpack2x16float(cross_kv[b2 + p1_idx]);
            var d2 = fma(kv0.x, q0.x, kv0.y * q0.y) + fma(kv1.x, q1.x, kv1.y * q1.y);
            if (has2) { let kv2 = unpack2x16float(cross_kv[b2 + p2_idx]); d2 = fma(kv2.x, q2.x, fma(kv2.y, q2.y, d2)); }
            if (has3) { let kv3 = unpack2x16float(cross_kv[b2 + p3_idx]); d2 = fma(kv3.x, q3.x, fma(kv3.y, q3.y, d2)); }
            s4.z = d2;
        }
        if (j0 + 3u < n_keys) {
            let b3 = head_base + (j0 + 3u) * (2u * hd2);
            let kv0 = unpack2x16float(cross_kv[b3 + p0_idx]);
            let kv1 = unpack2x16float(cross_kv[b3 + p1_idx]);
            var d3 = fma(kv0.x, q0.x, kv0.y * q0.y) + fma(kv1.x, q1.x, kv1.y * q1.y);
            if (has2) { let kv2 = unpack2x16float(cross_kv[b3 + p2_idx]); d3 = fma(kv2.x, q2.x, fma(kv2.y, q2.y, d3)); }
            if (has3) { let kv3 = unpack2x16float(cross_kv[b3 + p3_idx]); d3 = fma(kv3.x, q3.x, fma(kv3.y, q3.y, d3)); }
            s4.w = d3;
        }

        red_s[lid] = s4;
        workgroupBarrier();
        if (lane < 8u) { red_s[lid] = red_s[lid] + red_s[lid + 8u]; }
        workgroupBarrier();
        if (lane < 4u) { red_s[lid] = red_s[lid] + red_s[lid + 4u]; }
        workgroupBarrier();
        if (lane < 2u) { red_s[lid] = red_s[lid] + red_s[lid + 2u]; }
        workgroupBarrier();

        if (j0 < n_keys) {
            let sc = red_s[sg * 16u] + red_s[sg * 16u + 1u];
            let ok1 = (j0 + 1u) < n_keys;
            let ok2 = (j0 + 2u) < n_keys;
            let ok3 = (j0 + 3u) < n_keys;
            var tmax = sc.x;
            if (ok1) { tmax = max(tmax, sc.y); }
            if (ok2) { tmax = max(tmax, sc.z); }
            if (ok3) { tmax = max(tmax, sc.w); }
            let new_m = max(m, tmax);
            let corr = select(exp(m - new_m), 0.0, l == 0.0);
            let p0 = exp(sc.x - new_m);
            let p1 = select(0.0, exp(sc.y - new_m), ok1);
            let p2 = select(0.0, exp(sc.z - new_m), ok2);
            let p3 = select(0.0, exp(sc.w - new_m), ok3);
            l = fma(l, corr, (p0 + p1) + (p2 + p3));
            m = new_m;

            let v0 = head_base + j0 * (2u * hd2) + hd2;
            let s1 = 2u * hd2;
            let s2 = 4u * hd2;
            let s3 = 6u * hd2;
            let vp0 = vec2<f32>(p0);
            let vp1 = vec2<f32>(p1);
            let vp2 = vec2<f32>(p2);
            let vp3 = vec2<f32>(p3);

            o0 = fma(vp0, unpack2x16float(cross_kv[v0 + p0_idx]), o0 * corr);
            if (ok1) { o0 = fma(vp1, unpack2x16float(cross_kv[v0 + s1 + p0_idx]), o0); }
            if (ok2) { o0 = fma(vp2, unpack2x16float(cross_kv[v0 + s2 + p0_idx]), o0); }
            if (ok3) { o0 = fma(vp3, unpack2x16float(cross_kv[v0 + s3 + p0_idx]), o0); }

            o1 = fma(vp0, unpack2x16float(cross_kv[v0 + p1_idx]), o1 * corr);
            if (ok1) { o1 = fma(vp1, unpack2x16float(cross_kv[v0 + s1 + p1_idx]), o1); }
            if (ok2) { o1 = fma(vp2, unpack2x16float(cross_kv[v0 + s2 + p1_idx]), o1); }
            if (ok3) { o1 = fma(vp3, unpack2x16float(cross_kv[v0 + s3 + p1_idx]), o1); }

            if (has2) {
                o2 = fma(vp0, unpack2x16float(cross_kv[v0 + p2_idx]), o2 * corr);
                if (ok1) { o2 = fma(vp1, unpack2x16float(cross_kv[v0 + s1 + p2_idx]), o2); }
                if (ok2) { o2 = fma(vp2, unpack2x16float(cross_kv[v0 + s2 + p2_idx]), o2); }
                if (ok3) { o2 = fma(vp3, unpack2x16float(cross_kv[v0 + s3 + p2_idx]), o2); }
            }
            if (has3) {
                o3 = fma(vp0, unpack2x16float(cross_kv[v0 + p3_idx]), o3 * corr);
                if (ok1) { o3 = fma(vp1, unpack2x16float(cross_kv[v0 + s1 + p3_idx]), o3); }
                if (ok2) { o3 = fma(vp2, unpack2x16float(cross_kv[v0 + s2 + p3_idx]), o3); }
                if (ok3) { o3 = fma(vp3, unpack2x16float(cross_kv[v0 + s3 + p3_idx]), o3); }
            }
        }
        workgroupBarrier();
    }

    // 3. Merge the 16 partial online-softmax accumulators.
    red_o[sg * hd + 2u * p0_idx] = o0.x;
    red_o[sg * hd + 2u * p0_idx + 1u] = o0.y;
    red_o[sg * hd + 2u * p1_idx] = o1.x;
    red_o[sg * hd + 2u * p1_idx + 1u] = o1.y;
    if (has2) {
        red_o[sg * hd + 2u * p2_idx] = o2.x;
        red_o[sg * hd + 2u * p2_idx + 1u] = o2.y;
    }
    if (has3) {
        red_o[sg * hd + 2u * p3_idx] = o3.x;
        red_o[sg * hd + 2u * p3_idx + 1u] = o3.y;
    }
    if (lane == 0u) {
        red_m[sg] = m;
        red_l[sg] = l;
    }
    workgroupBarrier();

    if (lid < hd) {
        var M: f32 = -1e30;
        for (var g = 0u; g < 16u; g = g + 1u) {
            if (red_l[g] > 0.0) {
                M = max(M, red_m[g]);
            }
        }
        var total_l: f32 = 0.0;
        var acc_o: f32 = 0.0;
        for (var g = 0u; g < 16u; g = g + 1u) {
            let lg = red_l[g];
            if (lg > 0.0) {
                let wg = exp(red_m[g] - M);
                total_l = fma(wg, lg, total_l);
                acc_o = fma(wg, red_o[g * hd + lid], acc_o);
            }
        }
        out[head * hd + lid] = select(acc_o / total_l, 0.0, total_l == 0.0);
    }
}
