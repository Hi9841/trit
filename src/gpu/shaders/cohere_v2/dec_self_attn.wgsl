// Fused single-token GQA decoder self-attention for Cohere V2 (head_dim in {64, 128}).
// Performs Q/K per-head RMSNorm, Halves RoPE at st[0], race-free single-writer KV cache append
// (packed f16 u32 pairs via pack2x16float), and 8-group split-KV online-softmax attention.
// Workgroup storage: 6,208 bytes (< 16 KB).
// Dispatch: (dec_heads, 1, 1)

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
@group(0) @binding(4) var<storage, read_write> k_cache: array<u32>;
@group(0) @binding(5) var<storage, read_write> v_cache: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<storage, read> st: array<u32>;
@group(0) @binding(8) var<uniform> p: Params;

var<workgroup> q_sh: array<f32, 128>;
var<workgroup> k_cur: array<f32, 128>;
var<workgroup> v_cur: array<f32, 128>;
var<workgroup> red_s: array<f32, 128>;
var<workgroup> red_o: array<f32, 1024>;
var<workgroup> red_m: array<f32, 8>;
var<workgroup> red_l: array<f32, 8>;
var<workgroup> wg_done: u32;
var<workgroup> wg_pos: u32;

@compute @workgroup_size(128, 1, 1)
fn dec_self_attn(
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
        wg_pos = st[0];
    }
    if (workgroupUniformLoad(&wg_done) != 0u) {
        return;
    }
    let pos = workgroupUniformLoad(&wg_pos);
    let hd = p.hd;
    let half = hd >> 1u;
    let hd2 = hd >> 1u;
    let group = p.heads / p.kv_heads;
    let kvh = head / group;
    let is_writer = (head % group) == 0u;
    let rope_base = pos * hd;
    let scale = inverseSqrt(f32(hd));

    // 1. Q RMSNorm + Halves RoPE (pre-scaled by 1/sqrt(hd)) -> q_sh
    var qv: f32 = 0.0;
    if (lid < hd) {
        qv = qkv[head * hd + lid];
        q_sh[lid] = qv;
    }
    red_s[lid] = qv * qv;
    workgroupBarrier();
    if (lid < 64u) { red_s[lid] = red_s[lid] + red_s[lid + 64u]; }
    workgroupBarrier();
    if (lid < 32u) { red_s[lid] = red_s[lid] + red_s[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { red_s[lid] = red_s[lid] + red_s[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u) { red_s[lid] = red_s[lid] + red_s[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u) { red_s[lid] = red_s[lid] + red_s[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u) { red_s[lid] = red_s[lid] + red_s[lid + 2u]; }
    workgroupBarrier();
    let inv_q = inverseSqrt((red_s[0] + red_s[1]) / f32(hd) + p.eps);
    if (lid < hd) {
        q_sh[lid] = q_sh[lid] * inv_q * q_norm_w[lid];
    }
    workgroupBarrier();
    if (lid < half) {
        let lo = q_sh[lid];
        let hi = q_sh[lid + half];
        let c = rope_cs[rope_base + lid];
        let s = rope_cs[rope_base + half + lid];
        q_sh[lid] = fma(lo, c, -hi * s) * scale;
        q_sh[lid + half] = fma(hi, c, lo * s) * scale;
    }

    // 2. K RMSNorm + Halves RoPE -> k_cur, and V -> v_cur
    var kv: f32 = 0.0;
    if (lid < hd) {
        kv = qkv[p.qd + kvh * hd + lid];
        k_cur[lid] = kv;
        v_cur[lid] = qkv[p.qd + p.kvd + kvh * hd + lid];
    }
    workgroupBarrier();
    red_s[lid] = kv * kv;
    workgroupBarrier();
    if (lid < 64u) { red_s[lid] = red_s[lid] + red_s[lid + 64u]; }
    workgroupBarrier();
    if (lid < 32u) { red_s[lid] = red_s[lid] + red_s[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { red_s[lid] = red_s[lid] + red_s[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u) { red_s[lid] = red_s[lid] + red_s[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u) { red_s[lid] = red_s[lid] + red_s[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u) { red_s[lid] = red_s[lid] + red_s[lid + 2u]; }
    workgroupBarrier();
    let inv_k = inverseSqrt((red_s[0] + red_s[1]) / f32(hd) + p.eps);
    if (lid < hd) {
        k_cur[lid] = k_cur[lid] * inv_k * k_norm_w[lid];
    }
    workgroupBarrier();
    if (lid < half) {
        let lo = k_cur[lid];
        let hi = k_cur[lid + half];
        let c = rope_cs[rope_base + lid];
        let s = rope_cs[rope_base + half + lid];
        k_cur[lid] = fma(lo, c, -hi * s);
        k_cur[lid + half] = fma(hi, c, lo * s);
    }
    workgroupBarrier();

    // 3. Single-writer append of k_cur / v_cur to packed f16 KV cache at `pos`.
    let cache_head_base = (p.layer_idx * p.kv_heads + kvh) * p.max_len * hd2;
    if (is_writer && lid < hd2) {
        let off = cache_head_base + pos * hd2 + lid;
        k_cache[off] = pack2x16float(vec2<f32>(k_cur[2u * lid], k_cur[2u * lid + 1u]));
        v_cache[off] = pack2x16float(vec2<f32>(v_cur[2u * lid], v_cur[2u * lid + 1u]));
    }

    // 4. 8-group split-KV online softmax over cached keys [0..pos).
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

    let rounds = (pos + 7u) >> 3u;
    for (var r = 0u; r < rounds; r = r + 1u) {
        let j = r * 8u + sg;
        var s_part: f32 = 0.0;
        if (j < pos) {
            let k_off = cache_head_base + j * hd2;
            let kv0 = unpack2x16float(k_cache[k_off + p0_idx]);
            let kv1 = unpack2x16float(k_cache[k_off + p1_idx]);
            s_part = fma(kv0.x, q0.x, kv0.y * q0.y) + fma(kv1.x, q1.x, kv1.y * q1.y);
            if (has2) { let kv2 = unpack2x16float(k_cache[k_off + p2_idx]); s_part = fma(kv2.x, q2.x, fma(kv2.y, q2.y, s_part)); }
            if (has3) { let kv3 = unpack2x16float(k_cache[k_off + p3_idx]); s_part = fma(kv3.x, q3.x, fma(kv3.y, q3.y, s_part)); }
        }
        red_s[lid] = s_part;
        workgroupBarrier();
        if (lane < 8u) { red_s[lid] = red_s[lid] + red_s[lid + 8u]; }
        workgroupBarrier();
        if (lane < 4u) { red_s[lid] = red_s[lid] + red_s[lid + 4u]; }
        workgroupBarrier();
        if (lane < 2u) { red_s[lid] = red_s[lid] + red_s[lid + 2u]; }
        workgroupBarrier();
        if (j < pos) {
            let score = red_s[sg * 16u] + red_s[sg * 16u + 1u];
            let new_m = max(m, score);
            let corr = select(exp(m - new_m), 0.0, l == 0.0);
            let pk = exp(score - new_m);
            let vpk = vec2<f32>(pk);
            l = fma(l, corr, pk);
            m = new_m;
            let v_off = cache_head_base + j * hd2;
            o0 = fma(vpk, unpack2x16float(v_cache[v_off + p0_idx]), o0 * corr);
            o1 = fma(vpk, unpack2x16float(v_cache[v_off + p1_idx]), o1 * corr);
            if (has2) { o2 = fma(vpk, unpack2x16float(v_cache[v_off + p2_idx]), o2 * corr); }
            if (has3) { o3 = fma(vpk, unpack2x16float(v_cache[v_off + p3_idx]), o3 * corr); }
        }
        workgroupBarrier();
    }

    // 5. Current token contribution from k_cur / v_cur (in sg == 0).
    var s_cur: f32 = 0.0;
    if (sg == 0u) {
        let kc0 = vec2<f32>(k_cur[2u * p0_idx], k_cur[2u * p0_idx + 1u]);
        let kc1 = vec2<f32>(k_cur[2u * p1_idx], k_cur[2u * p1_idx + 1u]);
        s_cur = fma(kc0.x, q0.x, kc0.y * q0.y) + fma(kc1.x, q1.x, kc1.y * q1.y);
        if (has2) {
            let kc2 = vec2<f32>(k_cur[2u * p2_idx], k_cur[2u * p2_idx + 1u]);
            s_cur = fma(kc2.x, q2.x, fma(kc2.y, q2.y, s_cur));
        }
        if (has3) {
            let kc3 = vec2<f32>(k_cur[2u * p3_idx], k_cur[2u * p3_idx + 1u]);
            s_cur = fma(kc3.x, q3.x, fma(kc3.y, q3.y, s_cur));
        }
    }
    red_s[lid] = s_cur;
    workgroupBarrier();
    if (lane < 8u) { red_s[lid] = red_s[lid] + red_s[lid + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { red_s[lid] = red_s[lid] + red_s[lid + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { red_s[lid] = red_s[lid] + red_s[lid + 2u]; }
    workgroupBarrier();
    if (sg == 0u) {
        let score = red_s[0] + red_s[1];
        let new_m = max(m, score);
        let corr = select(exp(m - new_m), 0.0, l == 0.0);
        let pk = exp(score - new_m);
        let vpk = vec2<f32>(pk);
        l = fma(l, corr, pk);
        m = new_m;
        o0 = fma(vpk, vec2<f32>(v_cur[2u * p0_idx], v_cur[2u * p0_idx + 1u]), o0 * corr);
        o1 = fma(vpk, vec2<f32>(v_cur[2u * p1_idx], v_cur[2u * p1_idx + 1u]), o1 * corr);
        if (has2) { o2 = fma(vpk, vec2<f32>(v_cur[2u * p2_idx], v_cur[2u * p2_idx + 1u]), o2 * corr); }
        if (has3) { o3 = fma(vpk, vec2<f32>(v_cur[2u * p3_idx], v_cur[2u * p3_idx + 1u]), o3 * corr); }
    }

    // 6. Merge the 8 partial online-softmax accumulators.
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
        for (var g = 0u; g < 8u; g = g + 1u) {
            if (red_l[g] > 0.0) {
                M = max(M, red_m[g]);
            }
        }
        var total_l: f32 = 0.0;
        var acc_o: f32 = 0.0;
        for (var g = 0u; g < 8u; g = g + 1u) {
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
