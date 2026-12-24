// Batched cross-attention for Whisper: head wid.x of active window wid.y.
// Reads each f16 key/value vector ONCE across all row_count (<= 5) beams of the window.
//   binding 0  storage read        q         [total_rows, d] as vec4<f32>
//   binding 1  storage read        cross     [max_windows * stride_pos, 2 * d] as f16 (8 per vec4<u32>)
//   binding 2  storage read        win_meta  8 u32 per active window: (batch_slot, row_start, row_count, positions, counted, counted_end, count_log_bits, pad)
//   binding 3  storage read_write  out       [total_rows, d] as vec4<f32>
//   binding 4  uniform             { d, heads, stride_pos, pad }
// Dispatch: (heads, active_windows, 1). Head size 64.
// Workgroup memory: 1280 + 2048 + 512 + 4096 + 128 + 16 = 8,080 bytes (< 16 KB).

const GROUPS: u32 = 16u;

struct Params { d: u32, heads: u32, stride_pos: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> cross: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> win_meta: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> query: array<vec4<f32>, 80>;
var<workgroup> red_s4: array<vec4<f32>, 128>;
var<workgroup> red_s5: array<f32, 128>;
var<workgroup> red_o: array<vec4<f32>, 256>;
var<workgroup> red_m: array<f32, 16>;
var<workgroup> red_l: array<f32, 16>;
var<workgroup> wg_pos: u32;
var<workgroup> wg_rows: u32;

fn low(v: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)); }
fn high(v: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(v.z), unpack2x16float(v.w)); }

fn merge_beam(
    active: bool,
    lane: u32,
    sg: u32,
    sub: u32,
    dst: u32,
    lo: vec4<f32>,
    hi: vec4<f32>,
    m: f32,
    l: f32,
) {
    if (active) {
        red_o[sg * 16u + 2u * sub] = lo;
        red_o[sg * 16u + 2u * sub + 1u] = hi;
        if (sub == 0u) {
            red_m[sg] = m;
            red_l[sg] = l;
        }
    }
    workgroupBarrier();
    if (active && lane < 16u) {
        var top = -1e30;
        for (var g = 0u; g < GROUPS; g = g + 1u) {
            if (red_l[g] > 0.0) { top = max(top, red_m[g]); }
        }
        var sum = 0.0;
        var acc = vec4<f32>(0.0);
        for (var g = 0u; g < GROUPS; g = g + 1u) {
            let lg = red_l[g];
            if (lg > 0.0) {
                let wg = exp(red_m[g] - top);
                sum = fma(wg, lg, sum);
                acc = fma(vec4<f32>(wg), red_o[g * 16u + lane], acc);
            }
        }
        out[dst + lane] = select(acc / sum, vec4<f32>(0.0), sum == 0.0);
    }
    workgroupBarrier();
}

@compute @workgroup_size(128)
fn cross_attention_batch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let h = wid.x;
    let w = wid.y;
    let mbase = w * 8u;
    let batch_slot = win_meta[mbase];
    let row_start = win_meta[mbase + 1u];
    if (lane == 0u) {
        wg_rows = win_meta[mbase + 2u];
        wg_pos = win_meta[mbase + 3u];
    }
    let row_count = workgroupUniformLoad(&wg_rows);
    let positions = workgroupUniformLoad(&wg_pos);
    let counted = win_meta[mbase + 4u];
    let counted_end = win_meta[mbase + 5u];
    let count_log = bitcast<f32>(win_meta[mbase + 6u]);

    let quads = p.d >> 2u;
    let eights = p.d >> 3u;
    if (lane < row_count * 16u) {
        let b = lane >> 4u;
        let c = lane & 15u;
        query[lane] = q[(row_start + b) * quads + h * 16u + c] * 0.125;
    }
    workgroupBarrier();

    let sg = lane >> 3u;
    let sub = lane & 7u;
    let q0 = 2u * sub;
    let q1 = 2u * sub + 1u;
    var lo$ = vec4<f32>(0.0);  //for 0..5
    var hi$ = vec4<f32>(0.0);  //for 0..5
    var m$ = -1e30;  //for 0..5
    var l$ = 0.0;  //for 0..5

    let win_base = batch_slot * p.stride_pos * 2u * eights;
    let h_off = h * 8u + sub;

    for (var base = 0u; base < positions; base = base + GROUPS) {
        let j = base + sg;
        let ok = j < positions;
        var kl = vec4<f32>(0.0);
        var kh = vec4<f32>(0.0);
        var vl = vec4<f32>(0.0);
        var vh = vec4<f32>(0.0);
        if (ok) {
            let k_at = win_base + j * 2u * eights + h_off;
            let kv = cross[k_at];
            kl = low(kv);
            kh = high(kv);
            let vv = cross[k_at + eights];
            vl = low(vv);
            vh = high(vv);
        }
        red_s4[lane] = vec4<f32>(
            dot(query[q0], kl) + dot(query[q1], kh),
            dot(query[16u + q0], kl) + dot(query[16u + q1], kh),
            dot(query[32u + q0], kl) + dot(query[32u + q1], kh),
            dot(query[48u + q0], kl) + dot(query[48u + q1], kh),
        );
        red_s5[lane] = dot(query[64u + q0], kl) + dot(query[64u + q1], kh);
        workgroupBarrier();
        if (sub < 4u) {
            red_s4[lane] = red_s4[lane] + red_s4[lane + 4u];
            red_s5[lane] = red_s5[lane] + red_s5[lane + 4u];
        }
        workgroupBarrier();
        if (sub < 2u) {
            red_s4[lane] = red_s4[lane] + red_s4[lane + 2u];
            red_s5[lane] = red_s5[lane] + red_s5[lane + 2u];
        }
        workgroupBarrier();
        if (ok) {
            let sg0 = sg * 8u;
            let bias = select(0.0, count_log, j >= counted && j < counted_end);
            let s4 = red_s4[sg0] + red_s4[sg0 + 1u] + vec4<f32>(bias);
            let s5 = red_s5[sg0] + red_s5[sg0 + 1u] + bias;
            { let sc = s4.x; let nm = max(m0, sc); let c = select(exp(m0 - nm), 0.0, l0 == 0.0); let ew = exp(sc - nm); l0 = fma(l0, c, ew); m0 = nm; lo0 = fma(vec4<f32>(ew), vl, lo0 * c); hi0 = fma(vec4<f32>(ew), vh, hi0 * c); }
            { let sc = s4.y; let nm = max(m1, sc); let c = select(exp(m1 - nm), 0.0, l1 == 0.0); let ew = exp(sc - nm); l1 = fma(l1, c, ew); m1 = nm; lo1 = fma(vec4<f32>(ew), vl, lo1 * c); hi1 = fma(vec4<f32>(ew), vh, hi1 * c); }
            { let sc = s4.z; let nm = max(m2, sc); let c = select(exp(m2 - nm), 0.0, l2 == 0.0); let ew = exp(sc - nm); l2 = fma(l2, c, ew); m2 = nm; lo2 = fma(vec4<f32>(ew), vl, lo2 * c); hi2 = fma(vec4<f32>(ew), vh, hi2 * c); }
            { let sc = s4.w; let nm = max(m3, sc); let c = select(exp(m3 - nm), 0.0, l3 == 0.0); let ew = exp(sc - nm); l3 = fma(l3, c, ew); m3 = nm; lo3 = fma(vec4<f32>(ew), vl, lo3 * c); hi3 = fma(vec4<f32>(ew), vh, hi3 * c); }
            { let sc = s5; let nm = max(m4, sc); let c = select(exp(m4 - nm), 0.0, l4 == 0.0); let ew = exp(sc - nm); l4 = fma(l4, c, ew); m4 = nm; lo4 = fma(vec4<f32>(ew), vl, lo4 * c); hi4 = fma(vec4<f32>(ew), vh, hi4 * c); }
        }
        workgroupBarrier();
    }

    merge_beam(row_count > 0u, lane, sg, sub, (row_start + 0u) * quads + h * 16u, lo0, hi0, m0, l0);
    merge_beam(row_count > 1u, lane, sg, sub, (row_start + 1u) * quads + h * 16u, lo1, hi1, m1, l1);
    merge_beam(row_count > 2u, lane, sg, sub, (row_start + 2u) * quads + h * 16u, lo2, hi2, m2, l2);
    merge_beam(row_count > 3u, lane, sg, sub, (row_start + 3u) * quads + h * 16u, lo3, hi3, m3, l3);
    merge_beam(row_count > 4u, lane, sg, sub, (row_start + 4u) * quads + h * 16u, lo4, hi4, m4, l4);
}
