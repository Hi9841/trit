// FlashAttention (non-causal, v2) for the Whisper / Voxtral / MOSS audio encoder.
// Fixed head dimension hd = 64 (16 vec4<f32>), strided packed qkv [T, 3 * d], output [T, d].
// 2D register tiling (2 query rows x 4 key cols / 8 output floats per thread),
// 128-bit vec4<f32> global/shared loads, stride-17 padded shared layout,
// 4 workgroup barriers per 32-key tile, and 16,128 bytes (< 16 KB) workgroup storage.
//
// Group 0:
//   binding 0  storage read        qkv     [T, 3 * d / 4] vec4<f32>
//   binding 1  storage read_write  out     [T, d / 4] vec4<f32>
//   binding 2  uniform             Params  { t, d, heads, scale }
//
// Entry point: flash_attn
// Workgroup: (64, 1, 1) -> ty = lid / 8 (0..8 -> rows 2*ty, 2*ty+1), tx = lid % 8 (0..8)
// Dispatch: (ceil(T / 16), heads, 1)

const BR: u32 = 16u;
const BC: u32 = 32u;
const HD: u32 = 64u;
const HD4: u32 = 16u;
const STRIDE4: u32 = 17u;
const WG: u32 = 64u;

struct Params {
    t: u32,
    d: u32,
    heads: u32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: Params;

var<workgroup> q_tile: array<vec4<f32>, 272>;
var<workgroup> kv_tile: array<vec4<f32>, 544>;
var<workgroup> s_tile: array<f32, 512>;
var<workgroup> red_max: array<f32, 128>;
var<workgroup> red_sum: array<f32, 128>;

@compute @workgroup_size(64, 1, 1)
fn flash_attn(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let ty = lid / 8u;
    let tx = lid % 8u;
    let rA = ty * 2u;
    let rB = ty * 2u + 1u;
    let qA = wid.x * BR + rA;
    let qB = wid.x * BR + rB;
    let c0 = tx * 2u;
    let c1 = tx * 2u + 1u;
    let j_base = tx * 4u;

    let head = wid.y;
    let d4 = p.d / 4u;
    let qkv_stride4 = 3u * d4;
    let head_off4 = head * HD4;
    let k_off4 = d4 + head_off4;
    let v_off4 = 2u * d4 + head_off4;

    // Cooperative load of Q tile [16][16 vec4], pre-scaled by p.scale (4 vec4/thread).
    let q_baseA = rA * STRIDE4;
    let q_baseB = rB * STRIDE4;
    if (qA < p.t) {
        let q_srcA = qA * qkv_stride4 + head_off4;
        q_tile[q_baseA + c0] = qkv[q_srcA + c0] * p.scale;
        q_tile[q_baseA + c1] = qkv[q_srcA + c1] * p.scale;
    } else {
        q_tile[q_baseA + c0] = vec4<f32>(0.0);
        q_tile[q_baseA + c1] = vec4<f32>(0.0);
    }
    if (qB < p.t) {
        let q_srcB = qB * qkv_stride4 + head_off4;
        q_tile[q_baseB + c0] = qkv[q_srcB + c0] * p.scale;
        q_tile[q_baseB + c1] = qkv[q_srcB + c1] * p.scale;
    } else {
        q_tile[q_baseB + c0] = vec4<f32>(0.0);
        q_tile[q_baseB + c1] = vec4<f32>(0.0);
    }
    workgroupBarrier();

    var oA0 = vec4<f32>(0.0);
    var oA1 = vec4<f32>(0.0);
    var oB0 = vec4<f32>(0.0);
    var oB1 = vec4<f32>(0.0);
    var mA: f32 = 0.0;
    var lA: f32 = 0.0;
    var mB: f32 = 0.0;
    var lB: f32 = 0.0;

    let kr0 = rA;
    let kr1 = rB;
    let kr2 = rA + 16u;
    let kr3 = rB + 16u;
    let kv_dst0 = kr0 * STRIDE4;
    let kv_dst1 = kr1 * STRIDE4;
    let kv_dst2 = kr2 * STRIDE4;
    let kv_dst3 = kr3 * STRIDE4;
    let k_row0 = (j_base + 0u) * STRIDE4;
    let k_row1 = (j_base + 1u) * STRIDE4;
    let k_row2 = (j_base + 2u) * STRIDE4;
    let k_row3 = (j_base + 3u) * STRIDE4;
    let s_baseA = rA * BC + j_base;
    let s_baseB = rB * BC + j_base;
    let s_rowA = rA * BC;
    let s_rowB = rB * BC;
    let red_baseA = rA * 8u;
    let red_baseB = rB * 8u;

    for (var k_tile = 0u; k_tile < p.t; k_tile = k_tile + BC) {
        // (a) Cooperative load of K tile [32][16 vec4] into kv_tile (8 vec4/thread).
        let k_idx0 = k_tile + kr0;
        let k_idx1 = k_tile + kr1;
        let k_idx2 = k_tile + kr2;
        let k_idx3 = k_tile + kr3;
        if (k_idx0 < p.t) {
            let src0 = k_idx0 * qkv_stride4 + k_off4;
            kv_tile[kv_dst0 + c0] = qkv[src0 + c0];
            kv_tile[kv_dst0 + c1] = qkv[src0 + c1];
        } else {
            kv_tile[kv_dst0 + c0] = vec4<f32>(0.0);
            kv_tile[kv_dst0 + c1] = vec4<f32>(0.0);
        }
        if (k_idx1 < p.t) {
            let src1 = k_idx1 * qkv_stride4 + k_off4;
            kv_tile[kv_dst1 + c0] = qkv[src1 + c0];
            kv_tile[kv_dst1 + c1] = qkv[src1 + c1];
        } else {
            kv_tile[kv_dst1 + c0] = vec4<f32>(0.0);
            kv_tile[kv_dst1 + c1] = vec4<f32>(0.0);
        }
        if (k_idx2 < p.t) {
            let src2 = k_idx2 * qkv_stride4 + k_off4;
            kv_tile[kv_dst2 + c0] = qkv[src2 + c0];
            kv_tile[kv_dst2 + c1] = qkv[src2 + c1];
        } else {
            kv_tile[kv_dst2 + c0] = vec4<f32>(0.0);
            kv_tile[kv_dst2 + c1] = vec4<f32>(0.0);
        }
        if (k_idx3 < p.t) {
            let src3 = k_idx3 * qkv_stride4 + k_off4;
            kv_tile[kv_dst3 + c0] = qkv[src3 + c0];
            kv_tile[kv_dst3 + c1] = qkv[src3 + c1];
        } else {
            kv_tile[kv_dst3 + c0] = vec4<f32>(0.0);
            kv_tile[kv_dst3 + c1] = vec4<f32>(0.0);
        }
        workgroupBarrier();

        // (b) 2D register-tiled Q @ K^T (2 rows x 4 cols = 8 scores in registers),
        // then write per-lane local maximum over valid keys into red_max.
        var dA0: f32 = 0.0;
        var dA1: f32 = 0.0;
        var dA2: f32 = 0.0;
        var dA3: f32 = 0.0;
        var dB0: f32 = 0.0;
        var dB1: f32 = 0.0;
        var dB2: f32 = 0.0;
        var dB3: f32 = 0.0;
        for (var k4 = 0u; k4 < HD4; k4 = k4 + 1u) {
            let qa = q_tile[q_baseA + k4];
            let qb = q_tile[q_baseB + k4];
            let k0 = kv_tile[k_row0 + k4];
            let k1 = kv_tile[k_row1 + k4];
            let k2 = kv_tile[k_row2 + k4];
            let k3 = kv_tile[k_row3 + k4];
            dA0 = dA0 + dot(qa, k0);
            dA1 = dA1 + dot(qa, k1);
            dA2 = dA2 + dot(qa, k2);
            dA3 = dA3 + dot(qa, k3);
            dB0 = dB0 + dot(qb, k0);
            dB1 = dB1 + dot(qb, k1);
            dB2 = dB2 + dot(qb, k2);
            dB3 = dB3 + dot(qb, k3);
        }
        if (k_tile + j_base < p.t) {
            var lmaxA = dA0;
            var lmaxB = dB0;
            if (k_tile + j_base + 1u < p.t) {
                lmaxA = max(lmaxA, dA1);
                lmaxB = max(lmaxB, dB1);
            }
            if (k_tile + j_base + 2u < p.t) {
                lmaxA = max(lmaxA, dA2);
                lmaxB = max(lmaxB, dB2);
            }
            if (k_tile + j_base + 3u < p.t) {
                lmaxA = max(lmaxA, dA3);
                lmaxB = max(lmaxB, dB3);
            }
            red_max[red_baseA + tx] = lmaxA;
            red_max[red_baseB + tx] = lmaxB;
        }
        workgroupBarrier();

        // (c) Row max across valid lanes (lane 0 is always valid because k_tile < p.t),
        // online rescale, store P to s_tile and lane sums to red_sum, and load V into kv_tile.
        var tile_maxA = red_max[red_baseA];
        var tile_maxB = red_max[red_baseB];
        for (var other = 1u; other < 8u; other = other + 1u) {
            if (k_tile + other * 4u < p.t) {
                tile_maxA = max(tile_maxA, red_max[red_baseA + other]);
                tile_maxB = max(tile_maxB, red_max[red_baseB + other]);
            }
        }
        var new_mA = tile_maxA;
        var new_mB = tile_maxB;
        var alphaA: f32 = 0.0;
        var alphaB: f32 = 0.0;
        if (k_tile > 0u) {
            new_mA = max(mA, tile_maxA);
            new_mB = max(mB, tile_maxB);
            alphaA = exp(mA - new_mA);
            alphaB = exp(mB - new_mB);
        }
        oA0 = oA0 * alphaA;
        oA1 = oA1 * alphaA;
        lA = lA * alphaA;
        oB0 = oB0 * alphaB;
        oB1 = oB1 * alphaB;
        lB = lB * alphaB;

        var pA0: f32 = 0.0;
        var pA1: f32 = 0.0;
        var pA2: f32 = 0.0;
        var pA3: f32 = 0.0;
        var pB0: f32 = 0.0;
        var pB1: f32 = 0.0;
        var pB2: f32 = 0.0;
        var pB3: f32 = 0.0;
        if (k_tile + j_base + 0u < p.t) {
            pA0 = exp(dA0 - new_mA);
            pB0 = exp(dB0 - new_mB);
        }
        if (k_tile + j_base + 1u < p.t) {
            pA1 = exp(dA1 - new_mA);
            pB1 = exp(dB1 - new_mB);
        }
        if (k_tile + j_base + 2u < p.t) {
            pA2 = exp(dA2 - new_mA);
            pB2 = exp(dB2 - new_mB);
        }
        if (k_tile + j_base + 3u < p.t) {
            pA3 = exp(dA3 - new_mA);
            pB3 = exp(dB3 - new_mB);
        }
        s_tile[s_baseA + 0u] = pA0;
        s_tile[s_baseA + 1u] = pA1;
        s_tile[s_baseA + 2u] = pA2;
        s_tile[s_baseA + 3u] = pA3;
        s_tile[s_baseB + 0u] = pB0;
        s_tile[s_baseB + 1u] = pB1;
        s_tile[s_baseB + 2u] = pB2;
        s_tile[s_baseB + 3u] = pB3;

        red_sum[red_baseA + tx] = pA0 + pA1 + pA2 + pA3;
        red_sum[red_baseB + tx] = pB0 + pB1 + pB2 + pB3;

        if (k_idx0 < p.t) {
            let src0 = k_idx0 * qkv_stride4 + v_off4;
            kv_tile[kv_dst0 + c0] = qkv[src0 + c0];
            kv_tile[kv_dst0 + c1] = qkv[src0 + c1];
        } else {
            kv_tile[kv_dst0 + c0] = vec4<f32>(0.0);
            kv_tile[kv_dst0 + c1] = vec4<f32>(0.0);
        }
        if (k_idx1 < p.t) {
            let src1 = k_idx1 * qkv_stride4 + v_off4;
            kv_tile[kv_dst1 + c0] = qkv[src1 + c0];
            kv_tile[kv_dst1 + c1] = qkv[src1 + c1];
        } else {
            kv_tile[kv_dst1 + c0] = vec4<f32>(0.0);
            kv_tile[kv_dst1 + c1] = vec4<f32>(0.0);
        }
        if (k_idx2 < p.t) {
            let src2 = k_idx2 * qkv_stride4 + v_off4;
            kv_tile[kv_dst2 + c0] = qkv[src2 + c0];
            kv_tile[kv_dst2 + c1] = qkv[src2 + c1];
        } else {
            kv_tile[kv_dst2 + c0] = vec4<f32>(0.0);
            kv_tile[kv_dst2 + c1] = vec4<f32>(0.0);
        }
        if (k_idx3 < p.t) {
            let src3 = k_idx3 * qkv_stride4 + v_off4;
            kv_tile[kv_dst3 + c0] = qkv[src3 + c0];
            kv_tile[kv_dst3 + c1] = qkv[src3 + c1];
        } else {
            kv_tile[kv_dst3 + c0] = vec4<f32>(0.0);
            kv_tile[kv_dst3 + c1] = vec4<f32>(0.0);
        }
        workgroupBarrier();

        // (d) Update lA, lB, mA, mB from red_sum and accumulate P @ V (2 rows x 2 vec4).
        var tile_lA: f32 = 0.0;
        var tile_lB: f32 = 0.0;
        for (var other = 0u; other < 8u; other = other + 1u) {
            tile_lA = tile_lA + red_sum[red_baseA + other];
            tile_lB = tile_lB + red_sum[red_baseB + other];
        }
        lA = lA + tile_lA;
        lB = lB + tile_lB;
        mA = new_mA;
        mB = new_mB;

        for (var j = 0u; j < BC; j = j + 1u) {
            let pA = s_tile[s_rowA + j];
            let pB = s_tile[s_rowB + j];
            let v_row = j * STRIDE4;
            let v0 = kv_tile[v_row + c0];
            let v1 = kv_tile[v_row + c1];
            oA0 = fma(vec4<f32>(pA), v0, oA0);
            oA1 = fma(vec4<f32>(pA), v1, oA1);
            oB0 = fma(vec4<f32>(pB), v0, oB0);
            oB1 = fma(vec4<f32>(pB), v1, oB1);
        }
        workgroupBarrier();
    }

    if (qA < p.t) {
        let invA = 1.0 / lA;
        let out_baseA = qA * d4 + head_off4;
        out[out_baseA + c0] = oA0 * invA;
        out[out_baseA + c1] = oA1 * invA;
    }
    if (qB < p.t) {
        let invB = 1.0 / lB;
        let out_baseB = qB * d4 + head_off4;
        out[out_baseB + c0] = oB0 * invB;
        out[out_baseB + c1] = oB1 * invB;
    }
}
