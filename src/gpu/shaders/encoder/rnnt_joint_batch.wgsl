// The joint network of RNNT for four frames with one state of the decoder. A
// blank does not change that state, so `step_update` takes all blanks up to
// the first token at once, and the weights are read once for the four frames.
// 8 rows of 16 lanes. Workgroup memory: 14.6 KB.
// Dispatch: (ceil(vocab / 8), streams, 1). dh: a multiple of 8, at most 768.

struct Params {
    dh: u32,
    vocab: u32,
    t: u32,
    has_banned: u32,
}

@group(0) @binding(0) var<storage, read> enc_proj: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> dec: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> banned: array<u32>;
@group(0) @binding(5) var<storage, read> state_ctrl: array<u32>;
@group(0) @binding(6) var<storage, read_write> partials: array<u32>;
@group(0) @binding(7) var<uniform> p: Params;

var<workgroup> xs: array<vec4<f32>, 768>;
var<workgroup> red: array<vec4<f32>, 128>;
/// Of each row, for the four frames.
var<workgroup> best_v: array<vec4<f32>, 8>;
var<workgroup> best_i: array<vec4<u32>, 8>;
var<workgroup> wg_frame: u32;

@compute @workgroup_size(128, 1, 1)
fn rnnt_joint_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let stream = wid.y;
    let groups = ((p.vocab + 7u) >> 3u);
    let ctrl = stream * 8u;
    let lid = lid_v.x;
    if (lid == 0u) {
        wg_frame = select(state_ctrl[ctrl + 1u], NONE, state_ctrl[ctrl + 0u] != 0u);
    }
    let frame = workgroupUniformLoad(&wg_frame);
    if (frame == NONE) {
        return;
    }

    let dh4 = p.dh >> 2u;
    for (var i = lid; i < dh4; i = i + 128u) {
        let dv = dec[stream * dh4 + i];
        xs[$u * dh4 + i] = max(enc_proj[min(frame + $u, state_ctrl[ctrl + 7u] - 1u) * dh4 + i] + dv, vec4<f32>(0.0));  //for 0..4
    }
    workgroupBarrier();

    let g = lid >> 4u;
    let lane = lid & 15u;
    let r = wid.x * 8u + g;
    let k8 = p.dh >> 3u;
    var sum = vec4<f32>(0.0);
    if (r < p.vocab) {
        for (var c = lane; c < k8; c = c + 16u) {
            let wv = w[r * k8 + c];
            let at = c * 2u;
            sum[$] = add_half8(sum[$], wv, xs[$u * dh4 + at], xs[$u * dh4 + at + 1u]);  //for 0..4
        }
    }
    red[lid] = sum;
    workgroupBarrier();
    // Fold two levels per barrier, preserving the 8, 4, 2, 1 addition order.
    // Each of the four writers reads a disjoint set of four partials.
    if (lane < 4u) {
        red[lid] = (red[lid] + red[lid + 8u]) + (red[lid + 4u] + red[lid + 12u]);
    }
    workgroupBarrier();

    if (lane == 0u) {
        var takes = r < p.vocab;
        if (takes && p.has_banned != 0u) {
            takes = ((banned[r >> 5u] >> (r & 31u)) & 1u) == 0u;
        }
        best_i[g] = vec4<u32>(select(NONE, r, takes));
        if (takes) {
            best_v[g] = ((red[lid] + red[lid + 2u]) + (red[lid + 1u] + red[lid + 3u])) + bias[r];
        } else {
            best_v[g] = vec4<f32>(0.0);
        }
    }
    workgroupBarrier();

    if (lid < 4u) {
        var v = best_v[0][lid];
        var id = best_i[0][lid];
        for (var j = 1u; j < 8u; j = j + 1u) {
            if (better(best_v[j][lid], best_i[j][lid], v, id)) {
                v = best_v[j][lid];
                id = best_i[j][lid];
            }
        }
        partials[(stream * groups + wid.x) * 8u + 2u * lid] = bitcast<u32>(v);
        partials[(stream * groups + wid.x) * 8u + 2u * lid + 1u] = id;
    }
}
