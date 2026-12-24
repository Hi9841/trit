// The joint network of TDT for one frame: ReLU(encoder row + decoder output)
// times the f16 weights, and the best token and the best duration of the 16
// outputs of a workgroup. 8 groups of 16 lanes, each with 2 rows.
// Dispatch: (ceil(joint_n / 16), 1, 1). dh: a multiple of 8, at most 1024.

struct Params {
    dh: u32,
    vocab: u32,
    joint_n: u32,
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

var<workgroup> xs: array<vec4<f32>, 256>;
var<workgroup> red: array<vec2<f32>, 128>;
/// Of each group: the best token and the best duration.
var<workgroup> best_v: array<vec2<f32>, 8>;
var<workgroup> best_i: array<vec2<u32>, 8>;
var<workgroup> wg_done: u32;
var<workgroup> wg_frame: u32;

@compute @workgroup_size(128, 1, 1)
fn tdt_joint_argmax(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (lid == 0u) {
        wg_done = state_ctrl[0];
        wg_frame = state_ctrl[1];
    }
    if (workgroupUniformLoad(&wg_done) != 0u) {
        return;
    }
    let frame = workgroupUniformLoad(&wg_frame);

    let dh4 = p.dh >> 2u;
    for (var i = lid; i < dh4; i = i + 128u) {
        xs[i] = max(enc_proj[frame * dh4 + i] + dec[i], vec4<f32>(0.0));
    }
    workgroupBarrier();

    let g = lid >> 4u;
    let lane = lid & 15u;
    let row = vec2<u32>(0u, 8u) + wid.x * 16u + g;
    let k8 = p.dh >> 3u;
    var sum = vec2<f32>(0.0);
    if (row.x < p.joint_n) {
        for (var c = lane; c < k8; c = c + 16u) {
            let x0 = xs[c * 2u];
            let x1 = xs[c * 2u + 1u];
            sum.x = add_half8(sum.x, w[row.x * k8 + c], x0, x1);
            if (row.y < p.joint_n) { sum.y = add_half8(sum.y, w[row.y * k8 + c], x0, x1); }
        }
    }
    red[lid] = sum;
    workgroupBarrier();
    if (lane < $u) { red[lid] += red[lid + $u]; } workgroupBarrier();  //for 8 4 2

    if (lane == 0u) {
        let total = red[lid] + red[lid + 1u];
        var v = vec2<f32>(0.0);
        var id = vec2<u32>(NONE);
        for (var i = 0u; i < 2u; i = i + 1u) {
            let r = row[i];
            if (r >= p.joint_n) { continue; }
            let score = total[i] + bias[r];
            let kind = select(0u, 1u, r >= p.vocab);
            let at = r - kind * p.vocab;
            if (kind == 0u && p.has_banned != 0u && ((banned[r >> 5u] >> (r & 31u)) & 1u) != 0u) { continue; }
            // FXC (DirectX 12) takes no `v[kind] = score` in a loop.
            if (better(score, at, v[kind], id[kind])) {
                let this_kind = vec2<u32>(0u, 1u) == vec2<u32>(kind);
                v = select(v, vec2<f32>(score), this_kind);
                id = select(id, vec2<u32>(at), this_kind);
            }
        }
        best_v[g] = v;
        best_i[g] = id;
    }
    workgroupBarrier();

    if (lid < 2u) {
        var v = best_v[0][lid];
        var id = best_i[0][lid];
        for (var i = 1u; i < 8u; i = i + 1u) {
            if (better(best_v[i][lid], best_i[i][lid], v, id)) {
                v = best_v[i][lid];
                id = best_i[i][lid];
            }
        }
        // `step_update` takes four pairs. These are the first two.
        partials[wid.x * 8u + 2u * lid] = bitcast<u32>(v);
        partials[wid.x * 8u + 2u * lid + 1u] = id;
    }
}
