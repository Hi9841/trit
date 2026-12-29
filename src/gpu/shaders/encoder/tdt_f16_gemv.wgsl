// y = x * W^T + bias with f16 weights, for the last projection of the TDT and
// RNNT decoder. 8 rows of 16 lanes. Workgroup memory: 516 bytes.
// Dispatch: (ceil(n / 8), streams, 1). Each input has room for 2k values.

struct Params {
    n: u32,
    k: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> state_ctrl: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> red: array<f32, 128>;
var<workgroup> wg_skip: u32;

@compute @workgroup_size(128, 1, 1)
fn tdt_f16_gemv(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let stream = wid.y;
    let ctrl = stream * 8u;
    let lid = lid_v.x;
    if (lid == 0u) {
        // The decoder has ended, or the last step gave no token.
        wg_skip = select(0u, 1u, state_ctrl[ctrl + 0u] != 0u || state_ctrl[ctrl + 4u] == 0u);
    }
    if (workgroupUniformLoad(&wg_skip) != 0u) {
        return;
    }

    // Read the short input directly. Only the reduction needs staging.
    let lane = lid & 15u;
    let row = wid.x * 8u + (lid >> 4u);
    let k8 = p.k >> 3u;
    var sum = 0.0;
    if (row < p.n) {
        for (var c = lane; c < k8; c = c + 16u) {
            sum = add_half8(sum, w[row * k8 + c], x[stream * (p.k >> 1u) + c * 2u], x[stream * (p.k >> 1u) + c * 2u + 1u]);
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
    if (lane == 0u && row < p.n) {
        y[stream * p.n + row] = ((red[lid] + red[lid + 2u]) + (red[lid + 1u] + red[lid + 3u])) + bias[row];
    }
}
