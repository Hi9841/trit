// One LSTM layer of the TDT and RNNT decoder: the four gates over [input, state]
// with f16 weights, the new cell and hidden state, and the input of the next
// layer. 8 units of 16 lanes. Workgroup memory: 10.2 KB.
// Dispatch: (ceil(dh / 8), 1, 1). dh: a multiple of 8, at most 1024.

struct Params {
    dh: u32,
    layer: u32,
    n_layers: u32,
    _p0: u32,
}

@group(0) @binding(0) var<storage, read> joined_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> state_ctrl: array<u32>;
@group(0) @binding(4) var<storage, read_write> h_state: array<f32>;
@group(0) @binding(5) var<storage, read_write> c_state: array<f32>;
@group(0) @binding(6) var<storage, read_write> joined_out: array<f32>;
@group(0) @binding(7) var<uniform> p: Params;

var<workgroup> xs: array<vec4<f32>, 512>;
var<workgroup> red: array<vec4<f32>, 128>;
var<workgroup> wg_skip: u32;

@compute @workgroup_size(128, 1, 1)
fn tdt_lstm_fused(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (lid == 0u) {
        // The decoder has ended, or the last step gave no token.
        wg_skip = select(0u, 1u, state_ctrl[0] != 0u || state_ctrl[4] == 0u);
    }
    if (workgroupUniformLoad(&wg_skip) != 0u) {
        return;
    }

    for (var i = lid; 2u * i < p.dh; i = i + 128u) {
        xs[i] = joined_in[i];
    }
    workgroupBarrier();

    let lane = lid & 15u;
    let u = wid.x * 8u + (lid >> 4u);
    let k8 = p.dh >> 2u;
    var sum = vec4<f32>(0.0);
    if (u < p.dh) {
        for (var c = lane; c < k8; c = c + 16u) {
            let x0 = xs[c * 2u];
            let x1 = xs[c * 2u + 1u];
            sum[$] = add_half8(sum[$], w[($u * p.dh + u) * k8 + c], x0, x1);  //for 0..4
        }
    }
    red[lid] = sum;
    workgroupBarrier();
    if (lane < $u) { red[lid] += red[lid + $u]; } workgroupBarrier();  //for 8 4 2

    if (lane == 0u && u < p.dh) {
        var gate = red[lid] + red[lid + 1u];
        gate[$] += bias[$u * p.dh + u];  //for 0..4
        let input = 1.0 / (1.0 + exp(-gate.x));
        let forget = 1.0 / (1.0 + exp(-gate.y));
        let new_value = tanh(clamp(gate.z, -20.0, 20.0));
        let output = 1.0 / (1.0 + exp(-gate.w));
        let off = p.layer * p.dh + u;
        let c_new = fma(forget, c_state[off], input * new_value);
        let h_new = tanh(clamp(c_new, -20.0, 20.0)) * output;
        c_state[off] = c_new;
        h_state[off] = h_new;
        joined_out[u] = h_new;
        if (p.layer + 1u < p.n_layers) {
            joined_out[p.dh + u] = h_state[(p.layer + 1u) * p.dh + u];
        }
    }
}
