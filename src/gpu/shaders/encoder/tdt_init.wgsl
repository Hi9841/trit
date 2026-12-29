// Initialize GPU TDT/RNNT greedy decoder state, zero LSTM h/c, and stage blank input.
// Workgroup: (256, 1, 1). Dispatch: (1, streams, 1).

struct Params {
    t: u32,
    dh: u32,
    n_layers: u32,
    blank: u32,
    start_zero: u32,
    streams: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> embed: array<f32>;
@group(0) @binding(1) var<storage, read_write> h_state: array<f32>;
@group(0) @binding(2) var<storage, read_write> c_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> joined: array<f32>;
@group(0) @binding(4) var<storage, read_write> state_ctrl: array<u32>;
@group(0) @binding(5) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn tdt_init(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let stream = wid.y;
    let ctrl = stream * 8u;
    let tid = lid.x;
    let state_n = p.n_layers * p.dh;
    for (var i = tid; i < state_n; i = i + 256u) {
        h_state[stream * state_n + i] = 0.0;
        c_state[stream * state_n + i] = 0.0;
    }
    let emb_base = p.blank * p.dh;
    for (var c = tid; c < p.dh; c = c + 256u) {
        var v = 0.0;
        if (p.start_zero == 0u) {
            v = embed[emb_base + c];
        }
        joined[stream * 2u * p.dh + c] = v;
        joined[stream * 2u * p.dh + p.dh + c] = 0.0;
    }
    if (tid == 0u) {
        // A batch arrives with absolute start and exclusive end frames.
        let first = select(0u, state_ctrl[ctrl + 1u], p.streams > 1u);
        let end = select(p.t, state_ctrl[ctrl + 7u], p.streams > 1u);
        let done = select(0u, 1u, first == end);
        state_ctrl[ctrl + 0u] = done;
        state_ctrl[ctrl + 1u] = first;
        state_ctrl[ctrl + 2u] = 0u;
        state_ctrl[ctrl + 3u] = 0u;
        state_ctrl[ctrl + 4u] = select(1u, 0u, first == end);
        state_ctrl[ctrl + 5u] = p.blank;
        state_ctrl[ctrl + 6u] = 0u;
        state_ctrl[ctrl + 7u] = end;
    }
}
