// FastConformer residual addition and layer norm, one workgroup per row.
// x keeps the updated residual. y starts as the branch and ends normalized.
// Each lane owns the same elements in all three passes. Only the reductions
// exchange values between lanes. Keep the reduction order of layer_norm.
const WG: u32 = 256u;

struct Params {
    rows: u32,
    d: u32,
    eps: f32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> scratch: array<f32, 256>;

fn reduce_sum(lane: u32) -> f32 {
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            scratch[lane] = scratch[lane] + scratch[lane + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    return scratch[0];
}

@compute @workgroup_size(256)
fn residual_norm(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    let lane = lid.x;
    let live = row < p.rows;
    var partial = 0.0;
    if (live) {
        let base = row * p.d;
        for (var i = lane; i < p.d; i = i + WG) {
            let v = x[base + i] + p.scale * y[base + i];
            x[base + i] = v;
            partial = partial + v;
        }
    }
    scratch[lane] = partial;
    let mean = reduce_sum(lane) / f32(p.d);
    workgroupBarrier();

    partial = 0.0;
    if (live) {
        let base = row * p.d;
        for (var i = lane; i < p.d; i = i + WG) {
            let diff = x[base + i] - mean;
            partial = partial + diff * diff;
        }
    }
    scratch[lane] = partial;
    let inv = 1.0 / sqrt(reduce_sum(lane) / f32(p.d) + p.eps);

    if (live) {
        let base = row * p.d;
        for (var i = lane; i < p.d; i = i + WG) {
            let v = x[base + i];
            y[base + i] = (v - mean) * inv * weight[i] + bias[i];
        }
    }
}
