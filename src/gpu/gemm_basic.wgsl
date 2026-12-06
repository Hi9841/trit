// Fallback 16x16 tiled GEMM when shared-memory limits reject 64x64.
struct Params { m: u32, n: u32, k: u32, flags: u32 }

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<//W_TYPE//>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> xs: array<f32, TILE * TILE>;
var<workgroup> ws: array<f32, TILE * TILE>;

//LOAD_W//

@compute @workgroup_size(TILE, TILE, 1)
fn gemm(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let row = wid.y * TILE + lid.y;
    let col = wid.x * TILE + lid.x;
    var acc = 0.0;
    let tiles = (p.k + TILE - 1u) / TILE;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let k0 = t * TILE;
        let xcol = k0 + lid.x;
        var xv = 0.0;
        if (row < p.m && xcol < p.k) { xv = x[row * p.k + xcol]; }
        xs[lid.y * TILE + lid.x] = xv;
        let wcol = k0 + lid.y;
        var wv = 0.0;
        if (col < p.n && wcol < p.k) { wv = load_w(col, wcol); }
        ws[lid.x * TILE + lid.y] = wv;
        workgroupBarrier();
        for (var i = 0u; i < TILE; i = i + 1u) { acc += xs[lid.y * TILE + i] * ws[lid.x * TILE + i]; }
        workgroupBarrier();
    }
    if (row < p.m && col < p.n) {
        if ((p.flags & FLAG_BIAS) != 0u) { acc += bias[col]; }
        if ((p.flags & FLAG_RELU) != 0u) { acc = max(acc, 0.0); }
        y[row * p.n + col] = acc;
    }
}
