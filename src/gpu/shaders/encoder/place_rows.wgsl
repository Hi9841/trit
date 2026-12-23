// The input of the first encoder layer: rows of the convolutions, each with the
// embedding of its position. Silent positions share a row (`parts/silence.rs`).
//   binding 0  storage read        x       [frames / 2, d]
//   binding 1  storage read        embed   [positions, d]
//   binding 2  storage read        places  [positions] of { row of x, position }
//   binding 3  storage read_write  y       [t, d]
//   binding 4  uniform             { t, d, pad, pad }
// Dispatch: (t, 1, 1)

struct Params { t: u32, d: u32, _pad0: u32, _pad1: u32 }

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> embed: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> places: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(64)
fn place_rows(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let quads = p.d >> 2u;
    let place = places[wid.x];
    for (var i = lane; i < quads; i = i + 64u) {
        y[wid.x * quads + i] = x[place.x * quads + i] + embed[place.y * quads + i];
    }
}
