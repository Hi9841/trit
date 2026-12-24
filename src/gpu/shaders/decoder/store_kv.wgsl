// Puts the keys and values of this step at their place in the cache of a layer.
//   binding 0  storage read        qkv    [ROWS, 3 * d]
//   binding 1  storage read_write  cache  [positions * ROWS, 2 * d]
//   binding 2  storage read        state  position of row b at b
//   binding 3  uniform             { d, heads, tokens, pad }
// Dispatch: (ceil(2 * d / 4 / 64), rows, 1)

struct Params { d: u32, heads: u32, tokens: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> cache: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> state: array<u32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(64)
fn store_kv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let b = wid.y;
    let i = wid.x * 64u + lane;
    let quads = p.d >> 2u;
    if (i < 2u * quads) {
        cache[(state[b] * 5u + b) * 2u * quads + i] = qkv[b * 3u * quads + quads + i];
    }
}
