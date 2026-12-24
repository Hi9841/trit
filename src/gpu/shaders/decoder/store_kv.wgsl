// Puts the keys and values of this step at their place in the packed-f16 cache
// of a layer.
//   binding 0  storage read        qkv    [total_rows, 3 * d] as vec4<f32>
//   binding 1  storage read_write  cache  [max_windows * room * ROWS, 2 * d] as f16 (8 per vec4<u32>)
//   binding 2  storage read        state  4 u32 per active row: (batch_slot, beam_slot, pos, hist_off)
//   binding 3  uniform             { d, heads, room, pad }
// Dispatch: (ceil(2 * d / 8 / 64), total_rows, 1)

const ROWS: u32 = 5u;

struct Params { d: u32, heads: u32, room: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> cache: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> state: array<u32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(64)
fn store_kv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let r = wid.y;
    let i = wid.x * 64u + lane;
    let quads = p.d >> 2u;
    if (i < quads) {
        let batch_slot = state[r * 4u];
        let beam_slot = state[r * 4u + 1u];
        let pos = state[r * 4u + 2u];
        let dst = ((batch_slot * p.room + pos) * ROWS + beam_slot) * quads + i;
        let src = r * 3u * quads + quads + 2u * i;
        let a = qkv[src];
        let b = qkv[src + 1u];
        cache[dst] = vec4<u32>(
            pack2x16float(a.xy),
            pack2x16float(a.zw),
            pack2x16float(b.xy),
            pack2x16float(b.zw),
        );
    }
}
