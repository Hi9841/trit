// f32 values to f16, 8 in each vec4<u32>, without the shader-f16 feature.
//   binding 0  storage read        x    [n]
//   binding 1  storage read_write  y    [out_off + n / 8]
//   binding 2  uniform             { n, out_off, pad, pad }
// Dispatch: (ceil(n / 8 / 256), 1, 1)

struct Params { n: u32, out_off: u32, _pad0: u32, _pad1: u32 }

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> y: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256)
fn pack_f16(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < (p.n / 8u)) {
        let a = x[2u * i];
        let b = x[2u * i + 1u];
        y[p.out_off + i] = vec4<u32>(pack2x16float(a.xy), pack2x16float(a.zw), pack2x16float(b.xy), pack2x16float(b.zw));
    }
}
