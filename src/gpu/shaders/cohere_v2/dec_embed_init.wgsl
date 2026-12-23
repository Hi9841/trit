// Embeds prompt[0] into dec_x [dec_d] at the start of Cohere V2 decoding.
// Supports both Q8_0 (is_q8 != 0) and F16 packed u32 (is_q8 == 0) tied embedding tables.
// Dispatch: (ceil(dec_d / 256), 1, 1)

struct Params {
    d: u32,
    is_q8: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> embed_codes: array<u32>;
@group(0) @binding(1) var<storage, read> embed_scales: array<f32>;
@group(0) @binding(2) var<storage, read> prompt: array<u32>;
@group(0) @binding(3) var<storage, read_write> dec_x: array<f32>;
@group(0) @binding(4) var<storage, read> st: array<u32>;
@group(0) @binding(5) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn dec_embed_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (st[1] != 0u) {
        return;
    }
    let c = gid.x;
    if (c >= p.d) {
        return;
    }
    let tok = prompt[0];
    if (p.is_q8 != 0u) {
        let word = embed_codes[tok * (p.d >> 2u) + (c >> 2u)];
        let shift = (c & 3u) * 8u;
        let q = f32(extractBits(i32(word), shift, 8u));
        let sc = embed_scales[tok * (p.d >> 5u) + (c >> 5u)];
        dec_x[c] = q * sc;
    } else {
        let pair = unpack2x16float(embed_codes[tok * (p.d >> 1u) + (c >> 1u)]);
        dec_x[c] = select(pair.x, pair.y, (c & 1u) != 0u);
    }
}
