// Embeds prompt[w, 0] into dec_x[w, dec_d] at the start of batched Cohere V2 decoding.
// Supports both Q8_0 (is_q8 != 0) and F16 packed u32 (is_q8 == 0) tied embedding tables.
// Dispatch: (ceil(dec_d / 256), windows, 1)

struct Params {
    d: u32,
    is_q8: u32,
    prompt_stride: u32,
    state_stride: u32,
}

@group(0) @binding(0) var<storage, read> embed_codes: array<u32>;
@group(0) @binding(1) var<storage, read> embed_scales: array<f32>;
@group(0) @binding(2) var<storage, read> prompt: array<u32>;
@group(0) @binding(3) var<storage, read_write> dec_x: array<f32>;
@group(0) @binding(4) var<storage, read> st: array<u32>;
@group(0) @binding(5) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn dec_embed_init(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let w = wid.y;
    if (st[w * p.state_stride + 1u] != 0u) {
        return;
    }
    let c = wid.x * 256u + lid.x;
    if (c >= p.d) {
        return;
    }
    let tok = prompt[w * p.prompt_stride];
    let dst = w * p.d + c;
    if (p.is_q8 != 0u) {
        let word = embed_codes[tok * (p.d >> 2u) + (c >> 2u)];
        let shift = (c & 3u) * 8u;
        let q = f32(extractBits(i32(word), shift, 8u));
        let sc = embed_scales[tok * (p.d >> 5u) + (c >> 5u)];
        dec_x[dst] = q * sc;
    } else {
        let pair = unpack2x16float(embed_codes[tok * (p.d >> 1u) + (c >> 1u)]);
        dec_x[dst] = select(pair.x, pair.y, (c & 1u) != 0u);
    }
}
