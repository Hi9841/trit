// Functions of several shaders. `shader_source` in src/gpu/mod.rs puts them
// before each shader that calls one.

const NONE: u32 = 0xffffffffu;

/// `sum` plus eight f16 weights times eight values.
fn add_half8(sum: f32, w: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
    let a = unpack2x16float(w.x);
    let b = unpack2x16float(w.y);
    let c = unpack2x16float(w.z);
    let d = unpack2x16float(w.w);
    var s = fma(a.x, x0.x, fma(a.y, x0.y, sum));
    s = fma(b.x, x0.z, fma(b.y, x0.w, s));
    s = fma(c.x, x1.x, fma(c.y, x1.y, s));
    return fma(d.x, x1.z, fma(d.y, x1.w, s));
}

/// Whether token `i` with score `a` comes before `j` with `b`: a higher score,
/// or the first of two with the same. `NONE` is no token.
fn better(a: f32, i: u32, b: f32, j: u32) -> bool {
    return i != NONE && (j == NONE || a > b || (a == b && i < j));
}

/// `better` for four pairs.
fn better4(a: vec4<f32>, i: vec4<u32>, b: vec4<f32>, j: vec4<u32>) -> vec4<bool> {
    let wins = (a > b) | ((a == b) & (i < j));
    return (i != vec4<u32>(NONE)) & ((j == vec4<u32>(NONE)) | wins);
}
