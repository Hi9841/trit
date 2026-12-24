// What the two attentions of a decoder step share: `GROUPS` groups of 16 lanes,
// each with its part of the keys and its own largest score.

var<workgroup> red_o: array<f32, 128u * GROUPS>;
var<workgroup> red_m: array<f32, GROUPS>;
var<workgroup> red_l: array<f32, GROUPS>;

/// The part of a lane in the score of the key at `at`.
fn part(at: u32, pairs: u32, q0: vec2<f32>, q1: vec2<f32>, q2: vec2<f32>, q3: vec2<f32>) -> f32 {
    let k0 = unpack2x16float(keys[at]);
    let k1 = unpack2x16float(keys[at + 16u]);
    var d = fma(k0.x, q0.x, k0.y * q0.y) + fma(k1.x, q1.x, k1.y * q1.y);
    if (pairs > $u) { let k = unpack2x16float(keys[at + 16u * $u]); d = fma(k.x, q$.x, fma(k.y, q$.y, d)); }  //for 2..4
    return d;
}

/// The output of a head from its groups: the largest score of all takes the place
/// of that of each group.
fn merge(lid: u32, out_base: u32) {
    if (lid < p.hd) {
        var M: f32 = -1e30;
        for (var g = 0u; g < GROUPS; g = g + 1u) {
            if (red_l[g] > 0.0) {
                M = max(M, red_m[g]);
            }
        }
        var total_l: f32 = 0.0;
        var acc_o: f32 = 0.0;
        for (var g = 0u; g < GROUPS; g = g + 1u) {
            let lg = red_l[g];
            if (lg > 0.0) {
                let wg = exp(red_m[g] - M);
                total_l = fma(wg, lg, total_l);
                acc_o = fma(wg, red_o[g * p.hd + lid], acc_o);
            }
        }
        out[out_base + lid] = select(acc_o / total_l, 0.0, total_l == 0.0);
    }
}
