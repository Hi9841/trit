use super::*;
use crate::audio::mel::{self, MelFrontend};
use crate::cpu::activation;
use crate::cpu::fgemm;
use crate::cpu::tensors::{f16_to_f32, f32_to_f16};

fn test_gpu() -> Option<&'static MetalGpu> {
    let require = std::env::var("TRIT_TEST_REQUIRE_GPU").as_deref() == Ok("1");
    match MetalGpu::get() {
        Ok(g) => Some(g),
        Err(err) if require => {
            panic!("TRIT_TEST_REQUIRE_GPU=1 but MetalGpu unavailable: {err}")
        }
        Err(_) => None,
    }
}

fn det_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9E37_79B9);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let u = (x & 0xFFFF) as f32 / 32768.0 - 1.0;
            u * scale
        })
        .collect()
}

fn write_state(buf: &mut MetalBuf, st: &DecState) {
    buf.write_bytes(0, bytemuck::bytes_of(st));
}

fn round_f16(v: &[f32]) -> Vec<f32> {
    v.iter()
        .copied()
        .map(|x| f16_to_f32(f32_to_f16(x)))
        .collect()
}

fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rope_tables(positions: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| theta.powf(-((2 * i) as f32) / head_dim as f32))
        .collect();
    let mut cos_t = vec![0.0f32; positions * half];
    let mut sin_t = vec![0.0f32; positions * half];
    for p in 0..positions {
        let pos = p as f32;
        let row_off = p * half;
        for (i, &freq) in inv_freq.iter().enumerate() {
            let (s, c) = (pos * freq).sin_cos();
            cos_t[row_off + i] = c;
            sin_t[row_off + i] = s;
        }
    }
    (cos_t, sin_t)
}

fn cpu_rmsnorm_slice(src: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = w.len();
    let ss: f32 = src.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / d as f32 + eps).sqrt();
    src.iter().zip(w).map(|(&x, &wt)| x * inv * wt).collect()
}

fn cpu_rope_halves(v: &[f32], cos_row: &[f32], sin_row: &[f32]) -> Vec<f32> {
    let half = v.len() / 2;
    let mut out = vec![0.0f32; v.len()];
    for i in 0..half {
        let a = v[i];
        let b = v[i + half];
        let c = cos_row[i];
        let s = sin_row[i];
        out[i] = a * c - b * s;
        out[i + half] = b * c + a * s;
    }
    out
}

fn pack_cos_sin(cos_t: &[f32], sin_t: &[f32]) -> Vec<[f32; 2]> {
    cos_t.iter().zip(sin_t).map(|(&c, &s)| [c, s]).collect()
}

#[test]
fn param_struct_sizes_match_msl() {
    assert_eq!(std::mem::size_of::<GemmParams>(), 32);
    assert_eq!(std::mem::size_of::<GemvParams>(), 32);
    assert_eq!(std::mem::size_of::<DecState>(), 32);
    assert_eq!(std::mem::align_of::<GemmParams>(), 4);
    assert_eq!(std::mem::align_of::<GemvParams>(), 4);
    assert_eq!(std::mem::align_of::<DecState>(), 4);
}

#[test]
fn tile_heuristics_pick_known_kernels() {
    let shapes = [
        (1, 1, 1),
        (17, 37, 53),
        (38, 768, 4096),
        (48, 1280, 1280),
        (48, 3840, 1280),
        (64, 768, 768),
        (64, 16384, 1280),
        (80, 2304, 768),
        (80, 1280, 3840),
        (96, 3840, 1280),
        (129, 768, 768),
        (160, 2304, 768),
        (200, 2304, 768),
        (160, 768, 2304),
        (200, 768, 2304),
        (160, 2048, 768),
        (200, 2048, 768),
        (160, 8192, 768),
        (256, 2048, 768),
        (400, 3840, 1280),
        (4600, 256, 256),
    ];
    for &(m, n, _k) in &shapes {
        for paired in [false, true] {
            let (tm3, tn3, sg3, name3) = pick_tile_m3(m, n, paired);
            assert!(tm3 > 0 && tn3 > 0 && sg3 > 0);
            assert!(
                COMMON_METAL.contains(&format!("\"{name3}\"")),
                "missing M3 kernel {name3}"
            );
            for is_q8 in [false, true] {
                let (tm4, tn4, sg4, name4) = pick_tile_m4(is_q8, m, n, paired);
                assert!(tm4 > 0 && tn4 > 0 && sg4 > 0);
                assert!(
                    GEMM_M4_METAL.contains(&format!("\"{name4}\"")),
                    "missing M4 kernel {name4} for q8={is_q8} {m}x{n} paired={paired}"
                );
                assert!(
                    !matches!((tm4, tn4, sg4), (16, 32, 4) | (32, 16, 4)),
                    "unsafe residual tile ({tm4},{tn4},{sg4}) for q8={is_q8} {m}x{n}"
                );
            }
        }
    }

    assert_eq!(
        pick_tile_m3(129, 768, false),
        (32, 64, 4, "gemm_m3_32x64_4")
    );
    assert_eq!(pick_tile_m3(129, 64, false), (32, 64, 4, "gemm_m3_32x64_4"));
    assert_eq!(pick_tile_m3(129, 768, true), (64, 32, 4, "gemm_m3_64x32_4"));
}

#[test]
fn packed_int8_tiles_only_read_complete_aligned_i8mm_blocks() {
    let tile = |m, n, k, run_shift, offset, epi| {
        pick_int8_tile(
            GemmParams {
                m,
                n,
                k,
                valid_rows: m,
                scale: 1.0,
                pad: [0; 3],
            },
            Int8Layout {
                group_shift: 7,
                run_shift,
            },
            epi,
            offset,
        )
    };
    let packed = (16, 16, 2, "gemm_m3_int8_packed_16x16_2");
    assert!(ENCODERS_METAL.contains(packed.3));
    for m in [1, 15, 16, 17, 30, 192] {
        for epi in [Epi::Silu, Epi::Residual, Epi::Glu, Epi::Store] {
            assert_eq!(tile(m, 1024, 4096, 3, 16, epi), packed);
        }
    }
    let large = (32, 32, 4, "gemm_m3_int8_packed_32x32_4");
    assert!(ENCODERS_METAL.contains(large.3));
    for epi in [Epi::Float, Epi::Glu] {
        assert_eq!(tile(193, 1024, 4096, 3, 0, epi), large);
    }
    for (m, n, k, run, offset) in [
        (193, 48, 128, 3, 0),
        (193, 32, 120, 3, 0),
        (193, 32, 128, 2, 0),
        (193, 32, 128, 3, 8),
        (30, 24, 128, 3, 0),
        (30, 16, 120, 3, 0),
        (30, 16, 128, 2, 0),
        (30, 16, 128, 0, 0),
        (30, 16, 128, 3, 8),
    ] {
        let selected = tile(m, n, k, run, offset, Epi::Glu);
        assert_ne!(selected, packed);
        assert_ne!(selected, large);
    }
}

#[test]
fn metal_all_shader_libraries_compile() {
    let Some(gpu) = test_gpu() else { return };
    let _guard = crate::gpu::test_lock();
    // common.metal (eager on MetalGpu::get)
    let _ = gpu.pipeline("f32_to_f16", &[], &[]).unwrap();
    let _ = gpu.pipeline("layernorm_rows", &[], &[(1, false)]).unwrap();
    // encoders.metal (compiled in MetalGpu::init)
    let _ = gpu
        .encoder_pipeline("layernorm_rows_f32", &[], &[(1, false)])
        .unwrap();
    // cohere_v2.metal (lazy on first Cohere V2 use; exercises sub_conv0/sub_dw/qk_norm_rope64)
    let _ = gpu.pipeline_cohere("sub_conv0", &[], &[]).unwrap();
    let _ = gpu.pipeline_cohere("sub_dw", &[], &[]).unwrap();
    let _ = gpu.pipeline_cohere("qk_norm_rope64", &[], &[]).unwrap();
}

#[test]
fn compute_enc_drop_without_finish_does_not_abort() {
    let _guard = crate::gpu::test_lock();
    trim_if_init();
    let Some(gpu) = test_gpu() else { return };

    // Uncommitted command buffer whose encoder is dropped without calling `finish()`.
    let cb0 = gpu.command_buffer().unwrap();
    {
        let _enc0 = MetalGpu::compute_encoder(&cb0).unwrap();
    }
    drop(cb0);

    // Committed command buffer whose encoder is dropped without calling `finish()`.
    let count = 16usize;
    let src1 = det_vec(count, 5, 1.0);
    let b_src1 = gpu.upload_pod(&src1, false).unwrap();
    let b_dst1 = gpu.alloc_shared(count * 2, false).unwrap();
    let p_cast = gpu.pipeline("f32_to_f16", &[], &[]).unwrap();
    let n_u32 = count as u32;

    let cb1 = gpu.command_buffer().unwrap();
    {
        let enc1 = MetalGpu::compute_encoder(&cb1).unwrap();
        enc1.setComputePipelineState(&p_cast);
        set_buf(&enc1, &b_src1, 0, 0);
        set_buf(&enc1, &b_dst1, 0, 1);
        set_bytes(&enc1, &n_u32, 2);
        dispatch_tg(&enc1, (1, 1, 1), (32, 1, 1));
    }
    let _ = MetalGpu::commit(cb1).wait().unwrap();

    let mut got1 = vec![0u16; count];
    b_dst1.read_pod(0, &mut got1);
    let want1: Vec<u16> = src1.iter().copied().map(f32_to_f16).collect();
    assert_eq!(got1, want1);

    // Subsequent GPU command after drop + trim_if_init().
    trim_if_init();
    let src2 = det_vec(count, 6, 1.0);
    let b_src2 = gpu.upload_pod(&src2, false).unwrap();
    let b_dst2 = gpu.alloc_shared(count * 2, false).unwrap();
    let cb2 = gpu.command_buffer().unwrap();
    let enc2 = MetalGpu::compute_encoder(&cb2).unwrap();
    enc2.setComputePipelineState(&p_cast);
    set_buf(&enc2, &b_src2, 0, 0);
    set_buf(&enc2, &b_dst2, 0, 1);
    set_bytes(&enc2, &n_u32, 2);
    dispatch_tg(&enc2, (1, 1, 1), (32, 1, 1));
    enc2.finish();
    let _ = MetalGpu::commit(cb2).wait().unwrap();

    let mut got2 = vec![0u16; count];
    b_dst2.read_pod(0, &mut got2);
    let want2: Vec<u16> = src2.iter().copied().map(f32_to_f16).collect();
    assert_eq!(got2, want2);
}

#[test]
fn moonshine_token_steps_do_not_upload_weights() {
    use crate::models::{families::moonshine::Moonshine, files::Files, tiny::Tiny, Family};
    let Some(_) = test_gpu() else { return };
    let _guard = crate::gpu::test_lock();
    let (d, layers) = (32, 2);
    let mut t = Tiny::new();
    let stem = [(d, 127), (2 * d, 7 * d), (d, 6 * d)];
    for (i, (n, k)) in stem.into_iter().enumerate() {
        t.random(format!("model.encoder.conv{}.weight", i + 1), &[n, k], 0.1);
    }
    t.same("model.encoder.groupnorm.weight", d, 1.0);
    t.same("model.encoder.groupnorm.bias", d, 0.0);
    t.same("model.encoder.layer_norm.weight", d, 1.0);
    t.same("model.decoder.norm.weight", d, 1.0);
    t.random("model.decoder.embed_tokens.weight", &[d, d], 0.1);
    t.random("proj_out.weight", &[d, d], 0.1);
    for i in 0..layers {
        let p = format!("model.decoder.layers.{i}");
        for norm in ["input", "post_attention", "final"] {
            t.same(format!("{p}.{norm}_layernorm.weight"), d, 1.0);
        }
        for attn in ["self_attn", "encoder_attn"] {
            for proj in ["q", "k", "v", "o"] {
                t.random(format!("{p}.{attn}.{proj}_proj.weight"), &[d, d], 0.1);
            }
        }
        t.random(format!("{p}.mlp.fc1.weight"), &[2 * d, d], 0.1);
        t.random(format!("{p}.mlp.fc2.weight"), &[d, d], 0.1);
    }
    let dir = t.write("moonshine_metal");
    let vocab: Vec<_> = (0..d).map(|i| i.to_string()).collect();
    let tokenizer = serde_json::json!({"model": {"vocab": vocab}});
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    let config = crate::config::Json::from_value(serde_json::json!({
        "hidden_size": d, "intermediate_size": d, "vocab_size": d,
        "encoder_num_attention_heads": 2, "decoder_num_attention_heads": 2,
        "encoder_num_key_value_heads": 2, "decoder_num_key_value_heads": 2,
        "encoder_num_hidden_layers": 0, "decoder_num_hidden_layers": layers,
        "max_position_embeddings": 8, "decoder_start_token_id": 0, "eos_token_id": 1,
        "tie_word_embeddings": false
    }));
    let files = Files::open(&dir).unwrap();
    let before = weight_bytes();
    let model = crate::cpu::store::in_turn(|| {
        Moonshine::load(&files, &config, crate::Precision::F32, crate::Device::Gpu)
    })
    .unwrap();
    let stem_weights: usize = stem.into_iter().map(|(n, k)| n * k).sum();
    let expected = before + 2 * (stem_weights + layers * 2 * d * d) as u64;
    assert_eq!(weight_bytes(), expected);
    let options = crate::Options {
        beam: 16,
        ..Default::default()
    };
    model.segments(&det_vec(24_000, 87, 0.2), &options);
    assert_eq!(weight_bytes(), expected);
    drop(model);
    assert_eq!(weight_bytes(), before);
}

#[test]
fn moonshine_cross_kv_matches_separate_metal_products() {
    let Some(gpu) = test_gpu() else { return };
    let _guard = crate::gpu::test_lock();
    let (d, heads) = (416, 8);
    let layers: Vec<_> = (0..8)
        .map(|i| {
            let n = 2 * d;
            let w = det_vec(n * d, 41 + i, 0.125);
            if i == 0 {
                return Layer::f32(n, d, &w, Some(&det_vec(n, 42, 0.01))).unwrap();
            }
            let codes: Vec<_> = w.iter().map(|v| (v * 1000.0) as i8).collect();
            let run = if i % 2 == 0 { 3 } else { 0 };
            Layer::int8_packed(n, d, 32, run, &codes, &vec![0.001; n * d / 32], None).unwrap()
        })
        .collect();
    let mats: Vec<_> = layers.iter().map(fastconformer::Mat::from_metal).collect();
    for frames in [67, crate::gpu::MIN_ROWS, 193] {
        let x = det_vec(frames * d, 51, 0.5);
        let expected: Vec<_> = layers
            .iter()
            .map(|l| l.forward(&x, frames, false).unwrap())
            .collect();
        let packed = moonshine::cross_kv(&mats, &x, frames, d, heads).unwrap();
        assert_eq!(packed.len(), layers.len());
        let query = (&x[..d], d);
        let attend = |kv: &crate::layers::HeadMajor| {
            crate::layers::attention_with(query, kv, 1, (d, heads), false)
        };
        for (kv, result) in expected.iter().zip(&packed) {
            let separate = crate::layers::HeadMajor::new(
                (kv, 2 * d),
                (&kv[d..], 2 * d),
                frames,
                (d / heads, heads),
            );
            assert_eq!(&*attend(result), &*attend(&separate));
        }
        let (mut output, bytes) = gpu
            .scratch
            .lock()
            .cross_kv(gpu, &mats, &x, frames, d)
            .unwrap();
        let got = &output.as_mut_slice()[..bytes];
        for (chunk, kv) in got.chunks_exact(frames * 2 * d * 4).zip(&expected) {
            assert_eq!(chunk, bytemuck::cast_slice::<_, u8>(&kv[..]));
        }
    }
}

#[test]
fn metal_f16_layer_matches_cpu_forward_and_gelu_pair() {
    let Some(_) = test_gpu() else { return };
    let _guard = crate::gpu::test_lock();
    for (m, n, k, with_bias, relu) in [
        (17, 37, 53, false, false),
        (17, 37, 53, true, true),
        (65, 70, 64, true, false),
    ] {
        let x = det_vec(m * k, 1, 0.5);
        let w_raw = det_vec(n * k, 2, 0.25);
        let w_bits: Vec<u16> = w_raw.iter().copied().map(f32_to_f16).collect();
        let w_f32: Vec<f32> = w_bits.iter().copied().map(f16_to_f32).collect();
        let x_f16_rt = round_f16(&x);
        let bias = with_bias.then(|| det_vec(n, 3, 0.2));

        let layer = Layer::f16_bits(n, k, &w_bits, bias.as_deref()).unwrap();
        let got = layer.forward(&x, m, relu).unwrap();
        let want = fgemm::matmul_then(&x_f16_rt, m, k, &w_f32, n, bias.as_deref(), relu);
        assert_eq!(got.len(), want.len());
        let max_err = got
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 2e-3,
            "forward ({m}x{n}x{k} bias={with_bias} relu={relu}) max_err={max_err}"
        );
    }

    // Fused GELU pair
    let (m, k, h, n) = (25, 48, 96, 33);
    let x = det_vec(m * k, 10, 0.5);
    let w1_bits: Vec<u16> = det_vec(h * k, 11, 0.2)
        .into_iter()
        .map(f32_to_f16)
        .collect();
    let b1 = det_vec(h, 12, 0.1);
    let w2_bits: Vec<u16> = det_vec(n * h, 13, 0.2)
        .into_iter()
        .map(f32_to_f16)
        .collect();
    let b2 = det_vec(n, 14, 0.1);
    let l1 = Layer::f16_bits(h, k, &w1_bits, Some(&b1)).unwrap();
    let l2 = Layer::f16_bits(n, h, &w2_bits, Some(&b2)).unwrap();
    let got = l1.forward_gelu_pair(&l2, &x, m).unwrap();

    let x_rt = round_f16(&x);
    let w1_f: Vec<f32> = w1_bits.iter().copied().map(f16_to_f32).collect();
    let w2_f: Vec<f32> = w2_bits.iter().copied().map(f16_to_f32).collect();
    let mut mid = fgemm::matmul_then(&x_rt, m, k, &w1_f, h, Some(&b1), false);
    activation::gelu(&mut mid);
    for v in mid.iter_mut() {
        *v = f16_to_f32(f32_to_f16(*v));
    }
    let want = fgemm::matmul_then(&mid, m, h, &w2_f, n, Some(&b2), false);
    let max_err = got
        .iter()
        .zip(want.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 5e-3, "forward_gelu_pair max_err={max_err}");
}

#[test]
fn metal_gemm_paired_swiglu_glu_and_mask_valid() {
    let Some(gpu) = test_gpu() else { return };
    let _guard = crate::gpu::test_lock();
    let sentinel_bit = f32_to_f16(-7.5);
    for (idx, &(m, valid_rows, n, k)) in [(70, 65, 48, 64), (70, 65, 48, 40), (45, 39, 37, 37)]
        .iter()
        .enumerate()
    {
        let seed_base = 100 + idx as u32 * 10;
        let x_bits: Vec<u16> = det_vec(m * k, seed_base, 0.3)
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let w_bits: Vec<u16> = det_vec(2 * n * k, seed_base + 1, 0.25)
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let bias = det_vec(2 * n, seed_base + 2, 0.15);

        let x_f32: Vec<f32> = x_bits.iter().copied().map(f16_to_f32).collect();
        let w_f32: Vec<f32> = w_bits.iter().copied().map(f16_to_f32).collect();
        let ab = fgemm::matmul_then(&x_f32, m, k, &w_f32, 2 * n, Some(&bias), false);

        let b_x = gpu.upload_pod(&x_bits, false).unwrap();
        let b_w = gpu.upload_pod(&w_bits, false).unwrap();
        let b_bias = gpu.upload_pod(&bias, false).unwrap();
        let mut b_out = gpu.alloc_shared(m * n * 2, false).unwrap();

        for epi in [Epi::SwiGlu, Epi::Glu] {
            let sentinel = vec![sentinel_bit; m * n];
            b_out.write_pod(0, &sentinel);

            let cb = gpu.command_buffer().unwrap();
            let enc = MetalGpu::compute_encoder(&cb).unwrap();
            gpu.encode_gemm(
                &enc,
                (&b_x, 0),
                (&b_w, 0),
                Some((&b_bias, 0)),
                (&b_out, 0),
                GemmParams {
                    m: m as i32,
                    n: n as i32,
                    k: k as i32,
                    valid_rows: valid_rows as i32,
                    scale: 1.0,
                    pad: [0; 3],
                },
                epi,
                true,
            )
            .unwrap();
            enc.finish();
            let _ = MetalGpu::commit(cb).wait().unwrap();

            let mut got_bits = vec![0u16; m * n];
            b_out.read_pod(0, &mut got_bits);

            let mut max_err = 0.0f32;
            for (r, (got_row, ab_row)) in got_bits
                .chunks_exact(n)
                .zip(ab.chunks_exact(2 * n))
                .enumerate()
            {
                if r >= valid_rows {
                    for (c, &bits) in got_row.iter().enumerate() {
                        assert_eq!(
                            bits, 0,
                            "paired {epi:?} ({m}x{n}x{k} valid={valid_rows}) masked row {r} col {c} non-zero: {bits:#06x}"
                        );
                    }
                } else {
                    for (c, (&bits, (&a, &b))) in got_row
                        .iter()
                        .zip(ab_row[..n].iter().zip(&ab_row[n..]))
                        .enumerate()
                    {
                        let want = match epi {
                            Epi::SwiGlu => silu_f32(a) * b,
                            Epi::Glu => a * sigmoid_f32(b),
                            _ => unreachable!(),
                        };
                        let err = (f16_to_f32(bits) - want).abs();
                        max_err = max_err.max(err);
                        assert!(
                            err < 5e-3,
                            "paired {epi:?} ({m}x{n}x{k} valid={valid_rows}) r={r} c={c} got={} want={want} err={err}",
                            f16_to_f32(bits)
                        );
                    }
                }
            }
            assert!(
                max_err < 5e-3,
                "paired {epi:?} ({m}x{n}x{k}) max_err={max_err}"
            );
        }
    }
}

#[test]
fn metal_gemm_m4_q8_matches_cpu() {
    let Some(gpu) = test_gpu() else { return };
    if !gpu.has_metal4() {
        return;
    }
    let _guard = crate::gpu::test_lock();
    let (m, n, k) = (37usize, 64usize, 320usize);
    let x_bits: Vec<u16> = det_vec(m * k, 901, 0.3)
        .into_iter()
        .map(f32_to_f16)
        .collect();
    let x_f32: Vec<f32> = x_bits.iter().copied().map(f16_to_f32).collect();
    let codes: Vec<i8> = det_vec(2 * n * k, 902, 110.0)
        .into_iter()
        .map(|v| (v.round() as i32).clamp(-127, 127) as i8)
        .collect();
    let scales: Vec<f32> = det_vec(2 * n, 903, 0.004)
        .into_iter()
        .map(|v| v.abs() + 0.001)
        .collect();
    let bias = det_vec(2 * n, 904, 0.15);
    let mut w_f32 = vec![0.0f32; 2 * n * k];
    for r in 0..2 * n {
        for c in 0..k {
            w_f32[r * k + c] = f32::from(codes[r * k + c]) * scales[r];
        }
    }
    let b_x = gpu.upload_pod(&x_bits, false).unwrap();
    let b_w = gpu
        .upload_pod(bytemuck::cast_slice::<i8, u8>(&codes), false)
        .unwrap();
    let b_s = gpu.upload_pod(&scales, false).unwrap();
    let b_b = gpu.upload_pod(&bias, false).unwrap();
    let b_out_h = gpu.alloc_shared(m * n * 2, false).unwrap();
    let mut b_out_f = gpu.alloc_shared(m * n * 4, false).unwrap();
    let params = GemmParams {
        m: m as i32,
        n: n as i32,
        k: k as i32,
        valid_rows: m as i32,
        scale: 0.5,
        pad: [0; 3],
    };

    // 1. Direct gemm_m4_q8 with paired SwiGLU + bias.
    let p_q8 = gpu
        .pipeline_m4(
            "gemm_m4_q8_16x32_2",
            &[(0, Epi::SwiGlu as i32)],
            &[(1, true), (5, false)],
        )
        .unwrap();
    let cb1 = gpu.command_buffer().unwrap();
    let enc1 = MetalGpu::compute_encoder(&cb1).unwrap();
    enc1.setComputePipelineState(&p_q8);
    set_buf(&enc1, &b_x, 0, 0);
    set_buf(&enc1, &b_w, 0, 1);
    set_buf(&enc1, &b_b, 0, 2);
    set_buf(&enc1, &b_out_h, 0, 3);
    set_bytes(&enc1, &params, 4);
    set_buf(&enc1, &b_s, 0, 5);
    dispatch_tg(&enc1, (n.div_ceil(32), m.div_ceil(16), 1), (64, 1, 1));
    enc1.finish();
    let _ = MetalGpu::commit(cb1).wait().unwrap();
    let mut got_h = vec![0u16; m * n];
    b_out_h.read_pod(0, &mut got_h);
    let ab = fgemm::matmul_then(&x_f32, m, k, &w_f32, 2 * n, Some(&bias), false);
    let want_swi: Vec<f32> = ab
        .chunks_exact(2 * n)
        .flat_map(|row| {
            row[..n]
                .iter()
                .zip(&row[n..])
                .map(|(&a, &b)| silu_f32(a) * b)
        })
        .collect();
    let got_swi: Vec<f32> = got_h.iter().copied().map(f16_to_f32).collect();
    assert_close_metal(&got_swi, &want_swi, 1e-2, "gemm_m4_q8 swiglu");

    // 2. Direct gemm_m4_q8 with Epi::Residual + scale=0.5.
    let res0 = det_vec(m * n, 905, 0.5);
    b_out_f.write_pod(0, &res0);
    let p_res = gpu
        .pipeline_m4(
            "gemm_m4_q8_32x32_4",
            &[(0, Epi::Residual as i32)],
            &[(1, true), (5, false)],
        )
        .unwrap();
    let cb2 = gpu.command_buffer().unwrap();
    let enc2 = MetalGpu::compute_encoder(&cb2).unwrap();
    enc2.setComputePipelineState(&p_res);
    set_buf(&enc2, &b_x, 0, 0);
    set_buf(&enc2, &b_w, 0, 1);
    set_buf(&enc2, &b_b, 0, 2);
    set_buf(&enc2, &b_out_f, 0, 3);
    set_bytes(&enc2, &params, 4);
    set_buf(&enc2, &b_s, 0, 5);
    dispatch_tg(&enc2, (n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1));
    enc2.finish();
    let _ = MetalGpu::commit(cb2).wait().unwrap();
    let mut got_f = vec![0.0f32; m * n];
    b_out_f.read_pod(0, &mut got_f);
    let raw = fgemm::matmul_then(&x_f32, m, k, &w_f32[..n * k], n, Some(&bias[..n]), false);
    let want_res: Vec<f32> = res0
        .iter()
        .zip(raw.iter())
        .map(|(&r, &v)| r + 0.5 * v)
        .collect();
    assert_close_metal(&got_f, &want_res, 5e-3, "gemm_m4_q8 residual");
}

#[test]
fn metal_gemv_formats_and_gating_match_cpu() {
    let Some(gpu) = test_gpu() else { return };
    let _guard = crate::gpu::test_lock();
    let (n, k, m, eps) = (35usize, 64usize, 3usize, 1e-5f32);
    let groups = k / 32;
    let x_f32 = det_vec(m * k, 20, 0.7);
    let norm_w = det_vec(k, 21, 1.0);
    let bias = det_vec(n, 22, 0.25);

    // Compute normalized input on CPU for reference.
    let mut xn = vec![0.0f32; m * k];
    for (row, dst) in x_f32.chunks_exact(k).zip(xn.chunks_exact_mut(k)) {
        let normed = cpu_rmsnorm_slice(row, &norm_w, eps);
        dst.copy_from_slice(&normed);
    }

    // Test native Q4_0 GEMV (m=3, NORM=true, HAS_BIAS=true, GATED=true).
    let mut qs = vec![0u8; n * groups * 16];
    let mut sc_bits = vec![0u16; n * groups];
    let mut w_q4_ref = vec![0.0f32; n * k];
    for r in 0..n {
        for g in 0..groups {
            let s = f32_to_f16(0.05 + 0.01 * ((r + g) % 5) as f32);
            let sf = f16_to_f32(s);
            sc_bits[r * groups + g] = s;
            for j in 0..16 {
                let lo = ((r * 3 + g * 7 + j) % 16) as u8;
                let hi = ((r * 5 + g * 11 + j + 1) % 16) as u8;
                qs[(r * groups + g) * 16 + j] = lo | (hi << 4);
                w_q4_ref[r * k + g * 32 + j] = (lo as f32 - 8.0) * sf;
                w_q4_ref[r * k + g * 32 + j + 16] = (hi as f32 - 8.0) * sf;
            }
        }
    }

    let b_qs = gpu.upload_pod(&qs, false).unwrap();
    let b_sc = gpu.upload_pod(&sc_bits, false).unwrap();
    let b_x = gpu.upload_pod(&x_f32, false).unwrap();
    let b_nw = gpu.upload_pod(&norm_w, false).unwrap();
    let b_bias = gpu.upload_pod(&bias, false).unwrap();
    let mut b_out = gpu.alloc_shared(m * n * 4, false).unwrap();
    let mut b_state = gpu
        .alloc_shared(std::mem::size_of::<DecState>(), false)
        .unwrap();
    let st_active = DecState {
        pos: 0,
        done: 0,
        prompt_len: 1,
        max_len: 16,
        eos: 2,
        pad: [0; 3],
    };
    write_state(&mut b_state, &st_active);

    let pipe_m = gpu
        .pipeline_cohere(
            "gemv_q4_0_r1_rows",
            &[(0, Epi::Float as i32)],
            &[(1, true), (2, true), (4, true)],
        )
        .unwrap();
    let cb = gpu.command_buffer().unwrap();
    let enc = MetalGpu::compute_encoder(&cb).unwrap();
    enc.setComputePipelineState(&pipe_m);
    set_buf(&enc, &b_qs, 0, 0);
    set_buf(&enc, &b_x, 0, 1);
    set_buf(&enc, &b_sc, 0, 2);
    set_buf(&enc, &b_out, 0, 3);
    let gp = GemvParams {
        n: n as i32,
        k: k as i32,
        m: m as i32,
        scale: 1.0,
        eps,
        pad: [0; 3],
    };
    set_bytes(&enc, &gp, 4);
    set_buf(&enc, &b_state, 0, 5);
    set_buf(&enc, &b_nw, 0, 6);
    set_buf(&enc, &b_bias, 0, 7);
    set_tg_mem(&enc, 16, 0);
    dispatch_tg(&enc, (n.div_ceil(8), 1, 1), (256, 1, 1));
    enc.finish();
    let _ = MetalGpu::commit(cb).wait().unwrap();

    let mut got = vec![0.0f32; m * n];
    b_out.read_pod(0, &mut got);
    let want = fgemm::matmul_then(&xn, m, k, &w_q4_ref, n, Some(&bias), false);
    let max_err = got
        .iter()
        .zip(want.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-3, "gemv_q4_0 max_err={max_err}");

    // Verify GATED=true skips writing when done != 0.
    let sentinel = vec![-123.5f32; m * n];
    b_out.write_pod(0, &sentinel);
    write_state(
        &mut b_state,
        &DecState {
            done: 1,
            ..st_active
        },
    );
    let cb2 = gpu.command_buffer().unwrap();
    let enc2 = MetalGpu::compute_encoder(&cb2).unwrap();
    enc2.setComputePipelineState(&pipe_m);
    set_buf(&enc2, &b_qs, 0, 0);
    set_buf(&enc2, &b_x, 0, 1);
    set_buf(&enc2, &b_sc, 0, 2);
    set_buf(&enc2, &b_out, 0, 3);
    set_bytes(&enc2, &gp, 4);
    set_buf(&enc2, &b_state, 0, 5);
    set_buf(&enc2, &b_nw, 0, 6);
    set_buf(&enc2, &b_bias, 0, 7);
    set_tg_mem(&enc2, 16, 0);
    dispatch_tg(&enc2, (n.div_ceil(8), 1, 1), (256, 1, 1));
    enc2.finish();
    let _ = MetalGpu::commit(cb2).wait().unwrap();
    b_out.read_pod(0, &mut got);
    assert_eq!(got, sentinel, "GATED gemv modified output when done=1");

    // Test native Q8_0 GEMV (m=1, r4).
    let mut codes = vec![0i8; n * k];
    let mut w_q8_ref = vec![0.0f32; n * k];
    for r in 0..n {
        for g in 0..groups {
            let sf = f16_to_f32(sc_bits[r * groups + g]);
            for j in 0..32 {
                let q = (((r * 13 + g * 17 + j * 5) % 251) as i32 - 125) as i8;
                codes[r * k + g * 32 + j] = q;
                w_q8_ref[r * k + g * 32 + j] = f32::from(q) * sf;
            }
        }
    }
    let b_codes = gpu.upload_pod(&codes, false).unwrap();
    write_state(&mut b_state, &st_active);
    let pipe_q8 = gpu
        .pipeline_cohere(
            "gemv_q8_0_r4",
            &[(0, Epi::Float as i32)],
            &[(1, false), (2, true), (4, true)],
        )
        .unwrap();
    let cb3 = gpu.command_buffer().unwrap();
    let enc3 = MetalGpu::compute_encoder(&cb3).unwrap();
    enc3.setComputePipelineState(&pipe_q8);
    set_buf(&enc3, &b_codes, 0, 0);
    set_buf(&enc3, &b_x, 0, 1);
    set_buf(&enc3, &b_sc, 0, 2);
    set_buf(&enc3, &b_out, 0, 3);
    let gp1 = GemvParams { m: 1, ..gp };
    set_bytes(&enc3, &gp1, 4);
    set_buf(&enc3, &b_state, 0, 5);
    set_buf(&enc3, &b_nw, 0, 6);
    set_buf(&enc3, gpu.dummy(), 0, 7);
    dispatch_tg(&enc3, (n.div_ceil(32), 1, 1), (256, 1, 1));
    enc3.finish();
    let _ = MetalGpu::commit(cb3).wait().unwrap();
    let mut got1 = vec![0.0f32; n];
    b_out.read_pod(0, &mut got1);
    let want1 = fgemm::matmul_then(&xn[..k], 1, k, &w_q8_ref, n, None, false);
    let max_err_q8 = got1
        .iter()
        .zip(want1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err_q8 < 2e-3, "gemv_q8_0 max_err={max_err_q8}");

    // Test on-GPU quantize_rows_q4_affine + gemv_q4_affine_r1 and quantize_rows_q8_row + gemv_q8_row_r2.
    let w_src = det_vec(n * k, 30, 0.4);
    let w_bits: Vec<u16> = w_src.iter().copied().map(f32_to_f16).collect();
    let b_wsrc = gpu.upload_pod(&w_bits, false).unwrap();
    let b_q4 = gpu.alloc_shared(n * k / 2, false).unwrap();
    let b_sm = gpu.alloc_shared(n * groups * 4, false).unwrap();
    let b_q8 = gpu.alloc_shared(n * k, false).unwrap();
    let b_rs = gpu.alloc_shared(n * 4, false).unwrap();
    let p_qq4 = gpu
        .pipeline_cohere("quantize_rows_q4_affine", &[], &[])
        .unwrap();
    let p_qq8 = gpu
        .pipeline_cohere("quantize_rows_q8_row", &[], &[])
        .unwrap();
    let p_gq4 = gpu
        .pipeline_cohere(
            "gemv_q4_affine_r1",
            &[(0, Epi::Float as i32)],
            &[(1, false), (2, false), (4, true)],
        )
        .unwrap();
    let p_gq8 = gpu
        .pipeline_cohere(
            "gemv_q8_row_r2",
            &[(0, Epi::Float as i32)],
            &[(1, false), (2, false), (4, true)],
        )
        .unwrap();

    let cb4 = gpu.command_buffer().unwrap();
    let enc4 = MetalGpu::compute_encoder(&cb4).unwrap();
    let nk = [n as i32, k as i32];
    enc4.setComputePipelineState(&p_qq4);
    set_buf(&enc4, &b_wsrc, 0, 0);
    set_buf(&enc4, &b_q4, 0, 1);
    set_buf(&enc4, &b_sm, 0, 2);
    set_bytes(&enc4, &nk, 3);
    dispatch_tg(&enc4, (groups.div_ceil(32), n.div_ceil(8), 1), (32, 8, 1));
    enc4.setComputePipelineState(&p_qq8);
    set_buf(&enc4, &b_wsrc, 0, 0);
    set_buf(&enc4, &b_q8, 0, 1);
    set_buf(&enc4, &b_rs, 0, 2);
    let k_i32 = k as i32;
    set_bytes(&enc4, &k_i32, 3);
    dispatch_tg(&enc4, (n, 1, 1), (256, 1, 1));
    enc4.setComputePipelineState(&p_gq8);
    set_buf(&enc4, &b_q8, 0, 0);
    set_buf(&enc4, &b_x, 0, 1);
    set_buf(&enc4, &b_rs, 0, 2);
    set_buf(&enc4, &b_out, 0, 3);
    set_bytes(&enc4, &gp1, 4);
    set_buf(&enc4, &b_state, 0, 5);
    set_buf(&enc4, &b_nw, 0, 6);
    set_buf(&enc4, gpu.dummy(), 0, 7);
    dispatch_tg(&enc4, (n.div_ceil(16), 1, 1), (256, 1, 1));
    enc4.finish();
    let _ = MetalGpu::commit(cb4).wait().unwrap();

    let want_src = fgemm::matmul_then(&xn[..k], 1, k, &w_src, n, None, false);
    b_out.read_pod(0, &mut got1);
    let err_q8r = got1
        .iter()
        .zip(want_src.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_q8r < 0.05, "quantize+gemv_q8_row err={err_q8r}");

    let cb5 = gpu.command_buffer().unwrap();
    let enc5 = MetalGpu::compute_encoder(&cb5).unwrap();
    enc5.setComputePipelineState(&p_gq4);
    set_buf(&enc5, &b_q4, 0, 0);
    set_buf(&enc5, &b_x, 0, 1);
    set_buf(&enc5, &b_sm, 0, 2);
    set_buf(&enc5, &b_out, 0, 3);
    set_bytes(&enc5, &gp1, 4);
    set_buf(&enc5, &b_state, 0, 5);
    set_buf(&enc5, &b_nw, 0, 6);
    set_buf(&enc5, gpu.dummy(), 0, 7);
    set_tg_mem(&enc5, 16, 0);
    dispatch_tg(&enc5, (n.div_ceil(8), 1, 1), (256, 1, 1));
    enc5.finish();
    let _ = MetalGpu::commit(cb5).wait().unwrap();
    b_out.read_pod(0, &mut got1);
    let err_q4a = got1
        .iter()
        .zip(want_src.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_q4a < 0.25, "quantize+gemv_q4_affine err={err_q4a}");

    // Verify Q4 TG_CACHE=true + LANES=8 + G_CONST + EPI_ARGMAX + SKIP_INV.
    let tg_bytes = (17 * groups + 24) * 4;
    let p_gq4_l8 = gpu
        .pipeline_cohere(
            "gemv_q4_affine_l8_r1",
            &[(0, Epi::Float as i32), (8, groups as i32)],
            &[(1, false), (2, false), (4, true), (6, true), (7, false)],
        )
        .unwrap();
    let cb6 = gpu.command_buffer().unwrap();
    let enc6 = MetalGpu::compute_encoder(&cb6).unwrap();
    enc6.setComputePipelineState(&p_gq4_l8);
    set_buf(&enc6, &b_q4, 0, 0);
    set_buf(&enc6, &b_x, 0, 1);
    set_buf(&enc6, &b_sm, 0, 2);
    set_buf(&enc6, &b_out, 0, 3);
    set_bytes(&enc6, &gp1, 4);
    set_buf(&enc6, &b_state, 0, 5);
    set_buf(&enc6, &b_nw, 0, 6);
    set_buf(&enc6, gpu.dummy(), 0, 7);
    set_tg_mem(&enc6, tg_bytes, 0);
    dispatch_tg(&enc6, (n.div_ceil(16), 1, 1), (128, 1, 1));
    enc6.finish();
    let _ = MetalGpu::commit(cb6).wait().unwrap();
    let mut got_l8 = vec![0.0f32; n];
    b_out.read_pod(0, &mut got_l8);
    let diff_l8 = got1
        .iter()
        .zip(&got_l8)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff_l8 < 5e-3, "q4 l8 tg_cache diff={diff_l8}");

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct ArgmaxPair {
        val: f32,
        idx: i32,
    }
    let p_arg = gpu
        .pipeline_cohere(
            "gemv_q4_affine_r2",
            &[(0, Epi::Argmax as i32), (8, groups as i32)],
            &[(1, false), (2, false), (4, true), (6, true), (7, true)],
        )
        .unwrap();
    let num_tgs = n.div_ceil(16);
    let b_pairs = gpu.alloc_shared(num_tgs * 8, false).unwrap();
    let cb7 = gpu.command_buffer().unwrap();
    let enc7 = MetalGpu::compute_encoder(&cb7).unwrap();
    enc7.setComputePipelineState(&p_arg);
    set_buf(&enc7, &b_q4, 0, 0);
    set_buf(&enc7, &b_x, 0, 1);
    set_buf(&enc7, &b_sm, 0, 2);
    set_buf(&enc7, &b_pairs, 0, 3);
    set_bytes(&enc7, &gp1, 4);
    set_buf(&enc7, &b_state, 0, 5);
    set_buf(&enc7, &b_nw, 0, 6);
    set_buf(&enc7, gpu.dummy(), 0, 7);
    set_tg_mem(&enc7, tg_bytes, 0);
    dispatch_tg(&enc7, (num_tgs, 1, 1), (256, 1, 1));
    enc7.finish();
    let _ = MetalGpu::commit(cb7).wait().unwrap();
    let mut pairs = vec![ArgmaxPair { val: 0.0, idx: -1 }; num_tgs];
    b_pairs.read_pod(0, &mut pairs);
    let best_gpu = pairs
        .iter()
        .filter(|p| p.idx < n as i32)
        .max_by(|a, b| a.val.total_cmp(&b.val).then_with(|| b.idx.cmp(&a.idx)))
        .unwrap()
        .idx as usize;
    let best_ref = got1
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap()
        .0;
    assert_eq!(best_gpu, best_ref, "EPI_ARGMAX SKIP_INV mismatch");
}

#[test]
fn metal_gemv_large_k_swiglu_residual_and_unnormed() {
    let Some(gpu) = test_gpu() else { return };
    let _guard = crate::gpu::test_lock();
    let n = 37usize;
    let eps = 1e-5f32;
    let st_active = DecState {
        pos: 0,
        done: 0,
        prompt_len: 1,
        max_len: 16,
        eos: 2,
        pad: [0; 3],
    };
    let b_state = gpu
        .upload_pod(std::slice::from_ref(&st_active), false)
        .unwrap();

    for (idx, &k) in [1024usize, 1536usize].iter().enumerate() {
        let seed_base = 50 + idx as u32 * 20;
        let groups = k / 32;
        let x_f32 = det_vec(k, seed_base, 0.5);
        let x_h_bits: Vec<u16> = det_vec(k, seed_base + 1, 0.25)
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let x_h_rt: Vec<f32> = x_h_bits.iter().copied().map(f16_to_f32).collect();
        let norm_w = det_vec(k, seed_base + 2, 0.4);
        let xn = cpu_rmsnorm_slice(&x_f32, &norm_w, eps);
        let bias = det_vec(2 * n, seed_base + 3, 0.15);
        let res0 = det_vec(n, seed_base + 4, 0.5);

        // Paired [2 * N, K] Q8_0 and Q8Row weights with small scales to keep dot products well inside f16.
        let mut q8_0_codes = vec![0i8; 2 * n * k];
        let mut q8_0_scales = vec![0u16; 2 * n * groups];
        let mut w_q8_0_ref = vec![0.0f32; 2 * n * k];
        for r in 0..2 * n {
            for g in 0..groups {
                let s = f32_to_f16(0.0006 + 0.0001 * ((r + g) % 5) as f32);
                let sf = f16_to_f32(s);
                q8_0_scales[r * groups + g] = s;
                for j in 0..32 {
                    let q = (((r * 13 + g * 17 + j * 5 + idx * 3) % 251) as i32 - 125) as i8;
                    q8_0_codes[r * k + g * 32 + j] = q;
                    w_q8_0_ref[r * k + g * 32 + j] = f32::from(q) * sf;
                }
            }
        }

        let mut q8_row_codes = vec![0i8; 2 * n * k];
        let mut q8_row_scales = vec![0.0f32; 2 * n];
        let mut w_q8_row_ref = vec![0.0f32; 2 * n * k];
        for r in 0..2 * n {
            let sf = 0.0006 + 0.0001 * (r % 7) as f32;
            q8_row_scales[r] = sf;
            for j in 0..k {
                let q = (((r * 19 + j * 7 + idx * 11) % 251) as i32 - 125) as i8;
                q8_row_codes[r * k + j] = q;
                w_q8_row_ref[r * k + j] = f32::from(q) * sf;
            }
        }

        let b_xf = gpu.upload_pod(&x_f32, false).unwrap();
        let b_xh = gpu.upload_pod(&x_h_bits, false).unwrap();
        let b_nw = gpu.upload_pod(&norm_w, false).unwrap();
        let b_bias = gpu.upload_pod(&bias, false).unwrap();
        let b_q8_0_c = gpu.upload_pod(&q8_0_codes, false).unwrap();
        let b_q8_0_s = gpu.upload_pod(&q8_0_scales, false).unwrap();
        let b_q8_row_c = gpu.upload_pod(&q8_row_codes, false).unwrap();
        let b_q8_row_s = gpu.upload_pod(&q8_row_scales, false).unwrap();
        let b_out_h = gpu.alloc_shared(n * 2, false).unwrap();
        let mut b_out_f = gpu.alloc_shared(n * 4, false).unwrap();

        let gp = GemvParams {
            n: n as i32,
            k: k as i32,
            m: 1,
            scale: 0.5,
            eps,
            pad: [0; 3],
        };
        let grid_x = n.div_ceil(16);

        for (name, b_w, b_s, w_ref) in [
            ("gemv_q8_0_r2", &b_q8_0_c, &b_q8_0_s, &w_q8_0_ref),
            ("gemv_q8_row_r2", &b_q8_row_c, &b_q8_row_s, &w_q8_row_ref),
        ] {
            // 1. Epi::SwiGlu paired with NORM = true, HAS_BIAS = true.
            let p_swi = gpu
                .pipeline_cohere(
                    name,
                    &[(0, Epi::SwiGlu as i32)],
                    &[(1, true), (2, true), (4, true)],
                )
                .unwrap();
            let cb1 = gpu.command_buffer().unwrap();
            let enc1 = MetalGpu::compute_encoder(&cb1).unwrap();
            enc1.setComputePipelineState(&p_swi);
            set_buf(&enc1, b_w, 0, 0);
            set_buf(&enc1, &b_xf, 0, 1);
            set_buf(&enc1, b_s, 0, 2);
            set_buf(&enc1, &b_out_h, 0, 3);
            set_bytes(&enc1, &gp, 4);
            set_buf(&enc1, &b_state, 0, 5);
            set_buf(&enc1, &b_nw, 0, 6);
            set_buf(&enc1, &b_bias, 0, 7);
            dispatch_tg(&enc1, (grid_x, 1, 1), (256, 1, 1));
            enc1.finish();
            let _ = MetalGpu::commit(cb1).wait().unwrap();

            let mut got_h = vec![0u16; n];
            b_out_h.read_pod(0, &mut got_h);
            let ab = fgemm::matmul_then(&xn, 1, k, w_ref, 2 * n, Some(&bias), false);
            let max_swi_err = got_h
                .iter()
                .zip(ab[..n].iter().zip(&ab[n..]))
                .map(|(&bits, (&a, &b))| (f16_to_f32(bits) - silu_f32(a) * b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_swi_err < 5e-3,
                "{name} SwiGlu k={k} max_err={max_swi_err}"
            );

            // 2. Epi::Residual with scale = 0.5 and NORM = false using half input.
            b_out_f.write_pod(0, &res0);
            let p_res = gpu
                .pipeline_cohere(
                    name,
                    &[(0, Epi::Residual as i32)],
                    &[(1, false), (2, true), (4, false)],
                )
                .unwrap();
            let cb2 = gpu.command_buffer().unwrap();
            let enc2 = MetalGpu::compute_encoder(&cb2).unwrap();
            enc2.setComputePipelineState(&p_res);
            set_buf(&enc2, b_w, 0, 0);
            set_buf(&enc2, &b_xh, 0, 1);
            set_buf(&enc2, b_s, 0, 2);
            set_buf(&enc2, &b_out_f, 0, 3);
            set_bytes(&enc2, &gp, 4);
            set_buf(&enc2, &b_state, 0, 5);
            set_buf(&enc2, gpu.dummy(), 0, 6);
            set_buf(&enc2, gpu.dummy(), 0, 7);
            dispatch_tg(&enc2, (grid_x, 1, 1), (256, 1, 1));
            enc2.finish();
            let _ = MetalGpu::commit(cb2).wait().unwrap();

            let mut got_f = vec![0.0f32; n];
            b_out_f.read_pod(0, &mut got_f);
            let dot = fgemm::matmul_then(&x_h_rt, 1, k, &w_ref[..n * k], n, None, false);
            let max_res_err = got_f
                .iter()
                .zip(res0.iter().zip(dot.iter()))
                .map(|(&g, (&r0, &dv))| (g - (r0 + 0.5 * dv)).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_res_err < 2e-3,
                "{name} Residual k={k} max_err={max_res_err}"
            );
        }
    }
}

#[test]
fn metal_rmsnorm_dec_next_tie_break_and_mel_match_cpu() {
    let Some(gpu) = test_gpu() else { return };
    let _guard = crate::gpu::test_lock();

    // 1. rmsnorm_rows (256-thread general + 64-thread single-read D=768) and rmsnorm_rows1280 (D=1280).
    let p_rms = gpu.pipeline_cohere("rmsnorm_rows", &[], &[]).unwrap();
    let p_rms1280 = gpu.pipeline_cohere("rmsnorm_rows1280", &[], &[]).unwrap();
    for (idx, &(rows, d, eps, tpg, use_1280)) in [
        (7usize, 192usize, 1e-5f32, 256usize, false),
        (9, 197, 1e-5, 256, false),
        (5, 768, 2.441_406_3e-10, 64, false),
        (4, 1280, 1e-5, 64, true),
    ]
    .iter()
    .enumerate()
    {
        let x = det_vec(rows * d, 200 + idx as u32 * 2, 0.8);
        let w = det_vec(d, 201 + idx as u32 * 2, 1.2);
        let b_x = gpu.upload_pod(&x, false).unwrap();
        let b_w = gpu.upload_pod(&w, false).unwrap();
        let b_y = gpu.alloc_shared(rows * d * 2, false).unwrap();
        let np = NormParams { d: d as i32, eps };

        let cb_r = gpu.command_buffer().unwrap();
        let enc_r = MetalGpu::compute_encoder(&cb_r).unwrap();
        enc_r.setComputePipelineState(if use_1280 { &p_rms1280 } else { &p_rms });
        set_buf(&enc_r, &b_x, 0, 0);
        set_buf(&enc_r, &b_w, 0, 1);
        set_buf(&enc_r, &b_y, 0, 2);
        set_bytes(&enc_r, &np, 3);
        dispatch_tg(&enc_r, (rows, 1, 1), (tpg, 1, 1));
        enc_r.finish();
        let _ = MetalGpu::commit(cb_r).wait().unwrap();

        let mut got_bits = vec![0u16; rows * d];
        b_y.read_pod(0, &mut got_bits);
        let mut max_err = 0.0f32;
        for (row_x, row_bits) in x.chunks_exact(d).zip(got_bits.chunks_exact(d)) {
            let want = cpu_rmsnorm_slice(row_x, &w, eps);
            for (&bits, &wt) in row_bits.iter().zip(&want) {
                max_err = max_err.max((f16_to_f32(bits) - wt).abs());
            }
        }
        assert!(
            max_err < 2e-3,
            "rmsnorm_rows ({rows}x{d} tpg={tpg}) max_err={max_err}"
        );
    }

    // 2. dec_next lowest-id tie-break across different simdgroups (> 256 pairs) and EOS stop.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct ArgmaxPair {
        val: f32,
        idx: i32,
    }
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct DecNextParams {
        num_pairs: i32,
        d: i32,
        pad: [i32; 2],
    }

    let (num_pairs, v, d) = (300usize, 2500usize, 16usize);
    let mut pairs: Vec<ArgmaxPair> = (0..num_pairs)
        .map(|i| ArgmaxPair {
            val: -10.0,
            idx: (i * 8) as i32,
        })
        .collect();
    pairs[17] = ArgmaxPair {
        val: 4.25,
        idx: 317,
    };
    pairs[275] = ArgmaxPair {
        val: 4.25,
        idx: 1500,
    }; // tie with higher id; 317 must win
    let mut embed = vec![0u16; v * d];
    for (c, slot) in embed[317 * d..][..d].iter_mut().enumerate() {
        *slot = f32_to_f16(c as f32 * 0.5);
    }
    let mut b_pairs = gpu.upload_pod(&pairs, false).unwrap();
    let b_tokens = gpu.upload_pod(&[9i32, -1, -1, -1], false).unwrap();
    let mut b_state = gpu
        .alloc_shared(std::mem::size_of::<DecState>(), false)
        .unwrap();
    let b_embed = gpu.upload_pod(&embed, false).unwrap();
    let mut b_x = gpu.alloc_shared(d * 4, false).unwrap();
    write_state(
        &mut b_state,
        &DecState {
            pos: 0,
            done: 0,
            prompt_len: 1,
            max_len: 4,
            eos: 2,
            pad: [0; 3],
        },
    );
    let p_next = gpu.pipeline_cohere("dec_next", &[], &[]).unwrap();
    let dnp = DecNextParams {
        num_pairs: num_pairs as i32,
        d: d as i32,
        pad: [0; 2],
    };

    let cb = gpu.command_buffer().unwrap();
    let enc = MetalGpu::compute_encoder(&cb).unwrap();
    enc.setComputePipelineState(&p_next);
    set_buf(&enc, &b_pairs, 0, 0);
    set_buf(&enc, &b_tokens, 0, 1);
    set_buf(&enc, &b_state, 0, 2);
    set_bytes(&enc, &dnp, 3);
    set_buf(&enc, &b_embed, 0, 4);
    set_buf(&enc, &b_x, 0, 5);
    dispatch_tg(&enc, (1, 1, 1), (256, 1, 1));
    enc.finish();
    let _ = MetalGpu::commit(cb).wait().unwrap();

    let mut toks = [0i32; 4];
    b_tokens.read_pod(0, &mut toks);
    assert_eq!(toks[1], 317);
    assert_eq!(b_state.read_i32_atomic(0), 1);
    assert_eq!(b_state.read_i32_atomic(4), 0);
    let mut next_x = vec![0.0f32; d];
    b_x.read_pod(0, &mut next_x);
    for (c, &val) in next_x.iter().enumerate() {
        assert!((val - c as f32 * 0.5).abs() < 1e-3);
    }

    // Trigger EOS stop (`eos = 2`) and confirm `done` flips to 1 and `x`/`pos` stay unchanged.
    pairs[0] = ArgmaxPair { val: 9.0, idx: 2 };
    b_pairs.write_pod(0, &pairs);
    let x_sentinel = vec![-7.5f32; d];
    b_x.write_pod(0, &x_sentinel);

    let cb_eos = gpu.command_buffer().unwrap();
    let enc_eos = MetalGpu::compute_encoder(&cb_eos).unwrap();
    enc_eos.setComputePipelineState(&p_next);
    set_buf(&enc_eos, &b_pairs, 0, 0);
    set_buf(&enc_eos, &b_tokens, 0, 1);
    set_buf(&enc_eos, &b_state, 0, 2);
    set_bytes(&enc_eos, &dnp, 3);
    set_buf(&enc_eos, &b_embed, 0, 4);
    set_buf(&enc_eos, &b_x, 0, 5);
    dispatch_tg(&enc_eos, (1, 1, 1), (256, 1, 1));
    enc_eos.finish();
    let _ = MetalGpu::commit(cb_eos).wait().unwrap();

    b_tokens.read_pod(0, &mut toks);
    assert_eq!(toks[2], 2);
    assert_eq!(toks[3], -1);
    assert_eq!(b_state.read_i32_atomic(0), 1);
    assert_eq!(b_state.read_i32_atomic(4), 1);
    b_x.read_pod(0, &mut next_x);
    assert_eq!(next_x, x_sentinel);

    // Subsequent gated call while `done == 1` must be a no-op.
    let cb_done = gpu.command_buffer().unwrap();
    let enc_done = MetalGpu::compute_encoder(&cb_done).unwrap();
    enc_done.setComputePipelineState(&p_next);
    set_buf(&enc_done, &b_pairs, 0, 0);
    set_buf(&enc_done, &b_tokens, 0, 1);
    set_buf(&enc_done, &b_state, 0, 2);
    set_bytes(&enc_done, &dnp, 3);
    set_buf(&enc_done, &b_embed, 0, 4);
    set_buf(&enc_done, &b_x, 0, 5);
    dispatch_tg(&enc_done, (1, 1, 1), (256, 1, 1));
    enc_done.finish();
    let _ = MetalGpu::commit(cb_done).wait().unwrap();
    b_tokens.read_pod(0, &mut toks);
    assert_eq!(toks, [9, 317, 2, -1]);

    // 3. 512-point real FFT mel_frames + coalesced mel_stats vs CPU MelFrontend.
    let mels = 128usize;
    let samples = 4000usize;
    let audio: Vec<f32> = (0..samples)
        .map(|i| 0.3 * (i as f32 * 0.13).sin() + 0.15 * (i as f32 * 0.41).cos())
        .collect();
    let fe = MelFrontend::new(mels);
    let (cpu_mel, frames) = fe.compute(&audio);
    let filters = fe.dense_filters();
    let full_win = fe.hann_window();
    let left = (mel::N_FFT - mel::WIN_LENGTH) / 2;
    let win: Vec<f32> = full_win[left..left + mel::WIN_LENGTH]
        .iter()
        .map(|&v| v as f32)
        .collect();
    let nb = mel::N_FFT / 2 + 1;
    let mut tw = vec![[0.0f32; 2]; mel::N_FFT / 2];
    for (k, slot) in tw.iter_mut().enumerate() {
        let a = -2.0 * std::f64::consts::PI * (k as f64) / mel::N_FFT as f64;
        *slot = [a.cos() as f32, a.sin() as f32];
    }
    let mut ranges = vec![[0i32; 2]; mels];
    for (b, slot) in ranges.iter_mut().enumerate() {
        let row = &filters[b * nb..(b + 1) * nb];
        let mut lo = nb;
        let mut hi = 0usize;
        for (k, &val) in row.iter().enumerate() {
            if val != 0.0 {
                lo = lo.min(k);
                hi = k + 1;
            }
        }
        *slot = if lo < hi {
            [lo as i32, hi as i32]
        } else {
            [0, 0]
        };
    }
    let b_audio = gpu.upload_pod(&audio, false).unwrap();
    let b_win = gpu.upload_pod(&win, false).unwrap();
    let b_tw = gpu.upload_pod(&tw, false).unwrap();
    let b_flt = gpu.upload_pod(&filters, false).unwrap();
    let b_rng = gpu.upload_pod(&ranges, false).unwrap();
    let b_mel = gpu.alloc_shared(frames * mels * 4, false).unwrap();
    let b_stats = gpu.alloc_shared(mels * 8, false).unwrap();
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Mp {
        samples: i32,
        frames: i32,
        mels: i32,
        pad: i32,
        preemphasis: f32,
        log_guard: f32,
        pad_f: [f32; 2],
    }
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Msp {
        frames: i32,
        mels: i32,
        eps: f32,
        pad: i32,
    }
    let p_mf = gpu.pipeline_cohere("mel_frames", &[], &[]).unwrap();
    let p_ms = gpu.pipeline_cohere("mel_stats", &[], &[]).unwrap();
    let cb2 = gpu.command_buffer().unwrap();
    let enc2 = MetalGpu::compute_encoder(&cb2).unwrap();
    enc2.setComputePipelineState(&p_mf);
    set_buf(&enc2, &b_audio, 0, 0);
    set_buf(&enc2, &b_win, 0, 1);
    set_buf(&enc2, &b_tw, 0, 2);
    set_buf(&enc2, &b_flt, 0, 3);
    set_buf(&enc2, &b_rng, 0, 4);
    set_buf(&enc2, &b_mel, 0, 5);
    let mp = Mp {
        samples: samples as i32,
        frames: frames as i32,
        mels: mels as i32,
        pad: 0,
        preemphasis: mel::PREEMPHASIS,
        log_guard: 5.960_464_5e-8,
        pad_f: [0.0; 2],
    };
    set_bytes(&enc2, &mp, 6);
    dispatch_tg(&enc2, (frames.div_ceil(4), 1, 1), (128, 1, 1));
    enc2.setComputePipelineState(&p_ms);
    set_buf(&enc2, &b_mel, 0, 0);
    set_buf(&enc2, &b_stats, 0, 1);
    let msp = Msp {
        frames: frames as i32,
        mels: mels as i32,
        eps: 1e-5,
        pad: 0,
    };
    set_bytes(&enc2, &msp, 2);
    dispatch_tg(&enc2, (mels.div_ceil(32), 1, 1), (256, 1, 1));
    enc2.finish();
    let _ = MetalGpu::commit(cb2).wait().unwrap();
    let mut raw_mel = vec![0.0f32; frames * mels];
    let mut stats = vec![0.0f32; mels * 2];
    b_mel.read_pod(0, &mut raw_mel);
    b_stats.read_pod(0, &mut stats);
    let mut max_err = 0.0f32;
    for f in 0..frames {
        for b in 0..mels {
            let norm_v = (raw_mel[f * mels + b] - stats[b * 2]) * stats[b * 2 + 1];
            max_err = max_err.max((norm_v - cpu_mel[f * mels + b]).abs());
        }
    }
    assert!(max_err < 1e-2, "mel max_err={max_err}");
}

#[test]
fn metal_qk_norm_rope_and_attn_enc_match_cpu() {
    let Some(gpu) = test_gpu() else { return };
    let _guard = crate::gpu::test_lock();

    // 1. qk_norm_rope96 with q_rows > k_rows verifying trailing k rows stay untouched.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct NormRopeParams {
        row_stride: i32,
        q_heads: i32,
        k_heads: i32,
        q_off: i32,
        k_off: i32,
        q_rows: i32,
        k_rows: i32,
        pos0: i32,
        rope: i32,
        eps: f32,
        pad: [i32; 2],
    }

    let (hd, q_heads, k_heads) = (96usize, 4usize, 4usize);
    let d = q_heads * hd;
    let row_stride = 3 * d;
    let (q_rows, k_rows, pos0, eps) = (37usize, 33usize, 5usize, 1e-5f32);
    let qkv_init: Vec<u16> = det_vec(q_rows * row_stride, 300, 0.7)
        .into_iter()
        .map(f32_to_f16)
        .collect();
    let qw = det_vec(hd, 301, 1.1);
    let kw = det_vec(hd, 302, 1.1);
    let (cos_t, sin_t) = rope_tables(pos0 + q_rows, hd, 10_000.0);
    let cos_sin = pack_cos_sin(&cos_t, &sin_t);

    let b_qkv = gpu.upload_pod(&qkv_init, false).unwrap();
    let b_qw = gpu.upload_pod(&qw, false).unwrap();
    let b_kw = gpu.upload_pod(&kw, false).unwrap();
    let b_cs = gpu.upload_pod(&cos_sin, false).unwrap();
    let nrp = NormRopeParams {
        row_stride: row_stride as i32,
        q_heads: q_heads as i32,
        k_heads: k_heads as i32,
        q_off: 0,
        k_off: d as i32,
        q_rows: q_rows as i32,
        k_rows: k_rows as i32,
        pos0: pos0 as i32,
        rope: 1,
        eps,
        pad: [0; 2],
    };
    let p_nr = gpu.pipeline_cohere("qk_norm_rope96", &[], &[]).unwrap();
    let cb = gpu.command_buffer().unwrap();
    let enc = MetalGpu::compute_encoder(&cb).unwrap();
    enc.setComputePipelineState(&p_nr);
    set_buf(&enc, &b_qkv, 0, 0);
    set_buf(&enc, &b_qw, 0, 1);
    set_buf(&enc, &b_kw, 0, 2);
    set_buf(&enc, &b_cs, 0, 3);
    set_bytes(&enc, &nrp, 4);
    dispatch_tg(
        &enc,
        (q_rows.max(k_rows), (q_heads + k_heads).div_ceil(4), 1),
        (128, 1, 1),
    );
    enc.finish();
    let _ = MetalGpu::commit(cb).wait().unwrap();

    let mut qkv_got = vec![0u16; q_rows * row_stride];
    b_qkv.read_pod(0, &mut qkv_got);
    let half = hd / 2;
    let mut max_nr_err = 0.0f32;
    for r in 0..q_rows {
        let pos = pos0 + r;
        let cos_row = &cos_t[pos * half..(pos + 1) * half];
        let sin_row = &sin_t[pos * half..(pos + 1) * half];
        let row_init = &qkv_init[r * row_stride..(r + 1) * row_stride];
        let row_got = &qkv_got[r * row_stride..(r + 1) * row_stride];

        for h in 0..q_heads {
            let src_f: Vec<f32> = row_init[h * hd..(h + 1) * hd]
                .iter()
                .copied()
                .map(f16_to_f32)
                .collect();
            let want = cpu_rope_halves(&cpu_rmsnorm_slice(&src_f, &qw, eps), cos_row, sin_row);
            for (&bits, &wt) in row_got[h * hd..(h + 1) * hd].iter().zip(&want) {
                max_nr_err = max_nr_err.max((f16_to_f32(bits) - wt).abs());
            }
        }
        if r < k_rows {
            for h in 0..k_heads {
                let off = d + h * hd;
                let src_f: Vec<f32> = row_init[off..off + hd]
                    .iter()
                    .copied()
                    .map(f16_to_f32)
                    .collect();
                let want = cpu_rope_halves(&cpu_rmsnorm_slice(&src_f, &kw, eps), cos_row, sin_row);
                for (&bits, &wt) in row_got[off..off + hd].iter().zip(&want) {
                    max_nr_err = max_nr_err.max((f16_to_f32(bits) - wt).abs());
                }
            }
        } else {
            assert_eq!(
                row_got[d..2 * d],
                row_init[d..2 * d],
                "qk_norm_rope96 modified trailing k row {r}"
            );
        }
        assert_eq!(
            row_got[2 * d..3 * d],
            row_init[2 * d..3 * d],
            "qk_norm_rope96 modified v row {r}"
        );
    }
    assert!(max_nr_err < 3e-3, "qk_norm_rope96 max_err={max_nr_err}");

    // 2. attn_enc96 and attn_enc160 with T_k < T_q and exact-sized qkv (no +32 padding rows).
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct AttnEncParams {
        t_q: i32,
        t_k: i32,
        d: i32,
        qkv_stride: i32,
        k_off: i32,
        v_off: i32,
        pad: [i32; 2],
    }

    for (idx, &(hd_a, kernel_name)) in [(96usize, "attn_enc96"), (160, "attn_enc160")]
        .iter()
        .enumerate()
    {
        let heads = 3usize;
        let d_a = heads * hd_a;
        let stride = 3 * d_a;
        let (t_q, t_k) = (37usize, 33usize);
        let mut qkv_bits: Vec<u16> = det_vec(t_q * stride, 320 + idx as u32 * 5, 0.25)
            .into_iter()
            .map(f32_to_f16)
            .collect();
        // Poison K/V in rows >= t_k to verify masking.
        let poison = f32_to_f16(12.0);
        for (r, row) in qkv_bits.chunks_exact_mut(stride).enumerate() {
            if r >= t_k {
                row[d_a..3 * d_a].fill(poison);
            }
        }
        let b_qkv_a = gpu.upload_pod(&qkv_bits, false).unwrap();
        let b_out_a = gpu.alloc_shared(t_q * d_a * 2, false).unwrap();
        let aep = AttnEncParams {
            t_q: t_q as i32,
            t_k: t_k as i32,
            d: d_a as i32,
            qkv_stride: stride as i32,
            k_off: d_a as i32,
            v_off: (2 * d_a) as i32,
            pad: [0; 2],
        };
        let p_att = gpu.pipeline_cohere(kernel_name, &[], &[]).unwrap();
        let cb_a = gpu.command_buffer().unwrap();
        let enc_a = MetalGpu::compute_encoder(&cb_a).unwrap();
        enc_a.setComputePipelineState(&p_att);
        set_buf(&enc_a, &b_qkv_a, 0, 0);
        set_buf(&enc_a, &b_out_a, 0, 1);
        set_bytes(&enc_a, &aep, 2);
        dispatch_tg(&enc_a, (t_q.div_ceil(32), heads, 1), (128, 1, 1));
        enc_a.finish();
        let _ = MetalGpu::commit(cb_a).wait().unwrap();

        let mut got_bits = vec![0u16; t_q * d_a];
        b_out_a.read_pod(0, &mut got_bits);
        let qkv_f32: Vec<f32> = qkv_bits.iter().copied().map(f16_to_f32).collect();
        let scale = 1.0 / (hd_a as f32).sqrt();
        let mut max_att_err = 0.0f32;
        for h in 0..heads {
            for t in 0..t_q {
                let q = &qkv_f32[t * stride + h * hd_a..][..hd_a];
                let mut scores = Vec::with_capacity(t_k);
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..t_k {
                    let k = &qkv_f32[j * stride + d_a + h * hd_a..][..hd_a];
                    let s: f32 = q.iter().zip(k).map(|(&qv, &kv)| qv * kv).sum::<f32>() * scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut sum_p = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - max_s).exp();
                    sum_p += *s;
                }
                let mut acc = vec![0.0f32; hd_a];
                for (j, &p) in scores.iter().enumerate() {
                    let w = p / sum_p;
                    let v = &qkv_f32[j * stride + 2 * d_a + h * hd_a..][..hd_a];
                    for (o, &vv) in acc.iter_mut().zip(v) {
                        *o += w * vv;
                    }
                }
                let got_row = &got_bits[t * d_a + h * hd_a..][..hd_a];
                for (&bits, &wt) in got_row.iter().zip(&acc) {
                    max_att_err = max_att_err.max((f16_to_f32(bits) - wt).abs());
                }
            }
        }
        assert!(max_att_err < 3e-3, "{kernel_name} max_err={max_att_err}");
    }
}

#[test]
fn metal_dwconv_silu_and_subsampler_match_cpu() {
    let Some(gpu) = test_gpu() else { return };
    let _guard = crate::gpu::test_lock();

    // 1. dwconv_silu with T_valid < T_full verifying s >= T_valid input is masked to 0.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct DwConvParams {
        t_full: i32,
        t_valid: i32,
        c: i32,
        ks: i32,
        pad: i32,
        unused: [i32; 3],
    }

    let (t_full, t_valid, c, ks, pad) = (21usize, 17usize, 288usize, 9usize, 4usize);
    let mut g_bits: Vec<u16> = det_vec(t_full * c, 400, 0.5)
        .into_iter()
        .map(f32_to_f16)
        .collect();
    let poison_f16 = f32_to_f16(50.0);
    g_bits[t_valid * c..].fill(poison_f16);
    let g_rt: Vec<f32> = g_bits.iter().copied().map(f16_to_f32).collect();
    let dw_w = det_vec(c * ks, 401, 0.3);
    let mut dw_w_t = vec![0.0f32; ks * c];
    for ch in 0..c {
        for k in 0..ks {
            dw_w_t[k * c + ch] = dw_w[ch * ks + k];
        }
    }
    let dw_b = det_vec(c, 402, 0.2);

    let b_g = gpu.upload_pod(&g_bits, false).unwrap();
    let b_dw_w = gpu.upload_pod(&dw_w_t, false).unwrap();
    let b_dw_b = gpu.upload_pod(&dw_b, false).unwrap();
    let b_dw_y = gpu.alloc_shared(t_full * c * 2, false).unwrap();
    let dwp = DwConvParams {
        t_full: t_full as i32,
        t_valid: t_valid as i32,
        c: c as i32,
        ks: ks as i32,
        pad: pad as i32,
        unused: [0; 3],
    };
    let p_dw = gpu.pipeline_cohere("dwconv_silu", &[], &[]).unwrap();
    let cb = gpu.command_buffer().unwrap();
    let enc = MetalGpu::compute_encoder(&cb).unwrap();
    enc.setComputePipelineState(&p_dw);
    set_buf(&enc, &b_g, 0, 0);
    set_buf(&enc, &b_dw_w, 0, 1);
    set_buf(&enc, &b_dw_b, 0, 2);
    set_buf(&enc, &b_dw_y, 0, 3);
    set_bytes(&enc, &dwp, 4);
    dispatch_tg(&enc, (c.div_ceil(256), t_full.div_ceil(4), 1), (256, 1, 1));
    enc.finish();
    let _ = MetalGpu::commit(cb).wait().unwrap();

    let mut dw_got = vec![0u16; t_full * c];
    b_dw_y.read_pod(0, &mut dw_got);
    let mut max_dw_err = 0.0f32;
    for t in 0..t_full {
        for ch in 0..c {
            let mut acc = dw_b[ch];
            for k in 0..ks {
                let s = t as isize + k as isize - pad as isize;
                if s >= 0 && (s as usize) < t_valid {
                    acc += dw_w[ch * ks + k] * g_rt[s as usize * c + ch];
                }
            }
            let want = silu_f32(acc);
            max_dw_err = max_dw_err.max((f16_to_f32(dw_got[t * c + ch]) - want).abs());
        }
    }
    assert!(max_dw_err < 5e-3, "dwconv_silu max_err={max_dw_err}");

    // 2. sub_conv0 + sub_dw (both full and tiled) with t_out_valid < t_out verifying fused mel norm, SiLU, and zeroed trailing rows.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SubConvParams {
        t_in: i32,
        t_in_valid: i32,
        t_out: i32,
        t_out_valid: i32,
        f_in: i32,
        f_out: i32,
        ch: i32,
        first_row: i32,
        pad_t: i32,
        pad: [i32; 3],
    }

    let (t_in0, t_in0_valid, f_in0, ch) = (11usize, 5usize, 20usize, 40usize);
    let (t_out0, t_out0_valid, f_out0) = (
        (t_in0 - 1) / 2 + 1,
        (t_in0_valid - 1) / 2 + 1,
        (f_in0 - 1) / 2 + 1,
    ); // 6, 3, 10
    let (t_out1, t_out1_valid, f_out1) = (
        (t_out0 - 1) / 2 + 1,
        (t_out0_valid - 1) / 2 + 1,
        (f_out0 - 1) / 2 + 1,
    ); // 3, 2, 5

    let mut mel = det_vec(t_in0 * f_in0, 410, 1.0);
    mel[t_in0_valid * f_in0..].fill(99.0);
    let stats: Vec<[f32; 2]> = (0..f_in0)
        .map(|f| [0.1 * (f as f32 - 5.0) * 0.1, 0.8 + 0.02 * (f % 5) as f32])
        .collect();
    let w0 = det_vec(ch * 9, 411, 0.25);
    let b0 = det_vec(ch, 412, 0.15);
    let w1 = det_vec(ch * 9, 413, 0.25);
    let b1 = det_vec(ch, 414, 0.15);
    let transpose_w = |src: &[f32]| -> Vec<f32> {
        let mut dst = vec![0.0f32; 9 * ch];
        for c_idx in 0..ch {
            for k in 0..9 {
                dst[k * ch + c_idx] = src[c_idx * 9 + k];
            }
        }
        dst
    };

    let out_sentinel = f32_to_f16(-9.0);
    let b_mel = gpu.upload_pod(&mel, false).unwrap();
    let b_stats = gpu.upload_pod(&stats, false).unwrap();
    let b_w0 = gpu.upload_pod(&transpose_w(&w0), false).unwrap();
    let b_b0 = gpu.upload_pod(&b0, false).unwrap();
    let b_w1 = gpu.upload_pod(&transpose_w(&w1), false).unwrap();
    let b_b1 = gpu.upload_pod(&b1, false).unwrap();
    let mut b_sub0 = gpu.alloc_shared(t_out0 * f_out0 * ch * 2, false).unwrap();
    let mut b_sub1 = gpu.alloc_shared(t_out1 * f_out1 * ch * 2, false).unwrap();
    b_sub0.write_pod(0, &vec![out_sentinel; t_out0 * f_out0 * ch]);
    b_sub1.write_pod(0, &vec![out_sentinel; t_out1 * f_out1 * ch]);

    let sc0 = SubConvParams {
        t_in: t_in0 as i32,
        t_in_valid: t_in0_valid as i32,
        t_out: t_out0 as i32,
        t_out_valid: t_out0_valid as i32,
        f_in: f_in0 as i32,
        f_out: f_out0 as i32,
        ch: ch as i32,
        first_row: 0,
        pad_t: 1,
        pad: [0; 3],
    };
    let sc1 = SubConvParams {
        t_in: t_out0 as i32,
        t_in_valid: t_out0_valid as i32,
        t_out: t_out1 as i32,
        t_out_valid: t_out1_valid as i32,
        f_in: f_out0 as i32,
        f_out: f_out1 as i32,
        ch: ch as i32,
        first_row: 0,
        pad_t: 1,
        pad: [0; 3],
    };
    let p_sc0 = gpu.pipeline_cohere("sub_conv0", &[], &[]).unwrap();
    let p_sdw = gpu.pipeline_cohere("sub_dw", &[], &[]).unwrap();
    let cb2 = gpu.command_buffer().unwrap();
    let enc2 = MetalGpu::compute_encoder(&cb2).unwrap();
    enc2.setComputePipelineState(&p_sc0);
    set_buf(&enc2, &b_mel, 0, 0);
    set_buf(&enc2, &b_w0, 0, 1);
    set_buf(&enc2, &b_b0, 0, 2);
    set_buf(&enc2, &b_sub0, 0, 3);
    set_bytes(&enc2, &sc0, 4);
    set_buf(&enc2, &b_stats, 0, 5);
    let tg_x = ch.clamp(1, 256);
    dispatch_tg(
        &enc2,
        (ch.div_ceil(tg_x), f_out0.div_ceil(4), t_out0),
        (tg_x, 1, 1),
    );

    enc2.setComputePipelineState(&p_sdw);
    set_buf(&enc2, &b_sub0, 0, 0);
    set_buf(&enc2, &b_w1, 0, 1);
    set_buf(&enc2, &b_b1, 0, 2);
    set_buf(&enc2, &b_sub1, 0, 3);
    set_bytes(&enc2, &sc1, 4);
    dispatch_tg(
        &enc2,
        (ch.div_ceil(tg_x), f_out1.div_ceil(4), t_out1),
        (tg_x, 1, 1),
    );
    enc2.finish();
    let _ = MetalGpu::commit(cb2).wait().unwrap();

    let mut got0 = vec![0u16; t_out0 * f_out0 * ch];
    let mut got1 = vec![0u16; t_out1 * f_out1 * ch];
    b_sub0.read_pod(0, &mut got0);
    b_sub1.read_pod(0, &mut got1);

    // Verify 2-row tiled sub_conv0 + sub_dw produces bit-identical output to full pass.
    let mut b_tiled_out = gpu.alloc_shared(t_out1 * f_out1 * ch * 2, false).unwrap();
    b_tiled_out.write_pod(0, &vec![out_sentinel; t_out1 * f_out1 * ch]);
    let cb3 = gpu.command_buffer().unwrap();
    let enc3 = MetalGpu::compute_encoder(&cb3).unwrap();
    let mut start = 0usize;
    while start < t_out1 {
        let end = (start + 2).min(t_out1);
        let first = (2 * start).saturating_sub(1);
        let count = t_out0.min(2 * end) - first;
        let tile_in_valid = t_out0_valid.saturating_sub(first).min(count);
        let sc0_t = SubConvParams {
            t_in: t_in0 as i32,
            t_in_valid: t_in0_valid as i32,
            t_out: count as i32,
            t_out_valid: t_out0_valid as i32,
            f_in: f_in0 as i32,
            f_out: f_out0 as i32,
            ch: ch as i32,
            first_row: first as i32,
            pad_t: 1,
            pad: [0; 3],
        };
        enc3.setComputePipelineState(&p_sc0);
        set_buf(&enc3, &b_mel, 0, 0);
        set_buf(&enc3, &b_w0, 0, 1);
        set_buf(&enc3, &b_b0, 0, 2);
        set_buf(&enc3, &b_sub0, 0, 3);
        set_bytes(&enc3, &sc0_t, 4);
        set_buf(&enc3, &b_stats, 0, 5);
        dispatch_tg(
            &enc3,
            (ch.div_ceil(tg_x), f_out0.div_ceil(4), count),
            (tg_x, 1, 1),
        );

        let sc1_t = SubConvParams {
            t_in: count as i32,
            t_in_valid: tile_in_valid as i32,
            t_out: (end - start) as i32,
            t_out_valid: t_out1_valid as i32,
            f_in: f_out0 as i32,
            f_out: f_out1 as i32,
            ch: ch as i32,
            first_row: start as i32,
            pad_t: i32::from(start == 0),
            pad: [0; 3],
        };
        enc3.setComputePipelineState(&p_sdw);
        set_buf(&enc3, &b_sub0, 0, 0);
        set_buf(&enc3, &b_w1, 0, 1);
        set_buf(&enc3, &b_b1, 0, 2);
        set_buf(&enc3, &b_tiled_out, start * f_out1 * ch * 2, 3);
        set_bytes(&enc3, &sc1_t, 4);
        dispatch_tg(
            &enc3,
            (ch.div_ceil(tg_x), f_out1.div_ceil(4), end - start),
            (tg_x, 1, 1),
        );
        start = end;
    }
    enc3.finish();
    let _ = MetalGpu::commit(cb3).wait().unwrap();
    let mut got1_tiled = vec![0u16; t_out1 * f_out1 * ch];
    b_tiled_out.read_pod(0, &mut got1_tiled);
    assert_eq!(got1_tiled, got1, "tiled subsampler diverged from full pass");

    let mut ref0 = vec![0.0f32; t_out0 * f_out0 * ch];
    let mut max_sub0_err = 0.0f32;
    for t in 0..t_out0 {
        for f in 0..f_out0 {
            for c_idx in 0..ch {
                let o = (t * f_out0 + f) * ch + c_idx;
                if t >= t_out0_valid {
                    assert_eq!(got0[o], 0, "sub_conv0 trailing row {t} not zeroed");
                } else {
                    let mut acc = b0[c_idx];
                    for dt in 0..3 {
                        let ti = 2 * t as isize + dt as isize - 1;
                        if ti < 0 || ti as usize >= t_in0_valid {
                            continue;
                        }
                        for df in 0..3 {
                            let fi = 2 * f as isize + df as isize - 1;
                            if fi < 0 || fi as usize >= f_in0 {
                                continue;
                            }
                            let fi_u = fi as usize;
                            let norm_v =
                                (mel[ti as usize * f_in0 + fi_u] - stats[fi_u][0]) * stats[fi_u][1];
                            acc += w0[c_idx * 9 + dt * 3 + df] * norm_v;
                        }
                    }
                    let want = silu_f32(acc);
                    ref0[o] = f16_to_f32(f32_to_f16(want));
                    max_sub0_err = max_sub0_err.max((f16_to_f32(got0[o]) - want).abs());
                }
            }
        }
    }
    assert!(max_sub0_err < 3e-3, "sub_conv0 max_err={max_sub0_err}");

    let mut max_sub1_err = 0.0f32;
    for t in 0..t_out1 {
        for f in 0..f_out1 {
            for c_idx in 0..ch {
                let o = (t * f_out1 + f) * ch + c_idx;
                if t >= t_out1_valid {
                    assert_eq!(got1[o], 0, "sub_dw trailing row {t} not zeroed");
                } else {
                    let mut acc = b1[c_idx];
                    for dt in 0..3 {
                        let ti = 2 * t as isize + dt as isize - 1;
                        if ti < 0 || ti as usize >= t_out0 {
                            continue;
                        }
                        for df in 0..3 {
                            let fi = 2 * f as isize + df as isize - 1;
                            if fi < 0 || fi as usize >= f_out0 {
                                continue;
                            }
                            let in_v = ref0[(ti as usize * f_out0 + fi as usize) * ch + c_idx];
                            acc += w1[c_idx * 9 + dt * 3 + df] * in_v;
                        }
                    }
                    max_sub1_err = max_sub1_err.max((f16_to_f32(got1[o]) - acc).abs());
                }
            }
        }
    }
    assert!(max_sub1_err < 3e-3, "sub_dw max_err={max_sub1_err}");
}

#[test]
fn metal_dec_self_attn_one_gqa_and_cross_attn_match_cpu() {
    let Some(gpu) = test_gpu() else { return };
    let _guard = crate::gpu::test_lock();

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct DecAttnParams {
        m: i32,
        q_heads: i32,
        kv_heads: i32,
        qkv_stride: i32,
        k_off: i32,
        v_off: i32,
        s: i32,
        kv_stride: i32,
        eps: f32,
        pad: [i32; 3],
    }

    // 1. dec_self_attn_one128 with GQA (q_heads=4, kv_heads=2) at pos == 0 and pos == 3.
    let (q_heads, kv_heads, hd, max_len) = (4usize, 2usize, 128usize, 8usize);
    let qd = q_heads * hd;
    let kvd = kv_heads * hd;
    let qkv_stride = qd + 2 * kvd;
    let eps = 1e-5f32;
    let group = q_heads / kv_heads;
    let cache_len = kv_heads * max_len * hd;
    let sentinel = f32_to_f16(-42.5);

    let qw = det_vec(hd, 500, 1.1);
    let kw = det_vec(hd, 501, 1.1);
    let (cos_t, sin_t) = rope_tables(max_len, hd, 10_000.0);
    let cos_sin = pack_cos_sin(&cos_t, &sin_t);

    let b_qw = gpu.upload_pod(&qw, false).unwrap();
    let b_kw = gpu.upload_pod(&kw, false).unwrap();
    let b_cs = gpu.upload_pod(&cos_sin, false).unwrap();
    let mut b_qkv = gpu.alloc_shared(qkv_stride * 2, false).unwrap();
    let mut b_ck = gpu.alloc_shared(cache_len * 2, false).unwrap();
    let mut b_cv = gpu.alloc_shared(cache_len * 2, false).unwrap();
    let b_out = gpu.alloc_shared(qd * 2, false).unwrap();
    let mut b_state = gpu
        .alloc_shared(std::mem::size_of::<DecState>(), false)
        .unwrap();

    let p_one = gpu
        .pipeline_cohere("dec_self_attn_one128", &[], &[])
        .unwrap();
    let dap_self = DecAttnParams {
        m: 1,
        q_heads: q_heads as i32,
        kv_heads: kv_heads as i32,
        qkv_stride: qkv_stride as i32,
        k_off: qd as i32,
        v_off: (qd + kvd) as i32,
        s: 0,
        kv_stride: 0,
        eps,
        pad: [0; 3],
    };

    // Subcase A: pos == 0 (nkeys == 0).
    let qkv0: Vec<u16> = det_vec(qkv_stride, 510, 0.5)
        .into_iter()
        .map(f32_to_f16)
        .collect();
    b_qkv.write_pod(0, &qkv0);
    b_ck.write_pod(0, &vec![sentinel; cache_len]);
    b_cv.write_pod(0, &vec![sentinel; cache_len]);
    write_state(
        &mut b_state,
        &DecState {
            pos: 0,
            done: 0,
            prompt_len: 1,
            max_len: max_len as i32,
            eos: 2,
            pad: [0; 3],
        },
    );

    let cb0 = gpu.command_buffer().unwrap();
    let enc0 = MetalGpu::compute_encoder(&cb0).unwrap();
    enc0.setComputePipelineState(&p_one);
    set_buf(&enc0, &b_qkv, 0, 0);
    set_buf(&enc0, &b_qw, 0, 1);
    set_buf(&enc0, &b_kw, 0, 2);
    set_buf(&enc0, &b_cs, 0, 3);
    set_buf(&enc0, &b_ck, 0, 4);
    set_buf(&enc0, &b_cv, 0, 5);
    set_buf(&enc0, &b_state, 0, 6);
    set_bytes(&enc0, &dap_self, 7);
    set_buf(&enc0, &b_out, 0, 8);
    dispatch_tg(&enc0, (q_heads, 1, 1), (256, 1, 1));
    enc0.finish();
    let _ = MetalGpu::commit(cb0).wait().unwrap();

    let mut got_out0 = vec![0u16; qd];
    let mut got_ck0 = vec![0u16; cache_len];
    let mut got_cv0 = vec![0u16; cache_len];
    b_out.read_pod(0, &mut got_out0);
    b_ck.read_pod(0, &mut got_ck0);
    b_cv.read_pod(0, &mut got_cv0);

    let half = hd / 2;
    for kvh in 0..kv_heads {
        let k_in: Vec<f32> = qkv0[qd + kvh * hd..][..hd]
            .iter()
            .copied()
            .map(f16_to_f32)
            .collect();
        let k_want = cpu_rope_halves(
            &cpu_rmsnorm_slice(&k_in, &kw, eps),
            &cos_t[..half],
            &sin_t[..half],
        );
        let cache_off = kvh * max_len * hd;
        let max_ck_err = got_ck0[cache_off..cache_off + hd]
            .iter()
            .zip(&k_want)
            .map(|(&bits, &wt)| (f16_to_f32(bits) - wt).abs())
            .fold(0.0f32, f32::max);
        assert!(max_ck_err < 2e-3, "pos=0 cacheK kvh={kvh} err={max_ck_err}");
        assert_eq!(
            got_cv0[cache_off..cache_off + hd],
            qkv0[qd + kvd + kvh * hd..][..hd],
            "pos=0 cacheV kvh={kvh} mismatch"
        );
        for t in 1..max_len {
            let off = cache_off + t * hd;
            assert!(got_ck0[off..off + hd].iter().all(|&b| b == sentinel));
            assert!(got_cv0[off..off + hd].iter().all(|&b| b == sentinel));
        }
    }
    for h in 0..q_heads {
        let kvh = h / group;
        let max_o0_err = got_out0[h * hd..][..hd]
            .iter()
            .zip(&qkv0[qd + kvd + kvh * hd..][..hd])
            .map(|(&got_b, &want_b)| (f16_to_f32(got_b) - f16_to_f32(want_b)).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_o0_err < 1e-3,
            "pos=0 GQA head {h} output err={max_o0_err}"
        );
    }

    // Subcase B: pos == 3 with pre-populated cache [0..3).
    let pos = 3usize;
    let qkv3: Vec<u16> = det_vec(qkv_stride, 520, 0.5)
        .into_iter()
        .map(f32_to_f16)
        .collect();
    let mut init_ck = vec![sentinel; cache_len];
    let mut init_cv = vec![sentinel; cache_len];
    let past_k: Vec<u16> = det_vec(kv_heads * pos * hd, 521, 0.3)
        .into_iter()
        .map(f32_to_f16)
        .collect();
    let past_v: Vec<u16> = det_vec(kv_heads * pos * hd, 522, 0.3)
        .into_iter()
        .map(f32_to_f16)
        .collect();
    for kvh in 0..kv_heads {
        for t in 0..pos {
            let dst_off = (kvh * max_len + t) * hd;
            let src_off = (kvh * pos + t) * hd;
            init_ck[dst_off..dst_off + hd].copy_from_slice(&past_k[src_off..src_off + hd]);
            init_cv[dst_off..dst_off + hd].copy_from_slice(&past_v[src_off..src_off + hd]);
        }
    }
    b_qkv.write_pod(0, &qkv3);
    b_ck.write_pod(0, &init_ck);
    b_cv.write_pod(0, &init_cv);
    write_state(
        &mut b_state,
        &DecState {
            pos: pos as i32,
            done: 0,
            prompt_len: 1,
            max_len: max_len as i32,
            eos: 2,
            pad: [0; 3],
        },
    );

    let cb3 = gpu.command_buffer().unwrap();
    let enc3 = MetalGpu::compute_encoder(&cb3).unwrap();
    enc3.setComputePipelineState(&p_one);
    set_buf(&enc3, &b_qkv, 0, 0);
    set_buf(&enc3, &b_qw, 0, 1);
    set_buf(&enc3, &b_kw, 0, 2);
    set_buf(&enc3, &b_cs, 0, 3);
    set_buf(&enc3, &b_ck, 0, 4);
    set_buf(&enc3, &b_cv, 0, 5);
    set_buf(&enc3, &b_state, 0, 6);
    set_bytes(&enc3, &dap_self, 7);
    set_buf(&enc3, &b_out, 0, 8);
    dispatch_tg(&enc3, (q_heads, 1, 1), (256, 1, 1));
    enc3.finish();
    let _ = MetalGpu::commit(cb3).wait().unwrap();

    let mut got_out3 = vec![0u16; qd];
    let mut got_ck3 = vec![0u16; cache_len];
    let mut got_cv3 = vec![0u16; cache_len];
    b_out.read_pod(0, &mut got_out3);
    b_ck.read_pod(0, &mut got_ck3);
    b_cv.read_pod(0, &mut got_cv3);

    let cos_p = &cos_t[pos * half..(pos + 1) * half];
    let sin_p = &sin_t[pos * half..(pos + 1) * half];
    let mut k_cur_by_kvh = Vec::with_capacity(kv_heads);
    let mut v_cur_by_kvh = Vec::with_capacity(kv_heads);
    for kvh in 0..kv_heads {
        let k_in: Vec<f32> = qkv3[qd + kvh * hd..][..hd]
            .iter()
            .copied()
            .map(f16_to_f32)
            .collect();
        let k_want = cpu_rope_halves(&cpu_rmsnorm_slice(&k_in, &kw, eps), cos_p, sin_p);
        let pos_off = (kvh * max_len + pos) * hd;
        let max_ck_err = got_ck3[pos_off..pos_off + hd]
            .iter()
            .zip(&k_want)
            .map(|(&bits, &wt)| (f16_to_f32(bits) - wt).abs())
            .fold(0.0f32, f32::max);
        assert!(max_ck_err < 2e-3, "pos=3 cacheK kvh={kvh} err={max_ck_err}");
        assert_eq!(
            got_cv3[pos_off..pos_off + hd],
            qkv3[qd + kvd + kvh * hd..][..hd],
            "pos=3 cacheV kvh={kvh} mismatch"
        );
        for t in 0..max_len {
            if t == pos {
                continue;
            }
            let off = (kvh * max_len + t) * hd;
            assert_eq!(got_ck3[off..off + hd], init_ck[off..off + hd]);
            assert_eq!(got_cv3[off..off + hd], init_cv[off..off + hd]);
        }
        k_cur_by_kvh.push(round_f16(&k_want));
        v_cur_by_kvh.push(
            qkv3[qd + kvd + kvh * hd..][..hd]
                .iter()
                .copied()
                .map(f16_to_f32)
                .collect::<Vec<_>>(),
        );
    }

    let q_scale = 1.0 / (hd as f32).sqrt();
    let mut max_gqa_err = 0.0f32;
    for h in 0..q_heads {
        let kvh = h / group;
        let q_in: Vec<f32> = qkv3[h * hd..][..hd]
            .iter()
            .copied()
            .map(f16_to_f32)
            .collect();
        let mut q_rot = cpu_rope_halves(&cpu_rmsnorm_slice(&q_in, &qw, eps), cos_p, sin_p);
        for v in q_rot.iter_mut() {
            *v *= q_scale;
        }
        let mut scores = Vec::with_capacity(pos + 1);
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..=pos {
            let kt: Vec<f32> = if t < pos {
                let off = (kvh * max_len + t) * hd;
                init_ck[off..off + hd]
                    .iter()
                    .copied()
                    .map(f16_to_f32)
                    .collect()
            } else {
                k_cur_by_kvh[kvh].clone()
            };
            let s: f32 = q_rot.iter().zip(&kt).map(|(&qv, &kv)| qv * kv).sum();
            max_s = max_s.max(s);
            scores.push(s);
        }
        let mut sum_p = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max_s).exp();
            sum_p += *s;
        }
        let mut want_o = vec![0.0f32; hd];
        for (t, &p) in scores.iter().enumerate() {
            let w = p / sum_p;
            let vt: Vec<f32> = if t < pos {
                let off = (kvh * max_len + t) * hd;
                init_cv[off..off + hd]
                    .iter()
                    .copied()
                    .map(f16_to_f32)
                    .collect()
            } else {
                v_cur_by_kvh[kvh].clone()
            };
            for (o, &vv) in want_o.iter_mut().zip(&vt) {
                *o += w * vv;
            }
        }
        for (&bits, &wt) in got_out3[h * hd..][..hd].iter().zip(&want_o) {
            max_gqa_err = max_gqa_err.max((f16_to_f32(bits) - wt).abs());
        }
    }
    assert!(
        max_gqa_err < 3e-3,
        "dec_self_attn_one128 pos=3 max_err={max_gqa_err}"
    );

    // 2. cross_kv_norm_transpose + dec_cross_attn across both HD=96 (generic) and HD=128 (pipelined kv128)
    // with multiple layers, multiple query rows, and split-KV length S = 135 > 128.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct CrossKVParams {
        t3: i32,
        stride_t3: i32,
        l: i32,
        h: i32,
        eps: f32,
        pad: [i32; 3],
    }

    for &(chd, ckv_kernel, cross_kernel) in &[
        (96usize, "cross_kv_norm_transpose96", "dec_cross_attn96"),
        (128usize, "cross_kv_norm_transpose128", "dec_cross_attn128"),
    ] {
        let (clayers, cheads, crows, s_len) = (2usize, 4usize, 3usize, 135usize);
        let cd = cheads * chd;
        let qin_bits: Vec<u16> = det_vec(crows * cd, 540 + chd as u32, 0.3)
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let cqw = det_vec(chd, 541 + chd as u32, 1.1);
        let ckn = det_vec(clayers * chd, 543 + chd as u32, 1.0);
        let raw_ckv_bits: Vec<u16> = det_vec(s_len * clayers * 2 * cd, 542 + chd as u32, 0.25)
            .into_iter()
            .map(f32_to_f16)
            .collect();

        let b_qin = gpu.upload_pod(&qin_bits, false).unwrap();
        let b_cqw = gpu.upload_pod(&cqw, false).unwrap();
        let b_ckn = gpu.upload_pod(&ckn, false).unwrap();
        let b_raw_ckv = gpu.upload_pod(&raw_ckv_bits, false).unwrap();
        let b_ckv = gpu
            .alloc_shared(clayers * s_len * 2 * cd * 2, false)
            .unwrap();
        let b_cout = gpu.alloc_shared(crows * cd * 2, false).unwrap();
        write_state(
            &mut b_state,
            &DecState {
                pos: 0,
                done: 0,
                prompt_len: 1,
                max_len: max_len as i32,
                eos: 2,
                pad: [0; 3],
            },
        );
        let ckvp = CrossKVParams {
            t3: s_len as i32,
            stride_t3: s_len as i32,
            l: clayers as i32,
            h: cheads as i32,
            eps,
            pad: [0; 3],
        };
        let dap_cross = DecAttnParams {
            m: crows as i32,
            q_heads: cheads as i32,
            kv_heads: cheads as i32,
            qkv_stride: cd as i32,
            k_off: 0,
            v_off: cd as i32,
            s: s_len as i32,
            kv_stride: s_len as i32,
            eps,
            pad: [0; 3],
        };
        let p_ckv = gpu.pipeline_cohere(ckv_kernel, &[], &[]).unwrap();
        let p_cross = gpu.pipeline_cohere(cross_kernel, &[], &[]).unwrap();
        let test_layer = 1usize;
        let layer_off = test_layer * s_len * 2 * cd * 2;
        let cb_c = gpu.command_buffer().unwrap();
        let enc_c = MetalGpu::compute_encoder(&cb_c).unwrap();
        enc_c.setComputePipelineState(&p_ckv);
        set_buf(&enc_c, &b_raw_ckv, 0, 0);
        set_buf(&enc_c, &b_ckn, 0, 1);
        set_buf(&enc_c, &b_ckv, 0, 2);
        set_bytes(&enc_c, &ckvp, 3);
        dispatch_tg(&enc_c, (s_len, clayers, 1), (32 * cheads, 1, 1));

        enc_c.setComputePipelineState(&p_cross);
        set_buf(&enc_c, &b_qin, 0, 0);
        set_buf(&enc_c, &b_cqw, 0, 1);
        set_buf(&enc_c, &b_ckv, layer_off, 2);
        set_buf(&enc_c, &b_cout, 0, 3);
        set_buf(&enc_c, &b_state, 0, 4);
        set_bytes(&enc_c, &dap_cross, 5);
        dispatch_tg(&enc_c, (cheads, crows, 1), (256, 1, 1));
        enc_c.finish();
        let _ = MetalGpu::commit(cb_c).wait().unwrap();

        let mut cout_bits = vec![0u16; crows * cd];
        b_cout.read_pod(0, &mut cout_bits);
        let qin_f32: Vec<f32> = qin_bits.iter().copied().map(f16_to_f32).collect();
        let raw_f32: Vec<f32> = raw_ckv_bits.iter().copied().map(f16_to_f32).collect();
        let kn_w = &ckn[test_layer * chd..(test_layer + 1) * chd];
        let c_scale = 1.0 / (chd as f32).sqrt();
        let mut max_cross_err = 0.0f32;
        for row in 0..crows {
            for h in 0..cheads {
                let q_in = &qin_f32[row * cd + h * chd..][..chd];
                let mut q_norm = cpu_rmsnorm_slice(q_in, &cqw, eps);
                for v in q_norm.iter_mut() {
                    *v *= c_scale;
                }
                let mut scores = Vec::with_capacity(s_len);
                let mut max_s = f32::NEG_INFINITY;
                for s in 0..s_len {
                    let base = (s * clayers + test_layer) * (2 * cd);
                    let ks = cpu_rmsnorm_slice(&raw_f32[base + h * chd..][..chd], kn_w, eps);
                    let sc: f32 = q_norm.iter().zip(&ks).map(|(&qv, &kv)| qv * kv).sum();
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let mut sum_p = 0.0f32;
                for sc in scores.iter_mut() {
                    *sc = (*sc - max_s).exp();
                    sum_p += *sc;
                }
                let mut want = vec![0.0f32; chd];
                for (s, &p) in scores.iter().enumerate() {
                    let w = p / sum_p;
                    let base = (s * clayers + test_layer) * (2 * cd);
                    let vs = &raw_f32[base + cd + h * chd..][..chd];
                    for (o, &vv) in want.iter_mut().zip(vs) {
                        *o += w * vv;
                    }
                }
                let got_slice = &cout_bits[row * cd + h * chd..][..chd];
                for (&bits, &wt) in got_slice.iter().zip(&want) {
                    max_cross_err = max_cross_err.max((f16_to_f32(bits) - wt).abs());
                }
            }
        }
        assert!(
            max_cross_err < 3e-3,
            "{cross_kernel} max_err={max_cross_err}"
        );
    }
}

fn assert_close_metal(got: &[f32], want: &[f32], tol: f32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: len mismatch");
    let mut max_err = 0.0f32;
    let mut max_idx = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let err = (g - w).abs();
        if err > max_err {
            max_err = err;
            max_idx = i;
        }
    }
    assert!(
        max_err <= tol,
        "{tag}: max_err={max_err} > {tol} at [{max_idx}] got={} want={}",
        got[max_idx],
        want[max_idx]
    );
}

fn cpu_layernorm_row(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let d = x.len();
    let mean = x.iter().copied().sum::<f32>() / d as f32;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
    let inv = 1.0 / (var + eps).sqrt();
    (0..d).map(|i| (x[i] - mean) * inv * w[i] + b[i]).collect()
}

fn cpu_linear_bias(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    fgemm::matmul_then(x, m, k, w, n, b, false).to_vec()
}

/// A copy of the weights is what made Parakeet v3 take 1.3 GB on a Mac. With the cache,
/// Metal reads f16 and int8 weights in the file, also in the load that writes it, and
/// after the rest of the model is gone.
#[test]
fn metal_reads_cached_weights_in_the_file() {
    use crate::cpu::gemm::{Dense, Precision};
    if test_gpu().is_none() {
        return;
    }
    let _guard = crate::gpu::test_lock();
    let dir = std::env::temp_dir().join(format!("trit_metal_view_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.bin"), b"source").unwrap();
    let (n, k, m) = (512, 512, 70);
    let x = det_vec(m * k, 5, 0.5);
    for precision in [Precision::F16, Precision::Int8] {
        let layer = || {
            let weight = det_vec(n * k, 9, 0.1);
            let dense = Dense::with_precision_named(Some("w"), weight, None, n, k, precision)?;
            dense.on_gpu(crate::Device::Gpu)
        };
        let copied = layer().unwrap();
        let of = |dense: &Dense| dense.gpu_mat().unwrap();
        let mapped = |mat: &fastconformer::Mat| match mat.weights() {
            LayerWeights::F16(w) => w.is_mapped(),
            LayerWeights::Int8 { codes, scales, .. } => codes.is_mapped() && scales.is_mapped(),
            LayerWeights::Ternary { .. } => false,
        };
        assert!(!mapped(&of(&copied)), "no cache, no file");
        let want = copied.forward(&x, m);
        for load in ["the load that writes the file", "a load that finds it"] {
            let name = Some(format!("{}.bin", precision.name()));
            let loaded = crate::cpu::store::load(&dir, name, None, || {}, layer).unwrap();
            assert!(mapped(&of(&loaded.model)), "{precision:?}, {load}");
            drop(loaded.mapping);
            assert_eq!(
                &loaded.model.forward(&x, m)[..],
                &want[..],
                "{precision:?}, {load}"
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The weights of a file come to the GPU at once, and again and again until its last
/// buffer is gone. A program that ends its model gives the file back.
#[test]
fn metal_touches_a_file_as_long_as_a_layer_reads_it() {
    let Some(gpu) = test_gpu() else {
        return;
    };
    let _guard = crate::gpu::test_lock();
    let dir = std::env::temp_dir().join(format!("trit_metal_touch_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.bin"), b"source").unwrap();
    let load = || {
        let weight = crate::cpu::store::Store::named("w", vec![0x3c00u16; 64 * 64]);
        Layer::f16_bits(64, 64, &weight, None)
    };
    let loaded = crate::cpu::store::load(&dir, Some("w.bin".into()), None, || {}, load).unwrap();
    let file = match loaded.model.weights() {
        LayerWeights::F16(w) => Arc::downgrade(w.file.as_ref().expect("a view of the file")),
        _ => unreachable!(),
    };
    let touches = || file.upgrade().unwrap().touches.load(Ordering::Relaxed);
    let wait_for = |count| {
        let start = Instant::now();
        while touches() < count && start.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(touches() >= count, "{} of {count} touches", touches());
        start.elapsed()
    };
    assert!(
        wait_for(1) < TOUCH_EVERY,
        "the first touch comes with the load"
    );
    wait_for(3);
    // Calls keep the weights there themselves.
    let before = touches();
    for _ in 0..12 {
        loaded.model.forward(&[1.0; 64], 1, false).unwrap();
        std::thread::sleep(TOUCH_EVERY / 8);
    }
    assert!(touches() <= before + 1, "touches between calls");
    drop(loaded);
    std::thread::sleep(Duration::from_millis(200));
    assert!(file.upgrade().is_none(), "the file stays mapped");
    assert!(gpu.check_alive().is_ok());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn metal_gemm_m3_int8_matches_cpu_all_tiles_and_epilogues() {
    let Some(gpu) = test_gpu() else {
        return;
    };
    let _guard = crate::gpu::test_lock();
    let mut seed = 101u32;
    let next_i8 = |len: usize, s: u32| -> Vec<i8> {
        det_vec(len, s, 120.0)
            .into_iter()
            .map(|v| (v.round() as i32).clamp(-127, 127) as i8)
            .collect()
    };

    for &(group, m, n, k) in &[
        (32usize, 19usize, 37usize, 35usize),
        (32, 37, 100, 128),
        (128, 70, 70, 160),
        (32, 260, 260, 128),
    ] {
        let layout = Int8Layout {
            group_shift: if group == 32 { 5 } else { 7 },
            run_shift: 0,
        };
        let groups_per_row = k.div_ceil(group);
        seed = seed.wrapping_add(17);
        let x = round_f16(&det_vec(m * k, seed + 1, 0.5));
        let codes = next_i8(n * k, seed);
        let scales: Vec<f32> = det_vec(n * groups_per_row, seed + 2, 0.04)
            .into_iter()
            .map(|v| v.abs() + 0.002)
            .collect();
        let bias = det_vec(n, seed + 3, 0.25);

        let mut w_f32 = vec![0.0f32; n * k];
        for r in 0..n {
            for c in 0..k {
                // Match the Metal kernel's `half` dequantized weight tile in `Bs`.
                w_f32[r * k + c] = f16_to_f32(f32_to_f16(
                    f32::from(codes[r * k + c]) * scales[r * groups_per_row + c / group],
                ));
            }
        }

        let x_bits: Vec<u16> = x.iter().copied().map(f32_to_f16).collect();
        let b_x = gpu.upload_pod(&x_bits, false).unwrap();
        let b_w = gpu
            .upload_pod(bytemuck::cast_slice::<i8, u8>(&codes), false)
            .unwrap();
        let b_s = gpu.upload_pod(&scales, false).unwrap();
        let b_bias = gpu.upload_pod(&bias, false).unwrap();
        let b_y = gpu.alloc_shared(m * n * 4, false).unwrap();

        for (epi, use_bias, label) in [
            (Epi::Float, true, "float+bias"),
            (Epi::ReluFloat, true, "relu+bias"),
            (Epi::Silu, false, "silu"),
            (Epi::GeluExactHalf, true, "gelu+bias"),
            (Epi::Residual, false, "residual"),
        ] {
            let init_res = if epi == Epi::Residual {
                det_vec(m * n, seed + 9, 0.4)
            } else {
                vec![0.0f32; m * n]
            };
            if epi == Epi::Residual {
                let mut tmp = gpu.alloc_shared(m * n * 4, false).unwrap();
                tmp.write_pod(0, &init_res);
                let cb = gpu.command_buffer().unwrap();
                let enc = MetalGpu::compute_encoder(&cb).unwrap();
                gpu.encode_gemm_int8(
                    &enc,
                    (&b_x, 0),
                    (&b_w, 0),
                    (&b_s, 0),
                    layout,
                    use_bias.then_some((&b_bias, 0)),
                    (&tmp, 0),
                    GemmParams {
                        m: m as i32,
                        n: n as i32,
                        k: k as i32,
                        valid_rows: m as i32,
                        scale: 0.5,
                        pad: [0; 3],
                    },
                    epi,
                    false,
                )
                .unwrap();
                enc.finish();
                let _ = MetalGpu::commit(cb).wait().unwrap();
                let mut got = vec![0.0f32; m * n];
                tmp.read_pod(0, &mut got);
                let raw = cpu_linear_bias(&x, &w_f32, None, m, n, k);
                let want: Vec<f32> = init_res
                    .iter()
                    .zip(&raw)
                    .map(|(&r, &v)| r + 0.5 * v)
                    .collect();
                assert_close_metal(
                    &got,
                    &want,
                    5e-3,
                    &format!("int8 g={group} {m}x{n}x{k} {label}"),
                );
                continue;
            }

            let cb = gpu.command_buffer().unwrap();
            let enc = MetalGpu::compute_encoder(&cb).unwrap();
            gpu.encode_gemm_int8(
                &enc,
                (&b_x, 0),
                (&b_w, 0),
                (&b_s, 0),
                layout,
                use_bias.then_some((&b_bias, 0)),
                (&b_y, 0),
                GemmParams {
                    m: m as i32,
                    n: n as i32,
                    k: k as i32,
                    valid_rows: m as i32,
                    scale: 1.0,
                    pad: [0; 3],
                },
                epi,
                false,
            )
            .unwrap();
            enc.finish();
            let _ = MetalGpu::commit(cb).wait().unwrap();

            let mut raw = cpu_linear_bias(&x, &w_f32, use_bias.then_some(bias.as_slice()), m, n, k);
            match epi {
                Epi::Float => {
                    let mut got = vec![0.0f32; m * n];
                    b_y.read_pod(0, &mut got);
                    assert_close_metal(
                        &got,
                        &raw,
                        5e-3,
                        &format!("int8 g={group} {m}x{n}x{k} {label}"),
                    );
                }
                Epi::ReluFloat => {
                    for v in raw.iter_mut() {
                        *v = v.max(0.0);
                    }
                    let mut got = vec![0.0f32; m * n];
                    b_y.read_pod(0, &mut got);
                    assert_close_metal(
                        &got,
                        &raw,
                        5e-3,
                        &format!("int8 g={group} {m}x{n}x{k} {label}"),
                    );
                }
                Epi::Silu => {
                    for v in raw.iter_mut() {
                        *v = silu_f32(*v);
                    }
                    let mut got_bits = vec![0u16; m * n];
                    b_y.read_pod(0, &mut got_bits);
                    let got: Vec<f32> = got_bits.into_iter().map(f16_to_f32).collect();
                    // Output is stored as f16 (1 ULP = 0.015625 at magnitude 16..32).
                    assert_close_metal(
                        &got,
                        &raw,
                        2e-2,
                        &format!("int8 g={group} {m}x{n}x{k} {label}"),
                    );
                }
                Epi::GeluExactHalf => {
                    activation::gelu(&mut raw);
                    let mut got_bits = vec![0u16; m * n];
                    b_y.read_pod(0, &mut got_bits);
                    let got: Vec<f32> = got_bits.into_iter().map(f16_to_f32).collect();
                    assert_close_metal(
                        &got,
                        &raw,
                        2e-2,
                        &format!("int8 g={group} {m}x{n}x{k} {label}"),
                    );
                }
                _ => unreachable!(),
            }
        }
    }

    // Verify paired GLU epilogue + unified `Layer::int8_bytes` / `Layer::int8_words` / `forward_gelu_pair`.
    let (m, n, k) = (67usize, 64usize, 128usize);
    let x = round_f16(&det_vec(m * k, 401, 0.4));
    let codes_2n: Vec<i8> = det_vec(2 * n * k, 402, 100.0)
        .into_iter()
        .map(|v| (v.round() as i32).clamp(-127, 127) as i8)
        .collect();
    let scales_2n: Vec<f32> = det_vec(2 * n * (k / 32), 403, 0.02)
        .into_iter()
        .map(|v| v.abs() + 0.001)
        .collect();
    let bias_2n = det_vec(2 * n, 404, 0.2);

    let x_bits: Vec<u16> = x.iter().copied().map(f32_to_f16).collect();
    let b_x = gpu.upload_pod(&x_bits, false).unwrap();
    let b_c = gpu
        .upload_pod(bytemuck::cast_slice::<i8, u8>(&codes_2n), false)
        .unwrap();
    let b_s = gpu.upload_pod(&scales_2n, false).unwrap();
    let b_b = gpu.upload_pod(&bias_2n, false).unwrap();
    let b_y = gpu.alloc_shared(m * n * 2, false).unwrap();

    let cb = gpu.command_buffer().unwrap();
    let enc = MetalGpu::compute_encoder(&cb).unwrap();
    gpu.encode_gemm_int8(
        &enc,
        (&b_x, 0),
        (&b_c, 0),
        (&b_s, 0),
        Int8Layout {
            group_shift: 5,
            run_shift: 0,
        },
        Some((&b_b, 0)),
        (&b_y, 0),
        GemmParams {
            m: m as i32,
            n: n as i32,
            k: k as i32,
            valid_rows: m as i32,
            scale: 1.0,
            pad: [0; 3],
        },
        Epi::Glu,
        false,
    )
    .unwrap();
    enc.finish();
    let _ = MetalGpu::commit(cb).wait().unwrap();

    let mut got_bits = vec![0u16; m * n];
    b_y.read_pod(0, &mut got_bits);
    let got_glu: Vec<f32> = got_bits.into_iter().map(f16_to_f32).collect();
    let mut w_2n = vec![0.0f32; 2 * n * k];
    for r in 0..2 * n {
        for c in 0..k {
            w_2n[r * k + c] = f32::from(codes_2n[r * k + c]) * scales_2n[r * (k / 32) + c / 32];
        }
    }
    let full = cpu_linear_bias(&x, &w_2n, Some(&bias_2n), m, 2 * n, k);
    let mut want_glu = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let a = full[r * (2 * n) + c];
            let b = full[r * (2 * n) + n + c];
            want_glu[r * n + c] = a * sigmoid_f32(b);
        }
    }
    assert_close_metal(&got_glu, &want_glu, 8e-3, "int8 glu");

    let l_bytes = Layer::int8_bytes(
        n,
        k,
        32,
        &codes_2n[..n * k],
        &scales_2n[..n * 4],
        Some(&bias_2n[..n]),
    )
    .unwrap();
    let words: Vec<u32> = codes_2n[..n * k]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
        .collect();
    let l_words =
        Layer::int8_words(n, k, 32, &words, &scales_2n[..n * 4], Some(&bias_2n[..n])).unwrap();
    let out_b = l_bytes.forward(&x, m, false).unwrap();
    let out_w = l_words.forward(&x, m, true).unwrap();
    let mut want_rel = cpu_linear_bias(&x, &w_2n[..n * k], Some(&bias_2n[..n]), m, n, k);
    assert_close_metal(&out_b, &want_rel, 5e-3, "Layer::int8_bytes");
    for v in want_rel.iter_mut() {
        *v = v.max(0.0);
    }
    assert_close_metal(&out_w, &want_rel, 5e-3, "Layer::int8_words relu");
}

#[test]
fn metal_gemm_m3_ternary_matches_cpu_all_tiles_and_quantize() {
    let Some(_gpu) = test_gpu() else {
        return;
    };
    let _guard = crate::gpu::test_lock();
    for &(m, n, k) in &[
        (19usize, 37usize, 128usize),
        (65, 131, 256),
        (260, 260, 128),
    ] {
        let words_per_row = k / 16;
        let groups_per_row = k / 128;
        let raw_q = det_vec(n * k, 501 + m as u32, 1.4);
        let mut codes = vec![0u32; n * words_per_row];
        for r in 0..n {
            for w in 0..words_per_row {
                let mut packed = 0u32;
                for lane in 0..16 {
                    let v = raw_q[r * k + w * 16 + lane];
                    let q: u32 = if v < -0.35 {
                        0
                    } else if v > 0.35 {
                        2
                    } else {
                        1
                    };
                    packed |= q << (lane * 2);
                }
                codes[r * words_per_row + w] = packed;
            }
        }
        let scales: Vec<f32> = det_vec(n * groups_per_row, 509, 0.4)
            .into_iter()
            .map(|v| v.abs() + 0.05)
            .collect();
        let bias = det_vec(n, 513, 0.3);
        let x = det_vec(m * k, 517, 0.8);

        let mut xq = vec![0.0f32; m * k];
        for r in 0..m {
            for g in 0..groups_per_row {
                let base = r * k + g * 128;
                let peak = x[base..base + 128]
                    .iter()
                    .fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let sc = if peak > 0.0 { peak / 127.0 } else { 0.0 };
                let inv = if peak > 0.0 { 127.0 / peak } else { 0.0 };
                for i in 0..128 {
                    let q = (x[base + i] * inv).round_ties_even().clamp(-127.0, 127.0);
                    xq[base + i] = f16_to_f32(f32_to_f16(q * sc));
                }
            }
        }
        let mut w_f32 = vec![0.0f32; n * k];
        for r in 0..n {
            for w in 0..words_per_row {
                let word = codes[r * words_per_row + w];
                let sc = scales[r * groups_per_row + w / 8];
                for lane in 0..16 {
                    let code = ((word >> (lane * 2)) & 3) as i32 - 1;
                    w_f32[r * k + w * 16 + lane] = code as f32 * sc;
                }
            }
        }

        let layer = Layer::ternary(n, k, &codes, &scales, Some(&bias)).unwrap();
        let got = layer.forward(&x, m, false).unwrap();
        let want = cpu_linear_bias(&xq, &w_f32, Some(&bias), m, n, k);
        assert_close_metal(&got, &want, 6e-3, &format!("ternary {m}x{n}x{k}"));

        // Chained exact GELU pair with ternary first layer and f16 second layer.
        let n2 = 48usize;
        let w2 = det_vec(n2 * n, 530, 0.2);
        let l2 = Layer::f32(n2, n, &w2, None).unwrap();
        let got_pair = layer.forward_gelu_pair(&l2, &x, m).unwrap();
        let mut mid = want;
        activation::gelu(&mut mid);
        let mid_f16 = round_f16(&mid);
        let w2_f16 = round_f16(&w2);
        let want_pair = cpu_linear_bias(&mid_f16, &w2_f16, None, m, n2, n);
        assert_close_metal(
            &got_pair,
            &want_pair,
            8e-3,
            &format!("ternary+f16 pair {m}x{n}x{k}"),
        );
    }

    // Group-128 activation peak suppression edge check matching `quantize_group128.wgsl`.
    let codes = vec![0xAAAA_AAAAu32; 8];
    let scales = vec![1.0f32; 1];
    let layer = Layer::ternary(1, 128, &codes, &scales, None).unwrap();
    let mut x_edge = vec![0.25f32; 128];
    x_edge[0] = 127.0;
    let out_edge = layer.forward(&x_edge, 1, false).unwrap();
    assert!((out_edge[0] - 127.0).abs() < 0.25, "out={}", out_edge[0]);

    // Guard NaN, +-Inf, and deep subnormals (< 1e-35) under Metal fast math.
    let mut x_special = vec![0.0f32; 3 * 128];
    x_special[0] = f32::NAN;
    x_special[1] = 1.0;
    x_special[128] = f32::INFINITY;
    x_special[129] = f32::NEG_INFINITY;
    x_special[130] = 2.0;
    x_special[256] = 1e-40;
    x_special[257] = -1e-40;
    let out_special = layer.forward(&x_special, 3, false).unwrap();
    assert!(
        out_special.iter().all(|v| v.is_finite()),
        "out={:?}",
        &*out_special
    );
    assert!(
        (out_special[0] - 1.0).abs() < 0.1,
        "nan row={}",
        out_special[0]
    );
    assert!(
        (out_special[1] - 2.0).abs() < 0.1,
        "inf row={}",
        out_special[1]
    );
    assert_eq!(out_special[2], 0.0, "subnormal row={}", out_special[2]);
}

#[test]
fn metal_audio_encoder_matches_cpu_and_cross_kv_circuit_breaker() {
    let Some(_gpu) = test_gpu() else {
        return;
    };
    let _guard = crate::gpu::test_lock();
    super::super::FAILURES.store(0, Ordering::SeqCst);

    let (mels, d, heads, ffn, t) = (16usize, 64usize, 1usize, 128usize, 19usize);
    let in_len = 2 * t;
    let mel = det_vec(in_len * mels, 601, 0.5);
    let embed = det_vec(t * d, 602, 0.2);

    let conv1_w = det_vec(d * 3 * mels, 603, 0.15);
    let conv1_b = det_vec(d, 604, 0.1);
    let conv2_w = det_vec(d * 3 * d, 605, 0.12);
    let conv2_b = det_vec(d, 606, 0.1);

    let qkv_w = det_vec(3 * d * d, 607, 0.12);
    let qkv_b = det_vec(3 * d, 608, 0.05);
    let out_w = det_vec(d * d, 609, 0.12);
    let out_b = det_vec(d, 610, 0.05);
    let fc1_w = det_vec(ffn * d, 611, 0.12);
    let fc1_b = det_vec(ffn, 612, 0.05);
    let fc2_w = det_vec(d * ffn, 613, 0.12);
    let fc2_b = det_vec(d, 614, 0.05);
    let ln_aw = vec![1.05f32; d];
    let ln_ab = vec![0.02f32; d];
    let ln_fw = vec![0.95f32; d];
    let ln_fb = vec![-0.01f32; d];
    let final_w = vec![1.1f32; d];
    let final_b = vec![0.03f32; d];

    let mk_f32 = |n, k, w: &[f32], b: Option<&[f32]>| -> crate::gpu::encoder::Mat {
        let l = crate::gpu::Layer::f32(n, k, w, b, crate::gpu::Upload::AtLoad).unwrap();
        crate::gpu::encoder::Mat::from_layer(&l)
    };
    let enc = audio_encoder::AudioEncoder::build(
        audio_encoder::Cfg {
            mels: mels as u32,
            d: d as u32,
            heads: heads as u32,
            ffn: ffn as u32,
            positions: t as u32,
            keep: 1,
        },
        mk_f32(d, 3 * mels, &conv1_w, Some(&conv1_b)),
        mk_f32(d, 3 * d, &conv2_w, Some(&conv2_b)),
        &embed,
        vec![audio_encoder::LayerUpload {
            norm_attn: (&ln_aw, &ln_ab, 1e-5),
            norm_ffn: (&ln_fw, &ln_fb, 1e-5),
            qkv: mk_f32(3 * d, d, &qkv_w, Some(&qkv_b)),
            out: mk_f32(d, d, &out_w, Some(&out_b)),
            fc1: mk_f32(ffn, d, &fc1_w, Some(&fc1_b)),
            fc2: mk_f32(d, ffn, &fc2_w, Some(&fc2_b)),
        }],
        (&final_w, &final_b, 1e-5),
    )
    .unwrap();

    let got_enc = enc.encode(&mel).unwrap().values;

    // CPU reference.
    let c1_in = crate::layers::conv_columns(&mel, (in_len, mels), (3, 1, 1), in_len);
    let mut c1_out = cpu_linear_bias(&c1_in, &conv1_w, Some(&conv1_b), in_len, d, 3 * mels);
    activation::gelu(&mut c1_out);
    let c2_in = crate::layers::conv_columns(&c1_out, (in_len, d), (3, 2, 1), t);
    let mut stream = cpu_linear_bias(&c2_in, &conv2_w, Some(&conv2_b), t, d, 3 * d);
    activation::gelu(&mut stream);
    for (s, &e) in stream.iter_mut().zip(&embed) {
        *s += e;
    }

    let mut normed = vec![0.0f32; t * d];
    for r in 0..t {
        normed[r * d..(r + 1) * d].copy_from_slice(&cpu_layernorm_row(
            &stream[r * d..(r + 1) * d],
            &ln_aw,
            &ln_ab,
            1e-5,
        ));
    }
    let qkv = cpu_linear_bias(&normed, &qkv_w, Some(&qkv_b), t, 3 * d, d);
    let mut ctx = vec![0.0f32; t * d];
    let scale = 1.0 / (64.0f32).sqrt();
    for qi in 0..t {
        let q_row = &qkv[qi * 3 * d..qi * 3 * d + d];
        let mut scores = Vec::with_capacity(t);
        let mut max_s = f32::NEG_INFINITY;
        for kj in 0..t {
            let k_row = &qkv[kj * 3 * d + d..kj * 3 * d + 2 * d];
            let s = q_row.iter().zip(k_row).map(|(&a, &b)| a * b).sum::<f32>() * scale;
            max_s = max_s.max(s);
            scores.push(s);
        }
        let exps: Vec<f32> = scores.into_iter().map(|s| (s - max_s).exp()).collect();
        let inv = 1.0 / exps.iter().sum::<f32>();
        for (kj, &p) in exps.iter().enumerate() {
            let w = p * inv;
            let v_row = &qkv[kj * 3 * d + 2 * d..kj * 3 * d + 3 * d];
            for c in 0..d {
                ctx[qi * d + c] += w * v_row[c];
            }
        }
    }
    let out_attn = cpu_linear_bias(&ctx, &out_w, Some(&out_b), t, d, d);
    for (s, &a) in stream.iter_mut().zip(&out_attn) {
        *s += a;
    }
    for r in 0..t {
        normed[r * d..(r + 1) * d].copy_from_slice(&cpu_layernorm_row(
            &stream[r * d..(r + 1) * d],
            &ln_fw,
            &ln_fb,
            1e-5,
        ));
    }
    let mut h_ffn = cpu_linear_bias(&normed, &fc1_w, Some(&fc1_b), t, ffn, d);
    activation::gelu(&mut h_ffn);
    let out_ffn = cpu_linear_bias(&h_ffn, &fc2_w, Some(&fc2_b), t, d, ffn);
    for (s, &f) in stream.iter_mut().zip(&out_ffn) {
        *s += f;
    }
    let mut want_enc = vec![0.0f32; t * d];
    for r in 0..t {
        want_enc[r * d..(r + 1) * d].copy_from_slice(&cpu_layernorm_row(
            &stream[r * d..(r + 1) * d],
            &final_w,
            &final_b,
            1e-5,
        ));
    }
    assert_close_metal(&got_enc, &want_enc, 2e-2, "metal audio_encoder");

    // Cross-KV fused projection + 3-failure circuit breaker.
    assert!(enc.encode_cross_kv(&mel).is_err());
    let ck_w = det_vec(2 * d * d, 620, 0.15);
    let ck_b = det_vec(2 * d, 621, 0.05);
    enc.attach_cross_kv(vec![mk_f32(2 * d, d, &ck_w, Some(&ck_b))])
        .unwrap();
    let got_ck = enc.encode_cross_kv(&mel).unwrap().values;
    let want_ck = cpu_linear_bias(&want_enc, &ck_w, Some(&ck_b), t, 2 * d, d);
    assert_close_metal(&got_ck, &want_ck, 2e-2, "metal audio_encoder cross_kv");

    for step in 0..super::super::MAX_FAILURES {
        enc.fail_next_cross_kv();
        assert!(enc.try_encode_cross_kv(&mel).is_none());
        let expect_avail = step + 1 < super::super::MAX_FAILURES;
        assert_eq!(enc.cross_kv_available(), expect_avail);
        if !expect_avail {
            assert!(!enc.has_cross_kv_staging());
            assert!(enc.try_encode_cross_kv(&mel).is_none());
            assert!(enc.encode_cross_kv(&mel).is_err());
        }
    }
    super::super::FAILURES.store(0, Ordering::SeqCst);
    assert!(enc.encode(&mel).is_ok());
    enc.attach_cross_kv(vec![mk_f32(2 * d, d, &ck_w, Some(&ck_b))])
        .unwrap();
    assert!(enc.cross_kv_available() && enc.has_cross_kv_staging());
    assert!(enc.try_encode_cross_kv(&mel).is_some());
    super::super::FAILURES.store(0, Ordering::SeqCst);
}

#[test]
fn metal_fastconformer_encoder_matches_cpu_and_reach_growth() {
    let Some(_gpu) = test_gpu() else {
        return;
    };
    let _guard = crate::gpu::test_lock();
    let (d, f, heads, kernel) = (64usize, 128usize, 2usize, 5usize);
    let hd = d / heads;
    let initial_reach = 8usize;
    let mk_sine = |r: usize| -> Vec<f32> { det_vec((2 * r + 1) * d, 700 + r as u32, 0.5) };
    let sine0 = mk_sine(initial_reach);
    // 19 frames grow the reach from 8 inside `encode`. A take of 0.1 s has one.
    for frames in [19usize, 1, 2, 5] {
        let x_in = det_vec(frames * d, 701, 0.4);

        let ff1_u_w = det_vec(f * d, 702, 0.15);
        let ff1_d_w = det_vec(d * f, 703, 0.15);
        let qkv_w = det_vec(3 * d * d, 704, 0.15);
        let o_w = det_vec(d * d, 705, 0.15);
        let pw1_w = det_vec(2 * d * d, 706, 0.15);
        let pw2_w = det_vec(d * d, 707, 0.15);
        let ff2_u_w = det_vec(f * d, 708, 0.15);
        let ff2_d_w = det_vec(d * f, 709, 0.15);
        let rel_k_w = det_vec(d * d, 710, 0.15);

        let nw: [[Vec<f32>; 2]; 5] = [
            [vec![1.05; d], det_vec(d, 711, 0.02)],
            [vec![0.95; d], det_vec(d, 712, 0.02)],
            [vec![1.02; d], det_vec(d, 713, 0.02)],
            [vec![0.98; d], det_vec(d, 714, 0.02)],
            [vec![1.03; d], det_vec(d, 715, 0.02)],
        ];
        let bias_u = det_vec(d, 716, 0.05);
        let bias_v = det_vec(d, 717, 0.05);
        let dw = det_vec(kernel * d, 718, 0.2);
        let bn_scale = vec![1.05f32; d];
        let bn_shift = det_vec(d, 719, 0.03);

        let mk = |n, k, w: &[f32]| -> fastconformer::Mat {
            let l = crate::gpu::Layer::f32(n, k, w, None, crate::gpu::Upload::AtLoad).unwrap();
            fastconformer::Mat::from_layer(&l)
        };
        let enc = fastconformer::Encoder::build(
            fastconformer::Cfg {
                d: d as u32,
                f: f as u32,
                heads: heads as u32,
                kernel: kernel as u32,
                input_scale: 0.25,
                min_reach: 4,
                ff_w1: 0.5,
                conv_w1: 1.0,
                norm_eps: 1e-5,
            },
            vec![fastconformer::LayerUpload {
                norms: [
                    (&nw[0][0], &nw[0][1]),
                    (&nw[1][0], &nw[1][1]),
                    (&nw[2][0], &nw[2][1]),
                    (&nw[3][0], &nw[3][1]),
                    (&nw[4][0], &nw[4][1]),
                ],
                mats: vec![
                    mk(f, d, &ff1_u_w),
                    mk(d, f, &ff1_d_w),
                    mk(3 * d, d, &qkv_w),
                    mk(d, d, &o_w),
                    mk(2 * d, d, &pw1_w),
                    mk(d, d, &pw2_w),
                    mk(f, d, &ff2_u_w),
                    mk(d, f, &ff2_d_w),
                ],
                rel_k: mk(d, d, &rel_k_w),
                bias_u: &bias_u,
                bias_v: &bias_v,
                dw: &dw,
                bn_scale: &bn_scale,
                bn_shift: &bn_shift,
            }],
            &sine0,
            initial_reach as u32,
        )
        .unwrap();

        let got = enc.encode(&x_in, frames, mk_sine).unwrap();

        // Exact CPU reference matching grown reach `18`.
        let grown_reach = match frames > initial_reach + 1 {
            true => (frames - 1).max(4).max(initial_reach * 2),
            false => initial_reach,
        };
        let sine_grown = mk_sine(grown_reach);
        let mut x: Vec<f32> = x_in.iter().map(|&v| v * 0.25).collect();
        let ln_all = |src: &[f32], w: &[f32], b: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; frames * d];
            for r in 0..frames {
                out[r * d..(r + 1) * d].copy_from_slice(&cpu_layernorm_row(
                    &src[r * d..(r + 1) * d],
                    w,
                    b,
                    1e-5,
                ));
            }
            out
        };

        // FFN1
        let mut h = cpu_linear_bias(
            &ln_all(&x, &nw[0][0], &nw[0][1]),
            &ff1_u_w,
            None,
            frames,
            f,
            d,
        );
        for v in h.iter_mut() {
            *v = silu_f32(*v);
        }
        let res1 = cpu_linear_bias(&h, &ff1_d_w, None, frames, d, f);
        for (xv, &rv) in x.iter_mut().zip(&res1) {
            *xv += 0.5 * rv;
        }

        // Rel-pos MHA
        let qkv = cpu_linear_bias(
            &ln_all(&x, &nw[1][0], &nw[1][1]),
            &qkv_w,
            None,
            frames,
            3 * d,
            d,
        );
        let rel_len = 2 * grown_reach + 1;
        let rel = cpu_linear_bias(&sine_grown, &rel_k_w, None, rel_len, d, d);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut ctx = vec![0.0f32; frames * d];
        for head in 0..heads {
            for i in 0..frames {
                let mut scores = Vec::with_capacity(frames);
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..frames {
                    let pos = grown_reach as isize + j as isize - i as isize;
                    let r_off = (pos as usize) * d + head * hd;
                    let mut acc = 0.0f32;
                    for c in 0..hd {
                        let qv = qkv[i * 3 * d + head * hd + c];
                        let kv = qkv[j * 3 * d + d + head * hd + c];
                        let bu = bias_u[head * hd + c];
                        let bv = bias_v[head * hd + c];
                        acc += (qv + bu) * kv + (qv + bv) * rel[r_off + c];
                    }
                    acc *= scale;
                    max_s = max_s.max(acc);
                    scores.push(acc);
                }
                let exps: Vec<f32> = scores.into_iter().map(|s| (s - max_s).exp()).collect();
                let inv = 1.0 / exps.iter().sum::<f32>();
                for (j, &p) in exps.iter().enumerate() {
                    let w = p * inv;
                    for c in 0..hd {
                        ctx[i * d + head * hd + c] += w * qkv[j * 3 * d + 2 * d + head * hd + c];
                    }
                }
            }
        }
        let attn_out = cpu_linear_bias(&ctx, &o_w, None, frames, d, d);
        for (xv, &rv) in x.iter_mut().zip(&attn_out) {
            *xv += rv;
        }

        // Conv
        let pw1_out = cpu_linear_bias(
            &ln_all(&x, &nw[2][0], &nw[2][1]),
            &pw1_w,
            None,
            frames,
            2 * d,
            d,
        );
        let mut gated = vec![0.0f32; frames * d];
        for r in 0..frames {
            for c in 0..d {
                gated[r * d + c] = pw1_out[r * 2 * d + c] * sigmoid_f32(pw1_out[r * 2 * d + d + c]);
            }
        }
        let mut dw_out = vec![0.0f32; frames * d];
        let pad = (kernel - 1) / 2;
        for r in 0..frames {
            for c in 0..d {
                let mut acc = 0.0f32;
                for kk in 0..kernel {
                    let s = r as isize + kk as isize - pad as isize;
                    if s >= 0 && (s as usize) < frames {
                        acc += dw[kk * d + c] * gated[s as usize * d + c];
                    }
                }
                dw_out[r * d + c] = silu_f32(acc * bn_scale[c] + bn_shift[c]);
            }
        }
        let conv_out = cpu_linear_bias(&dw_out, &pw2_w, None, frames, d, d);
        for (xv, &rv) in x.iter_mut().zip(&conv_out) {
            *xv += rv;
        }

        // FFN2 + norm_out
        let mut h2 = cpu_linear_bias(
            &ln_all(&x, &nw[3][0], &nw[3][1]),
            &ff2_u_w,
            None,
            frames,
            f,
            d,
        );
        for v in h2.iter_mut() {
            *v = silu_f32(*v);
        }
        let res2 = cpu_linear_bias(&h2, &ff2_d_w, None, frames, d, f);
        for (xv, &rv) in x.iter_mut().zip(&res2) {
            *xv += 0.5 * rv;
        }
        let want = ln_all(&x, &nw[4][0], &nw[4][1]);

        assert_close_metal(
            &got,
            &want,
            2e-2,
            &format!("metal fastconformer, {frames} frames"),
        );
    }

    // Also exercise FastConformer with all-ternary weights (`d=128`, `kernel=3`).
    let (td, tf, thead, tk, tt) = (128usize, 128usize, 2usize, 3usize, 17usize);
    let make_tern = |rows: usize, cols: usize, s: u32| -> (fastconformer::Mat, Vec<f32>) {
        let words_per = cols / 16;
        let groups_per = cols / 128;
        let raw = det_vec(rows * cols, s, 1.5);
        let mut codes = vec![0u32; rows * words_per];
        for r in 0..rows {
            for w in 0..words_per {
                let mut packed = 0u32;
                for l in 0..16 {
                    let v = raw[r * cols + w * 16 + l];
                    let q = if v < -0.4 {
                        0u32
                    } else if v > 0.4 {
                        2
                    } else {
                        1
                    };
                    packed |= q << (l * 2);
                }
                codes[r * words_per + w] = packed;
            }
        }
        let scales: Vec<f32> = det_vec(rows * groups_per, s + 5, 0.25)
            .into_iter()
            .map(|v| v.abs() + 0.02)
            .collect();
        let mat = fastconformer::Mat::from_metal(
            &Layer::ternary(rows, cols, &codes, &scales, None).unwrap(),
        );
        let mut wf = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for w in 0..words_per {
                let word = codes[r * words_per + w];
                let sc = scales[r * groups_per + w / 8];
                for l in 0..16 {
                    wf[r * cols + w * 16 + l] = (((word >> (l * 2)) & 3) as i32 - 1) as f32 * sc;
                }
            }
        }
        (mat, wf)
    };
    let (t_ff1_u, _) = make_tern(tf, td, 801);
    let (t_ff1_d, _) = make_tern(td, tf, 802);
    let (t_qkv, _) = make_tern(3 * td, td, 803);
    let (t_o, _) = make_tern(td, td, 804);
    let (t_pw1, _) = make_tern(2 * td, td, 805);
    let (t_pw2, _) = make_tern(td, td, 806);
    let (t_ff2_u, _) = make_tern(tf, td, 807);
    let (t_ff2_d, _) = make_tern(td, tf, 808);
    let (t_rel_k, _) = make_tern(td, td, 809);
    let t_one = vec![1.0f32; td];
    let t_zero = vec![0.0f32; td];
    let t_dw = det_vec(tk * td, 810, 0.15);
    let t_sine = |r: usize| det_vec((2 * r + 1) * td, 820 + r as u32, 0.4);
    let t_enc = fastconformer::Encoder::build(
        fastconformer::Cfg {
            d: td as u32,
            f: tf as u32,
            heads: thead as u32,
            kernel: tk as u32,
            input_scale: 1.0,
            min_reach: 16,
            ff_w1: 0.5,
            conv_w1: 1.0,
            norm_eps: 1e-5,
        },
        vec![fastconformer::LayerUpload {
            norms: [
                (&t_one, &t_zero),
                (&t_one, &t_zero),
                (&t_one, &t_zero),
                (&t_one, &t_zero),
                (&t_one, &t_zero),
            ],
            mats: vec![t_ff1_u, t_ff1_d, t_qkv, t_o, t_pw1, t_pw2, t_ff2_u, t_ff2_d],
            rel_k: t_rel_k,
            bias_u: &t_zero,
            bias_v: &t_zero,
            dw: &t_dw,
            bn_scale: &t_one,
            bn_shift: &t_zero,
        }],
        &t_sine(16),
        16,
    )
    .unwrap();
    let t_got = t_enc
        .encode(&det_vec(tt * td, 830, 0.4), tt, t_sine)
        .unwrap();
    assert_eq!(t_got.len(), tt * td);
    assert!(t_got.iter().all(|v| v.is_finite()));
}

#[test]
fn apple_gpu_and_weight_bytes_contract() {
    let Some(_) = test_gpu() else {
        return;
    };
    let _guard = crate::gpu::test_lock();
    let gpu = crate::gpu::Gpu::get().expect("Gpu::get");
    assert!(gpu.path().contains("Metal"));
    assert!(gpu.shader_f16());
    assert!(gpu.supports_int8());
    assert!(crate::gpu::can_fuse_gelu());

    let before = crate::gpu::weight_bytes();
    {
        let layer = crate::gpu::Layer::f32(
            64,
            128,
            &vec![0.1f32; 64 * 128],
            None,
            crate::gpu::Upload::AtLoad,
        )
        .unwrap();
        let after_load = crate::gpu::weight_bytes();
        assert!(after_load > before);
        let mat = crate::gpu::encoder::Mat::from_layer(&layer);
        drop(mat);
        assert_eq!(crate::gpu::weight_bytes(), after_load);
    }
    assert_eq!(crate::gpu::weight_bytes(), before);
}

/// A row whose SIMD groups read the first sum after the second has replaced it is wrong
/// by itself: equal rows then differ. It took a row in some ten thousand.
#[test]
fn metal_rows_with_two_sums_are_all_equal() {
    let _guard = crate::gpu::test_lock();
    let Some(gpu) = test_gpu() else { return };
    const ROWS: usize = 4096;
    const ROUNDS: usize = 100;
    let d = 1024usize;
    let cols = 126usize;
    let tile = |row: &[f32]| row.repeat(ROWS);
    // A mean and a largest score far from zero: a wrong one shows.
    let row: Vec<f32> = det_vec(d, 7, 2.0).iter().map(|x| x + 3.0).collect();
    let score_row: Vec<f32> = det_vec(cols, 9, 4.0).iter().map(|x| x + 5.0).collect();
    let scores = tile(&score_row);
    let b_x = gpu.upload_pod(&tile(&row), false).unwrap();
    let b_w = gpu.upload_pod(&vec![1.0f32; d], false).unwrap();
    let b_half = gpu.alloc_shared(ROWS * d * 2, false).unwrap();
    let b_f32 = gpu.alloc_shared(ROWS * d * 4, false).unwrap();
    let mut b_scores = gpu.alloc_shared(ROWS * cols * 4, false).unwrap();
    let softmax = gpu.encoder_pipeline("softmax_rows_f32", &[], &[]).unwrap();

    let odd = |values: &[u8], bytes: usize| {
        let first = &values[..bytes];
        values.chunks_exact(bytes).filter(|r| *r != first).count()
    };
    let mut wrong = [0usize; 3];
    for _ in 0..ROUNDS {
        b_scores.write_pod(0, &scores);
        let cb = gpu.command_buffer().unwrap();
        let enc = MetalGpu::compute_encoder(&cb).unwrap();
        for (out, out_f32) in [(&b_half, false), (&b_f32, true)] {
            gpu.encode_layernorm(
                &enc,
                (&b_x, 0),
                (&b_w, 0),
                None,
                (out, 0),
                ROWS,
                d,
                1e-5,
                out_f32,
            )
            .unwrap();
        }
        enc.setComputePipelineState(&softmax);
        set_buf(&enc, &b_scores, 0, 0);
        set_bytes(&enc, &[ROWS as u32, cols as u32], 1);
        dispatch_tg(&enc, (ROWS, 1, 1), (256, 1, 1));
        enc.finish();
        let _ = MetalGpu::commit(cb).wait().unwrap();
        for (i, (buf, bytes)) in [(&b_half, d * 2), (&b_f32, d * 4), (&b_scores, cols * 4)]
            .into_iter()
            .enumerate()
        {
            let mut out = vec![0u8; ROWS * bytes];
            buf.read_bytes(0, &mut out);
            wrong[i] += odd(&out, bytes);
        }
    }
    assert_eq!(
        wrong,
        [0; 3],
        "odd rows of layernorm_rows, layernorm_rows_f32, softmax_rows_f32 in {} each",
        ROWS * ROUNDS
    );
}

#[test]
fn metal_fastconformer_softmax_matches_full_threadgroup() {
    let _guard = crate::gpu::test_lock();
    let Some(gpu) = test_gpu() else { return };
    let pipe = gpu.encoder_pipeline("softmax_rows_f32", &[], &[]).unwrap();
    const ROWS: usize = 5;
    for cols in [1, 31, 32, 33, 95, 126, 255, 256, 257, 513] {
        let scores = det_vec(ROWS * cols, 17, 4.0);
        let run = |threads| {
            let buf = gpu.upload_pod(&scores, false).unwrap();
            let cb = gpu.command_buffer().unwrap();
            let enc = MetalGpu::compute_encoder(&cb).unwrap();
            enc.setComputePipelineState(&pipe);
            set_buf(&enc, &buf, 0, 0);
            set_bytes(&enc, &[ROWS as u32, cols as u32], 1);
            dispatch_tg(&enc, (ROWS, 1, 1), (threads, 1, 1));
            enc.finish();
            MetalGpu::commit(cb).wait().unwrap();
            let mut out = vec![0.0f32; scores.len()];
            buf.read_pod(0, &mut out);
            out
        };
        let got = run(fastconformer::softmax_threads(cols));
        assert_eq!(got, run(256), "row width {cols}");
        for (input, output) in scores.chunks(cols).zip(got.chunks(cols)) {
            let max = input.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = input.iter().map(|x| (x - max).exp()).sum();
            for (&x, &y) in input.iter().zip(output) {
                assert!((y - (x - max).exp() / sum).abs() < 1e-6, "row width {cols}");
            }
        }
    }
}

#[test]
fn metal_fastconformer_attention_preserves_fma_order() {
    use fastconformer::ATTENTION_TILE;
    let Some(gpu) = test_gpu() else { return };
    let _guard = crate::gpu::test_lock();
    let rel_pipe = gpu
        .encoder_pipeline("rel_pos_scores_half", &[], &[])
        .unwrap();
    let sum_pipe = gpu
        .encoder_pipeline("attn_weighted_sum_half", &[], &[])
        .unwrap();
    for (t, heads, hd) in [
        (1usize, 1, 3),
        (17, 2, 31),
        (32, 2, 32),
        (50, 3, 37),
        (65, 8, 128),
    ] {
        let d = heads * hd;
        let reach = t - 1;
        let rel_len = 2 * reach + 1;
        let scale = 1.0 / (hd as f32).sqrt();
        let half = |n, seed| {
            det_vec(n, seed, 0.3)
                .into_iter()
                .map(|x| f32_to_f16(x + 0.5))
                .collect::<Vec<_>>()
        };
        let qkv = half(t * 3 * d, 820);
        let rel = half(rel_len * d, 821);
        let u = det_vec(d, 822, 0.1);
        let v = det_vec(d, 823, 0.1);
        let qkv_buf = gpu.upload_pod(&qkv, false).unwrap();
        let rel_buf = gpu.upload_pod(&rel, false).unwrap();
        let u_buf = gpu.upload_pod(&u, false).unwrap();
        let v_buf = gpu.upload_pod(&v, false).unwrap();
        let scores_buf = gpu.alloc_shared(heads * t * t * 4, false).unwrap();
        let out_buf = gpu.alloc_shared(t * d * 2, false).unwrap();
        let cb = gpu.command_buffer().unwrap();
        let enc = MetalGpu::compute_encoder(&cb).unwrap();
        let shape = [t as u32, d as u32, heads as u32, hd as u32];
        let params = [
            shape[0],
            shape[1],
            shape[2],
            shape[3],
            reach as u32,
            scale.to_bits(),
        ];
        let grid = |cols: usize| {
            (
                cols.div_ceil(ATTENTION_TILE),
                t.div_ceil(ATTENTION_TILE),
                heads,
            )
        };
        enc.setComputePipelineState(&rel_pipe);
        set_buf(&enc, &qkv_buf, 0, 0);
        set_buf(&enc, &rel_buf, 0, 1);
        set_buf(&enc, &u_buf, 0, 2);
        set_buf(&enc, &v_buf, 0, 3);
        set_buf(&enc, &scores_buf, 0, 4);
        set_bytes(&enc, &params, 5);
        dispatch_tg(&enc, grid(t), (16, 16, 1));
        // Use the raw scores so the exact comparison excludes softmax rounding.
        enc.setComputePipelineState(&sum_pipe);
        set_buf(&enc, &scores_buf, 0, 0);
        set_buf(&enc, &qkv_buf, 0, 1);
        set_buf(&enc, &out_buf, 0, 2);
        set_bytes(&enc, &shape, 3);
        dispatch_tg(&enc, grid(hd), (16, 16, 1));
        enc.finish();
        MetalGpu::commit(cb).wait().unwrap();
        let mut scores = vec![0.0f32; heads * t * t];
        let mut out = vec![0u16; t * d];
        scores_buf.read_pod(0, &mut scores);
        out_buf.read_pod(0, &mut out);
        for h in 0..heads {
            for i in 0..t {
                let row = &scores[(h * t + i) * t..][..t];
                for (j, &got) in row.iter().enumerate() {
                    let mut acc = 0.0;
                    for c in 0..hd {
                        let col = h * hd + c;
                        let q = f16_to_f32(qkv[i * 3 * d + col]);
                        let k = f16_to_f32(qkv[j * 3 * d + d + col]);
                        let r = f16_to_f32(rel[(h * rel_len + reach + j - i) * hd + c]);
                        acc = (q + u[col]).mul_add(k, (q + v[col]).mul_add(r, acc));
                    }
                    assert_eq!(got.to_bits(), (acc * scale).to_bits(), "score {h}/{i}/{j}");
                }
                for c in 0..hd {
                    let col = h * hd + c;
                    let mut acc = 0.0;
                    for (j, &s) in row.iter().enumerate() {
                        acc = s.mul_add(f16_to_f32(qkv[j * 3 * d + 2 * d + col]), acc);
                    }
                    assert_eq!(out[i * d + col], f32_to_f16(acc), "value {h}/{i}/{c}");
                }
            }
        }
    }
}
