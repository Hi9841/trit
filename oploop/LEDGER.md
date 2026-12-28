# GPU optimization session, 2026-12-03

Control: `219181d` plus the existing reduction barriers and their test. Frozen release binaries and raw samples are in `target/trit-oploop/neon-xhigh/`. The CLI SHA-256 is `b0e2bbb0409ff3e803f7e65016e99f7c62342a8e8ccca9c1812a3c3313d259ac`. Build: `cargo build --release --locked --workspace`, Rust 1.100.0. Windows x64, Ryzen 9 7950X3D, NVIDIA RTX 4090, HiOS power plan (unchanged). No native Metal or Linux measurement yet.

Primary journey: warm English Parakeet Redux dictation on the 16 `tts16` clips. Run `oploop/gpu_pair.py` on one backend at a time under its exclusive lock. Each of eight AB/BA pairs starts a process for each side, discards its first clip and compares all transcript strings. Count a gain only at a median reduction of at least 5% and paired p < 0.01. Qualify with `ab.py` and the longer recordings before shipping; no changed text or increased subset error totals. Verify GPU use; exclude fallback. Report startup separately from warm latency. Do not transfer timing claims between adapters, OSes or backends.

In the preceding Redux profile, the 20.95 s clip took 45.5 ms warm, with 19.7 ms of GPU matrix products. A 20% decrease in product time could remove 3.94 ms (8.7% wall time) if the rest stays unchanged. Eliminating the 0.5 ms SiLU pass alone cannot clear the 5% gate on this clip. These are bounds for this clip, not predictions for the panel. Previous correctness floor and full-corpus results are in `target/trit-oploop/s1203/session.md`.

Live Vulkan A/A: eight pairs, 16 clips each, same text throughout. Median absolute paired change 2.20%, signed B/A median 0.9975, p = 0.727. Raw data: `aa-vulkan.json`.

Live DX12 A/A on the same panel: median absolute paired change 4.84%, B/A median 0.9910, p = 1.0. The CLI found the same RTX 4090 on both sides for each API (`aa-dx12.json`).

Separate timestamp runs (`live-profile.json`), two identical calls per process, reported here for the second call. On `med-01` the Vulkan product time was 14.3 ms of 25.0 ms wall and DX12 was 13.5 of 22.1 ms. On `long-01`, Vulkan was 21.6 of 47.6 ms and DX12 21.1 of 41.8 ms. `short-01` produced no encoder timestamps on either API: the 48-frame cutoff selected CPU, as intended. It is a protected regression journey, not evidence about a GPU kernel. With the disk cache warm, process wall time including load, two transcriptions and exit was 0.34 to 0.41 s on Vulkan and 7.73 to 7.77 s on DX12. This is not a breakdown of initialization or compilation time.

Control checks: serial Vulkan workspace tests 23/23 plus one doctest; CPU-only 18/18 plus one doctest; release workspace Clippy and format check passed. Default parallel workspace tests aborted twice with Windows `0xc0000409`, including with the DXC tools on PATH. The harness did not identify a failing test. Both aborts were on the unchanged control; the serial test pass is not evidence that the concurrency failure is fixed.

A fresh `doctor` process without model inference took 5.03 to 5.51 s on DX12 versus 0.164 to 0.168 s on Vulkan (bracketed DX12/Vulkan/Vulkan/DX12, two samples per backend, warm on-disk caches, `doctor-process.json`). A GPU-startup candidate should be tested on *time to first transcript*, not credited with all the time in `doctor` or counted as a warm inference improvement.

## Whisper: test one premise before moving the encoder

Neon proposed a resident encoder, online softmax and a fused feed-forward pair together. We did not accept the proposed tolerance instead of exact text or assume Vulkan numbers applied to Metal. A live Whisper large-v3-turbo Q8_0 profile confirmed a warm 509 ms GPU call on Vulkan versus 653 ms CPU on one 5.125 s clip; CPU attention (including head-major copy) took 417 ms across two GPU calls. This justifies profiling attention separately, not a forecast for rewriting the encoder.

The cheaper independent test: keep the existing projections and existing GELU shader; let DX12 reuse the Vulkan single-submission pair, avoiding a readback and re-upload of the intermediate. The pilot forced the test to fail rather than skip if the GPU, pipeline or SIMD reference was unavailable. Its shader output and end-to-end pair matched the existing bitwise reference on this device. That test is not an all-input float proof. The kept dispatch is restricted to RTX 4090 PCI `10de:2684`; other DX12 adapters and Metal keep the old route. Compile the optional DX12 pipeline only on first use. No change to `Device::Auto`. Do not infer a VRAM traffic number from latency alone.

| Forced DX12, Whisper large-v3-turbo Q8_0 | Control | Candidate | Check |
|---|---:|---:|---|
| Pilot, warm `tts16`, three A/B rounds | 731.6 ms | 551.9 ms | Median of round medians. Per-clip reduction 23.9%, paired p = 0.000031. |
| Final, warm `tts16`, three rounds in reverse order | 726.6 ms (725.8 to 726.7) | 538.5 ms (538.0 to 558.7) | Per-clip reduction 25.1%, paired p = 0.000031. All 16 transcripts matched in every round. |
| Full corpus, all four sets | 223 word errors | 223 word errors | Final CLI's paired FFI build gave identical text on 456/456; clean 55, other 149, tech 17, tts16 2. One correctness pass, not a separate controlled timing estimate. |
| New process through first transcript, disk caches warm | 6.74 s | 6.29 s | Medians over four AB/BA pairs; all texts matched. Not a cold-boot or significant speed claim. |
| Three long-clean files, warm | 2.74 s | 2.35 s | Medians over two AB/BA pairs; all texts matched. Small regression panel, not a corpus-wide claim. |

On the reversed short panel the benchmark reported median private bytes / peak process working set of 2862 / 1893 MiB (control) versus 2829 / 1894 MiB (candidate). On the separate full runs the peak was 1878 versus 1931 MiB. Neither number measures VRAM. Raw samples: `qualified-reverse.json`, `qualified-full.json`, `dx12-whisper-full.json`, `qualified-journeys.json` in the session directory. Final CLI SHA-256 `c586fe49b54f44fbce5d1b968cb5dc496b453d8d2348afdbb037cdb7d8cde80b`.

**CPU discovery:** A CPU-only pair in a GPU-enabled build used to call `Gpu::get()` before discovering it had no GPU weights. Skipping that lookup reduced Whisper tiny's first CPU transcription on `med-01` from median 5551 ms to 34 ms, eight fresh-process pairs with DX12 selected and exact text in each (8/8, two-sided sign p = 0.0078125). This is initialization, not a faster CPU kernel. No corresponding saving is claimed for builds already compiled without `gpu`.

Protected warm journeys: over the 200 clean clips, Whisper tiny CPU was 31.5 vs 31.3 ms (three rounds; per-clip B/A 0.995, below the useful margin), with 231 errors and identical transcripts throughout. Parakeet Redux `tts16`, eight blocks per API: Vulkan B/A 0.999, DX12 1.023, both sign p = 0.289, identical texts. Neither delta establishes a speed change. GPU timings are specific to Windows driver 621.01; Metal and other DX12 GPUs were deliberately not enabled. All benchmark locks were released and no host settings were changed.

**Verification:** Lean and Rust tests are described in `verification/README.md`. On Windows the final serial suite passed 27 workspace library tests and one doctest, and 22 CPU-only library tests and one doctest. The focused production DX12 bitwise test passed with `TRIT_TEST_REQUIRE_GELU=1`; that flag forbids skipping. CPU and default-feature release Clippy, format, and the 150-mutation file regression suite passed. Cross-checks including test targets passed for Apple arm64 and x86-64 and Linux arm64-musl. No native Mac, Linux, Intel GPU or AMD GPU timing or hosted CI run is claimed. Source changes are uncommitted. The three pre-existing encoder/barrier edits remain untouched.

## Resident GPU `audio_encoder::Encoder` + `flash_attn.wgsl` (Hydrogen `xhigh` implementation)

Control A for this iteration: frozen binaries `target/trit-oploop/neon-xhigh/prev.exe` and `prev.dll` built from the end-of-run-9 working tree (which already includes the DX12 `gelu_exact` and CPU discovery fixes). Implementation was performed exclusively by Gemini 4 Hydrogen (`thought_level: xhigh`); Neon profiled, challenged, reviewed, and qualified.

**Hypothesis & scope:** In the live `whisper-large-v3-turbo` Q8_0 profile, the encoder took ~448 ms of 508.7 ms warm time on Vulkan (208.7 ms CPU attention + HeadMajor, 23.9 ms CPU layer norm, plus 98 GPU round trips and 2.02 GB copies; 130 round trips and 3.98 GB on Metal and non-4090 DX12). Moving the post-conv Transformer (`embed_positions` + `L` layers + final norm) in `src/models/parts/audio_encoder.rs` into a single-submission resident GPU encoder (`src/gpu/audio_encoder.rs`) with portable non-causal `hd = 64` tiled online-softmax attention (`src/gpu/shaders/encoder/flash_attn.wgsl`, `< 16 KB` workgroup storage, zero `-inf` arithmetic, uniform barriers for Metal/DX12/Vulkan) eliminates all per-layer host-device round trips while keeping `conv1`/`conv2` and `Device::Auto` (`gpu_gain: false`) unchanged.

- **Iteration 1 (v1 scalar `flash_attn.wgsl`, `@workgroup_size(128)`, 14,848 B shared):**
  - `whisper-large-v3-turbo` Q8_0 (`tts16`, 3 rounds, 0/16 text diffs, 2 errors each): Vulkan 510.4 ms to 264.9 ms (per-clip B/A 0.524, p = 3.1e-05, CPU time 135.4 s to 29.0 s); DX12 541.5 ms to 268.4 ms (per-clip B/A 0.503, p = 3.1e-05, CPU time 141.5 s to 28.6 s).
  - `TRIT_GPU_PROFILE=1` exposed the new hot spot: `flash_attn` took 116.3 ms of 184.9 ms GPU pass on Vulkan (117.0 ms of 185.5 ms on DX12, 63% of GPU time) due to scalar loads, 8-way shared-memory bank conflicts (`HD = 64`), low compute-to-shared-load ratio, and 6 barriers per 32-key tile.
- **Iteration 2 (v2 `vec4<f32>` `flash_attn.wgsl`, `@workgroup_size(64)`, 2x4 register tiling, stride-17 padded tiles, 4 barriers/tile, 16,128 B shared, plus `HostProducts` fallback guard refinement):**
  - `TRIT_GPU_PROFILE=1` warm clip: `flash_attn` dropped from 116.3 ms to 40.6 ms on Vulkan (-65%; total GPU pass 108.4 ms: `gemm` 65.2, `flash_attn` 40.6, `gelu` 1.1, `ln` 1.0, `res` 0.6) and from 117.0 ms to 47.0 ms on DX12 (-60%; total GPU pass 115.4 ms: `gemm` 66.1, `flash_attn` 47.0, `gelu` 0.9, `ln` 0.8, `res` 0.5).
  - Also fixed parallel GPU test crash (`0xc0000409`): `pipeline()` in `src/gpu/mod.rs` now acquires `SCOPE_LOCK` around its validation error scope, so parallel `cargo test --release --locked --workspace` passes 29/29 tests + 1 doctest.

| Model & backend (`TRIT_DEVICE=gpu`) | Control (`prev.dll`) | Resident v2 (`resident-v2.dll`) | Check |
|---|---:|---:|---|
| `whisper-large-v3-turbo` Q8_0 Vulkan, `tts16` (3 rounds) | 512.7 ms (509.4 to 518.9) | 191.2 ms (190.9 to 191.4) | Per-clip B/A 0.372 (-62.8%), paired p = 3.1e-05. Round CPU 134.7 to 28.4 s. Peak WS 1771 vs 1772 MB. 2 vs 2 errors, 0/16 diffs. |
| `whisper-large-v3-turbo` Q8_0 Vulkan, reversed `tts16` (3 rounds) | 511.0 ms (510.8 to 511.2) | 191.0 ms (190.0 to 191.5) | Per-clip A/B 2.703x faster, paired p = 3.1e-05. 2 vs 2 errors, 0/16 diffs. |
| `whisper-large-v3-turbo` Q8_0 DX12, `tts16` (3 rounds) | 533.8 ms (533.7 to 539.4) | 201.0 ms (201.0 to 201.3) | Per-clip B/A 0.376 (-62.4% vs `prev`, -72.3% vs `219181d` 726.6 ms), paired p = 3.1e-05. Round CPU 141.8 to 27.2 s. 2 vs 2 errors, 0/16 diffs. |
| `whisper-large-v3-turbo` Q8_0 DX12, reversed `tts16` (3 rounds) | 538.1 ms (536.1 to 540.2) | 201.0 ms (200.1 to 201.6) | Per-clip A/B 2.682x faster, paired p = 3.1e-05. 2 vs 2 errors, 0/16 diffs. |
| `whisper-large-v3-turbo` Q8_0 Vulkan, full 456 clips | 509.8 ms, 223 errors | 191.0 ms, 223 errors | Per-clip B/A 0.375, round CPU 3751.8 to 689.7 s, peak WS 1774 to 1755 MB. Clean 54 vs 55, other 150 vs 149, tech 17, tts16 2 (3/456 diffs). |
| `whisper-large-v3-turbo` Q8_0 DX12, full 456 clips | 538.8 ms, 223 errors | 202.4 ms, 224 errors | Per-clip B/A 0.377, round CPU 3949.7 to 705.8 s. Clean 55, other 150 vs 149, tech 17, tts16 2 (1/456 diffs). |
| `whisper-tiny` Vulkan, full 456 clips | 32.2 ms, 752 errors | 19.6 ms, 753 errors | Per-clip B/A 0.608 (-39.2%), paired p = 1.9e-76. Below J1 CPU WER floor (760). |
| `whisper-base.en` Vulkan, full 456 clips | 61.2 ms, 482 errors | 35.2 ms, 478 errors | Per-clip B/A 0.574 (-42.6%), paired p = 1.9e-76. 4 fewer word errors. |
| Cold process through first transcript (`med-01`, 4 AB/BA pairs) | Vulkan 1.614 s / DX12 6.575 s | Vulkan 1.283 s / DX12 7.405 s | Warm on-disk caches, 0/4 text diffs on each API. DX12 pays +0.83 s one-time shader compile on cold process startup. |

Raw samples in `target/trit-oploop/neon-xhigh/`: `resident-v2-vulkan-tts16.json`, `resident-v2-dx12-tts16.json`, `resident-v2-vulkan-rev.json`, `resident-v2-dx12-rev.json`, `resident-v2-vulkan-full456.json`, `resident-v2-dx12-full456.json`, `resident-v2-vulkan-tiny-full456.json`, `resident-v2-vulkan-base-full456.json`. Binary SHA-256: `resident-v2.exe` `8befe698a0f13465ac2d2febb32adda85fd139927afffee727d2fa44f6942c79`, `resident-v2.dll` `d836739e4dc9ce8084af13ef212aaaac2ada1fbbd336bd1076532838b0003eb8`.

**Lean 4 formal verification (`verification/FlashAttn.lean`):** Added pure Lean 4.19.0 proofs (zero `sorry`, axiom-audited to `propext`, `Quot.sound`, `Classical.choice` in `verification/check.py`) covering exact online-softmax tile-merging equivalence (`tile_merging_eq_flatten`, `tiles_eq_global_two_pass`, `partition_invariance`), tail-masking invariance (`tail_masking_invariance`), v2 shared-memory size (`16128 < 16384`), strided `vec4<f32>` QKV/out and padded shared-memory indexing bounds, stride-17 bank separation (`stride4_bank_properties`, `distinct_rows_mod8_distinct_banks`, `key_cols_distinct_banks`), and exact key/query tile coverage (`tile_coverage`, `q_tile_coverage`, `first_lane_always_valid`).

**Checks & limits:** Parallel workspace tests 29/29 + 1 doctest; CPU-only tests 22/22 + 1 doctest; live `TRIT_TEST_REQUIRE_GPU=1` `audio_encoder` tests 2/2 on Vulkan and 2/2 on DX12; default and CPU-only release Clippy, `cargo fmt --check`, `trit skill --check`, `git diff --check`, and `python verification/check.py` all passed. Cross-target compile checks (`--tests`) passed for `aarch64-apple-darwin`, `x86_64-apple-darwin`, and `aarch64-unknown-linux-musl` (`trit`). No native macOS Metal, Linux Vulkan, Intel GPU, or AMD GPU timings are claimed. All benchmark locks released; changes remain uncommitted.

## Single-submit GPU conv stem (`conv_columns.wgsl`) + Lean 4 `Int8.lean` (Hydrogen `xhigh` implementation)

Control A for this iteration: `target/trit-oploop/neon-xhigh/resident-v2.dll` (`resident-v2.exe`). Candidate B: `target/trit-oploop/neon-xhigh/conv-stem.dll` (`conv-stem.exe`), SHA-256 `3e0864a7edc346d3f1533def13cd21b9273f25d4a3807d76c56b509ca31efce0` (`conv-stem.exe` `a0d2bbe2829ce56a52dff186479ac62d608820d61889295024709fb83d6e3f54`). Implementation was performed exclusively by Gemini 4 Hydrogen (`thought_level: xhigh`); `flash_attn.wgsl` v2 was kept unchanged so the conv-stem A/B stays unconfounded.

- **Changes:** Added `src/gpu/shaders/encoder/conv_columns.wgsl` and folded `conv1` + `gelu_exact` + `conv2` + `gelu_exact` into `AudioEncoder::encode(mel)` (`src/gpu/audio_encoder.rs`, `src/models/parts/audio_encoder.rs`), reducing a 30-second Whisper/Voxtral/MOSS audio encoder window from 3 GPU submits (~58 MB host-device copies + 2 CPU im2col/GELU passes) to 1 GPU submit with a 1.54 MB mel upload.
- **Correctness & WER parity (exact 0-diff vs `resident-v2`):**
  - `whisper-large-v3-turbo` Q8_0 Vulkan, full 456 clips (`conv-stem-vulkan-full456.json`): **223 vs 223 word errors**, **0 of 456 texts differing** (`clean` 54, `other` 150, `tech` 17, `tts16` 2).
  - `whisper-large-v3-turbo` Q8_0 DX12, `tts16` (`conv-stem-dx12-tts16.json`): **2 vs 2 errors**, **0 of 16 texts differing**.
  - `whisper-tiny` Vulkan, `clean` 200 clips (`conv-stem-vulkan-tiny-clean.json`): **226 vs 226 errors**, **0 of 200 texts differing**.
  - `whisper-base.en` Vulkan, `clean` 200 clips (`conv-stem-vulkan-base-clean.json`): **127 vs 127 errors**, **0 of 200 texts differing**.
- **Invalid idle-host timing trial (host GPU contention):** `nvidia-smi` showed active external GPU load (`FortniteClient-Win64-Shipping.exe`, 34% to 46% RTX 4090 utilization, 121 to 145 W) during the `conv-stem` timing runs, inflating control `resident-v2` `whisper-large-v3-turbo` latency from 191.2 ms to 324.4 ms (Vulkan) and 345.9 ms (DX12). Under that contention, `whisper-tiny` still measured 31.7 to 29.2 ms (per-clip B/A 0.929, p = 9.5e-25, CPU time -9.7%), `whisper-base.en` measured 57.3 to 55.4 ms (per-clip B/A 0.947, p = 6.6e-19, CPU time -7.4%, peak WS 391 to 374 MB), and `whisper-large-v3-turbo` measured -3.6% CPU time on both APIs with 0.0 ms GPU `conv_cols` timestamp overhead. Idle-host paired timing for `resident-v2.dll` vs `conv-stem.dll` remains pending an idle GPU; no idle-host `whisper-large-v3-turbo` latency claim is made for `conv-stem` yet.
- **Lean 4 formal verification (`verification/Int8.lean`, `verification/Int8Vectors.lean`, `src/cpu/int8.rs`):** Proved VNNI unsigned-flip equivalence and `BitVec 32` non-overflow bounds for groups up to 128 (`flip_bounds`, `flip_xor_eq`, `vnni_eq_scalar`, `vnni_i32_bounds`, `vnni_prefix_i32_bounds`, `vnni_quad_step_eq`, `vnni_machine_eq_scalar`), AVX2 `maddubs` sign-trick equivalence and strict `i16` non-saturation on `[-127, 127]` plus `-128` contrast saturation (`avx2_term_eq`, `avx2_pair_no_sat`, `minus_128_saturates`, `avx2_machine_eq_scalar`), packed `Path::at` bounds and injectivity for 4-byte SIMD and `NeonMmla` 8x8 (`simdAt_lt`, `simdAt_inj`, `mmlaAt_lt`, `mmlaAt_inj`), and `conv_columns.wgsl` indexing bounds (`conv_col_out_lt`, `conv_col_in_lt`). Audited via `collectAxioms` to standard Lean axioms only; differential test `verification_int8_dot_matches_integer_oracle` checks 896 oracle vectors against production `Int8` scalar, AVX2, and VNNI paths.
- **Checks:** Parallel workspace tests 31/31 + 1 doctest; CPU-only tests 23/23 + 1 doctest; live `TRIT_TEST_REQUIRE_GPU=1` `audio_encoder` tests 3/3 on Vulkan and 3/3 on DX12; default and CPU-only release Clippy, `cargo fmt --check`, `trit skill --check`, `git diff --check`, `python verification/check.py` (all 3 Lean proof modules + 5 Rust differential tests), and cross-target `cargo check --release --locked --tests` for `aarch64-apple-darwin`, `x86_64-apple-darwin`, and `aarch64-unknown-linux-musl` (`trit`) all passed. No native macOS Metal, Linux Vulkan, Intel GPU, or AMD GPU timings are claimed. All benchmark locks released; changes remain uncommitted.

## Fused Whisper decoder `cross_kv` pass + Lean 4 `GgmlQuants.lean` (Hydrogen `xhigh` implementation)

Control A for this iteration: `target/trit-oploop/neon-xhigh/conv-stem.dll` (`conv-stem.exe`). Candidate B: `target/trit-oploop/neon-xhigh/cross-kv.dll` (`cross-kv.exe`), SHA-256 `6f4e97fb3d7dec8111fd7751a60323d75f0a076a85b11c7e35a3bd76fac8afb2` (`cross-kv.exe` `08a3e714faf4a7f1c0959fcfd9e862cd368e6e3d0e6b286b9964037738db72e5`). Implementation was performed exclusively by Gemini 4 Hydrogen (`thought_level: xhigh`).

- **Changes:** Added `AudioEncoder::attach_cross_kv` and `AudioEncoder::encode_cross_kv` (`src/gpu/audio_encoder.rs`), wired into `Encoder` (`src/models/parts/audio_encoder.rs`) and `Whisper::encode_session` (`src/models/families/whisper/model.rs`, `src/models/families/whisper/mod.rs`). On `Device::Gpu`, an entire 30-second Whisper window (conv stem + Transformer + all `L_dec` decoder `cross_kv` projections) runs in ONE GPU command submission, keeping `encoded` (`buf1`) on-device without readback or `L_dec` re-uploads and reusing `wide` scratch storage. `AudioEncoder::encode` stays unchanged for Voxtral and MOSS.
- **Correctness & WER parity (exact 0-diff vs `conv-stem`, under active Fortnite 42% GPU contention):**
  - `whisper-large-v3-turbo` Q8_0 Vulkan, full 456 clips (`cross-kv-vulkan-full456.json`): **223 vs 223 word errors**, **0 of 456 texts differing** (`clean` 54, `other` 150, `tech` 17, `tts16` 2); round CPU time -5.8% (886.3 to 835.2 s), peak working set -50 MB (1779 to 1729 MB); `TRIT_GPU_PROFILE=1` confirmed `cross_kv` runs inside the single submission.
  - `whisper-large-v3-turbo` Q8_0 DX12, `tts16` (`cross-kv-dx12-tts16.json`): **2 vs 2 errors**, **0 of 16 texts differing**; round CPU time -3.9%.
  - `whisper-tiny` Vulkan, `clean` 200 clips (`cross-kv-vulkan-tiny-clean.json`): **226 vs 226 errors**, **0 of 200 texts differing**; per-clip B/A 0.952 (p = 3.4e-13), round CPU time -9.6%, peak WS 307 to 292 MB.
  - `whisper-base.en` Vulkan, `clean` 200 clips (`cross-kv-vulkan-base-clean.json`): **127 vs 127 errors**, **0 of 200 texts differing**; per-clip B/A 0.988 (p = 0.0014), round CPU time -14.8% (6 decoder layers fused).
  - Because external GPU load (`FortniteClient-Win64-Shipping.exe`, 42% utilization, 156 W) was active throughout, idle-host paired timing (`prev.dll` vs `resident-v2.dll` vs `cross-kv.dll`) remains pending an idle GPU; no idle-host latency claim is made beyond `resident-v2`.
- **Lean 4 formal verification (`verification/GgmlQuants.lean`, `verification/GgmlVectors.lean`, `src/cpu/ggml_quants.rs`):** Proved nibble, 5-bit, and 6-bit value bounds, bit-extraction equivalence and disjointness, pack/unpack roundtrips, index bounds and bijections (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `scale_min_k4`, `Q4_K`, `Q5_K`, `Q6_K`), and GGUF block layout safety. Audited via `collectAxioms` to standard Lean axioms only; differential test `verification_ggml_expand_matches_lean_oracle` verifies bit-exact `f32` equality against Lean's oracle across all 7 block formats.
- **Checks:** Parallel workspace tests 33/33 + 1 doctest; CPU-only tests 24/24 + 1 doctest; live `TRIT_TEST_REQUIRE_GPU=1` `audio_encoder` tests 4/4 on Vulkan and 4/4 on DX12; default and CPU-only release Clippy, `cargo fmt --check`, `trit skill --check`, `git diff --check`, `python verification/check.py` (all 4 Lean proof modules + 6 Rust differential tests), and cross-target `cargo check --release --locked --tests` for `aarch64-apple-darwin`, `x86_64-apple-darwin`, and `aarch64-unknown-linux-musl` (`trit`) all passed. No native macOS Metal, Linux Vulkan, Intel GPU, or AMD GPU timings are claimed. All benchmark locks released; changes remain uncommitted.

## Final GPT-6.2 Sol (`high`) verification and idle-host GPU + CPU benchmarks (`219181d` vs `ship`)

Independent read-only audit by GPT-6.2 Sol (`high`) caught 4 blockers and 3 notes, all resolved by Gemini 4 Hydrogen (`xhigh`) and signed off as **PASS** by GPT-6.2 Sol (`high`):
- `AudioEncoder::build` reuses the adapter-gated `Gpu::gelu_pipeline()` (Vulkan and RTX 4090 DX12) with no duplicate `gelu_exact.wgsl` compilation.
- `AudioEncoder::try_encode_cross_kv` checks the per-encoder `cross_kv` circuit breaker under `self.inner.lock()` before calling `gpu::try_run`, so disabled or unattached skips never touch global `FAILURES`; 3 consecutive fused failures disable `cross_kv` and drop its staging buffer without resetting on fallback `encode()`.
- `verification/check.py` explicitly sets `encoding="utf-8"` and passes under `PYTHONUTF8=0` (Windows `cp1252`).
- `verification/Int8.lean` models byte-level `abs8` and wrapping two's-complement `sign8` (`avx2_byte_ops_match_int`, `minus_128_sign_breaks`).
- `push_scopes`/`pop_scopes` cover bind-group creation in `build` and `attach_cross_kv` (atomic commit on success); shader, proof, and reference docs accurately state per-lane stride-17 bank separation, fixture oracle scope, and fallback behavior.

Idle-host benchmarks (Windows 11, Ryzen 9 7950X3D, RTX 4090 at 3% idle / 34 C, driver 621.01, warm caches) comparing pinned `219181d` (`control.dll` / `control.exe`) against final `ship.dll` (`f91a580c11d8c61c574236f5aed083ebfb4526fccd06e60deb67d4f0a80709b2`) / `ship.exe` (`2165ffe351e622b7cb563943f53b6a8bc915f6b4beeba5d0b5559cf5bd7eb821`):

| Journey (`oploop/ab.py`, `219181d` control vs `ship`) | Control (`219181d`) | Final (`ship`) | Change and check |
|---|---:|---:|---|
| GPU Vulkan, `whisper-large-v3-turbo` Q8_0 (`tts16`, 3 rounds) | 547.6 ms (540.5 to 547.6) | 196.0 ms (193.0 to 196.8) | Per-clip B/A 0.361 (-63.9%, 2.77x faster), p = 3.1e-05. Round CPU 141.4 to 27.3 s (-80.7%). 2 vs 2 errors, 0/16 diffs. |
| GPU DX12, `whisper-large-v3-turbo` Q8_0 (`tts16`, 3 rounds) | 783.9 ms (780.2 to 802.6) | 205.4 ms (200.2 to 209.9) | Per-clip B/A 0.261 (-73.9%, 3.83x faster), p = 3.1e-05. Round CPU 181.3 to 26.6 s (-85.3%). 2 vs 2 errors, 0/16 diffs. |
| GPU Vulkan, `whisper-tiny` (`clean` 200, 3 rounds) | 35.8 ms (35.3 to 39.2) | 20.0 ms (18.6 to 21.0) | Per-clip B/A 0.549 (-45.1%, 1.82x faster), p = 1.4e-34. Round CPU 119.2 to 61.2 s. 227 to 226 errors (-1). |
| GPU Vulkan, `whisper-base.en` (`clean` 200, 3 rounds) | 69.0 ms (66.6 to 69.6) | 37.1 ms (36.7 to 40.1) | Per-clip B/A 0.546 (-45.4%, 1.83x faster), p = 1.4e-34. Round CPU 233.6 to 110.7 s. 128 to 127 errors (-1). |
| GPU Vulkan, `parakeet-redux` (`tts16`, 3 rounds, protected) | 21.3 ms (21.1 to 21.6) | 21.1 ms (21.0 to 21.1) | Per-clip B/A 0.989, p = 0.32 (flat). 6 vs 6 errors, 0/16 diffs. |
| CPU, `parakeet-redux` (`clean,other,tech` 440 clips) | 28.0 ms, 287 errors | 27.6 ms, 287 errors | Per-clip B/A 0.990. Exact TDT floor: clean 81, other 172, tech 34; 0/440 diffs. |
| CPU, `whisper-tiny` (`clean` 200, 3 rounds) | 33.8 ms (29.3 to 34.1) | 29.8 ms (29.1 to 31.7) | Per-clip B/A 0.924, p = 2.1e-27. Peak WS 284 to 225 MB (-59 MB). 231 vs 231 errors, 0/200 diffs. |
| CPU, `moonshine-tiny` (`clean` 200, 3 rounds) | 17.2 ms (16.2 to 17.3) | 17.0 ms (16.9 to 17.4) | Per-clip B/A 0.989, p = 0.03 (flat). Peak WS 305 to 245 MB (-60 MB). 133 vs 133 errors, 0/200 diffs. |
| Cold CPU first transcript (`whisper-tiny`, DX12 build, 4 AB/BA pairs) | 5699.2 ms (5571.1 to 5766.6) | 104.6 ms (101.9 to 128.9) | 54.5x faster (skips GPU init on CPU-only pairs); 0/4 diffs. |

Final idle Vulkan `TRIT_GPU_PROFILE=1` on `whisper-large-v3-turbo` Q8_0 (warm 2nd clip): 112.9 ms single-submit pass (`gemm` 65.7 ms, `flash_attn` 41.0 ms, `cross_kv` 3.0 ms, `ln` 1.2 ms, `gelu` 1.1 ms, `res` 0.8 ms, `conv_cols` 0.0 ms). Raw JSONs in `target/trit-oploop/neon-xhigh/final-*.json`.

Final checks passed: parallel `cargo test --release --locked --workspace` (34 unit tests + 1 doctest), CPU-only `cargo test --release --locked -p trit --no-default-features` (24 unit tests + 1 doctest), live `TRIT_TEST_REQUIRE_GPU=1` `audio_encoder` tests on Vulkan (5/5) and DX12 (5/5), `TRIT_TEST_REQUIRE_GELU=1`, default and CPU-only release Clippy, `cargo fmt --check`, `trit skill --check`, `PYTHONUTF8=0 python verification/check.py` (all 4 Lean 4.19.0 proof modules + 6 Rust differential tests), and cross-target `cargo check --release --locked --tests` for `aarch64-apple-darwin`, `x86_64-apple-darwin`, and `aarch64-unknown-linux-musl` (`trit`). No native macOS Metal, Linux Vulkan, Intel GPU, or AMD GPU timings are claimed.

## Closeout on v0.21.0 (2026-12-04)

The resident GPU encoder and fused Whisper projections landed in `10e97d0`. `664e3af` added Metal qualification on Apple M5 Pro and native GPU int8/Q8 weights. The earlier timings compare those builds, not the current tree against v0.21.0. No native Linux timing was collected in this closeout.

**CPU experiment 2: reject.** On Ryzen 9 7950X3D, compare the retained all-core/multi-wave dispatcher (`exp1.dll`) with the same dispatcher plus the unfinished VNNI specialization (`closeout-candidate.dll`). Run `oploop/ab.py` on CPU with Parakeet Unified English Q8_0, `--sets tts16 --rounds 3`, then swap the libraries and repeat. Ratios below are median per-clip candidate / retained, after taking each clip's median time across rounds. Above 1 means slower.

| Run order | Candidate / retained | Paired signed-rank p | Text differences across all rounds |
|---|---:|---:|---:|
| Retained first | 1.015 | 0.0063 | 0 / 48 |
| Candidate first | 1.014 | 0.00031 | 0 / 48 |

Both orders favored the retained dispatcher. The VNNI changes were removed without changing the earlier dispatcher or its tests. This rejects the candidate on short clips; it does not establish its speed on long audio or other CPUs. Local artifacts in `target/trit-oploop/cpu-opt/`: `closeout-unified*.json`, the pre-rollback working-tree patch (`closeout-full.patch`), and both libraries. SHA-256: retained `5f48345d8d2084709e0a9d5c7a54abfcab28af808ecd3d900754bc9bc855084b`, candidate `6f4d534a8473285adff517030b86f59cc1f1260edf40b8a04272711599ae4dd1`.

**Windows GPU check:** The RTX 4090 passed all six resident-encoder tests with Vulkan and with DX12 when the Windows SDK's x64 `dxcompiler.dll` and `dxil.dll` were on `PATH`. With the ordinary shell path, the first DX12 test had not finished after 406 seconds and was stopped. That run is not a pass or a measurement of inference latency. The SDK path was set only for the test process.

**Retained CPU build:** A fresh release build reproduced `exp1.dll` byte for byte. Against `control.dll` on CPU Parakeet Redux (one interleaved A/B round, 440 clips), median latency fell from 27.7 to 22.7 ms, with a paired per-clip ratio of 0.845 and p = 1.3e-73. All 440 transcripts matched; clean/other/tech errors stayed 81/172/34. Using all cores traded latency for more CPU time (128.8 to 205.2 CPU-seconds per round) and private memory (1058 to 1133 MiB). This is not a compute-efficiency win. Raw rows: `target/trit-oploop/cpu-opt/closeout-retained-redux.json`. Workspace and CPU-only release tests, both release Clippy configurations, formatting and the Lean CI command passed on the retained tree.

## CPU efficiency session, 2026-12-04

Reference: v0.21.0 at `e72c40d`, original one-cache Parakeet placement and original dispatcher. Use the pinned `cpu-opt/control.dll` (SHA-256 `380674b3f0c0882bf1cdf580c7e85cd9070d6217ceaaf92604f62e8abe15adbf`). Reject the earlier all-core default for this objective. Relative to it, the old control already saves 37% CPU time (128.8 / 205.2), at higher latency; it is not a new gain. Keep the HiOS AC power scheme unchanged. One benchmark at a time under the `oploop/bench.lock` file lock.

Gate fixed before comparisons: same model, audio, and exact text on every call. Compare total process CPU time for the same audio (equivalent ratio to CPU-seconds per audio minute). Require at least 10% less CPU, p50 at most 2% worse and p95 at most 5% worse, or a statistically significant latency gain with flat or lower CPU. Require an independent run and tail check before keeping a win. No loss of WER or material memory regression. Baseline A/A first on `clean`. Short screens may reject but cannot qualify a change. Primary journey: warm Parakeet Redux dictation; include a back-to-back guard and full `clean,other,tech` accuracy for a qualifying candidate. Do not claim energy savings or portable gains.

H1: the worker loop checks for park every 256 spins. `Entered::drop` already signals rest at the end of a call; do not model a guaranteed 3 ms post-call spin. Even if all seven helpers spun for a full 3 ms after each call, the saving on the prior 440-clip control would be at most 9.24 CPU-seconds (7.2%, below target). This is only a post-call bound; internal gaps are unmeasured. Hydrogen could not build shorter-spin candidates (provider quota). H2: isolate the existing multi-wave dispatch with baseline placement, without writing another kernel. H3: use the existing `TRIT_THREADS` override to screen a smaller team for reduced idle and synchronization cost; this also changes affinity policy and is a host-specific configuration, not a pure scaling curve.

Baseline floor: Vulkan workspace release suite 41 library + CLI + FFI + doctest, CPU-only 28 library + CLI + doctest, workspace release Clippy passed. Freshly built control `efficiency/base.dll` SHA-256 `523ee60d3ab7f9cc2864b785a647e0b5faccde9b4298f3ef082b3fe5b4c6187e` replaces the archived control for all session timings. Both DLLs have identical `.text`, `.data`, `.pdata` and `.reloc` sections; the PE timestamp and `.rdata` differ. No timing mixes the two DLLs. `clean` A/A (3 rounds, 200 clips/round, 81 errors each, zero raw text differences) B/A median block ratios: CPU 0.991 (0.977-1.016), p50 0.998 (0.970-1.053), p95 0.999 (0.984-1.039). The paired test from the original fixed-order harness reported p < 0.01 on identical DLLs. Do not qualify single-order results. Balance order with `--alternate-order` (even rounds) and compare independent runs. For the flat-CPU latency route require at least 5% lower p50 in addition to p < 0.01, same or lower CPU and the tail guard. Use four rounds for short screens, and confirm promising candidates with a wider corpus. `oploop/efficiency.py` reports blockwise ranges and verifies raw output in every round.

### Plateau status: retain the original one-cache default

Windows Ryzen 9 7950X3D, Parakeet Redux, AC. Four warm rounds of the same WAVs per side, alternating AB/BA, one side per process. Each cell is the median paired B/A ratio [min, max] over the four rounds, not a confidence interval. Lower is better. A/A uses the same DLL twice. No raw transcript or error count changed in any round: 6 errors on `tts16` (16 clips), 81 on `clean` (200 clips).

| Trial (raw JSON stem) | CPU seconds | Median latency | p95 latency |
|---|---:|---:|---:|
| `noise-balanced` | 0.915 [0.857, 1.100] | 0.977 [0.795, 1.014] | 0.978 [0.824, 1.047] |
| `spin1-screen` | 0.979 [0.969, 0.984] | 1.132 [0.948, 1.172] | 0.993 [0.887, 1.177] |
| `spin0-screen` | 1.028 [0.984, 1.067] | 1.145 [1.043, 1.209] | 1.110 [0.871, 1.360] |
| `threads6-screen` | 0.945 [0.846, 1.026] | 1.254 [1.221, 1.277] | 1.304 [1.273, 1.315] |
| `threads7-screen` | 0.929 [0.865, 1.116] | 1.079 [1.029, 1.190] | 1.153 [0.892, 1.239] |
| `threads8-screen` | 1.100 [0.977, 1.289] | 1.066 [0.823, 1.131] | 1.108 [1.089, 1.245] |
| `dispatch-screen` | 0.972 [0.870, 1.152] | 0.972 [0.867, 0.999] | 0.989 [0.773, 1.205] |
| `spin1-clean` | 1.009 [0.952, 1.040] | 1.026 [0.955, 1.027] | 0.987 [0.971, 1.011] |
| `dispatch-clean` | 0.984 [0.934, 1.012] | 0.981 [0.947, 1.005] | 0.979 [0.942, 1.017] |

Reject all three scheduling hypotheses. On `clean` the 1 ms spin did not save CPU. Forcing six or seven threads saved some CPU on `tts16` but missed both latency guards; forcing eight was worse on all three metrics. The dispatcher alone was closest on `clean`: CPU 64.06 vs 63.19 s per round (side medians), paired CPU -1.6%, p50 -1.9%, p95 -2.1%. Its per-clip signed-rank p = 0.000043 does not establish a useful gain: neither the 10% CPU nor the 5% latency threshold was met. Do not extrapolate from the short screen: the same binary on both sides showed an apparent 8.5% CPU saving there. No candidate went on to full-corpus or burst qualification. No change to production inference code.

Next target: the profiled CPU-only baseline on `tts16` spent 533.5 of 772.3 ms in ternary products including quantization (3,072 calls); activation quantization alone took 16.3 ms. These are nested wall times, not CPU or energy measurements. Start with the 1024 x 4096 and 4096 x 1024 ternary products in the <=512-frame bin: 176.5 ms combined versus an estimated arithmetic floor of 129.8 ms. The 46.7 ms gap is a model estimate, not a predicted saving. Reducing repeated activation preparation alone has a smaller ceiling (2.1% of profiled wall time even if eliminated). Inspect packed-weight and activation reuse before changing dispatch again. Keep the integer-dot proof and differential tests as the numerical floor.

Raw rows and the independent CPU profile (`profile.txt`) are under `target/trit-oploop/cpu-opt/efficiency/`. The earlier experimental source is archived there in `pre-session.patch`. No model, host policy, or portable performance default changed. No GPU, macOS, Linux, energy or power result is implied by these trials.

### Ternary weight-reuse trial, 2026-12-04

Host and latency/CPU gates unchanged. `trit doctor` selects AVX512-VNNI with eight workers. Compare two locked CPU-only release FFI builds, an unmodified `e72c40d` control (`tile-control.dll`) and a 12-frame candidate (`tile12.dll`). The six-frame kernel decodes weights for two 16-row blocks together. A single-block, 12-frame tile can halve weight loads and unpack operations across twelve frames but must broadcast activations twice. This is a trade, not a prediction of lower DRAM traffic. The product stage is 69% of profiled wall time, including quantization. Test the primary `clean` corpus: 200 clips, four balanced rounds, exact transcripts in every round. Keep only under the previously fixed thresholds and after independent qualification. No new dispatch policy, packing format or scale arithmetic.

Reject the 12-frame tile. Across four balanced rounds, median paired candidate/control CPU time was 1.053 [0.998, 1.079], p50 was 1.060 [1.052, 1.075], and p95 was 1.056 [1.016, 1.105]. Side medians: 62.16 vs 65.45 CPU-seconds per 200 clips; 29.86 vs 31.51 ms p50; 101.08 vs 106.96 ms p95. Raw transcripts matched in all 800 pairs; 81 word errors per side per round. The broader tile did not help this host. The benchmark does not establish whether activation loads, register pressure or another effect caused the regression. No full-corpus or cross-platform speed claim.

Only the test expansion remains: the Lean oracle emits 1,600 exact outputs (25 frames, 32 rows, two widths) rather than 448. This exercises successive tiles and a leftover frame, but is not a proof of compiled intrinsics. The CI verification command passed on the candidate. Raw trial, candidate patch, and both CPU-only libraries: `target/trit-oploop/cpu-opt/efficiency/{tile12-clean.json,tile12.patch,tile12.dll,tile-control.dll}`. Control SHA-256 `f96a6af2f786c20170aa63de5d220eb8294003175812d9262b8063f9e8178808`, candidate `9ab764022e56c3d171bc5aa16a1d8be25501aa5fa1b410803ee628745444ce46`.

### Six-frame GFNI unpack, 2026-12-04

Test one change to the full six-frame AVX512-VNNI path on the Windows 7950X3D. No activation, weight layout, frame count or dot order change. In the control release library assembly (`cargo rustc --release --locked --no-default-features --lib -- --emit=asm`), the inner six-frame quad loop has 48 `vpdpbusd`, 24 `vpbroadcastd`, 2 packed weight loads, 6 shifts and 8 masks. Instruction counts are not cycle counts. Three byte transforms per packed vector could replace each shift-mask pair with one GFNI affine instruction. The CPU supports GFNI; a separate 768-case hardware check covers all byte values at the three shifted positions. Matrix operands and any spills may erase the saving. Compare the locked CPU-only control from the preceding trial against the guarded candidate on `clean` with four alternating rounds, no thread or ISA override. Same keep thresholds, transcript checks and qualification requirements as above.

The local proof `target/trit-oploop/cpu-opt/efficiency/Unpack.lean` defines each affine output bit as the parity of the input bits selected by its matrix row. Lean 4.19.0 checked all 256 inputs for all three matrices using `decide`; `#print axioms` reports none. Separately, 768 hardware checks passed. Neither check proves dispatch, compiler lowering, or end-to-end performance.

Reject and revert GFNI on this host. In four alternating rounds on 200 clean clips, all 800 transcript pairs matched, with 81 word errors per side per round. Median paired candidate/control ratios [min, max]: process CPU 1.092 [1.033, 1.128], median latency 1.065 [1.037, 1.088], p95 latency 1.089 [1.016, 1.122]. All three worsened in every round. The candidate passed `python verification/check.py` (six differential tests) and `ternary_forward_matches_scalar`. The rollback keeps the existing 25-frame oracle. No GPU, Linux or macOS claim. In `target/trit-oploop/cpu-opt/efficiency/`: `gfni-clean.json`, `gfni.patch`, `gfni.dll` (SHA-256 `ac7450a03a3db134d704c440546debd5f04ce46cfa811eb54878a1c57bfdaef2`) and `gfni_trial.ps1`. This rejects the measured implementation, not every possible use of GFNI.

# Multi-CPU optimization session, 2026-12-07

Control: `3ef984a` (`v0.22.0`), unmodified working tree. Frozen release binaries are in `target/trit-oploop/all-cpus/`: `control.exe` (SHA-256 `c04b7fa48e9fe6754b56b859e9686905daa5b695615a2c6fb11d2d51e99b131e`) and `control.dll` (SHA-256 `faa30268dbd8f7f5b33cc3cc3d1b9f6570c212bfbea01c976cb097c4277b0e9b`). Host: Windows x64, AMD Ryzen 9 7950X3D (16 physical / 32 logical cores, 16 MB L2, 128 MB L3, AVX-512 VNNI + GFNI + AVX2 + FMA + F16C), HiOS AC power plan, Rust 1.100.0. Direct hardware timing covers x86-64 ISAs via `TRIT_ISA` (`default` AVX-512 VNNI, `avxvnni` 256-bit EVEX, `avx2`, `scalar`) and thread scaling (`TRIT_THREADS=1, 4`, default). Intel 16-YMM `AvxVnniVex` / `Vnni256Vex` and ARM64 (`aarch64`) paths are verified by assembly inspection, cross-compilation, and unit/oracle tests; no native Intel client, Apple Silicon, or Linux hardware timings are claimed.

**Hardware roofline (`kernel_bench peak`):**
- One L3 domain (8 threads): 5.14 GHz, `vpdpbusd` 0.98/cyc/core (2.582 T/s), `vfmadd` 0.98/cyc/core (0.645 T/s).
- All cores (16 threads): 5.07 GHz, `vpdpbusd` 0.99/cyc/core (5.162 T/s), `vfmadd` 0.99/cyc/core (1.286 T/s).

**Baseline correctness floor (all passed, 0 failures):**
- `cargo test --release --locked --workspace`: 65 passed (59 lib + 1 bin + 4 ffi + 1 doctest).
- `cargo test --release --locked -p trit --no-default-features`: 48 passed (46 lib + 1 bin + 1 doctest).
- `cargo clippy --workspace --all-targets --release -- -D warnings` and CPU-only `-p trit --no-default-features`: clean.
- `PYTHONUTF8=0 python verification/check.py` (Lean 4.19.0 + 6 Rust verification tests): exit 0.
- `control.exe doctor`: `problems: 0, ready`.

**Keep gate (fixed before Iteration 1):**
- Every iteration tests one hypothesis with `oploop/ab.py --alternate-order --rounds 4` (`TRIT_DEVICE=cpu`), comparing against `prev.dll`.
- Keep only with zero raw transcript differences in all rounds, exact TDT/WER floors preserved (Parakeet Redux `clean` 81, `other` 172, `tech` 34), `p < 0.01`, latency reduction clearly above A/A noise (>= 2% on 200-clip `clean`, >= 5% on 16-clip `tts16` with `clean` confirmation for AllCores/Whisper), flat or lower CPU time, and no regression on protected ISAs/models.

**Balanced A/A noise baseline (`control.dll` vs `control.dll`, 4 alternating rounds, `TRIT_DEVICE=cpu`):**

| Journey (`aa/*.json`) | A median (range) | B median (range) | Per-clip B/A | CPU B/A | Text diffs |
|---|---:|---:|---:|---:|---:|
| `parakeet-redux`, AVX-512, `clean` (200) | 30.0 ms (29.2–31.2) | 29.4 ms (29.1–29.7) | 0.996 (p=0.0036) | 1.010 | 0 / 800 (81 err) |
| `parakeet-redux`, AVX2, `tts16` (16) | 38.5 ms (37.1–39.2) | 36.3 ms (36.2–41.3) | 0.987 (p=0.083) | 0.974 | 0 / 64 (6 err) |
| `parakeet-tdt-0.6b-v3`, AVX2, `tts16` (16) | 62.1 ms (60.2–65.4) | 61.7 ms (60.4–69.5) | 1.004 (p=0.13) | 1.014 | 0 / 64 (5 err) |
| `whisper-base.en`, AVX2, `tts16` (16, AllCores) | 93.8 ms (79.3–96.6) | 86.7 ms (78.0–96.9) | 0.938 (p=0.0034) | 0.937 | 0 / 64 (9 err) |

Note: `whisper-base.en` (`Spread::AllCores` on dual-CCD 7950X3D) shows bimodal 78 vs 96 ms rounds on identical binaries, so all Whisper/AllCores candidates require 200-clip `clean` confirmation rather than 16-clip `tts16` alone.

**Baseline profile & assembly findings (`target/trit-oploop/all-cpus/profiles/`):**
- `activation::exp_sums`: no AVX2 or ARM64 NEON path (3 passes + scalar strided `add_columns`; `softmax 48x1500` is 740 ns/row AVX2 vs 514 ns/row AVX-512), and `avx512::exp_sums` has 91 vector stack spills plus un-interleaved `exp_k::<1>` for `rows < 8`.
- `kernels` (ternary): `avx2_task` has 83 vector stack spills (spilling `dots16` inside the inner `quad` loop -> 1.281 T/s, 50% of 2.582 T/s peak); `vnni256_vex_task` has 92 vector stack spills; `vnni256_evex_task` uses `max_f = 4` (splitting `m = 5` into `4+1`); `scalar_rows` is 6x slower than scalar `int8` (`0.008` vs `0.047 T/s`) due to non-vectorizable div/rem indexing.
- `int8`: `avx2_task` hits only `0.721 T/s` (2.89x slower than AVX-512 on `parakeet-tdt-0.6b-v3`: 1649 vs 571 ms) due to `vpsignb` + `vpmaddubsw` + `vpmaddwd` port contention, missing K-blocking, missing `m=1` 2-chain, and `4+1` `m=5` splits; `Vnni256Evex`/`Vnni256Vex` use `max_f = 4`; `inline_work(Path::Vnni512) = 1_000_000` leaves `384x384 m=5` (737K MACs) and `1024x512 m=1` (524K MACs) single-threaded on AVX-512 (slower than AVX-VNNI).
- `fgemm`: `matmul_nn_into` has no K-blocking (streams 384 KB `V` 32x on AVX2/NEON and 8x on AVX-512); `tile_layout`/`avx512::block` checks `k.is_multiple_of(512)` even for `f16` (limiting Whisper base.en `51864x512` to 3 columns instead of 4); AVX2 `five_rows` skips whenever `bias.is_some()`, forcing a `PANEL` copy and `4+1` pass on Moonshine `m=5` layers.

### Iteration 1 (reject): single-pass `reduce16` `activation::exp_sum_in_place`

Replaced 8-row transposed `activation::exp_sums` with single-pass per-row `exp_sum_in_place` using 16-lane `reduce16` across AVX-512, AVX2, NEON, and scalar. On `kernel_bench softmax 48x1500`, thread time fell on all ISAs (AVX-512 least 482.8 to 409.9 ns, AVX2 724.0 to 534.6 ns, scalar 2788.0 to 2520.4 ns). However, changing the row summation order from left-to-right column order changed one transcript on `whisper-base.en` `clean` (126 to 125 word errors), failing the zero-diff gate, and softmax is only ~4.2% of Whisper AVX2 wall time. Reverted cleanly; any later `exp_sums` optimization for AVX2/NEON must preserve exact left-to-right column summation order.

### Iteration 2 (keep): zero-spill ternary kernels across AVX2, AVX-VNNI (VEX + EVEX), and scalar (`src/cpu/kernels.rs`)

Changes:
- Replaced the 2-block x 4-frame AVX2 ternary kernel (83 vector stack spills) and 16-YMM `AvxVnniVex` kernel (92 spills) with zero-spill 1-block x 6-frame kernels using sequential in-place 2-bit shift unpacking (`z = srli_epi16::<2>(z)`), avoiding both inner-loop stack spills and 8-way 4 KB L1d set conflicts at `k = 4096` (a 1-block x 8-frame variant hit the 8-way 4 KB conflict and regressed 8-thread `clean` by +0.7%).
- Raised 32-YMM `AvxVnniEvex` ternary from `max_f = 4` to `max_f = 6` (single-pass `m = 5`, 33% fewer weight loads/unpacks).
- Replaced `scalar_rows` div/rem indexing with contiguous slice indexing (`&self.codes[row * k + g * GROUP..][..GROUP]`).
- Expanded `verification_group_dot_matches_integer_oracle` to test all detected x86-64 ternary ISAs against Lean 4.19.0.

`kernel_bench ternary one 1024 4096` (all hashes bit-identical to baseline):
- AVX2: `m=64` 0.2128 to 0.2022 ms (`1.275` to `1.363 T/s`), `m=256` 0.8412 to 0.8138 ms (`1.281` to `1.353 T/s`).
- AVX-VNNI (EVEX): `m=5` 0.0199 to 0.0167 ms (`1.098` to `1.336 T/s`, +22%), `m=64` 0.1445 to 0.1382 ms (`1.875` to `1.962 T/s`), `m=256` 0.5749 to 0.5460 ms (`1.877` to `1.974 T/s`).
- Scalar: `m=1` 0.5482 to 0.0848 ms (6.5x), `m=5` 2.7260 to 0.4015 ms (6.8x), `m=64` 34.5134 to 4.7497 ms (7.3x), `m=256` 138.1781 to 19.1743 ms (7.2x).
- Assembly verified: 0 inner-loop vector spills in `kernels::avx2_task` (`F=6`) and `kernels::vnni256_vex_task` (`F=6`, with all 6 `acc` vectors kept in registers across groups).

Balanced 4-round A/B (`prev.dll` vs `iter2b-ternary6/cand.dll`, `TRIT_DEVICE=cpu`):

| Journey (`iter2b-ternary6/*.json`) | Prev median (range) | Cand median (range) | Per-clip B/A | CPU B/A | Text diffs |
|---|---:|---:|---:|---:|---:|
| `parakeet-redux`, AVX2, `clean` (200) | 44.0 ms (43.4–44.7) | 42.2 ms (41.1–43.3) | 0.962 (p=3.1e-29) | 0.947 | 0 / 800 (81 err) |
| `parakeet-redux`, AVX2 1-thread, `tts16` (16) | 235.2 ms (217.1–267.5) | 223.8 ms (203.9–241.4) | 0.946 (p=3.1e-05) | 0.954 | 0 / 64 (6 err) |
| `parakeet-redux`, AVX-VNNI, `clean` (200) | 32.8 ms (32.6–33.0) | 31.7 ms (31.4–32.6) | 0.965 (p=7.0e-30) | 0.943 | 0 / 800 (81 err) |
| `parakeet-redux`, AVX-512, `tts16` (guard) | 25.4 ms (24.7–28.0) | 24.5 ms (24.4–27.1) | 0.995 (p=0.38) | 1.053 | 0 / 64 (6 err) |

Checks: 48 CPU-only tests, Lean 4.19.0 + 6 Rust verification tests (`PYTHONUTF8=0 python verification/check.py`), and CPU-only release Clippy all passed. Promoted `iter2b-ternary6/cand.dll` to `prev.dll`.

### Iteration 3 (reject): bundled `int8` AVX2 `vpmovsxbw + vpmaddwd` + `Vnni256` `max_f = 6` + `Vnni512` `inline_work = 350_000`

Tested three `int8.rs` changes together (`iter3-int8`):
1. Lowering `inline_work(Path::Vnni512)` from `1_000_000` to `350_000` sped up isolated `kernel_bench` (`1024x512 m=1` 0.0048 to 0.0020 ms, `384x384 m=5` 0.0032 to 0.0023 ms), but regressed live dual-CCD `AllCores` `whisper-tiny` AVX-512 `clean` (200 clips, 4 rounds) by +9.3% (28.5 to 30.7 ms, B/A 1.093, p=7e-34, CPU +10.4%) due to cross-CCD synchronization on 5,448 tiny decoder calls. Reject permanently.
2. Replacing AVX2 `maddubs` with `vpmovsxbw + vpmaddwd` (with `WidenedX` i16 activation buffer) hit 0.753 T/s at `1024x4096 m=64` (vs 0.721 T/s), confirming Zen 4's `vpmaddwd` shares the same 1/cycle pipe ceiling as `vpmaddubsw`, but regressed `m=256`, `k=512`, `q8_0`, and `parakeet-tdt-0.6b-v3` AVX2 `tts16` (B/A 1.047). Reverted.
3. Raising `Vnni256Evex` and 16-YMM `Vnni256Vex` to `max_f = 6` had zero inner-loop spills across `F = 2..6`, improved `kernel_bench` `1024x4096 m=5` by +25% and `m=256` by +4.1%, and improved `parakeet-tdt-0.6b-v3` AVX-VNNI `tts16` (30.1 to 29.6 ms, B/A 0.984, p=0.00031, CPU -2.8%, 0/64 diffs); will retest isolated after `fgemm.rs`.

### Iteration 4 (keep): `fgemm.rs` `ALIAS_K`, AVX2 biased `five_rows`, and L1d K-blocked `matmul_nn_into` (`src/cpu/fgemm.rs`)

Changes:
- Added `Weight::ALIAS_K` (`512` for `f32`, `2048` for `u16`/`f16`) so AVX-512 `tile_layout` and `avx512::block` use 4-column tiles (`5x4`) on `f16` `k = 512` projections (such as Whisper base.en `51864x512`) instead of 3-column tiles (`5x3`).
- Generalized `avx2::five_rows` (`fgemm::matmul_then` for `m == 5` `f16` weights) to support `bias`, `relu`, and any `k` (`k % 8` tail), removing the `PANEL` widening copy and `4+1` double weight pass on Moonshine and Whisper AVX2 `m = 5` projections.
- Added bitwise-identical L1d K-blocking (`nn_k_block(n) = (4096 / n).clamp(32, 256)`) to `nn_avx2::block` (`k > k_blk && (rows > 6 || cols > 16)`), `nn_neon::block` (`k > k_blk && (m > 6 || n > 16)`), and `nn_avx512::block` (only when `k > k_blk && cols > 64`, avoiding reload overhead on single-strip `hd <= 64` heads); kept `Scalar` unblocked (Iteration 4a showed K-blocking single-strip `nn_avx512` regressed `0.0595 -> 0.0614 ms` and K-blocking `Scalar` regressed `0.2637 -> 0.3335 ms`, both fixed in 4b).

`kernel_bench` (all hashes bit-identical to baseline):
- AVX2: `f16 51864x512 m=5` 0.2611 to 0.2103 ms (-19.5%), `f16 2304x288 m=5` 0.0108 to 0.0082 ms (-24%), `nn 64x1500 m=48` 0.0683 to 0.0581 ms (-14.9%), `attention 48x1500` 235.62 to 183.05 us median (183.15 to 174.42 us p5).
- AVX-512: `nn 64x1500 m=48` 0.0595 to 0.0595 ms (recovered, zero regression).

Balanced 4-round A/B (`prev.dll` vs `iter4b-fgemm/cand.dll`, `TRIT_DEVICE=cpu`):

| Journey (`iter4b-fgemm/*.json`) | Prev median (range) | Cand median (range) | Per-clip B/A | CPU B/A | Text diffs |
|---|---:|---:|---:|---:|---:|
| `moonshine-tiny`, AVX2, `clean` (200) | 18.9 ms (18.2–19.3) | 18.0 ms (17.6–18.3) | 0.950 (p=1.3e-29) | 0.932 | 0 / 800 (133 err) |
| `moonshine-base`, AVX2, `tts16` (16) | 34.9 ms (32.3–35.0) | 30.9 ms (30.8–31.1) | 0.957 (p=0.0034) | 0.935 | 0 / 64 (4 err) |
| `whisper-base.en`, AVX2 8-thread, `tts16` (16) | 126.6 ms (118.9–127.4) | 122.9 ms (118.7–126.3) | 0.976 (p=6.1e-05) | 0.982 | 0 / 64 (9 err) |
| `whisper-base.en`, AVX2 16-thread, `clean` (200) | 90.1 ms (82.3–97.7) | 90.7 ms (83.8–96.5) | 1.003 (p=0.54, dual-CCD bimodal) | 0.999 | 0 / 800 (126 err) |
| `whisper-base.en`, AVX-512, `clean` (200) | 67.0 ms (66.6–67.7) | 66.9 ms (66.4–67.1) | 0.994 (p=0.0024) | 1.002 | 0 / 800 (123 err) |
| `parakeet-redux`, AVX-512, `tts16` (guard) | 24.6 ms (24.5–31.3) | 24.9 ms (24.4–30.8) | 0.996 (p=0.90) | 0.954 | 0 / 64 (6 err) |

Checks: 48 CPU-only tests, CPU-only release Clippy, and balanced A/B passed. Promoted `iter4b-fgemm/cand.dll` (SHA-256 `195F12A2F0C58D48C67FDD32359CF55F0BD537B2B2E04B63E1F6FE23CCF7211C`) to `prev.dll`.

### Iteration 5 (keep): `int8.rs` 6-frame `Vnni256` (VEX + EVEX), AVX2 K-blocking / `m=1` 2-chain / `m=5` 1-block tile, and slice-indexed `scalar_row` (`src/cpu/int8.rs`)

Changes:
- Raised `Vnni256Evex` and 16-YMM `Vnni256Vex` (`Intel 12th-15th Gen`) from `max_f = 4, strip = 32` to `max_f = 6, strip = 36, tails = [2, 3, 4, 5]` (and `dispatch_2d_with` tile `4 -> 6`), executing `m = 5` beam-search decoder products in one pass and cutting weight loads by 33% on larger batches with zero inner-loop spills.
- Added L1d K-blocking (`K_BYTES = 1024, MIN_K = 2048, STRIP = 32`), 2-chain `avx2_tile_m1`, and a zero-spill 1-block 5-frame `avx2_tile_1b5` (`5 acc + 5 dots + 1 ones + 2 w/mag + 2 tmp = 15 <= 16 YMMs`) to `avx2_task` (reading weights once for `m = 5` instead of `4+1`).
- Replaced indexed loops in `scalar_row` with contiguous slice iterators (`ws.iter().zip(xs)`). Kept `inline_work` and `Vnni512` untouched.

Note on invalid trial: an initial run (`task-374`) overlapped with external `target/tech-bench/scripts/run_trit.py --threads 16` host contention (`kernel_bench peak` fell to 1.461 T/s); those timings were discarded and all measurements below were taken after `tech-bench` finished and `kernel_bench peak` returned to 5.12 GHz / 2.495 T/s (`vfmadd` 0.645 T/s).

`kernel_bench` (idle host, all hashes bit-identical to baseline):
- AVX-VNNI: `int8 1024x4096 m=5` 0.0215 to 0.0184 ms (+21.6% T/s, `1.008` to `1.226 T/s`), `m=256` 0.5941 to 0.5748 ms (`1.825` to `1.883 T/s`), `384x384 m=5` 0.0027 to 0.0018 ms (-33% median).
- AVX2: `int8 1024x4096 m=5` 0.0392 to 0.0374 ms (-4.6%), `384x384 m=5` 0.0049 to 0.0028 ms (-43% median), `m=1` 0.0093 to 0.0091 ms, `q8_0 m=1` 0.0108 to 0.0104 ms, `m=64/256` flat.
- Scalar: `int8 1024x4096 m=1` 0.1015 to 0.0871 ms (-14.2%), `m=64` 5.7549 to 5.1454 ms (-10.6%), `m=256` 24.4156 to 20.6320 ms (-15.5%), `q8_0 m=1` 0.1658 to 0.1041 ms (-37.2%), `q8_0 m=64` 9.9206 to 6.4398 ms (-35.1%).

Balanced 4-round A/B (`prev.dll` vs `iter5-int8/cand.dll`, idle host, `TRIT_DEVICE=cpu`):

| Journey (`iter5-int8/*.json`) | Prev median (range) | Cand median (range) | Per-clip B/A | CPU B/A | Text diffs |
|---|---:|---:|---:|---:|---:|
| `parakeet-tdt-0.6b-v3`, AVX-VNNI, `tts16` (16) | 31.3 ms (30.1–33.6) | 30.1 ms (29.9–33.3) | 0.986 (p=0.00043) | 0.946 | 0 / 64 (5 err) |
| `whisper-base.en`, AVX-VNNI, `clean` (200) | 67.9 ms (61.5–68.8) | 65.1 ms (61.7–68.1) | 0.962 (p=9.5e-13) | 0.958 | 0 / 800 (123 err) |
| `whisper-tiny`, AVX-VNNI 8-thread, `clean` (200) | 38.1 ms (36.0–40.3) | 37.1 ms (36.5–39.7) | 0.967 (p=2.0e-12) | 0.966 | 0 / 800 (236 err) |
| `whisper-tiny`, AVX-VNNI 16-thread, `clean` recheck (200) | 30.8 ms (29.4–32.1) | 30.7 ms (29.1–32.4) | 1.008 (p=0.0021, dual-CCD bimodal) | 0.997 | 0 / 800 (236 err) |
| `whisper-base.en`, AVX2 8-thread, `tts16` (16) | 126.5 ms (119.0–127.8) | 122.4 ms (119.7–126.4) | 0.963 (p=3.1e-05) | 0.954 | 0 / 64 (9 err) |
| `parakeet-tdt-0.6b-v3`, AVX2, `tts16` (16) | 60.9 ms (60.6–61.7) | 60.4 ms (59.7–68.1) | 0.989 (p=0.034) | 0.989 | 0 / 64 (5 err) |
| `parakeet-tdt-0.6b-v3`, AVX-512, `tts16` (guard) | 26.8 ms (26.4–28.1) | 27.1 ms (26.9–27.4) | 1.001 (p=0.63) | 1.010 | 0 / 64 (5 err) |

Checks: 48 CPU-only tests, multi-ISA `int8::tests` (`avxvnni`, `avx2`, `scalar`), Lean 4.19.0 + 6 Rust verification tests (`PYTHONUTF8=0 python verification/check.py`), and CPU-only release Clippy all passed. Promoted `iter5-int8/cand.dll` to `prev.dll`.

### Iteration 6 (keep): exact-order fused `activation::exp_sums` (AVX-512, AVX2, NEON) and SIMD `HeadMajor` key transpose (`src/cpu/activation.rs`, `src/layers.rs`)

Changes:
- Added SIMD `transpose_8_keys` (`transpose_8_keys_avx2` 8x8 on x86-64 AVX2/AVX-512 and `transpose_8_keys_neon` 4x4 on ARM64) in `src/layers.rs` for `HeadMajor::new` (bit-exact key layout).
- Added exact left-to-right column-summation `avx2::exp_sums` (4-row in-register 4x8 transpose + transpose-free `exp_k::<2>` single-row fast path), `neon::exp_sums` (4-row 4x4 transpose + `exp_k::<4>` single-row fast path), and `avx512::exp_sums` single-row `exp_k::<4>` + interleaved `rows < 8` paths in `src/cpu/activation.rs`. (Iteration 6a's 8-row AVX2 transpose won -6.7% on `whisper-tiny` AVX2 but added +4.3% CPU on `moonshine-tiny` due to `rows = 1` and `rows = 5` running the 8-row transpose; Iteration 6b's 4-row + 1-row design eliminated the regression.)

`kernel_bench` (idle host, 5.12 GHz / 2.581 T/s, all hashes bit-identical to baseline):
- `attention` `head-major copy`: AVX-512 66.72 to 24.57 us median (-63%, 2.71x), AVX2 56.95 to 21.40 us median (-62%, 2.66x).
- `softmax`: AVX-512 `1x50` 218.8 to 156.2 ns least (-29%); AVX2 `48x1500` 724.0 to 676.7 ns least, `5x1500` 981.2 to 762.5 ns least (-22%), `1x50` 162.5 to 137.5 ns least (-15%).

Balanced 4-round A/B (`prev.dll` vs `iter6b-softmax-hm/cand.dll`, `TRIT_DEVICE=cpu`):

| Journey (`iter6b-softmax-hm/*.json`) | Prev median (range) | Cand median (range) | Per-clip B/A | CPU B/A | Text diffs |
|---|---:|---:|---:|---:|---:|
| `moonshine-tiny`, AVX-512, `clean` (200) | 16.3 ms (15.8–17.7) | 16.0 ms (16.0–16.5) | 0.987 (p=6.4e-05) | 0.973 | 0 / 800 (133 err) |
| `whisper-base.en`, AVX-512, `clean` (200) | 64.6 ms (60.7–77.9) | 64.3 ms (60.3–69.4) | 0.989 (p=0.0055) | 0.978 | 0 / 800 (123 err) |
| `moonshine-tiny`, AVX2, `clean` (200) | 19.0 ms (18.2–19.3) | 18.6 ms (18.3–19.5) | 0.992 (p=0.12) | 1.020 | 0 / 800 (133 err) |
| `whisper-base.en`, AVX2 8-thread, `tts16` (16) | 126.3 ms (120.2–127.3) | 126.2 ms (124.6–127.6) | 0.994 (p=0.30) | 0.995 | 0 / 64 (9 err) |
| `whisper-tiny`, AVX2 8-thread, `clean` (200) | 59.3 ms (56.5–66.5) | 59.8 ms (58.8–64.0) | 1.008 (p=0.011) | 1.013 | 0 / 800 (229 err) |

Checks: 48 CPU-only tests + multi-ISA `activation::tests`/`layers::tests` (`avx2`, `scalar`) and CPU-only release Clippy passed. Promoted `iter6b-softmax-hm/cand.dll` to `prev.dll`.



### Iteration 7 (keep): native `Bf16` weight path and generic `half::matvec_slice<W>` for `F16`/`Bf16`/`F32` (`src/cpu/fgemm.rs`, `src/cpu/half.rs`, `src/cpu/tensors.rs`, `src/cpu/gemm.rs`, `src/prof.rs`)

Changes:
- Added `#[repr(transparent)] pub struct Bf16(pub u16)` implementing `store::Plain` and `fgemm::Weight` (`WIDEN = true`, `ALIAS_K = 2048`, exact 16-bit shift widening across AVX-512, AVX2, ARM64 NEON, and scalar) plus `Tensors::is_native_bf16` and `Tensors::bf16_bits` reading GGUF `BF16` weights directly without expanding to `f32`.
- Added `Weights::Bf16` in `Dense::load_in` and `Dense::table` (with distinct `bf16:` cache tags so existing `f32:` caches never collide) and generalized `half::matvec_slice<W: Weight>` (8-row FMA tiles with coarse 2-wave dispatch) across `F16`, `Bf16`, and `F32` for `rows == 1 && !relu && in_features % 16 == 0`.
- Saved pre-Cohere-opt `prev.dll` (end of Iteration 6b, SHA-256 `3D48E46AB66CC89C1880C8BDD708D2CB56F7181C0BDE70B80AC4B5E8DD3AD7E2`) as `target/trit-oploop/all-cpus/cohere-base.dll`.

Balanced 4-round A/B (`prev.dll` vs `iter7-bf16/cand.dll`, idle host `5.12 GHz / 2.581 T/s`, `TRIT_DEVICE=cpu`):

| Journey | Prev median (range) | Cand median (range) | Per-clip B/A | CPU B/A | Private / Peak WS (MB) | Text diffs |
|---|---:|---:|---:|---:|---:|---:|
| `cohere2-bf16`, AVX-512 16T, `tts16` (`TRIT_CACHE=0`) | 417.4 ms (406.7–438.4) | 287.6 ms (259.8–292.6) | 0.648 (p=3.1e-05) | 0.651 | 9540/8434 → 5266/4333 | 0 / 64 (4 err) |
| `cohere2-bf16`, AVX2 16T, `tts16` (`TRIT_CACHE=0`) | 471.5 ms (430.1–498.2) | 333.7 ms (307.2–338.4) | 0.704 (p=3.1e-05) | 0.693 | 9539/8446 → 5297/4339 | 0 / 64 (4 err) |
| `parakeet-redux`, AVX-512, `tts16` (guard) | 24.6 ms (24.5–31.0) | 25.1 ms (24.9–26.2) | 1.000 (p=0.82) | 0.939 | 924/374 → 926/375 | 0 / 64 (6 err) |

Checks: 65 workspace tests (59 lib + 1 bin + 4 ffi + 1 doctest), 48 CPU-only tests, multi-ISA `fgemm::tests`/`half::tests` (`avx2`, `scalar`), and default + CPU-only release Clippy all passed. Promoted `iter7-bf16/cand.dll` (SHA-256 `C4D45E2B58872A43A0867507D5AB0E0B7264391BC3CAA91755AAE6B2CA20A948`) to `prev.dll`.

### Iteration 8 (keep): direct fused SIMD `half::q8_matvec` for single-row `Q8` projections and token tables (`src/cpu/half.rs`, `src/cpu/gemm.rs`, `src/prof.rs`)

Hypothesis: In the Cohere profiles (`cohere-profiles/`), `q8 wide 16384 x 1024` (`dec.embed.token.weight`, `rows = 1`) cost 141.7 ms of 1693.6 ms (8.4%) on `cohere2-nano-q4_0` and 229.4 ms of 5833.8 ms (3.9%) on `cohere2-q8_0` because `Q8::matmul_then` expanded blocks into thread-local f32 `PANEL` scratch via `fgemm::matmul_widened` before multiplying. Widening `i8` weights directly in SIMD registers (AVX-512 8/4/1 rows, AVX2 4/1 rows, NEON 4/1 rows, scalar fallback) with coarse `matvec_tasks` removes the widening pass, eliminates per-worker `PANEL` allocations, and matches the share bound (`~6%` on nano, `~2.7%` on full).

Host-load note: `FortniteClient-Win64-Shipping` (PID 22664) was active on the host during timing (12–21% total CPU; `kernel_bench peak one` measured `4.87 GHz`, `vpdpbusd` `2.314 T/s`, `vfmadd` `0.563 T/s` vs `5.14 GHz / 2.582 T/s` idle). Sides were strictly interleaved with `--alternate-order --rounds 4`.

Balanced 4-round A/B (`prev.dll` vs `iter8-q8vec/cand.dll`, `TRIT_DEVICE=cpu`):

| Journey (`iter8-q8vec/*.json`) | Prev median (range) | Cand median (range) | Per-clip B/A | CPU B/A | Round time B/A | Private / Peak WS (MB) | Text diffs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cohere2-nano-q4_0`, AVX-512 16T, `tts16` | 46.0 ms (43.7–47.6) | 42.9 ms (40.6–44.1) | 0.941 (p=9.2e-05) | 0.935 | 0.958 | 1072/796 → 1021/741 | 0 / 64 (4 err) |
| `cohere2-nano-q4_0`, AVX2 16T, `tts16` | 60.2 ms (59.6–64.1) | 59.0 ms (55.6–59.5) | 0.953 (p=3.1e-05) | 0.982 | 0.953 | 1086/796 → 1023/762 | 0 / 64 (4 err) |
| `cohere2-q8_0`, AVX-512 16T, `tts16` | 144.2 ms (140.9–147.7) | 144.7 ms (139.7–156.2) | 0.980 (p=0.0063) | 0.975 | 0.972 | 1076/2574 → 1006/2526 | 0 / 64 (4 err) |
| `parakeet-redux`, AVX-512, `tts16` (guard) | 31.5 ms (29.7–34.6) | 31.3 ms (30.5–33.5) | 0.981 (p=0.21) | 0.999 | 0.985 | 925/374 → 925/375 | 0 / 64 (6 err) |

Checks: 66 workspace tests (60 lib + 1 bin + 4 ffi + 1 doctest), 47 CPU-only tests, multi-ISA `half::tests` (`avx512`, `avx2`, `scalar`), and default + CPU-only release Clippy all passed (0 warnings). Promoted `iter8-q8vec/cand.dll` (SHA-256 `318D290AC3263C7037BBE68B72E3F26EB8D44493BA94B4E357BA2F578B2BFA38`) to `prev.dll`.

## Pure Metal Apple backend, native Q4_0, and mobile updates (v0.23.0, 2026-12-08)

### Windows x86-64 native `Q4_0` and end-to-end A/B (`win_bench_final.json`)

Artifacts (Windows 11 x64, AMD Ryzen 9 7950X3D, `TRIT_DEVICE=cpu`):
- `cand_win.dll`: SHA-256 `420787A345666DFF7B35BED7872948EB950058FCB5CD9CB262D703FE44F31E04`
- `prev.dll` (end of Iteration 8): SHA-256 `318D290AC3263C7037BBE68B72E3F26EB8D44493BA94B4E357BA2F578B2BFA38`
- `control.dll` (`v0.22.0` `3ef984a`): SHA-256 `FAA30268DBD8F7F5B33CC3CC3D1B9F6570C212BFBEA01C976CB097C4277B0E9B`

Host roofline (`kernel_bench peak one`, 8 threads): clock `5.12 GHz`, `vpdpbusd` `0.96/cyc/core` (`2.506 T/s`), `vfmadd` `0.99` (`0.645 T/s`); `nn` medians `265x128 m=1` `0.0014 ms`, `m=64` `0.0319 ms`, `128x265 m=1` `0.0009 ms`, `m=64` `0.027 ms`.

Balanced 4-round A/B (`cand_win.dll` against `prev.dll` and `control.dll`, `parakeet_redux_440_avx512` 1 round):

| Journey (`win_bench_final.json`) | Baseline | Baseline median (range) | `cand_win` median (range) | Per-clip B/A (Wilcoxon p) | CPU B/A (s) | Private / Peak WS (MB) | Diffs & errors |
|---|---|---|---|---:|---:|---:|---|
| `cohere2-nano-q4_0`, AVX-512, `tts16` | `prev.dll` | 30.383 ms (29.716 to 31.064) | 27.934 ms (26.411 to 30.791) | 0.9004 (3.05e-05) | 1.000 (6.156 to 6.156) | 1489.4/750.8 to 1384.8/500.4 | 0/64 (4 err) |
| `cohere2-nano-q4_0`, AVX2, `tts16` | `prev.dll` | 58.192 ms (52.206 to 62.400) | 42.778 ms (39.516 to 45.753) | 0.7213 (3.05e-05) | 0.7304 (11.883 to 8.680) | 1518.2/770.5 to 1287.8/495.0 | 0/64 (4 err) |
| `cohere2-q4_0`, AVX-512, `tts16` | `prev.dll` | 123.431 ms (122.249 to 137.371) | 106.303 ms (98.628 to 114.983) | 0.8208 (3.05e-05) | 0.8115 (26.312 to 21.352) | 3385.4/2699.3 to 2259.2/1374.8 | 0/64 (4 err) |
| `cohere2-q8_0`, AVX-512, `tts16` | `prev.dll` | 132.995 ms (127.873 to 139.339) | 129.882 ms (124.203 to 136.772) | 0.9887 (0.0833) | 1.013 (27.055 to 27.406) | 3386.1/2611.3 to 3402.5/2634.5 | 0/64 (4 err) |
| `parakeet-unified-q4_0`, AVX-512, `tts16` | `prev.dll` | 35.115 ms (34.140 to 44.069) | 33.526 ms (33.246 to 34.579) | 0.9708 (0.193) | 1.0193 (7.305 to 7.445) | 1818.3/1013.2 to 1506.6/604.0 | 0/64 (7 err) |
| `parakeet-unified-q4_0`, AVX2, `tts16` | `prev.dll` | 67.317 ms (66.959 to 73.323) | 53.960 ms (53.640 to 55.202) | 0.7984 (3.05e-05) | 0.8148 (14.680 to 11.961) | 1869.0/1040.9 to 1528.2/606.8 | 0/64 (7 err) |
| `parakeet-redux`, AVX-512, `tts16` | `prev.dll` | 24.597 ms (24.297 to 29.785) | 24.338 ms (24.151 to 25.388) | 0.9873 (0.00763) | 0.8977 (5.805 to 5.211) | 925.4/374.4 to 924.8/374.5 | 0/64 (6 err) |
| `parakeet-redux`, AVX-512, `clean,other,tech` (1 round) | `prev.dll` | 26.814 ms | 26.897 ms | 1.003 (0.265) | 0.9816 (125.891 to 123.578) | 1055.9/538.8 to 1054.7/539.6 | 0/440 (81/172/34) |
| `whisper-base.en`, AVX-512, `tts16` | `prev.dll` | 61.516 ms (54.848 to 64.786) | 61.536 ms (56.008 to 65.389) | 1.0056 (0.821) | 1.0119 (17.734 to 17.945) | 944.2/272.0 to 944.2/271.9 | 0/64 (9 err) |
| `moonshine-tiny`, AVX-512, `clean` (200) | `prev.dll` | 15.698 ms (15.503 to 16.530) | 15.866 ms (15.088 to 16.647) | 1.0011 (0.927) | 1.0102 (33.680 to 34.023) | 966.8/229.5 to 966.4/233.8 | 0/800 (133 err) |
| `parakeet-redux`, AVX2, `clean` (200) | `control.dll` | 43.783 ms (43.430 to 44.384) | 41.728 ms (41.294 to 42.157) | 0.9577 (1.65e-32) | 0.9409 (91.297 to 85.898) | 1119.4/540.0 to 1119.4/541.0 | 0/800 (81 err) |
| `moonshine-tiny`, AVX2, `clean` (200) | `control.dll` | 19.655 ms (19.080 to 20.174) | 18.317 ms (17.577 to 18.856) | 0.9434 (9.44e-27) | 0.9408 (40.414 to 38.023) | 999.1/246.1 to 1004.8/232.0 | 0/800 (133 err) |

Reverted experiment note: lowering `ATTENTION_INLINE_WORK` in `src/layers.rs` was tested and reverted (kept at `524_288`) after failing to beat the balanced A/B keep gate.

### Cloud Mac same-VM benchmark (`mac_bench_final.json`)

Host: Revyl macOS 26.6.2 VM (`25G83`, `Apple M5 Pro (Virtual)`, 11 vCPUs, 14 GiB RAM, `Apple Paravirtual device` `air64_v27` Metal 3). Corpus: 40 LibriSpeech `test-clean` clips (285.74 s, 780 normalized words, `cache=false`, 3 rounds).

Binary size and linkage (`libtrit_ffi.dylib`):
- `v0.22.0` (`base_3ef984a`, `wgpu` Metal): `10,694,032` bytes (`10.69 MB`, 82 crates).
- `v0.23.0` (`cand_metal`, pure `objc2-metal`): `8,091,920` bytes (`8.09 MB`, 34 crates); `otool -L` links only Apple system frameworks (`Metal`, `CoreFoundation`, `Foundation`, `libobjc.A.dylib`, `libiconv.2.dylib`, `libSystem.B.dylib`).

| Model | Library & path | Total (range) | Speed | Clip p50 / p95 | Word errors | Peak RSS | Diffs vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|
| `parakeet-redux` | `base_3ef984a` CPU | 2273.5 ms (2190.6 to 2307.7) | 125.68x | 40.9 / 124.9 ms | 7 (0.90 %) | 606.8 MB | 0 / 40 |
| `parakeet-redux` | `cand_metal` CPU | 2288.7 ms (2269.4 to 2423.6) | 124.85x | 41.9 / 119.3 ms | 7 (0.90 %) | 608.1 MB | 0 / 40 |
| `parakeet-redux` | `base_3ef984a` `wgpu` Metal | 3504.5 ms (3442.3 to 3528.1) | 81.54x | 86.6 / 169.8 ms | 7 (0.90 %) | 480.6 MB | 0 / 40 |
| `parakeet-redux` | `cand_metal` Pure Metal FastConformer | 1932.9 ms (1895.7 to 2207.1) | 147.83x | 39.2 / 91.2 ms | 7 (0.90 %) | 636.9 MB | 1 / 40 |
| `whisper-base.en` | `base_3ef984a` CPU | 4597.7 ms (4570.2 to 4688.8) | 62.15x | 104.2 / 148.8 ms | 22 (2.82 %) | 339.6 MB | 0 / 40 |
| `whisper-base.en` | `cand_metal` CPU | 4525.0 ms (4521.6 to 4565.3) | 63.15x | 98.0 / 143.7 ms | 22 (2.82 %) | 336.9 MB | 0 / 40 |
| `whisper-base.en` | `base_3ef984a` `wgpu` Metal | 3507.0 ms (3432.1 to 3524.2) | 81.48x | 71.2 / 140.6 ms | 22 (2.82 %) | 374.8 MB | 1 / 40 |
| `whisper-base.en` | `cand_metal` Pure Metal AudioEncoder+cross_kv | 3579.1 ms (3482.0 to 3591.2) | 79.84x | 75.3 / 124.3 ms | 22 (2.82 %) | 398.6 MB | 0 / 40 |
| `moonshine-tiny` (`f16`) | `base_3ef984a` CPU | 1337.9 ms (1322.7 to 1409.2) | 213.58x | 22.2 / 73.6 ms | 23 (2.95 %) | 232.6 MB | 0 / 40 |
| `moonshine-tiny` (`f16`) | `cand_metal` CPU | 1323.4 ms (1310.4 to 1429.1) | 215.92x | 25.1 / 73.8 ms | 23 (2.95 %) | 236.0 MB | 0 / 40 |
| `moonshine-tiny` (`f16`) | `base_3ef984a` `wgpu` Metal | timeout (> 30 s) | - | - | - | - | - |
| `moonshine-tiny` (`f16`) | `cand_metal` Pure Metal Layer | 1985.0 ms (1968.7 to 2096.7) | 143.95x | 38.9 / 90.3 ms | 23 (2.95 %) | 311.4 MB | 0 / 40 |
| `cohere2-nano-q8_0` | `cand_metal` CPU | 2664.5 ms (2481.2 to 2731.9) | 107.24x | 46.3 / 143.6 ms | 4 (0.51 %) | 893.7 MB | 0 / 40 |
| `cohere2-nano-q8_0` | `cand_metal` Pure Metal `Q8_0` (default) | 1466.1 ms (1465.2 to 1471.4) | 194.90x | 29.0 / 67.7 ms | 4 (0.51 %) | 1519.2 MB | 0 / 40 |
| `cohere2-nano-q8_0` | `cand_metal` Pure Metal `Q4` | 1328.6 ms (1327.7 to 1329.1) | 215.06x | 26.7 / 59.1 ms | 5 (0.64 %) | 1486.9 MB | 3 / 40 |
| `cohere2-nano-f16` | `cand_metal` CPU | 5897.0 ms (5620.2 to 5937.8) | 48.46x | 101.6 / 360.0 ms | 4 (0.51 %) | 1222.7 MB | 0 / 40 |
| `cohere2-nano-f16` | `cand_metal` Pure Metal `Q8Row` (default) | 1458.5 ms (1458.0 to 1460.5) | 195.92x | 28.9 / 66.9 ms | 4 (0.51 %) | 1756.6 MB | 0 / 40 |
| `cohere2-nano-q4_0` | `cand_metal` CPU | 2433.8 ms (2377.8 to 2543.9) | 117.40x | 43.2 / 129.2 ms | 5 (0.64 %) | 534.2 MB | 0 / 40 |
| `cohere2-nano-q4_0` | `cand_metal` Pure Metal `Q4_0` | 1314.6 ms (1311.6 to 1314.9) | 217.35x | 26.4 / 58.1 ms | 5 (0.64 %) | 1288.4 MB | 0 / 40 |
| `cohere2-q8_0` | `cand_metal` CPU | 9130.6 ms (8930.1 to 9310.6) | 31.29x | 154.0 / 489.4 ms | 1 (0.13 %) | 2807.6 MB | 0 / 40 |
| `cohere2-q8_0` | `cand_metal` Pure Metal `Q8_0` (default) | 5203.3 ms (5195.9 to 5211.2) | 54.92x | 103.5 / 238.3 ms | 1 (0.13 %) | 5368.0 MB | 0 / 40 |

Checks and limitations on the macOS VM:
- ARM64 ISA parity (`default`, `i8mm`, `dotprod`, `neon`, `scalar`) matched on `cohere2-nano-q4_0` and `parakeet-redux` (`"The woman seemed thoughtful."` on `1284-1180-0016`).
- `release_memory_cpu_only` passed with zero newly loaded Metal or GPU images.
- Bare-metal macOS 26 Metal 4 (`gemm_m4.metal`) did not execute in the paravirtualized VM (`air64_v27` exposes Metal 3 only).
- `cohere2-nano-q4_0` was quantized on the VM from the published `Q8_0` GGUF for this comparison.
- Full 456-clip 3-round Windows CPU runtime benchmarks (`bench/runtimes.py`) were refreshed on `2026-12-09` on `v0.23.0` (`bench/wer_rule.py` exited 0).

## Subtractive CUDA acceleration session (2026-12-16, PR #4)

### Control, target hardware, and clean final binaries

- Baseline control A: `main` commit `7b78244b7978c42e96890bd80eaacfac9f30a9f0` (`target/rethink/base/trit_ffi.dll` and `trit.exe`).
- Final qualified build B: `perf/simplify-cuda-cpu-defaults` commit `2111740` (3 code commits across 13 files, `+2,552 / -3,900`, net `-1,348` lines; `target/rethink/final-subtract/`):
  - `trit.exe` SHA-256: `06C019664BD990E0CE30EBD48DB17FD4FA819FDC5A26ED5676701DF3346656CF`
  - `trit_ffi.dll` SHA-256: `E70B373E69903DB25FA61CA3CD0FD63073F3E86E1D23CBE51F7E517C0EF5E090`
- Host hardware: Windows 11 x64, AMD Ryzen 9 7950X3D (16 cores, HiOS power plan unchanged), NVIDIA GeForce RTX 4090 (driver `621.01`, CUDA `sm_89`, 1% idle GPU utilization, 30.3 C).
- Raw qualification JSONs: `target/rethink/final-subtract-bench/`. `src/cpu/`, `src/gpu/metal/`, `src/gpu/shaders/`, `src/tts/`, `src/audio/`, `src/text/`, and `src/models/families/` are untouched.

### Kept commits (3 atomic commits, 13 files, net -1,348 lines)

1. `d25eb17`: Fix FP16 Redux relative attention drift with FP32 tiled attention, delete `fc_megakernel`, run FastConformer through CUDA graphs with fused normalizations, deduplicate CUDA symbols, GEMM templates, and S1-mini/Whisper reductions (`-2,710` net lines), prefer CUDA on supported NVIDIA GPUs, and update docs and skill text.
2. `534a3e0`: Add CUDA Conv2d subsampling (FP32 and GGUF), coalesced shared-scale `cp.async` Tensor Core GEMMs, tiled Q8_0 subsampling with unit attention rescale skip, and CUDA audio-LLM `CausalLm` prefill and greedy decoding (fixes `qwen3-asr-0.6b` hang on `wgpu` Vulkan).
3. `2111740`: Fix 128 to 256 byte per-thread `.local` register spills across 17 CUDA Tensor Core GEMMs via `#pragma unroll` epilogues and zero-spill `64x128` tiling, add fused `gelu_quant_i8`, and upgrade Whisper CUDA decoder Int8 GEMV to planar `dp4a`.

### Removed changes (subtract-before-you-add pruning)

Removed ~8,400 lines of additive megakernels and ~14,000 lines of small/unverified changes from earlier waves: cooperative Canary decoder (`+2,638`), cooperative TDT/RNNT megakernel (`+2,165`), `CausalLm` v2 megakernel (`+2,028`, only 0.3 ms faster on S1-mini), CUDA raw-PCM NeMo mel (`+1,171`), on-GPU `VadHead` (`+593`), native `Q4_K`/`Q6_K` CPU kernels (`+3,861`), unverified Apple Metal additions (`+3,700`), Qwen3-ASR audio encoder rewrite (`+1,138`), TTS CPU vectorization (`+1,165`), Whisper CPU `HeadMajorF16` (`+870`) and `OneCache` decode, `wgpu` subgroup shaders (`+663`), and thread-pool/micro-tweak churn.

### Fresh idle RTX 4090 GPU benchmarks (`main` `7b78244` vs `2111740`, `TRIT_DEVICE=gpu`)

`tts16` totals `140.25 s` across 16 clips; full corpus totals `3,201.06 s` (`53.4 min`) across 456 clips.

| Model and corpus | Before `7b78244` | After `2111740` | Per-clip B/A (speedup) | Wall time (real-time) | Host CPU time | Errors and diffs |
|---|---:|---:|---:|---:|---:|---|
| `whisper-large-v3-turbo-q8_0` (`tts16`, 4r) | 189.98 ms | 40.93 ms | 0.218 (4.58x, p = 3.1e-05) | 3.45 to 0.77 s (182x RT) | 23.94 to 1.46 s (16.4x less) | 2 to 2 err, 0/16 diffs |
| `whisper-large-v3-turbo-q8_0` (full 456, 1r) | 185.63 ms | 41.53 ms | 0.226 (4.43x, p = 1.9e-76) | 91.28 to 20.48 s (156x RT) | 603.48 to 32.98 s (18.3x less) | 222 to 220 err (clean 55, other 146, tech 17, tts16 2; floor 223) |
| `s1-mini` (`--cleanup`, 62 cases, 4r) | 71.42 ms | 17.15 ms | 0.249 (4.02x, p = 7.6e-12) | 5.43 to 1.28 s | | 26 to 27 err, 2/62 diffs |
| `whisper-base.en` (`tts16`, 4r) | 37.82 ms | 10.97 ms | 0.283 (3.54x, p = 3.1e-05) | 0.82 to 0.24 s (584x RT) | 11.23 to 1.09 s (10.3x less) | 9 to 9 err, 0/16 diffs |
| `parakeet-rnnt-0.6b` (`tts16`, 4r) | 20.89 ms | 6.47 ms | 0.309 (3.24x, p = 3.1e-05) | 0.40 to 0.14 s (1,002x RT) | 1.61 to 0.79 s (2.0x less) | 7 to 7 err, 0/16 diffs |
| `parakeet-tdt-0.6b-v3` (`tts16`, 4r) | 21.93 ms | 7.14 ms | 0.325 (3.07x, p = 3.1e-05) | 0.42 to 0.15 s (935x RT) | 1.64 to 0.98 s (1.7x less) | 5 to 5 err, 0/16 diffs |
| `parakeet-unified-en-gguf` (`tts16`, 4r) | 20.88 ms | 8.36 ms | 0.407 (2.46x, p = 3.1e-05) | 0.41 to 0.17 s (825x RT) | 1.79 to 0.73 s (2.4x less) | 7 to 7 err, 0/16 diffs |
| `parakeet-redux` (`tts16`, 4r) | 20.77 ms | 7.53 ms | 0.426 (2.35x, p = 3.1e-05) | 0.41 to 0.17 s (825x RT) | 2.00 to 1.05 s (1.9x less) | 6 to 6 err, 0/16 diffs |
| `whisper-tiny` (`tts16`, 4r) | 17.21 ms | 9.77 ms | 0.577 (1.73x, p = 3.1e-05) | 0.36 to 0.22 s (638x RT) | 5.12 to 0.98 s (5.2x less) | 6 to 5 err (-1 error on `short-01`) |
| `canary-1b-v2` (`tts16`, 4r) | 62.86 ms | 39.42 ms | 0.627 (1.60x, p = 3.1e-05) | 1.41 to 1.02 s (138x RT) | 8.63 to 7.48 s (1.2x less) | 4 to 4 err, 0/16 diffs |
| `qwen3-asr-0.6b` (`tts16`, 4r) | hangs on Vulkan | 60.48 ms | 4.26x vs CPU (258 ms) | 1.61 s (87x RT) | 6.59 s | 5 err (0/16 diffs vs `5ff5851` CUDA) |

CPU TDT floor guard (`parakeet-redux`, `clean,other,tech` 440 clips, 2r, `src/cpu/` untouched): exact `81 / 172 / 34` errors (`287` total), `0` of `440` diffs.

### Verification checks on final commit `2111740`

- `python tools/cuda_ptx.py --check`, `cargo fmt --all -- --check`, and `git diff --check`: passed.
- `cargo clippy --workspace --all-targets --release -- -D warnings` and `-p trit --no-default-features`: passed (0 warnings).
- `cargo test --release --workspace`: 98 passed (92 `trit` lib, 1 `trit` bin, 4 `trit-ffi`, 1 doctest), 0 failed.
- `cargo test --release -p trit --no-default-features`: 71 passed (69 `trit` lib, 1 `trit` bin, 1 doctest), 0 failed.
- `trit skill --check skill/SKILL.md --check-docs docs/reference.md --check-catalog site/catalog.json`: all current.
- Zig cross-compiles: `aarch64-apple-darwin --tests`, `x86_64-apple-darwin`, and `aarch64-unknown-linux-musl` (`--no-default-features`) all exited 0.

## Least work on the CPU, 2026-12-21

Goal: 100 times less time and CPU time on every family with the same text. `oploop/BOUNDS.md` derives the least time of a call: 2.0 to 5.9 times under the present time, so 100 times is not possible with these graphs.

Control A: `c3917e6` (v0.27.4 and two site commits), CPU-only, SHA-256 `e247b5b4d5a74a6d32222c682889fa59c6cba510d30e2c2e21fb6321a2d50ec6`. Candidate B: branch `perf/cpu-least-work`, not committed, SHA-256 `531bacced9aa0fe23ce470e949e39a2a3c1e9a8fdba0e0b4472e31805ca7310c`. Ryzen 9 7950X3D, Windows 11, `TRIT_DEVICE=cpu`. Raw rows: `target/least-work/q/`.

Kept:

- **Shares of a phase (`team::Homes`):** the workers of the FastConformer and Cohere encoders waited for 26 to 32 % of the two largest phases, which had 32 pieces for 16 threads. Each worker now starts with its own units, cut along the frames, and then takes what others have left. Ternary pieces have 12 rows or more, int8 pieces 96, because int8 weights come from memory again for each piece.
- **Convolution in strips (`layers::conv_strips`):** wav2vec 2.0 wrote the columns of a whole take (up to 400 MB) to memory before each product. One task now makes, multiplies, and finishes 96 rows. The group norm sums by channel in parallel, in the same order.
- **Feed-forward pair in strips of 24 rows (`Dense::forward_gelu_pair`):** int8 pairs up to 3 MB only. wav2vec 2.0 (4.7 MB) took 6 % more time with it, and the f16 pair of Moonshine base 4 %.
- **Products of decoder steps on the same threads (`team::for_each_again`):** only for the all-core team, which spans two L3 domains. Moonshine tiny, in one domain, lost 1 % with it.
- **New pool buffers as zero pages of the system**, not filled on the calling thread.

All 456 clips, both run orders, one order for each process pair. Two rounds for each order, one for the last six models that `qualify.sh` runs (Cohere 2, wav2vec 2.0, Whisper base.en, Moonshine base, Canary, Qwen3-ASR). Ratios are B / A. Every text was the same in every round, so the errors are too.

| Model | Mean, ms | Ratio of means | CPU time | Per clip, A first (p) | Per clip, B first (p) | Errors |
|---|---:|---:|---:|---:|---:|---:|
| wav2vec 2.0 base | 53.7 to 45.8 | 0.852 | 0.853 | 0.871 (1e-62) | 0.885 (3e-65) | 630 |
| Whisper base.en | 62.7 to 55.7 | 0.888 | 0.879 | 0.890 (4e-72) | 0.893 (8e-67) | 470 |
| Whisper tiny | 28.5 to 26.5 | 0.930 | 0.932 | 0.928 (4e-71) | 0.932 (2e-73) | 768 |
| Parakeet Redux | 22.6 to 21.2 | 0.936 | 0.925 | 0.960 (2e-53) | 0.943 (4e-64) | 293 |
| Parakeet TDT v3 | 25.4 to 24.0 | 0.946 | 0.926 | 0.973 (7e-13) | 0.958 (1e-23) | 207 |
| Cohere Transcribe 2 Q8_0 | 116.8 to 112.5 | 0.963 | 0.964 | 0.972 (3e-37) | 0.972 (4e-41) | 152 |
| Cohere Transcribe 2 nano Q8_0 | 34.5 to 33.2 | 0.963 | 0.971 | 0.970 (3e-37) | 0.974 (2e-23) | 202 |
| Parakeet CTC 0.6B | 21.7 to 21.2 | 0.975 | 0.970 | 0.986 (0.87) | 0.962 (2e-25) | 232 |
| Nemotron streaming | 35.2 to 34.6 | 0.984 | 1.005 | 0.999 (0.24) | 0.990 (8e-05) | 290 |
| Canary 1B v2 | 89.5 to 88.5 | 0.989 | 0.988 | 0.990 (2e-37) | 0.986 (3e-52) | 221 |
| Qwen3-ASR 0.6B | 296.3 to 295.7 | 0.998 | 0.998 | 0.997 (0.0014) | 0.999 (0.19) | 278 |
| Parakeet TDT-CTC 110M | 9.4 to 9.4 | 1.002 | 1.046 | 0.996 (0.064) | 1.013 (3e-08) | 335 |
| Moonshine base | 37.7 to 37.7 | 1.002 | 1.010 | 1.005 (2e-22) | 1.001 (0.13) | 416 |
| Parakeet RNNT 0.6B | 23.0 to 23.1 | 1.003 | 1.004 | 0.988 (0.048) | 0.991 (0.36) | 185 |
| Moonshine tiny | 18.2 to 18.3 | 1.005 | 0.999 | 1.006 (2e-18) | 1.004 (4e-13) | 557 |

Seven models gain by more than the noise of this harness (about 1 % with one library on both sides). Parakeet CTC and Nemotron pass in one order only. Canary passes in both, at 1 %, which is inside the noise. The rest did not change; Moonshine tiny is 0.5 % slower in both orders and the 110M model used 5 % more CPU time.

Rejected:

- **A draft model for the greedy decoders:** Qwen3-ASR 0.40, Canary 0.68 (16 clips, same text). The owner wants no second model and no setting. Patch: `target/least-work/with-draft.patch`.
- **All cores for wav2vec 2.0 and for Canary's encoder:** 26 % and 17 % less time, but 98 % and 15 % more CPU time.
- **Prefetch of int8 weights:** the next block, the next phase, or a stream through all phases changed nothing on short clips of TDT v3. Its product phases already read about 48 of the 67.5 GB/s.
- **Non-temporal prefetch to keep some layers in L3:** 13 to 18 % more time.
- **Ranks bound to threads across calls**, and **the same threads for int8 decoder steps:** no change.
- **Frames cut at 12 rows for int8:** 5 % more time.

A single round in one order gave Parakeet CTC 1.083 for an early candidate that four balanced rounds put at 1.018. Do not judge a change of a few percent from one round.

Checks on the candidate: 78 library tests with the default path, `avx2`, `avxvnni`, and `scalar`; 105 library tests and the FFI tests with the `gpu` feature; Clippy for both feature sets; `cargo fmt --check`; a type check for `aarch64-unknown-linux-musl`. Long recordings with Parakeet Redux (80 clips, two alternating rounds): the same text, 187 and 479 errors, per-clip ratio 0.988 (p = 0.00035). Not run: a test or a timing on arm64, long recordings on other models, `bench/rates.py`, `bench/hostile.py`, the voices, and the Lean check.

## The slowest calls on the CPU, 2026-12-22

`oploop/PERF.md` has the numbers. Calls of one process now run one at a time in the order they came, with slices (`src/cpu/turn.rs`). At half load, the p99 is 0.19 to 0.37 of the old one for one model, and 0.31 for all kinds of calls together. One call alone takes the same time (1.002 to 1.004). Cost: the p99 of the cleaner next to a voice, 1.11.

## Two CPU calls at once, 2026-12-22

Control A: `perf/stt-first-place` at `77a89f7` (v0.28.0 and the CUDA path of Cohere 2 Nano), SHA-256 `1b8840e8...c069c`. Candidate B: the same with this change, CPU-only build. Ryzen 9 7950X3D, `TRIT_DEVICE=cpu`, `oploop/tail.py`, half load.

- **Bug found and fixed (in v0.28.0 too):** a worker thread did not know its team. A task that asked for the size of its team (`team::threads()`) asked team 0. In a process that had not run a one-domain model yet, that started team 0 with 32 threads and no pinning. After one call of Whisper tiny, Moonshine tiny in the same process took 944 ms of CPU time for each call and not 166, and its p50 was 23.1 ms and not 16.1. Workers now know their team, and `cpu::slot_config` is the one place that configures a team.
- **Two lanes (`turn.rs`), kept:** calls that meet run two at a time, each on its own L3 domain with its own team. Prediction (simulator of 2026-12-22): p99 of Redux 176 to 95 ms. Measured: 231 to 170 ms. A call that runs alone is not changed.
- **Split for 500 ms after calls meet, kept:** the same latency as without it (p99 158 and 162 ms, 895 calls), and 13 % less CPU time for each call of Redux.

| Load, A to B | Calls | p50, ms | p95, ms | p99, ms | CPU for each call, ms |
|---|---:|---:|---:|---:|---:|
| Redux | 454 | 41.6 to 40.8 | 146.7 to 119.1 | 231.1 to 169.6 | 422 to 338 |
| Redux and Whisper tiny | 400 | 41.0 to 45.8 | 114.8 to 103.3 | 163.7 to 132.7 | 459 to 346 |
| All kinds of calls | 531 | 52.3 to 42.1 | 202.6 to 153.8 | 735.7 to 484.7 | 808 to 446 |
| Moonshine tiny | 477 | 39.1 to 24.6 | 113.8 to 84.6 | 214.3 to 118.1 | 181 to 220 |
| Whisper tiny | 345 | 47.4 to 51.6 | 132.5 to 129.4 | 190.2 to 188.2 | 511 to 398 |
| Dictation, 2.5 calls per second | 141 | 24.4 to 24.4 | 67.5 to 68.0 | 87.3 to 92.7 | 475 to 444 |
| Redux next to long recordings | 107 | 24.5 to 31.2 | 94.6 to 98.6 | 130.1 to 157.4 | 601 to 530 |

The gain of "all" includes the bug fix. Costs: a short call next to a long recording has 8 cores and not 16 (p50 24.5 to 31.2 ms), a long recording next to other calls takes 254 to 395 ms (8 calls), and Moonshine tiny takes 22 % more CPU time, because the second domain has a third of the L3 cache. One call at a time (`ab.py`, 16 clips, 6 rounds): Redux 0.979, Moonshine tiny 0.992, Whisper tiny 1.008, none significant. `contract.py`: 418 responses the same, also with eight threads. 0 wrong texts under load. Not measured: a CPU with more than two L3 domains, Linux, arm64.

Two measurement traps of this day: `forge build` without `--llvm` gives kernels 19 times slower, and a lock file that holds a process id does not work between shells that different programs start.

## Two windows of a long recording at once, 2026-12-22

Control A: the two-lane scheduler (`72e5ca8`). Candidate B: `turn::parts`, CPU-only build. A helper thread takes windows on the second L3 domain while no other call needs the CPU. One process for each side and round, in turns. Every text was the same.

| Model | Recordings | Time B / A | CPU time B / A | Rounds |
|---|---|---:|---:|---:|
| wav2vec 2.0 base | 6 of `long-clean` | 0.667 | 1.107 | 1 |
| Moonshine tiny | 5, 15 and 30 minutes | 0.729 | 1.429 | 2 |
| Moonshine base | 8 of `long-clean` | 0.748 | 1.404 | 2 |
| Qwen3-ASR 0.6B | 5 minutes | 0.748 | 0.787 | 1 |
| Canary 1B v2 | 5 of `long-clean` | 0.815 | 1.412 | 1 |
| Whisper tiny | 5, 15 and 30 minutes | 0.856 | 0.844 | 2 |
| Parakeet TDT-CTC 110M | 5 minutes | 0.856 | 0.807 | 2 |
| Parakeet Redux | 5, 15 and 30 minutes | 0.861 | 0.840 | 2 |
| Cohere Transcribe 2 nano | 5 minutes | 0.866 | 0.859 | 2 |
| Parakeet TDT v3 | 5, 15 and 30 minutes | 0.878 | 0.859 | 2 |
| Nemotron streaming | 5 minutes | 0.910 | 0.850 | 2 |
| Cohere Transcribe 2 Q8_0 | 5 minutes | 0.971 | 0.961 | 1 |

- **Fewest windows:** a model of all cores needs 4 windows. With 2 or 3 windows of 60 s, Parakeet Redux took 3 % more time.
- **Whisper that detects the language** keeps the windows in order: the first window with speech gives the language to the others.
- **Cohere held its turn for a whole recording** (also in v0.28.0): its own loop had no `turn::pass`. Next to a 6 minute recording on Cohere Transcribe 2, a short call of Redux took 6,198 ms. With `turn::parts`: p50 44 ms, slowest 1,025 ms (48 calls). The recording then takes 6.3 to 8.3 s.
- **Cost:** Moonshine and Canary take about 1.4 times the CPU time, because the second domain has a third of the L3 cache. The peak memory of wav2vec 2.0 goes from 764 to 1,290 MB.
- `contract.py`: 418 responses the same. Short calls next to a long recording: the same p50 and p95 as A (212 calls).
- **A call after a pause, no change made:** 0.2 to 3 s of idle time cost Redux 2 to 3 ms of 23.

## CPU decoders and Whisper, 2026-12-22

Control A: `77a89f7`. Gemini Helium (`xhigh`) wrote the first two changes, on the branch `t3/cpu-decoders-canary-cohere-nano`.

- **Cohere Transcribe 2 nano: decoder on one L3 domain, kept.** 456 clips: mean 35.2 to 34.6 ms, CPU time 0.795. The same change made the 2B model 6 % slower (117.9 to 125.0 ms, 278 clips), because its decoder (134 MB) does not fit in one 96 MB cache. Now only a decoder up to `ONE_CACHE_DECODER` runs there; the 2B model is back at 0.986.
- **Moonshine: the beam steps in one thread session, kept.** 456 clips: tiny 0.960 of the mean time, base 0.939, the same text.
- **Whisper: cross-attention keys and values as f16 (`HeadMajor::halved`), kept.** A token reads all of them: 110 MB in small, 295 MB in medium, and the products ran at 6 to 16 % of the peak because they waited for memory. A task widens one head into its own cache. Only from 48 MB (`HALVE_FROM`), so tiny and base keep f32. LibriSpeech, mean ms: small.en 228.5 to 208.5, medium.en 701.7 to 636.6, medium 709.8 to 648.0, small 225.1 to 212.8, large-v3-turbo 666.2 to 656.5. 23 of 973 texts differ; word errors 646 to 636.
- **Rejected, Canary decoder in one session:** 0.98 of the time for 780 lines. The commit `3814f2e` is on the branch.
- **Rejected, two int8 blocks of four for one row:** faster alone (4 to 11 %), slower in Canary (1.034).
- **Rejected, the same attention head on the same thread in each step of Whisper:** 1.000.
- **Rejected, to skip vocabulary rows exactly:** the embeddings are not low rank (rank 64 holds 30 to 54 %), and five beams need the sum over all rows.
- **Not started, a new Q8_0 tile:** it runs at 63 to 66 % of the peak; the two float steps for each 32 weights allow about 80 %.

## CUDA: more families, and the attention of Parakeet, 2026-12-22

RTX 4090, `TRIT_DEVICE=gpu`, 456 clips. Gemini Helium (`xhigh`) wrote these on the branch `t3/cuda-paths-canary-moonshine-wav2vec2`.

| Model | p50, ms | p99, ms | CPU time | Word errors |
|---|---:|---:|---:|---:|
| Nemotron streaming | 44.3 to 7.9 | 194.0 to 15.5 | 0.071 | 290 to 290 |
| Canary 1B v2 | 66.0 to 20.8 | 216.8 to 71.8 | 0.078 | 225 to 222 |
| Moonshine base | 32.1 to 15.8 | 169.5 to 79.8 | 0.065 | 416 to 415 |
| Moonshine tiny | 19.1 to 10.1 | 97.1 to 51.1 | 0.080 | 557 to 559 |

- **A model that falls back to the CPU** kept the small team of a GPU model and did not queue: Nemotron took 1.4 times the CPU's time with `--device gpu`. `Family::uses_gpu` tells.
- **wav2vec 2.0 with CUDA** now runs on the CPU: a copy for each product made it 1.6 times slower than the CPU.
- **Relative attention with three TF32 products** (about 22 bits): recordings of a minute take 0.75 of the time with Parakeet v3 (median 42.7 to 32.0 ms, 2,032 times real time) and 0.86 with Unified. On 536 clips the errors went from 754 to 757 (v3), which looked like a loss. On all 5,559 recordings of LibriSpeech test-clean and test-other: v3 2,951 to 2,943, Unified 2,543 to 2,538, Redux 3,833 to 3,831. Joined to recordings of a minute: v3 2,734 to 2,721, Redux 3,420 to 3,427, Unified +11, +1 and -7 for three ways to join them. An earlier version of the same kernel had 161 to 177 on `long-clean` and was dropped.
- **Features of the next window during the GPU work:** 0.97 to 0.98 of the time for recordings of more than one window.

- **One Whisper window at a time on CUDA (also a bug in 0.28.0):** the decoder holds the state of one window. With several callers, a call lost it to the next one and began again on the CPU: 1 to 3 of 80 texts differed. Whisper small.en, eight callers: slowest call 2,210 to 399 ms, CPU time for each call 392 to 62 ms, 23 to 25 calls per second, p50 49 to 317 ms (the calls now wait in turn). The same lock for Moonshine gave no other texts and fewer calls per second (70 to 57), so it has none.

**A count of errors on 456 clips cannot show a change of a few errors.** Use the 5,559 recordings (`bench/clips-src`), and compare clip by clip with a sign test.

## Review of v0.28.0 and v0.29.0, 2026-12-23

Fixes, not speed work. On the CPU, 12 runs of 6 models gave the same text; Moonshine tiny 0.997 (p = 0.12), Parakeet Redux on `long-clean` 0.991 of the time in 2 rounds, which is noise.

- **Moonshine on CUDA, a greedy call during a beam search:** the search went on with the audio of the greedy call and gave another text ("To To To ..."), 1 of 192 calls from 4 threads. Each window now ends the search that runs, which starts again on the CPU: 0 of 800 wrong.
- **Rejected again, one Moonshine window at a time on CUDA:** correct too, but p50 with 4 threads went from 28 to 88 ms.
- **`conv_strips` with a GPU copy** made one round trip for each strip of 96 frames. It now makes one product for each group. Not timed: no wav2vec 2.0 model on this computer.
- **A long recording and its helper** could take turns on the whole CPU after a short call. The call now leaves a domain to a helper that waits.
- **Voxtral Realtime** did not pause between tokens. No model on this computer to time it.

## Speed duel, the CPU side, 2026-12-23

Control: `d35c81e`. 7950X3D, `ab.py --alternate-order`, 2 or 4 rounds, the same text on every clip. Most rows have 16 or 56 clips, so they show the direction; the nine-model benchmark gives the numbers to publish. Each row is against the build before it.

| Change | Model | Time | CPU time |
|---|---|---:|---:|
| Whisper's encoder in tiles in one session | small.en, medium.en, turbo | 0.908, 0.924, 0.910 | 0.93, 0.91, 0.91 |
| Float convolution layers in the FastConformer session | Parakeet Unified (200 clips) | 0.930 | 0.91 |
| Beam step in one session, ranks bound to threads | small.en, medium.en | 0.931, 0.950 | 0.94, 0.95 |
| Decoder weights by the cache of each core (`cpu::cache_shares`) | Cohere 2B | 0.946 | 0.93 |
| The same, with the token table in the session | small.en, medium.en | 0.982, 0.981 | 0.99, 0.99 |
| Nano's decoder on all cores | Cohere nano | 0.921 | 1.07 to 1.11 |

- **Cache shares:** a decoder reads all its weights for each token. The L3 domains have 96 and 32 MB, so equal shares did not fit the small one. A pass over 134 MB took 0.85 ms with equal shares and 0.36 to 0.45 ms with 72 % on the large domain. For a decoder far above the caches (medium, 600 MB) the same shares cost 3 %, so `Worker::own` then gives equal ones. CPUs with equal caches always get equal shares.
- **Ranks of a session** went to the threads in the order they came, so a rank had other weights in its cache at each step. Bound ranks gave 3 % of the beam step's gain, and nothing for Redux.
- **A trap:** the first two trials of the beam step measured nothing, because the token table has another type and the new path gave `None`. Look at the profile before a "no change" is written down.
- **Rejected, to stop the beam search when no live beam can beat the best ended one:** 4 to 6 % fewer steps, but another text on 4 to 6 % of 1,401 recordings. With a margin of 0.1: 1 to 2 % fewer steps.
- **Rejected, to skip small attention weights in Whisper's encoder:** at most 0.7 % of the blocks are below 1e-8.
- **Rejected, non-temporal prefetch for part of a decoder:** no gain in a loop over 139 to 600 MB.
- **Rejected, 256 MB in the buffer pool between calls:** medium 0.988, small 0.968, for up to 240 MB of memory while idle.
- **Rejected, several units in one task of the cross-attention build:** 1.00.
- **Not worth it:** Parakeet v3 has no gain. 9 of its 22 ms read 600 MB of weights once, and its decoder products take 15 to 22 us each.

## Speed duel, round 2: every CPU and every GPU, 2026-12-23

The owner asked for gains that do not depend on 3D cache or on CUDA. Control: `02980ef`, both sides of round 1. Claude Opus had the CPU, Whisper on Vulkan and DirectX 12, and the shader compiler; Gemini 4 Neon had Cohere and Parakeet on Vulkan and DirectX 12, and later CUDA and Metal. `target/duel/as_cpu.py` runs a command as on another CPU: `desktop` is 8 cores with 32 MB of L3, `avx2` the same without AVX-512.

**An error in round 1:** `bench/comparison.py` set `TRIT_GPU_BACKEND=cuda` for every GPU run, so its Vulkan and DirectX 12 columns ran on CUDA. The numbers were thrown away. A result now has the name of its adapter.

### Whisper: a few silent positions for all of them, kept

Whisper encodes 30 s. After a recording of 5 s, 25 s of that are silence, and to cut it ruins the text (28 % word errors for small.en, and 49 % in the note on base.en). But the silent positions are copies of each other but for their position. One of each four (one of three for d = 1280) stands for all when `ln(count)` goes on its score before each softmax, in the encoder and in the cross-attention.

- 20 positions after the audio and the last 50 of the window all stay. The models look at a few fixed positions near the end when there is nothing to see.
- The measure to find this was the KL divergence of the token probabilities, not the errors: 278 recordings show in a minute what 5,559 cannot show in an hour. `src/models/parts/silence.rs` has the table.
- **Rejected:** the mean position of a block and not its middle (4 times the shift), only the margin and no tail, sizes that grow with the distance (no better for the same rows), and to keep the fixed positions that a model looks at (1.88 against 2.18).
- tiny keeps every position: 1 of 4 shifts it 20 times as much as Q8_0 weights do.
- FLEURS, 363 German and 266 Japanese recordings, errors before and after: small 927 to 923 and 1,642 to 1,624, large-v3-turbo 479 to 482 and 468 to 462. medium with 1 of 4, Japanese: 824 to 839 (8 worse, 4 better).
- Not tried: Voxtral and MOSS, which use the same encoder but read its rows and not only its keys.

All 5,559 recordings in Trit with 5 beams, Q8_0, Vulkan, word errors:

| Model | Whole window | Thinned | Recordings worse, better | Sign test p |
|---|---:|---:|---:|---:|
| large-v3-turbo (Vulkan) | 3,046 | 3,041 | 53, 54 | 1.00 |
| medium.en (CUDA) | 4,396 | 4,397 | 42, 41 | 1.00 |
| medium (CUDA) | 4,031 | 4,049 | 54, 62 | 0.52 |
| small.en (CUDA) | 4,885 | 4,886 | 37, 35 | 0.91 |
| small.en (Vulkan) | 4,857 | 4,886 | 29, 15 | 0.05 |

The backend in brackets is the one of the whole window. small has 5,224 errors; no whole-window run of all recordings was kept to compare it clip by clip (round 1 counted 5,240 on CUDA).

### Decoder steps on cores that are not equally fast, kept

The threads of a decoder step meet after each phase, and each had the same share, so a phase took as long as its slowest core. `src/cpu/pace.rs` measures how long each thread works on its shares and gives the next steps shares that end together. It took the place of `cpu::cache_shares` of round 1, which knew only cores with different caches.

| Cores | Model | Time, measured shares to equal ones |
|---|---|---:|
| 4 fast, 4 slow | Cohere nano, small.en | 0.64, 0.75 |
| 8 fast, 8 slow | medium.en, Cohere 2B | 0.73, 0.69 |
| 8 equal | small.en (AVX2), Cohere nano, Moonshine tiny | 1.00, 1.01, 0.99 |
| 7950X3D | Cohere 2B, nano (against `cache_shares`) | 0.94, 0.98 |

The slow cores are **emulated**: their threads wait until each share took 2.2 times as long. No hybrid CPU was here to measure. A load on the second hardware thread of a core is no model for one: it made the core only 15 % slower, and Windows moved the threads away.

### Whisper on Vulkan and DirectX 12, kept

RTX 4090, `tts16` and `tech`, p50 in ms. "Before" is `02980ef`.

| Step | small.en | large-v3-turbo | medium.en |
|---|---:|---:|---:|
| Before, Vulkan | 101.6 | not measured | not measured |
| Decoder, attention, and int8 products on the GPU, Vulkan | 42.2 | 78.9 | 93.6 |
| Thinned silence (turbo with 1 of 2), Vulkan | 32.3 | 56.4 | 73.6 |
| Thinned silence, DirectX 12 | 59.4 to 45.2 | not measured | 139.3 to 100.2 |

- **Shaders:** wgpu fills workgroup memory with zeros and counts the turns of each loop. The compiler of DirectX 12 took 60 to 80 s for one shader with that: Parakeet Redux loaded in 219 s, and in 1.5 s without. The bounds checks stay (2 to 3 % of the time).
- **The beam search** keeps the keys and values where a step wrote them, and a beam is a list of places, so a beam that splits copies nothing. CPU time of small.en: 0.055 of before.
- **Encoder attention:** one query for each thread, so 256 queries share one read of the keys. 40 to 16 ms for a window of turbo.
- **int8 products** with `dot4I8Packed` where Vulkan reports the instruction as accelerated: 63 to 39 ms for turbo. DirectX 12 needs shader model 6.4 for it, which FXC does not have.
- **A bug that the tests missed:** the buffer of the int8 inputs had the size of the feed-forward input, and a convolution can be wider. No published model has that shape. The GPU tests had only run on CUDA; AGENTS.md now has the command for each backend.
- **Rejected:** f16 keys in workgroup memory (10 % of the attention, for less precision), and only more queries in a group (no effect).
- **AVX2 without VNNI** runs int8 products at 27 % of the 512-bit peak. It needs three operations on the two multiplier ports for each 32 products, so 33 % is its limit. No change made.

### Cohere and Parakeet on Vulkan and DirectX 12 (Gemini 4 Neon), kept

RTX 4090, `ab.py --alternate-order`, p50 in ms. "Before" has the shader fix above, so that it does not count twice.

| Model | Clips | Before, Vulkan | Decoder on the GPU, 32 x 32 products | int8 products | DirectX 12 |
|---|---|---:|---:|---:|---:|
| Cohere nano | `clean` | 116.8 | 19.3 | 12.7 | 83.6 to 18.4 |
| Cohere 2B | `tts16`, `tech` | 198.2 | 44.8 | 24.9 | 181.5 to 45.5 |
| Parakeet v3 | `clean` | 21.4 | 16.9 | 0.475 of the time | 21.0 to 16.1 |
| Parakeet Unified | `clean` | 21.9 | 17.5 | 9.3 | 20.9 to 16.6 |

- **Cohere:** subsampling, encoder, cross-attention keys, prompt, and greedy decoder run on the GPU, several tokens in one submission. CPU time of nano: 369 to 11 s for 400 calls. The host's peak memory of 2B: 2,811 to 524 MB.
- **Parakeet:** subsampling and the TDT decoder on the GPU. The RNNT decoder looks at 4 frames in one pass, since most of them are blank.
- **Products of 32 x 32** with 64 threads for small shapes: 2 to 6 %. **Rejected:** 64 x 64 with f32 (1.19 to 1.23), because half as many workgroups leave the GPU idle.
- **int8 products** as for Whisper, with a tile of 32 x 32 for small shapes, tiles with a stride of 5 (no two reads of one bank), and a quantizer of one pass. Whisper turbo gained 15 % more from these.
- **Rejected, activations in groups of 128** for the int8 weights of Parakeet v3: 61 to 60 errors on 200 clips, but 2,947 to 2,976 on 5,559 (55 worse, 34 better, p = 0.03). Groups of 32 give 2,952 at the same speed.
- **Cost:** 131 to 244 MB more private memory on Vulkan (before the review below, which took 320 MB of video memory off Parakeet after a long window).

All 5,559 recordings, Vulkan, before and after the int8 products: v3 2,947 to 2,952, v3 Q8_0 2,955 to 2,949, Unified 2,548 to 2,537, Cohere 2B 2,107 to 2,105, nano 2,628 to 2,628. No sign test is below p = 0.36.

### Thinned silence on CUDA and Metal (Gemini 4 Neon), kept

`clean`, 4 rounds, p50 in ms: small.en 24.2 to 21.5, small 24.8 to 21.9, medium.en 53.5 to 46.4, medium 51.1 to 44.3, large-v3-turbo 28.7 to 21.2. Errors on 5,559 recordings: small.en 4,885 to 4,869, small 5,240 to 5,224, medium.en 4,396 to 4,390, large-v3-turbo 3,057 to 3,038, medium 4,031 to 4,073 (61 worse, 54 better, p = 0.58; on Vulkan 4,049). Metal was only type-checked.

### The CPU side of Gemini 4 Neon, kept

Cross-attention reads f16 keys and values without a widened copy, AVX2 widens f16 panels once, and `conv_strips` runs in one session (the last one is gone again, see below): small.en 0.977 (`desktop`) and 0.983 (`avx2`), medium 0.957, Parakeet v3 0.986 (`desktop`), 0.993 (`avx2`), and 0.920 on 16 cores, Parakeet Redux 0.979. 55 to 199 MB less private memory in Whisper.

- **Rejected:** a 1 x 5 AVX2 tile (1.088), one session for the token table of Whisper (0.999), and fewer barriers in Cohere's decoder (1.00 on 8 cores).

### The nine models, v0.29.0 to `2f6c55d`

`bench/comparison.py --priority`, 456 clips (92 for Whisper on the CPU), 3 rounds, 7950X3D and RTX 4090, p50 in ms. DirectX 12: 56 clips (`tts16`, `tech`), one round.

| Model | CPU | CUDA | Vulkan | DirectX 12 | DirectX 12 load, s |
|---|---:|---:|---:|---:|---:|
| Parakeet v3 | 22.3 to 20.4 | 5.4 to 4.9 | 21.5 to 8.2 | 19.7 to 15.6 | 227 to 2.5 |
| Parakeet Unified | 30.0 to 27.2 | 8.1 to 6.1 | 21.5 to 9.5 | 19.3 to 16.3 | 449 to 2.7 |
| Cohere 2B | 92.2 to 84.2 | 25.0 to 19.6 | 289 to 27.1 | 180 to 45.0 | 91 to 3.7 |
| Cohere nano | 27.2 to 24.2 | 10.3 to 8.2 | 114 to 12.1 | 95.6 to 17.4 | 86 to 3.1 |
| Whisper large-v3-turbo | 643 to 248 | 34.3 to 21.1 | 176 to 42.0 | 173 to 65.8 | 258 to 3.0 |
| Whisper small | 188 to 76.3 | 30.1 to 20.5 | 134 to 33.2 | 136 to 45.0 | 255 to 2.1 |
| Whisper small.en | 192 to 71.7 | 29.0 to 19.9 | 130 to 32.8 | 132 to 43.6 | 252 to 1.5 |
| Whisper medium | 601 to 272 | 56.2 to 43.8 | 346 to 69.7 | 313 to 101 | 245 to 3.7 |
| Whisper medium.en | 592 to 270 | 56.1 to 43.2 | 339 to 70.0 | 300 to 97.5 | 249 to 3.8 |

- **Cohere 2B on Vulkan:** v0.29.0 took 2,484, 2,470, and 289 ms in the three rounds. The table has the best one. The reason is not known. The new build took 27 ms in each.
- **8 cores with AVX2 (`as_cpu.py avx2`, 56 clips, 2 rounds):** the Whisper models take 0.40 to 0.41 of the time for a clip, Cohere nano 0.99, Cohere 2B 1.00, Parakeet v3 1.01, Unified 1.01. So the CPU gains of Parakeet and Cohere above are gains on 16 cores only.
- **Texts of Whisper that changed from v0.29.0:** 28 of 460 on the CPU, 120 of 2,280 on CUDA, 130 of 2,280 on Vulkan; 3 to 11 % by model. 42 of the 278 have more word errors, 44 fewer, and the others the same number. On the CPU, Parakeet and Cohere changed none.
- **Load:** Parakeet v3 on CUDA 0.31 to 0.53 s, all models on Vulkan 0.05 to 0.35 s more.
- **Peak memory of the host on CUDA:** 967 to 311 MB for Parakeet v3, 1,310 to 428 MB for large-v3-turbo.

### Review of the duel (2026-12-24)

RTX 4090. "Before" is the library of the duel (2f6c55d), and `ab.py --alternate-order` gives the times.

- **A call that never ended:** Moonshine and wav2vec2 on Vulkan and DirectX 12, in v0.29.0 too. The first product with a width that is no multiple of 4 compiled a shader while its thread held the lock for that. The test of these shapes compiled each shader before, so it did not see it. `the_first_product_of_a_device_ends` takes a new device.
- **The GPU fails and the files are gone:** Whisper gave tokens that no model made (`[22, 0, 0, 0, 0, 4]`), and Parakeet and Cohere an empty text. It is an error now.
- **Subsampler of Parakeet on Vulkan and DirectX 12 in passes of 10 s:** 1,496 to 1,176 MB of video memory after a window of 60 s, at 1.008 of the time there and 0.999 on `clean`. With at most 128 MiB for a buffer, as on some phones, each long window failed on the GPU first: 60 to 65 ms, now 37. Two buffers of Cohere had 4 times their size: 64 MB less from the load on.
- **More beams than the GPU takes (`--beam 8`, Vulkan):** each window was encoded twice. small.en 134 to 111 ms, large-v3-turbo 165 to 131 ms.
- **Tests:** with an error put into the TDT and Cohere decoders and the subsampler, on CUDA and in the shaders, all 126 tests passed. Two new ones fail.
- **A position table that the GPU did not finish:** a window of more than 30 s makes a longer table for Parakeet's attention. When the GPU failed until the end of that call, later windows read empty buffers and gave another text with no error, on Vulkan and DirectX 12, in v0.29.0 too. `reach` is 0 now until the table is there, as it was on CUDA.
- **A race in the CUDA decoders of Whisper and Cohere:** warp 0 could write the second sum of a layer norm before a late warp had read the first. Found by reading, never seen. As many barriers as before, and the same bits.
- **No effect:** the 32 x 32 tile in the encoder of Whisper on DirectX 12 and Vulkan, which only that encoder did not have (0.998 to 1.005).

### The same engines in half of the code (2026-12-24)

The engines of the duel had each part several times. Without tests, proofs and comments they were 12,962 lines more than v0.29.0, and are 5,107 more now. `ab.py --alternate-order`, 4 rounds, first version against the final one, time for a clip. **0 texts of 56 changed, for each of 11 models on each backend of the GPU, and none on the CPU.**

| Model | CUDA | Vulkan | DirectX 12 |
|---|---:|---:|---:|
| Parakeet v3 | 0.978 | 1.003 | 1.006 |
| Parakeet Unified | 0.917 | 0.995 | 0.999 |
| Cohere 2B | 0.943 | 0.998 | 1.004 |
| Cohere nano | 0.961 | 0.998 | 1.004 |
| Whisper large-v3-turbo | 0.970 | 1.000 | 0.995 |
| Whisper small.en | 0.937 | 1.000 | 1.001 |
| Whisper medium | 0.945 | 1.000 | 1.000 |
| Parakeet Redux | 0.998 | 1.001 | 1.003 |
| Moonshine base | 1.000 | 0.985 | 1.004 |
| Whisper base.en | 0.948 | 0.996 | 0.990 |
| Whisper tiny | 0.932 | 0.997 | 0.984 |

**Removed on CUDA, each gave nothing or cost time:** the second beam search of Whisper (3 to 6 % faster without it), the tiles of 64 x 32 and 128 x 64 for weights in groups of 32 (Unified 8 %, Cohere 3 to 5 % faster without them), and in Cohere's decoder the prompt of 6 tokens, the split of a row over 2 or 4 warps, two warps for a row, and the quantizer into shared memory.

**Kept after a test without it:** the small int8 tile (12 to 21 %), the 32-column tiles on DirectX 12 (3 to 5 %), RNNT with 4 frames in a pass (12 to 22 %), and the 128 x 64 tile for groups of 128 (2 % of Parakeet v3).

- **Short shaders were slower at first.** One function for four copies of a loop made Cohere's two attentions 13 and 19 % slower on DirectX 12: its compiler kept every test of the head size, which came from a buffer. With the size as a number in the source they take 0.86 to 0.92 of the time of the long ones, on Vulkan too. The same with the int8 product: a condition that is always true for the small tile cost 10 to 20 % until it was a constant.
- **CPU, `conv_strips` in one session: removed.** 1.000 in 10 rounds on 16 cores. One product for a whole convolution of Whisper is as fast, and holds 40 MB less than the strips.
- **CPU, f16 keys and values without a copy: kept.** Without them small.en takes 1.04 on 16 cores, and 1.08 with the older column panels too. On 8 cores it was 1.00 to 1.03, so a test there is not enough.
- **CPU, the panels of columns outside the loop over the rows: kept,** in one place and not two. Parakeet Unified takes 1.15 without them on 16 cores.
- **CPU, first version against the final one:** 16 cores: Whisper large-v3-turbo 1.015, Whisper medium 0.999, Whisper small.en 1.012, Parakeet Unified 1.003, Parakeet v3 1.005, Parakeet Redux 1.003, Cohere 2B 0.994, Cohere nano 0.989. 8 cores with AVX2: Parakeet Redux 0.983, Parakeet v3 1.001, Moonshine base 0.991, Cohere nano 1.007, Whisper small.en 1.004, Whisper base.en 0.986. After a call, large-v3-turbo holds 413 MB (v0.29.0: 432) and small.en 306 (423).
- **Timing with a busy computer:** a library against itself gave 1.016. The timestamps of the GPU, put into the engine of Cohere for a test, found the slow shaders. The wall time did not.

**Faults that the TLA+ models of the threads found,** all fixed: a long Parakeet recording and a load on another thread waited for each other for ever (Vulkan and DirectX 12), the LSTM layers of Parakeet shared one place for their gates (CUDA, 1,123 of 2,659 tokens right with one block held back), a finished recording waited for the turns of other calls, and two faults of the weight cache.

### The published benchmark on main, `d27f56a` (2026-12-24)

`bench/comparison.py`, 456 clips (92 for Whisper small to large on the CPU), 3 rounds, 7950X3D and RTX 4090, median ms for a clip. CPU and CUDA: v0.29.0 to main. Vulkan and DirectX 12: main only. v0.29.0 on them is in the table of the nine models above, on DirectX 12 with 56 clips. v0.29.0 ran again on the same day with two models: 0.99 to 1.02 of its times, and the same texts.

| Model | CPU | CUDA | Vulkan | DirectX 12 |
|---|---:|---:|---:|---:|
| Parakeet v3 | 19.9 to 19.8 | 5.3 to 4.6 | 8.2 | 15.9 |
| Parakeet Unified | 27.6 to 25.5 | 7.8 to 5.5 | 9.4 | 16.2 |
| Cohere 2B | 89.4 to 85.5 | 23.8 to 17.2 | 27.0 | 46.4 |
| Cohere nano | 26.4 to 24.1 | 9.9 to 7.3 | 12.1 | 17.6 |
| Whisper large-v3-turbo | 635 to 244 | 33.3 to 19.1 | 41.6 | 71.7 |
| Whisper medium | 578 to 269 | 53.9 to 39.5 | 69.8 | 113 |
| Whisper medium.en | 580 to 270 | 53.0 to 38.5 | 69.3 | 110 |
| Whisper small | 187 to 73.9 | 29.1 to 18.5 | 32.9 | 51.2 |
| Whisper small.en | 185 to 73.2 | 27.8 to 17.7 | 32.5 | 49.2 |
| Whisper base.en | 52.0 to 25.0 | 10.1 to 9.4 | 23.8 | 28.1 |
| Whisper tiny | 24.4 to 24.6 | 8.8 to 6.7 | 16.3 | 22.6 |

Word errors of 8,683 on the GPU, and the texts on CUDA that are not those of v0.29.0:

| Model | CUDA, v0.29.0 | CUDA | Vulkan | DirectX 12 | Texts of 456 |
|---|---:|---:|---:|---:|---:|
| Parakeet v3 | 208 | 208 | 212 | 211 | 0 |
| Parakeet Unified | 183 | 183 | 182 | 182 | 0 |
| Cohere 2B | 152 | 152 | 152 | 152 | 1 |
| Cohere nano | 203 | 202 | 200 | 202 | 2 |
| Whisper large-v3-turbo | 218 | 220 | 222 | 224 | 35 |
| Whisper medium | 295 | 284 | 288 | 287 | 35 |
| Whisper medium.en | 288 | 289 | 289 | 284 | 19 |
| Whisper small | 363 | 359 | 362 | 365 | 15 |
| Whisper small.en | 332 | 328 | 334 | 331 | 16 |
| Whisper base.en | 464 | 475 | 477 | 476 | 32 |
| Whisper tiny | 756 | 756 | 760 | 759 | 19 |

- **Whisper base.en is the one with more errors here:** 11 on CUDA and 3 on the CPU (470 to 473), from the thinned silence. All 5,559 recordings do not show it: 7,535 to 7,522, greedy, in PyTorch (`silence.rs`). It takes 0.48 of the time on the CPU, and only 0.93 on CUDA.
- **Moonshine and Whisper tiny on the CPU:** 1.01 to 1.02, as the control of v0.29.0. The same texts.
- **Load:** 0.21 to 0.79 s on CUDA, 0.23 to 1.08 s on Vulkan, 1.6 to 3.2 s on DirectX 12.

### Not measured

A GPU of AMD, Intel, or a phone, Metal, an arm64 CPU, and a CPU with fast and slow cores. The arm64 and macOS code passes Clippy.

## 2026-12-26. Q8_0 FastConformer on macOS i8mm

The release builds ran on a Revyl virtual M5 Pro. Both builds already
used the ordinary product for ternary layers on i8mm. The
persistent i8mm product calls `paired` on all frames for every output unit in
`Int8::run_units_into`. Let the ordinary product pair once per projection
by declining Q8_0 tiles in `QLayer::of`. Keep the other ISAs and regular
128-value int8 groups unchanged.

Run `oploop/ab.py MODEL A B --alternate-order --rounds 2 --sets clean,other`
with a loaded engine, default precision, English and no dictionary.
Both sides produced identical raw text on all 400 clips in both rounds.
Seconds are the sum of call times per pass, excluding model load and
the harness sleeps. B/A is the median of per-clip ratios after taking
each clip's median across the two rounds. Paired Wilcoxon p-values.

| Model | A seconds | B seconds | B/A | p | Errors clean / other |
|---|---:|---:|---:|---:|---:|
| TDT v3 | 31.25, 31.73 | 25.02, 24.98 | 0.881 | 2.3e-66 | 60 / 128 |
| Unified | 30.95, 31.01 | 24.10, 24.09 | 0.866 | 4.0e-67 | 54 / 100 |

The standard harness warms with the first clean clip. Excluding it leaves
399 unique fresh clips per process. Median summed times on those clips
fell from 31.38 to 24.91 seconds for TDT v3 and from 30.87 to 24.01
seconds for Unified. Paired ratios still round to 0.881 and 0.866.

Repeat with a separate warmup (260-123288-0028), one caller on a
prestarted pool, and 40 clips in memory. Take zero-based indices
5, 15, ..., 195 sorted by size then name in clean and other. Reverse
the clips and build order on alternate rounds. Six rounds per build,
all 480 transcript pairs identical. Median elapsed seconds [min, max]:

| Model | A | B | Reduction |
|---|---:|---:|---:|
| TDT v3 | 3.568 [3.420, 3.649] | 2.849 [2.706, 2.944] | 20.2% |
| Unified | 3.445 [3.383, 3.517] | 2.645 [2.633, 2.743] | 23.2% |

These results cover the virtual Mac CPU only. The dispatch test exercises
both the quantized and mixed-layer entry points. A source-text lint
cannot determine which instruction set a loaded layer uses.

## 2026-12-26 | Switching between 44.1 and 48 kHz

Windows x64, Ryzen 9 7950X3D, Forge 0.2.3 (`forge build --llvm --release`,
default features), control `2c4b9a2`. Other builds ran on the machine. Each
pair ran in separate processes, AB then BA in turn. Times are medians of
round means (range), with two-sided Wilcoxon signed-rank p on paired means.
The single-threaded tests used logical CPU 26. Twelve A/A pairs gave a
median absolute paired difference of 0.86% for mixed 100 ms and 0.82% for
mixed 1 s. Twelve A/B pairs gave the following microseconds per call.

| Input to `trit::resample` | Control | Separate 44.1 kHz table | p |
|---|---:|---:|---:|
| Alternating, 100 ms | 276.12 (267.18-285.11) | 12.11 (11.55-16.30) | 0.00049 |
| Alternating, 1 s | 393.85 (381.09-433.42) | 121.46 (116.33-137.37) | 0.00049 |
| Fixed 44.1 kHz, 100 ms | 10.35 (10.24-10.95) | 10.45 (10.25-10.97) | 0.15 |
| Fixed 48 kHz, 100 ms | 11.56 (11.39-13.79) | 11.66 (11.49-11.73) | 0.30 |
| Fixed 44.1 kHz, 1 s | 86.18 (85.20-91.78) | 86.26 (84.04-90.95) | 0.52 |
| Fixed 48 kHz, 1 s | 94.33 (93.12-117.16) | 92.80 (92.14-94.30) | 0.00049 |

Use the mono PCM16 pair `1089-134686-0009.wav` from `bench/arena_clips.py`.
Divide by 32768, cycle through complete blocks in order and call once
per rate per block, 44.1 first. Warm both rates, then time 800 calls at
100 ms and 240 at 1 s. Time each call through return with `Instant`, then
hash every output bit pattern as in `examples/resample_check.rs`. Both sides
gave `b813ac8da8d2d34a` and `4ea7e88d941cb025`. A second 12 pairs under
heavier load gave 305.31 to 14.64 and 452.10 to 134.70 us, both p=0.00049.
In a separate diagnostic, alternating empty inputs took 243 us before and
0.13 us after. With no dot products, the cost is building the tap tables.
Keep the 160 by 96 f32 table (60 KiB) after first use plus the last other
table (up to 4 MiB). The first use still builds the filter.

Fixed rows use a fresh process for each rate, four warmups per length,
then 2,000 and 300 calls respectively. Order matters. In the mixed driver,
repeating each block twice at a fixed rate after alternating, 1 s at
48 kHz took 118.00 to 130.01 us (p=0.00049), then 135.20 to 142.69 us
on repeat (p=0.20). The slowdown did not carry over to fixed-only runs.
All sample hashes matched. No general fixed-rate speed claim.

For whole files, sort the 57 names and alternate both copies of each.
After one warmup pair, `trit::read_wav` averaged 2.102 to 1.745 ms per
file (12 pairs, p=0.027), then 2.461 to 1.975 ms (12 more, p=0.00049).
All 12,780,355 samples hashed to `01a99e7acafbf7d9`. The first run missed
the significance gate. With one warm Parakeet Redux on CPU, default threads
and `transcribe_wav(language="en")` on all 114 files, eight pairs gave
32.40 (31.68-34.29) to 32.54 (31.75-34.06) ms/file, p=0.95. All raw texts
matched in every run. Median process CPU per pass was 55.02 to 55.76 s
and peak working set 378.13 to 377.76 MiB. Filter setup accounted for
less than 1% of transcription time. No measurable transcription gain.

## Moonshine Base Q8_0 on Apple M5 Pro, 2026-12-28

macOS 27.3, 18 cores, 48 GiB, rustc 1.100.0. Baseline Trit v0.30.3
(`4fa1ba9`). Both libraries built with `cargo build --release --locked -p trit-ffi`.
The six-model Mac panel uses English and one beam. The default decoder
uses five beams and was checked separately.

- Keep the ordinary i8mm matrix path's shared input pack. An earlier
  experiment repeated row pairing per output block and slowed Moonshine.
  In `Dense::forward_gelu_pair`, 24-row strips leave cores idle when there
  are fewer strips than workers. Split the two Q8_0 i8mm products by columns
  in that case.
- Defer decoder projections that only see 1 to 16 rows, below the 48-row
  GPU threshold. Cast the encoder result once and submit all eight decoder
  key/value products together. Keep the CPU fallback. The packed 32 by 32
  Metal tile alone took 2.810 to 2.724 s per pass on 80 clips (six rounds,
  paired p = 2.6e-8). Keep the 16 by 16 tile through 192 rows.
- Rejected moving normalization into a larger Metal submission. It changed
  13 of 456 transcripts despite three fewer word errors. A dedicated i8mm
  one-row kernel gave no clear win (40 clips, CPU p = 0.76).

Warm passes of 40 clips (270.99 s of audio), eight alternating A/B rounds.
Rates are audio duration divided by median pass time. Ranges are the
fastest and slowest passes. The signed-rank test pairs per-clip medians.

| Device | Before, s | After, s | Before | After | Throughput | Latency B/A | Paired p |
|---|---|---|---:|---:|---:|---:|---:|
| CPU | 0.955 (0.936 to 1.010) | 0.917 (0.894 to 1.013) | 283.8x | 295.5x | +4.1% | 0.939 | 1.1e-5 |
| Metal | 1.520 (1.479 to 1.595) | 1.436 (1.394 to 1.496) | 178.3x | 188.7x | +5.9% | 0.928 | 3.1e-10 |

The 20-clip check against the same baseline (six rounds) went from
289.9x to 305.5x on CPU and 181.4x to 195.6x on Metal. Against the saved
regressed build (`5773ce2a`, library SHA-256 prefix), the same panel
went from 271.9x to 294.0x on CPU and 172.6x to 182.9x on Metal. A
separate 40-clip comparison with the build before that regression
(`5aab42b6`) went from 276.8x to 285.9x on CPU (six rounds, p = 0.00032).
Those older builds also differ from v0.30.3 in other changes.

The shared Metal kernels also ran on the other five Q8_0 checkpoints
with the same 20 clips. All raw transcripts matched across six alternating
rounds. A speed claim requires p < 0.01 and a change over 1% on both
throughput and paired median latency.

| Model on Metal | Before | After | Paired p | Result |
|---|---:|---:|---:|---|
| Moonshine Base | 181.4x | 195.6x | 9.5e-06 | faster |
| Parakeet v3 | 198.6x | 198.9x | 0.93 | inconclusive |
| Parakeet Unified English | 222.4x | 222.9x | 0.41 | inconclusive |
| Cohere Nano | 371.5x | 371.7x | 0.76 | inconclusive |
| Cohere 2B | 149.3x | 149.2x | 0.87 | inconclusive |
| Whisper Turbo | 22.7x | 23.4x | 3.8e-06 | faster |

With the default five beams on the 40 tech clips (169.13 s), six
alternating rounds against v0.30.3 went from 219.9x to 233.7x on CPU
(p = 3.7e-9) and 141.0x to 147.0x on Metal (p = 2.3e-5). Use
`oploop/ab.py` with `--sets tech --burst --alternate-order --rounds 6`.

All raw texts matched for each device and decoder on the 456 clips
(8,683 words, whisper-normalizer 0.1.12). Greedy had 472 errors on CPU
and 475 on Metal. Five beams had 415 on each. After five loads with two
calls each, a drop and an idle release per load, tracked GPU weights
returned to zero each time. macOS `leaks -atExit` found zero leaked bytes
on each backend in two-load runs.

Save the baseline library as `target/before.dylib` before building the
candidate. Run from the repository root with the clips and model in place.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy --with whisper-normalizer==0.1.12 \
  python bench/mac_bench.py --before target/before.dylib --models moonshine-base \
  --clips 40 --rounds 8 --out target/moonshine-ab
```

## Parakeet TDT v3 and Unified English Q8_0 on Apple M5 Pro, 2026-12-28

Baseline `32f9233`, macOS 27.3, 18 cores, 48 GiB, rustc 1.100.0.
Both libraries used `cargo build --release --locked -p trit-ffi`.
English, one beam, no dictionary. The CPU runs used 18 threads.

- In the persistent FastConformer encoder, write each Q8_0 activation
  directly into its half of an i8mm frame pair. The next phase reads
  that pair for every output tile. This avoids the repeat packing that
  made the ordinary product faster on 2026-12-26. Use two adjacent scale
  groups per feed-forward tile where possible and allow 24-frame pieces.
  Keep ordinary products and the macOS ternary choice unchanged.
- On Metal, 16 by 16 threads compute 32 by 32 tiles of relative scores
  and weighted sums. Each output keeps its original FMA order. Allow
  up to 12 CPU workers for subsampling and decoding with Parakeet
  encoders at least 1024 wide. Keep four for smaller encoders.
- In 20-clip trials, the attention change alone improved throughput by
  about 5% on v3 and 6% on Unified. With eight host workers the gains
  reached 17% and 13%. Using all 18 gave no clear benefit over 12 and
  cost more CPU time. Wider i8mm register tiles and separately unrolling
  the 32-value quantizer did not consistently help both models.

Six alternating A/B and B/A rounds over 40 clips (270.99 s). Throughput
is audio duration divided by median pass time, excluding load. B/A is
the median per-clip latency ratio. The two-sided Wilcoxon signed-rank
test uses each clip's median time. CPU time is the change in median
process CPU seconds per pass, summed across threads. Metal trades more
CPU work for lower latency. No calls fell back from Metal.

| Model | Device | Before | After | Speed change | B/A | Paired p | CPU time | Errors on 456 clips |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| TDT v3 | CPU | 147.2x | 151.5x | +2.9% | 0.964 | 0.0013 | -4.1% | 210 |
| TDT v3 | Metal | 195.4x | 233.9x | +19.7% | 0.858 | 1.8e-12 | +75.0% | 208 |
| Unified English | CPU | 138.7x | 146.6x | +5.7% | 0.961 | 1e-08 | -5.5% | 179 |
| Unified English | Metal | 216.6x | 252.2x | +16.5% | 0.893 | 1.8e-12 | +67.0% | 182 |

All timed outputs matched. On all 456 clips (8,683 words,
whisper-normalizer 0.1.12), raw transcripts and error totals matched
the baseline for each model on each device. Each combination also
passed five load/drop cycles with two calls per load and idle memory
release. Tracked GPU weight bytes returned to zero each time. Separate
two-load runs with macOS `leaks -atExit` found zero leaked bytes.

Save the baseline library as `target/before.dylib`, rebuild the candidate
and repeat with the Mac benchmark models and clips in place.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy --with whisper-normalizer==0.1.12 \
  python bench/mac_bench.py --before target/before.dylib --models parakeet-v3 parakeet-unified \
  --clips 40 --rounds 6 --out target/parakeet-ab
```

## Parakeet host CPU time on Metal, Apple M5 Pro, 2026-12-28

Baseline `1740aba` includes the Parakeet speedups above. Same hardware,
Q8_0 files, build and 40-clip panel. Each build transcribed 270.99 seconds
of English audio per pass for six rounds, alternating which went first.
CPU seconds sum process time across all threads for one pass. The Mac
benchmark now reports this alongside throughput. Both use median pass
totals. B/A and paired p use the per-clip median wall times as above.

- Cap large Metal Parakeet models at nine host threads. Smaller models
  keep four. At eight, Unified was 0.6% slower in a four-round
  trial, within the noise. At seven, it lost 1.5%. Reducing the worker
  count alone also cost speed.
- Let Metal unroll the two 32-element attention products. The existing
  tile loads already zero-fill both operands beyond the input. Keep
  the FMA order and reuse the first softmax exponential. Short rows
  now dispatch only the SIMD groups they need.
- On Apple silicon Macs, the greedy decoder skips large sets of rows
  excluded by the caller's existing language mask. Gather active f32
  rows in NEON tiles and restore logits in vocabulary order before
  argmax. Blank, duration and dictionary handling stay the same.
  Unified masks too few tokens to use this path.
- Larger quantized Metal tiles and double buffering of the small
  quantized tile slowed the trials. Splitting host thread counts
  between subsampling and decoding did not help consistently.

| Model | Device | Before | After | Speed change | B/A | Paired p | CPU s before | CPU s after | CPU change |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TDT v3 | Metal | 235.5x | 246.2x | +4.6% | 0.964 | 1.8e-12 | 2.933 | 1.999 | -31.9% |
| TDT v3 | CPU | 158.7x | 158.4x | -0.2% | 1.006 | 0.51 | 30.164 | 30.239 | +0.2% |
| Unified English | Metal | 253.9x | 255.4x | +0.6% | 0.998 | 0.042 | 1.932 | 1.643 | -14.9% |
| Unified English | CPU | 150.5x | 150.7x | +0.1% | 0.996 | 0.13 | 31.772 | 31.664 | -0.3% |

On Metal, the median ratio of CPU time to wall time per pass
fell from 2.55 to 1.82 cores for v3 and 1.81 to 1.55 for Unified
(paired CPU time p = 1.8e-12 for each). Unified throughput and both
CPU-only rates were within the noise of the previous build.

A second comparison used `32f9233`, before both Parakeet changes.
The faster Metal runs still consume more process CPU time than that
four-thread baseline.

| Model | Device | Before | After | Speed change | B/A | Paired p | CPU s before | CPU s after | CPU change |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TDT v3 | Metal | 196.0x | 245.4x | +25.2% | 0.823 | 1.8e-12 | 1.703 | 2.015 | +18.3% |
| Unified English | Metal | 218.0x | 255.4x | +17.2% | 0.896 | 1.8e-12 | 1.160 | 1.640 | +41.4% |
| TDT v3 | CPU | 142.2x | 151.0x | +6.2% | 0.934 | 9.1e-12 | 33.469 | 31.526 | -5.8% |
| Unified English | CPU | 142.2x | 148.8x | +4.6% | 0.938 | 2.7e-09 | 33.486 | 31.598 | -5.6% |

Every timed transcript matched. No Metal calls fell back to the CPU.
All 456 transcripts per model and device also matched the previous
build exactly. Word errors out of 8,683 words stayed at 208 and 182
on Metal, 210 and 179 on CPU (v3 and Unified respectively). Five
load, transcribe, release and drop cycles per model and device left
zero tracked GPU weight bytes each time. Separate two-load runs of
macOS `leaks -atExit` reported zero leaked bytes for all four cases.

To repeat, save the `1740aba` release library as `target/before.dylib`
and run the command in the preceding entry. Repeat with `32f9233`
for the comparison before both changes.

## Parakeet convolutional subsampling on Metal, Apple M5 Pro, 2026-12-28

At `dd9cb2b`, the Mac CPU ran all five convolutions before handing
the subsampled features to Metal. Here Metal runs the three spatial
convolutions and two pointwise projections for the 128-bin, 256-channel
subsampler with f32 weights and symmetric padding. The CPU still runs
the final projection and decoder. This applies to wide TDT and RNNT
models on Apple silicon Macs. Other shapes keep their existing paths.

- Keep the spatial multiply and add separate. Fast math changed a comma
  to a period on one Unified recording even though word
  errors stayed the same. Compile these two kernels separately and match
  the NEON reduction order. Test the f32 values bit for bit.
- Process 32 output steps at a time. The next strip starts eight input
  frames early to preserve the convolution context. Its first output
  is discarded. The two private scratch buffers total at most 10.32 MiB
  regardless of input length. Input and final output still scale with time.
- Cap the host team at six for TDT, four for RNNT. On the 40-clip trial
  with four threads, v3 lost 1.9% throughput. Unified kept its speed.
  Reordering CPU pointwise products saved little. One SIMD group per
  16 by 16 quantized tile and direct activation loads slowed both models.

Same Mac, release flags, Q8_0 files, English, one beam and no dictionary
as above. Each A/B ran six alternating rounds on 40 clips (270.99 s).
Throughput uses the median pass time. CPU seconds sum all threads for
a pass, then take the median. B/A and paired p use the per-clip median
wall times. The paired CPU time test gave p < 0.01 for both models.

| Model | Before | After | Speed change | B/A | Paired p | CPU s before | CPU s after | CPU change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TDT v3 | 246.9x | 250.1x | +1.3% | 0.986 | 1.3e-11 | 2.007 | 1.090 | -45.7% |
| Unified English | 254.9x | 258.4x | +1.4% | 0.984 | 1.8e-08 | 1.641 | 0.610 | -62.8% |

Separate runs against the release and the build before the original
Parakeet optimizations used the same settings.

| Baseline | Model | Before | After | Speed change | B/A | Paired p | CPU s before | CPU s after | CPU change |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4e8823f` | TDT v3 | 235.7x | 250.3x | +6.2% | 0.948 | 1.8e-12 | 2.950 | 1.083 | -63.3% |
| `4e8823f` | Unified English | 253.7x | 258.2x | +1.7% | 0.985 | 9.1e-12 | 1.919 | 0.609 | -68.2% |
| `32f9233` | TDT v3 | 197.1x | 249.6x | +26.6% | 0.819 | 1.8e-12 | 1.682 | 1.081 | -35.7% |
| `32f9233` | Unified English | 218.8x | 257.7x | +17.8% | 0.880 | 1.8e-12 | 1.132 | 0.610 | -46.2% |

Every timed transcript matched with no GPU fallback. All 456 transcripts
per model on Metal matched `dd9cb2b`, including punctuation. On 8,683
words, v3 kept 208 errors, Unified 182. CPU outputs matched the previous
456-clip reference (210 and 179 errors). All four combinations returned
tracked GPU weight bytes to zero after each of five load and drop cycles.
macOS `leaks -atExit` found zero leaked bytes in separate two-load runs.

Save the `dd9cb2b` release library as `target/before.dylib`, rebuild with
`cargo build --locked --release -p trit-ffi`, and run the Parakeet command
above with `--devices metal`. Use a different output folder for each baseline.
