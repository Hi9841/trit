# One kernel: the 128-value ternary group dot

Parakeet Redux stores weights as codes 0, 1, 2. The AVX2 path in `src/cpu/kernels.rs` packs four codes into each byte and accumulates pairs in signed 16-bit lanes before widening once per group. A mistake can silently change a transcript. This is a useful first target: it has a short integer specification, a non-obvious safety argument, and a scalar implementation to compare against. No proof code is compiled or loaded by Trit.

## What is proved

`Ternary.lean` models one output row and one frame. For 128 pairs `(cᵢ, qᵢ)`, with `cᵢ ∈ {0,1,2}` and `−127 ≤ qᵢ ≤ 127`, the answer before scaling is `Σ (cᵢ − 1) qᵢ`. A quad is four consecutive inputs. The SIMD model adds the first two unsigned-code products to one lane, the second two to another, widens, then subtracts the sum of all activations.

| Proof | Meaning for the implementation |
|---|---|
| `byte_implementation`, `pack_roundtrip`, `word_roundtrip`, `simd_unpack` | The little-endian word operation in `pack_span` preserves each two-bit field. Logical shifts of adjacent 16-bit halves give the same masked fields as 32-bit shifts, including across a byte boundary. Masked word inputs represent bytes whose upper six bits are clear. |
| `scalar_eq_simd`, `accumulator_bounds`, `machine_eq_scalar` | The machine model saturates each pair, adds in `BitVec 16`, then widens and subtracts in signed 32 bits. It equals the signed-weight dot. Each pair lies in ±508, each lane after **any prefix** of at most 32 quads in ±16,256, the widened sum in ±32,512, and the corrected result in ±16,256. This justifies the existing once-per-group widening, not arbitrarily larger groups. |
| `tie_even`, `code_bounds`, `clipped_error`, `group_quant_error` | For exact fixed-point inputs and a positive step `s`, nearest/ties-to-even followed by clipping gives codes in range. For `abs(x) ≤ 127s`, reconstruction differs from `x` by at most `s/2`. With ternary weights of magnitude at most one, the worst-case absolute group error is at most `128s/2` before the weight scale. Integer input and step are measured in the same units; this also describes rationals with a common denominator. |
| `activation_load`, `packed_load`, `flat_index` | For valid loop indices, the last byte of a four-activation read and of a 32-byte packed tile is in bounds. The row-major offset is below the mathematical allocation size. The model loader separately rejects empty dimensions, partial groups and overflow of `n*k`. These are local bounds, not a proof of allocator success, pointer provenance or every unsafe access. |

**Where the proof stops.** The model starts with valid codes and quantized activations. The float implementation computes `max/127`, forms a rounded reciprocal, multiplies, rounds and clamps. The ideal error bound does **not** claim an IEEE-754 bound for arbitrary Rust inputs, subnormals, NaNs, overflow or f16 scales. Floating scale multiplication, FMA order, GPU shaders, the base-3 file decoder and final transcripts are not proved equivalent. A proof over the AVX2 lane arrangement is not a proof of AArch64's `smmla` layout. The test suite checks some of these boundaries; passing it does not remove them.

## Run the same gate as CI

From the repository root, with Rust, Python 3 and elan (or Lean 4.19.0 on PATH), run this on Windows, macOS or Linux:

```sh
python verification/check.py
```

Set `LEAN` to the absolute path of `lean` if it is not on PATH. The runner checks the compiler version and removes its temporary module and vectors after the Rust tests finish.

CI downloads the pinned Lean release and checks its SHA-256. Only Lean's standard distribution is required. A dependency audit of the imported proof module in `Vectors.lean` rejects theorems with axioms other than Lean's standard `propext`, `Quot.sound` and `Classical.choice`. The modules without vectors of that kind get the same audit from `check.py`. In particular, neither a proof hole nor an axiom trusting a native decision procedure is allowed. The vector generator uses evaluation, **not** as a proof rule. The Rust tests compare 1,600 outputs (25 frames across one- and two-group widths) from the Lean specification with the production scalar and available SIMD paths, including AVX2 when present. Unit scales make these integer outputs exactly representable in `f32`. Packing tests exhaust all 81 ternary combinations for each byte lane; quantizer tests exercise every representable half-step at three exact scales. The existing `quantized_matches_scalar_and_clamps_special_floats` test covers additional float cases. None of these tests belongs to a release binary.

As negative controls, changing the third packing coefficient from 16 to 8 failed the byte proof; increasing the group limit to 33 quads failed the tight accumulator bound; injecting a theorem based on a new axiom failed the dependency audit. These changes were made only to temporary proof input, not to this tree.

## `FlashAttn.lean` tiled online-softmax equivalence and shader bounds

`FlashAttn.lean` models the self-attention of the audio encoder without a mask, for heads of 64 values, in `src/gpu/shaders/encoder/flash_attn.wgsl` (`QUERIES = 256`, `KEYS = 32`, `QUADS = 16`, 16,384 bytes of workgroup memory, all that WebGPU promises). It uses only Lean 4.19.0's standard library (`Std`), contains no `sorry` or local axioms, and compiles under `-DwarningAsError=true` with a `collectAxioms` check in `verification/check.py`.

The CI runner also checks the literal WGSL constants, workgroup size and array declarations, plus the Rust dispatch tile and storage budget, against the Lean definitions. `tools/lint.py` compares the same numbers without Lean, so a change to the shader that leaves the proof behind fails in 2 s. A change in declaration syntax may require updating `flash_geometry.py`. Neither verifies shader instructions, barrier placement, or floating-point behavior.

| Proof | Meaning for `flash_attn.wgsl` |
|---|---|
| `weight_shift`, `foldl_stepEntry_eq_stepTile` | Over any ordered score type and commutative ring with exact shift `shift a b` (`shift a a = 1` and `shift_mul`), the tile-level rescaling (`tile_top`, `fade`, tile denominator, tile numerator) matches entry-by-entry online softmax. |
| `tile_merging_eq_flatten`, `tiles_eq_global_two_pass`, `partition_invariance` | Folding `stepTile` across any `tiles : List (List Entry)` yields the same `(m, l, o)` state as folding `stepEntry` over `tiles.flatten`, and matches two-pass global softmax evaluated at the global maximum `M`. |
| `low_start_eq_global_two_pass` | The shader has no empty state: it starts at `top = -3e38` with zero sums. When no valid score is below that start, the final state is the one of the two-pass softmax, and the start value does not reach the output. |
| `counted_key_eq_copies` | A key whose weight is `n` times that of an entry (`count_log = ln n` on its score) gives the denominator and numerator of `n` copies of that entry. This is the algebra behind the thinned silence of Whisper. Real silent positions are only nearly equal, and `src/models/parts/silence.rs` has the measured difference. |
| `tail_masking_maxValid`, `tail_masking_globalDenom`, `tail_masking_globalNumer`, `tail_masking_invariance` | Leaving out the entries with `k >= T` in the last tile (`count`) gives the same `maxValid?`, sums, `stepTile`, and online state as masking them. |
| `tile_dims_exact`, `shared_memory_le_16kb`, `clamped_query_lt`, `qkv_stride_*_lt`, `out_offset_lt`, `tile_load_coords`, `tile_load_coverage`, `tile_load_disjoint`, `tile_read_lt`, `tile_coverage`, `query_coverage`, `tile_not_empty` | `keys` and `values` (512 `vec4` each) take 16,384 bytes. Q, K, and V offsets stay under `T * 3 * d4`, also for a lane past the last query, and outputs stay under `T * d4`. Each place of a tile is written by exactly one lane, as the `vec4` that `j * QUADS + quad` reads later, and every read of `keys`, `values` and `score` is in bounds. Every key and every query below `T` is handled once, and each visited tile has a key. |

**Where the proof stops.** The online-softmax equivalence holds in an exact algebraic ring rather than IEEE-754 `f32`, so it omits floating-point rounding order, non-associative summation, `exp` approximation error, and `layer_norm`, `gelu_exact`, or `gemm` composition. That no score is below `-3e38` is an assumption about the model's values. It does not model WGSL barrier placement or GPU memory visibility. Instead, `conv_columns_matches_cpu`, `flash_attn_matches_cpu_with_non_multiple_tail`, and `resident_audio_encoder_matches_cpu` in `src/gpu/audio_encoder.rs` test numeric parity against CPU execution, also for lengths that do not fill the last tile. The attention shaders of Cohere, Parakeet, CUDA and Metal have no proof.

## `Int8.lean` quantized dot product and layout bounds

`Int8.lean` models the signed 8-bit matrix product in `src/cpu/int8.rs` and the im2col indexing of `src/gpu/shaders/encoder/conv_columns.wgsl` (`-127 ≤ w ≤ 127`, `-127 ≤ x ≤ 127`). It uses only Lean 4.19.0's standard library (`Std`), has no `sorry` or local axioms, compiles under `-DwarningAsError=true`, and passes the `collectAxioms` check in `Int8Vectors.lean`.

| Proof | Meaning for `src/cpu/int8.rs` and `conv_columns.wgsl` |
|---|---|
| `flip_bounds`, `flip_xor_eq`, `vnni_eq_scalar`, `vnni_i32_bounds`, `vnni_prefix_i32_bounds`, `vnni_machine_eq_scalar`, `vnni_quad_step_eq` | Shifting signed weights by `128` (`code ^ i8::MIN`) keeps each byte in `[1, 255]`, and initializing `dots` to `-128 * sum(x)` cancels the shift on any group of at most 128 elements (`Q8_0` 32 or `Int8` 128). Unsigned dot sums stay within `±4,145,280`, negative biases within `±2,080,768`, final scalar dots within `±2,064,512`, and every running `BitVec 32` accumulator prefix stays within `±2,080,768` (`[-2147483648, 2147483647]`). |
| `avx2_term_eq`, `avx2_byte_ops_match_int`, `avx2_pair_no_sat`, `avx2_machine_eq_scalar` | For inputs in `[-127, 127]`, byte-level `abs8` and `sign8` (`_mm256_abs_epi8`, `_mm256_sign_epi8`) match integer `natAbs` and `signApply`, preserve each product `w * x`, and keep every two-element pair sum in `[-32258, 32258]`, so `_mm256_maddubs_epi16` never saturates in signed `i16`. Widening `BitVec 16` pairs into `BitVec 32` and summing up to 64 pairs (`128` elements) matches the exact integer dot. |
| `minus_128_sign_breaks` | At the instruction level, `_mm256_abs_epi8(-128i8)` produces unsigned `128`, whereas `_mm256_sign_epi8(-128i8, -128i8)` wraps `-(-128)` in two's complement `i8` back to `-128`. Each lane yields `128 * (-128) = -16384` (pair sum `-32768`), flipping sign against the true product `16384`, while two true products sum to `32768 > 32767` above `i16::MAX`. This is why both `quantize_code` and `Quantized` clamp to `±127`. |
| `simdAt_lt`, `simdAt_inj`, `mmlaAt_lt`, `mmlaAt_inj` | The packed layouts in `Path::at` (`[n / rows][k / 4][rows][4]` and Arm64 `NeonMmla` `[n / 8][k / 8][8][8]`) stay strictly below `n * k` and map distinct `(row, kk)` pairs to distinct indices when `n` divides by `rows` and `k` divides by `4` or `8`. |
| `conv_col_out_lt`, `conv_col_in_lt` | For `t < out_frames`, `c < channels`, `tap < 3`, and bounded `pos = t * stride + tap`, every write in `conv_columns.wgsl` stays below `out_frames * (channels * 3)` and every non-pad read stays below `frames * channels`. |

**Where the proof stops.** The Lean theorems cover integer arithmetic after quantization and local packed indices. They do not verify float scale multiplication (`w_scale * x_scale`), `round_ties_even` quantization error, `f16` scale rounding in `Q8_0`, bias addition, or unverified `i8 = -128` bytes loaded directly from an external GGUF `Q8_0` file without clamping. In `verification/check.py`, `Int8Vectors.lean` generates 896 deterministic test vectors across group sizes `32` (`Q8_0`) and `128` (`Int8`) including `±127` extremes, and `verification_int8_dot_matches_integer_oracle` compares them against `Int8::from_q8_0`, `Int8::quantize`, and every available scalar and SIMD path on the host CPU.

## `Silence.lean` the positions of thinned silence

`Silence.lean` models `Thinned::of`, `features` and `row` in `src/models/parts/silence.rs`: of the silence that fills a window of Whisper, 1 of `keep` positions runs and counts for `keep`. The theorems hold for every length of the window and of the audio, and for every `keep`.

| Proof | Meaning for `silence.rs` |
|---|---|
| `weights_add_up`, `counted_once` | The rows that count once and `keep` times those that count for several are exactly the positions of the window, and each position is counted by one row. The code rounds `first` up for this. |
| `positions_increasing`, `position_stands_for_itself` | The positions that run rise strictly, are below the length of the window, and each is one of those that it counts for. |
| `audio_and_margin_stay`, `end_stays` | Each position with audio and the 20 after it stay, at their own place. The last 50 stay too. All of these count once. |
| `audioEnd_spec`, `runs_whole` | All frames from the end of the audio on are equal to the last one. It says when a window runs whole: `keep < 2`, or no room for two blocks between the margin and the end. |
| `positions_length`, `counts_in_row`, `features_fit`, `row_lt` | Slices are in bounds: the counted keys in a row of scores, the two parts of the features (which do not overlap), and `row(i)` in the rows that the convolutions give. |
| `row_has_the_value_of_its_position`, `row_has_the_value_of_the_window` | Row `row(i)` of two convolutions of width 3, the second with stride 2, over the short features is the row of the whole window at the position of `i`. The weights, the biases and the activations can be any functions. |

`SilenceVectors.lean` prints 570 windows, and `verification_thinned_silence_matches_the_model` compares the sizes, the positions, the rows and the logarithm of `Thinned` with them.

As negative controls, a `first` that is not rounded up, a weight of `keep + 1`, a `SEAM` of 0, room for one block only, and a row one too far each failed a proof. In the Rust code, six such faults each failed the test.

**Where the proof stops.** The *numbers of positions* are exact. The code stores `ln(keep)` as `f32` and `exp` rounds again, so the weight in the softmax is `keep` with a relative error of about 1e-7. The softmax itself is `counted_key_eq_copies` in `FlashAttn.lean`. That one silent position is like the next is **not** proved: they have different position embeddings. The table in `silence.rs` has the measured shift. Two frames are equal as `f32` values, so `-0.0` equals `0.0`, and a last frame with a NaN equals no frame, not even itself: that window runs whole. The numbers are natural numbers, without the end of `usize`. The code in `src/gpu` that uploads `row(i)` and the positions is not modeled.

## `Pace.lean` the shares of the threads

`Pace.lean` models `divide`, `Seen::plan` and `Seen::part` in `src/cpu/pace.rs`, and `Worker::aligned_range` in `src/cpu/team.rs`. The code computes in `f32` the first guess of each share, `(total as f32 * speed / all) as usize`, and which thread ends first with one more unit. In the theorems the guess is any list of numbers and the choice any thread. So they hold for every speed (zero, infinite, not a number) and every rounding.

| Proof | Meaning for `pace.rs` and `team.rs` |
|---|---|
| `Cuts.covers`, `Cuts.inside_and_in_order` | For any cuts that start at 0, never go back and end at the total: each unit is in the part of exactly one thread, no part leaves the total, and the parts are in the order of the threads. |
| `take_one`, `takeBack`, `takeBack_spec` | The loop that takes units back always ends, and `-= 1` never wraps below zero: the largest share has a unit while the sum is above the total. |
| `divide_spec`, `plan_covers`, `part_length` | The shares add up to the total, one for each thread, and their running sums are such cuts. |
| `even_cuts` | `rank * total / ranks` are such cuts: for even speeds, and for a team without a pace. |
| `aligned_cuts`, `aligned_cut_on_block` | Parts in blocks of `align` are such cuts too, and each cut is between two blocks or at the end. |
| `Cuts.fit_u32` | The cuts fit the `u32` that holds them, for a total that fits. |

`PaceVectors.lean` computes the same floats with `Float32` and prints 573 splits for 2 to 64 threads, with speeds that are equal, very slow, zero, infinite or mixed, and totals up to 2^32 - 1. `verification_parts_match_the_model` compares the parts that a `Worker` gets.

As negative controls, a model that takes no units back, gives one too few, rounds the number of blocks down, or ends a part one unit too far each failed a proof. In the Rust code, no units taken back, the rest given to the first thread, equal parts rounded up, unused speeds, and an aligned part past the end each failed the test.

**Where the proof stops.** The theorems do not say that the shares are good, only that no work is lost or done twice. The measurement (`look`) is not modeled, and it needs no proof for this: it only gives speeds. That all threads of a step read the same cuts is assumed: `step` writes them while the other threads wait at a barrier. A total of 2^32 units or more never has a pace. `rank * total` has 64 bits here; on a 32-bit computer it can wrap from 67 million units on.

## `Int8Gpu.lean` the int8 product on Vulkan

`Int8Gpu.lean` models `gemm_int8.wgsl`, `quantize_int8.wgsl` and the dispatch in `src/gpu/int8_dot.rs`. The layout is proved for any `Tile`: a side, the lines that all lanes load together, the loads of each lane, and the stride of the places. `Tile.Good` has the conditions, and `large_good` and `small_good` check them for the tiles of 64 and 32 rows.

| Proof | Meaning for the shaders |
|---|---|
| `code_bounds` | `clamp` keeps each activation code in -127..127, and its byte keeps the sign. |
| `pack4_byte`, `dot4_pack4` | `dot4I8Packed` over two packed words is the plain dot of their four codes: the first code is in the low byte, as `pack4xI8` and a little-endian read of the weights put it. |
| `dots_exact`, `holds_below`, `not_holds_after`, `products_that_fit` | A sum of 32 products does not wrap `i32`, and is at most 516,128, so `f32` holds it exactly. With a weight of -128, which a GGUF file can have, it is at most 520,192. Up to 1,032 products are still exact. |
| `dots_eq_cpu` | For the same codes it is the whole number of the VNNI and AVX2 kernels of `Int8.lean`. |
| `code_place`, `loaded_dot`, `one_scale_for_32`, `steps_cover` | The words that a lane reads from the buffers are those of the right 32 values of the right row and column. These 32 have one scale on each side. The steps have every value below `k` once. |
| `place_lt`, `place_inj`, `place_loaded`, `scale_loaded`, `tile_read_lt`, `tiles_fit_in_16kb` | Each place of the workgroup memory is written by one lane, every place that is read was written, and all are in bounds. Both tiles take less than the 16 KiB that WebGPU promises. |
| `codes_read_lt`, `x_scale_read_lt`, `w_scale_read_lt` | All reads of codes and scales are in bounds, for scales of 32 and of 128 weights. |
| `arc_output`, `arc_stage` | For the 32 and 64 row tiles of `gemm_int8_arc.wgsl`, each output has a unique lane and accumulator. Each 16-byte part of a row has one loading lane and fits within the padded stride. |
| `output_once`, `y_write` | Each output of the matrix is made by exactly one lane of the `ceil(n / rows) * ceil(m / rows)` workgroups, and has its own place. |
| `quantized_once`, `group_maximum`, `quantizer_covers` | Each word of codes is written by one lane, and all lanes of a group read the maximum of that group only. |

`int8_geometry.py` reads the sizes from the shaders and from `int8_dot.rs`, and Lean compares them with `LARGE`, `SMALL` and the sizes of the quantizer. The Arc checks also require eight rows of lanes, two columns per lane and a stride of five. `tools/lint.py` does the same without Lean.

As negative controls, a clamp at -128..128, two bytes of a word in the wrong order, one load for each lane of the small tile, a stride of 3, and 2,000 products in one sum each failed a proof. In the code, a stride of 4 for `tx` only, a tile of 128 rows, and a clamp at -128 each failed the comparison of the sizes.

**Where the proof stops.** The theorems are about whole numbers and places. The largest value of a group, the division by the scale, the f16 form of the scale, the sum over the groups and the bias are floats, and are not proved. A GPU can divide with an error, so a value between two codes can get the other one than on the CPU. NaN and infinity are not covered. Weights with one scale for 128 values are not the same product on both sides: the CPU has one activation scale for 128 values, and the GPU one for each 32. That `dot4I8Packed` and `pack4xI8` do what the WGSL specification says, that the barriers order the memory, and that the buffers have room for `m` rows and `n` columns is assumed. There are no vectors from Lean for the GPU: CI has none. `products_match_the_cpu` in `int8_dot.rs` compares both tiles with the scalar product on a computer with Vulkan.

## `Beam.lean` the beam search with the best tokens only

A GPU gives the best `width + 1` tokens of each beam and not all logits (`StepOut::Offers`). `Beam.lean` models `search_fused` in `src/models/parts/beam.rs` with both rules: the stable sort, the walk, what ends and what goes on, the ranks, the end of the search, and the limit. The model is any function from a text to its next tokens, so the theorems hold with ties, with blocked tokens, and with beams that have fewer tokens to offer than asked.

| Proof | Meaning for `beam.rs` and the shaders |
|---|---|
| `search_same` | The whole search gives the same text with the same score from the best `width + 1` tokens of each beam as from all of them. |
| `transformers_same`, `openAi_same`, `walk_spec`, `kept_le` | The same for one step of each rule. The end of the text is at most one token of a beam, so `width` live ones and it are all that a step can use. `width_is_not_enough` has a step that is wrong with `width` tokens. |
| `scores_sorted` | A score is `score + ((logit - max) - log_sum)` in floats. Rounding can make two scores equal and cannot turn them around, so the tokens of a beam stay sorted. |
| `behind_total`, `order_perm`, `keep_eq`, `best_of_parts`, `rounds_eq` | How `top`, `top_tokens.wgsl` and the kernels of CUDA find these tokens: each lane, warp or group keeps its best ones, and one best head after the other gives the best of all. This needs one order everywhere: the higher logit, and of equal ones the lower token. |
| `ties_matter`, `same_length` | Another order of equal tokens gives another text. All live beams have the same number of tokens, which `Places.lean` needs. |

`BeamVectors.lean` prints 288 searches over all tokens and 120 rows of logits, full of ties. `verification_search_matches_the_model` compares `search` and `top` with them, and `shaders.py` compares `top_tokens.wgsl`.

As negative controls, `width` tokens, two ends of the text in a beam, a sort that is not stable, and no rule for equal tokens each failed a proof. In the shader, the higher of two equal tokens, blocked tokens, and a barrier less each failed the test, and so did five faults in `beam.rs`.

**Where the proof stops.** The order of the scores has to be total and transitive: `f32::total_cmp` is, and `<` in a shader is only without NaN. A GPU computes the logits and the sum with other rounding than the CPU, so near ties can still go the other way: the theorem is about the same logits. `extracted.py` compares the text of `wd_topk_better` with the order of the proof, and nothing runs the kernels of CUDA here.

## `Transducer.lean` the greedy decoders of Parakeet

`Transducer.lean` models `Transducer::greedy` in `src/models/parts/transducer.rs`, one frame at a time, and the decoder on wgpu, `step_update.wgsl`: for RNNT it takes up to four frames that `rnnt_joint_batch.wgsl` scored with one state, and for TDT one frame with its duration from `tdt_joint_argmax.wgsl`. The networks are any functions of the tokens so far and the frame.

| Proof | Meaning for the shaders |
|---|---|
| `rnnt_step`, `rnnt_same` | Four frames at a time give the tokens and the frames of one at a time: a blank changes no state, the first token ends the step, and `max_symbols` moves to the next frame. Also when fewer than four frames are left. |
| `tdt_step`, `tdt_same` | A step with a duration is a turn of the CPU: with duration 0 and `max_symbols`, a blank with duration 0, and a duration past the end. |
| `step_progress`, `cpu_ends` | A decoder ends after at most `t * max_symbols` steps. The last submission of `Decoder::plan` has more. |
| `tokens_fit` | There are never more than `t * max_symbols` tokens, the room that `Decoder::prepare` gives them: `overflow` is never set. |
| `cpu_unique`, `no_symbols_is_one` | Steps after the end change nothing, and a `max_symbols` of 0 is one of 1, as `Decoder::new` has it. |
| `stream_lookahead`, `stream_remaining` | Adding a clip's start to its frame numbers preserves the RNNT lookahead and the number of remaining frames. |
| `stream_disjoint` | In-range indices in a fixed-stride stream buffer are disjoint across streams. |

`TransducerVectors.lean` prints 588 texts. `verification_greedy_matches_the_model` runs the real `decode` with weights that copy the frame. `shaders.py` runs the joint shaders and the update shader in turn, 496 of the texts, with equal scores, banned tokens, and more groups than lanes.

The interpreter also dispatches four streams together for RNNT and TDT. It checks initialization, lookahead at a clip boundary, token IDs and absolute frame numbers. A separate four-stream case checks the LSTM and projection shaders with distinct inputs and states, including a blank and an ended stream.

As negative controls, a frame that was not scored, a token that does not end the step, a blank that keeps the symbols, a blank that stays, and too little room each failed a proof, and nine faults in the shaders and three in `greedy` each failed the test.

**Where the proof stops.** The scores are floats, and a GPU can round them in another order. The theorem assumes the same best tokens. When every token is banned, the CPU takes token 0 and the shader a blank. No caller does that. Lean treats the network as a function. The stream lemmas assume in-range indices and arithmetic without overflow. The decoders of CUDA and Metal have no proof.

## `Drafts.lean` the guesses of the shared language model

`verify_drafts` in `src/models/parts/causal_lm.rs` guesses tokens from a lookup and checks them in one step.

| Proof | Meaning for `causal_lm.rs` |
|---|---|
| `same_text` | The text is the one of `greedy_from_first`, for any guess, right or wrong, when no guess has a token that ends the text and none is longer than the tokens that are left but one. `continuation` stops before both. |
| `step_sound` | After a step the rows of the cache up to `pos` are those of the text: a rejected guess leaves no trace. |
| `guessed_end_goes_on` | A right guess of the end of a text would write on after it: why `continuation` stops there. |

`verification_drafts_match_the_model` runs the real `verify_drafts` with 180 prompts and lookups that are right for some tokens.

**Where the proof stops.** The next token is a function of the text here. In the code a batch of 18 tokens and one of 1 can use other kernels, and a rounding between two nearly equal tokens can then choose the other one.

As negative controls, one token too many and a cache that is not cut each failed a proof. In the Rust code, one token too many, a guess that goes over the end, a cache that is one row too long, and no room for the last token each failed the test.

## `Places.lean` the cache of Whisper on Vulkan and DirectX 12

In `src/gpu/whisper_decoder.rs` the keys and values of a token stay where its step wrote them, and a beam is a list of places.

| Proof | Meaning for `whisper_decoder.rs` |
|---|---|
| `step_keeps` | A step never writes a place that a list of at most `seen` tokens has. |
| `step_holds` | After a step each slot reads the history of its parent and its own token, for any choice of parents. |
| `prompt_holds` | A prompt of any length does the same in passes of at most five rows, where a row reads what the rows before it wrote in the same pass. |
| `Holds.first` | A slot can go back to its first tokens: the next temperature of a window begins there. |
| `store_lt`, `state_lt` | The places and the lists are in bounds, and the place does not depend on the room, so `grow` can copy the cache. |

`extracted.py` compares the formulas in the Rust code and in the shaders with those of the model, in the gate and in the lint. `shaders.py` runs `store_kv.wgsl` and `self_attention.wgsl` for a prompt of 7 tokens and five steps of beams that split, end and change places: each row attends to its own history.

As negative controls, one row for all beams, a place without its row, and six rows in five places each failed a proof, and three faults in the shaders each failed the test.

**Where the proof stops.** All beams of a step need the same number of tokens. `different_lengths_break` shows what happens otherwise. The search gives that (`Beam.same_length`), and `step` does not check it. That a slot has the text of its session is the work of the caller. The formulas in the Rust code are compared by their text, and no test without a GPU runs that part. The caches of CUDA copy a slot into a second bank before they write, and have no proof.

## `Passes.lean` the subsampler of Parakeet in passes

`passes` in `src/gpu/transducer.rs` cuts the features into parts that give up to 128 encoder rows each.

| Proof | Meaning for `transducer.rs` |
|---|---|
| `every_row_once` | Each encoder row is given by one pass. |
| `pass_rows` | It has the value that one pass over the whole window gives, for any weights, any number of frames, both paddings, and at both ends. |
| `pass_in_buffer`, `pass_fits` | What a pass reads and writes is in the buffers. |
| `two_rows_are_needed` | With one row less before a pass, a causal model gets a wrong row. |

A pass of a causal model can read up to 6 frames after the end of the window, which a longer window left in the buffer: 1,018 to 1,023 frames give 129 rows, so the first pass takes 1,024 frames. `pass_rows` proves that no row that the pass gives depends on them.

`extracted.py` compiles `passes` and `out_len` from the source as they are, and compares 86 windows with `PassesVectors.lean`. As negative controls, one row before a pass and a pass that ends seven frames early each failed the proof.

**Where the proof stops.** The convolutions are functions of three rows. `shaders.py` runs `sub_conv0_relu.wgsl` and `sub_dw2d.wgsl` on small inputs and finds these rows, for both paddings. The products between them, for each row alone, are not run. The frequencies are not cut, and so not modeled.

## Shaders without a GPU

CI has no GPU. `wgsl.py` turns the text of a shader into Python, one generator for each lane, and runs it, with the lines that `shader_source` in `src/gpu/mod.rs` writes out and with `common.wgsl`: the lanes of a workgroup in turn up to the next barrier. It stops when two lanes touch the same place between two barriers and one of them writes, when an index is out of bounds, and when the lanes do not reach the same barrier. It knows the part of WGSL that the decoders use, and its floats have 64 bits, so the tests use values that need no rounding. It says nothing about a driver.

## `GgmlQuants.lean` GGUF bit packing and layout bounds

`GgmlQuants.lean` models bit unpacking, packing roundtrips, code bounds, index bijections, and block layout arithmetic for the seven expanded GGUF block formats in `src/cpu/ggml_quants.rs`: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, and `Q6_K`. It uses only Lean 4.19.0's `Std`, has no `sorry` or local axioms, compiles under `-DwarningAsError=true`, and passes the `collectAxioms` check in `GgmlVectors.lean`.

| Proof | Meaning for `src/cpu/ggml_quants.rs` |
|---|---|
| `unpackLo_lt_16`, `unpackHi_lt_16`, `q4_roundtrip_masked`, `q4_roundtrip`, `q4_0_bounds`, `q4_1_bounds` | Low and high nibbles stay in `0..15`, packing nibbles under `16` recovers both inputs, and `Q4_0` signed offsets lie in `-8..7`. |
| `q5_high_bits_eq`, `q5_disjoint`, `q5_0_bounds`, `q5_1_bounds`, `q5_roundtrip` | The two 32-bit shift expressions for `xh0` and `xh1` extract bits `j` and `j + 16` of `qh`, keep bit 4 disjoint from the 4-bit nibbles, bound unpacked values to `0..31` or `-16..15` for `Q5_0`, and invert packing across 32 elements. |
| `scale_min_k4_bounds`, `scale_min_k4_roundtrip` | Every decoded 6-bit scale and min from `scale_min_k4` stays in `0..63` for both `j < 4` and `4 ≤ j < 8`, and recovers packed 6-bit K-quant scale arrays byte for byte. |
| `q5k_step_eq`, `q5k_mask_disjoint`, `q5k_mask_partition`, `q5k_val_eq_or`, `q5_k_bounds`, `q5_k_roundtrip`, `q5_k_index_lt`, `q5_k_index_inj` | Shifting 1 and 2 by two bits per `is` step produces the exact pair masks, all eight bit masks are pairwise disjoint and union to `0xFF`, adding `16` matches ORing `0x10`, decoded values stay in `0..31`, and output indices injectively cover `0..255`. |
| `q6kRaw_le_63`, `q6kRaw_toInt_eq_toNat`, `q6_k_bounds`, `q6_k_roundtrip`, `q6_k_index_lt`, `q6_k_index_inj`, `q6_k_ql_lt`, `q6_k_qh_lt`, `q6_k_scale_index_lt` | Masked 6-bit `Q6_K` values stay in `0..63`, so `raw as i8` never wraps negative and subtracting `32` stays in `-32..31`. Packing 4-element quads recovers every 6-bit input, output indices are injective in `0..255`, and `ql`, `qh`, and `sc` reads stay below `128`, `64`, and `16`. |
| `blockSpec_pos`, `block_headers_fit`, `expand_block_bounds`, `layout_consistent` | Every `BlockType` specifies positive sizes whose segment sums equal the block byte length, block reads and writes stay inside slice bounds, and `layout` roundtrips whole-block byte counts. |

**Where the proof stops.** `GgmlQuants.lean` proves bit-packing, unpacking, range, disjointness, index bijection, and block layout theorems for the seven GGUF block formats. `evalBlock` and `GgmlVectors.lean` act as an executable integer-scale fixture oracle that emits deterministic two-block test vectors for differential checks (`verification_ggml_expand_matches_lean_oracle`) against `BlockType::expand`, rather than a proved theorem of IEEE-754 `f16_to_f32` conversion or float dequantization equivalence. The proofs do not cover arbitrary binary16 floats, `f32` rounding or negative-zero rules, float summation order, or subsequent `Precision::Q8_0` requantization in `Tensors`.

## `tla/` the threads and the locks

Lean proves the arithmetic. The models in `verification/tla` are of the protocols between threads, where a mistake stops a call, loses a wake, or mixes two calls. TLC, the checker of TLA+, goes through **every** order of the steps of a model, for a few threads. A test sees only the orders that the computer happens to give.

Run them with Java 11 or later and `tla2tools.jar` 1.8.0 (the script says where to get it, and checks its SHA-256). They take under a minute:

```sh
TLA2TOOLS=<path of tla2tools.jar> python verification/tla/check.py
```

A model without a mistake must have no error. Each `_bug_` configuration has one mistake in it, and the script fails when TLC does **not** find it, or finds another violation than the one it names.

| Model | Code | What holds in every order | Mistakes that TLC finds |
|---|---|---|---|
| `Turn` | `src/cpu/turn.rs`: the queue, its lanes, `pass`, and `parts` with a helper | One call on a lane, and none next to `Whole` (`OneCallOnALane`). `remove` takes the call of its own thread (`OwnNumber`). No part runs without a turn (`WorkHasATurn`). Every call ends or is cancelled, and the queue is empty then (`AllEnd`). A long call with no part left does not wait for the turn of another call (`EndsOnItsOwn`) | `bug_panic`: a caller that panics leaves parts to its helper, and both wait for ever (fixed in d35c81e). `bug_helper`: a `pass` in `parts` waits until a cancel, not until the last part. **New** |
| `TeamJobs` | `src/cpu/team.rs`: `persistent_run`, `for_each`, `work`, `run_tasks` | No thread has a task of an older job (`TasksOfThisJob`). Every job ends: no wake is lost between "spin", "park" and "new job" (`JobsEnd`) | `bug_wake`: a worker counts itself in `parked` after its last look at the generation |
| `TeamBarrier` | `Worker::barrier`, `park`, `abort`, `end_step` | Nobody passes a barrier before all arrived (`NobodyIsAhead`). Nobody reads a share while rank 0 plans the next step (`SharesStay`). All threads leave, also after a panic (`AllLeave`) | `bug_wake`: the last arrival notifies without the lock. `bug_plan`: no barrier before `end_step` |
| `GpuLocks` | `SCOPE_LOCK`, the `OnceLock`s of the shaders, the buffer pool, and the team of the CPU, on Vulkan and DirectX 12 | While a call has work, some thread can go on (`NoCallWaitsForever`) | `bug_v0290`: a shader is compiled inside error scopes, whose lock its thread has. `bug_reentrant`: the same with the lock of today, which a thread can take again: two threads still wait for each other. `bug_frontend`: Parakeet made its next features inside the scopes, and a load uploaded from tasks of the team. **New** |
| `GpuWindow` | The window numbers of Whisper's decoder on CUDA and on Vulkan, and of Moonshine's on CUDA, with the takeover by the CPU | A step never reads the window of another caller (`OwnAudio`). A recording that lets a short call go first between two of its steps keeps its windows on the GPU, and so does the short call (`OnlyErrorsLeave`). Every call ends (`CallsEnd`) | `bug_greedy`: a greedy call of Moonshine takes no number (fixed in d35c81e). `bug_lock`: Whisper on CUDA without its lock. `bug_place` and `bug_place_audio`: sharing place 0 can force a search off the GPU or mix audio. Separate runs check both failures |
| `KernelSum` | `block_sum_512` in `src/gpu/cuda/kernels.cu` | Each warp gets the total of the sum that it asked for (`OwnSum`) | `bug_place`: the total goes through place 0 (fixed in 1b4fb29) |
| `KernelSteps` | The grid barrier with two counters (`tdt_grid_sync`), and `tdt_run_dec_step` | No block is ahead of a barrier (`NobodyIsAhead`). A block reads the gates of its own layer (`OwnLayer`). The launch ends (`AllLeave`) | `bug_gates`: both layers of the LSTM have one place for their gates. **New.** `bug_left`: the counters do not start at 0 |
| `WeightCache` | `store::load` in `src/cpu/store.rs`, with two processes, a crash, a change of the model's files, and damage to the cache file | The weights behind a mapping are whole, and stay so (`MappedIsWhole`). A file has the weights of the files in its tag (`TagIsTrue`). A load that skips the comparison with the digest has a whole file (`SealIsTrue`) | `bug_name`: two containers with the same process id write one temporary file. `bug_change`: the files change during the first load, and change back later. **New, both.** `bug_seal`: a load seals a file that somebody wrote to after the comparison |

The mistakes marked **New** were in the code until these models. Reading the code for a model showed them, TLC confirmed each, and each has a fix. A test fails without it, but for the gates: there the wrong tokens only came with a block that was held back on purpose.

Two results that are not mistakes in the code:

- Whisper on CUDA **needs** the lock of its window for the right text, not only for speed: after an error it numbers its windows from 1 again, so an old number can fit a new window, and a window whose encoder fails leaves the old number on the new audio. A decoder that takes the next number first, always a higher one, does not need the lock for that (`GpuWindow_moonshine.cfg`).
- The two counters of the grid barrier are not needed for safety: with one counter TLC finds no error either, because the targets only go up.

`tools/lint.py` (rule `proof`) compares the order of the calls in each modeled function with the order in the model, so a change to one fails in 2 s. It compares texts, not meaning.

**Where the models stop.** They are models that a person wrote next to the code, not a translation of it. The numbers are small: two or three threads, blocks or processes, two parts, two layers, three jobs. A mistake that needs more is not found. Every step sees all earlier writes of the other threads, so a `Relaxed` in the place of a needed `Acquire` or `Release` is not found, and neither is a GPU that orders memory in another way than its barriers promise. Time is left out: a slice, a spin or the 500 ms of `MEET_FOR` can end at any moment, so nothing here says how long a call waits. `Turn` has one long call and at most two others, on a CPU with two L3 domains. The model of one call at a time on a smaller CPU is left out. `GpuLocks` has one program for each order of locks that is in the code; a new order needs a new program. The rule `scopes` of the lint, and an assertion in `pipeline` in test builds, look for that. The other kernels in `kernels.cu` were read for the same mistake as in `KernelSteps`, and have no model.

Not modeled, on purpose: `FAILURES` in `src/gpu/mod.rs` (one atomic counter that stays at 3 once it is there, by its compare-and-swap), `OnCpu` (an `OnceLock`, with a test for a load that fails), and the buffer pool `src/cpu/buf.rs` (one lock around each access).

## Aeneas investigation

We examined [Aeneas at `bdd300b`](https://github.com/AeneasVerif/aeneas/tree/bdd300bddcc9704c6c46273d38478ed30af1c5f3) and its [Lean tutorial](https://github.com/AeneasVerif/aeneas/tree/bdd300bddcc9704c6c46273d38478ed30af1c5f3/tests/lean/Tutorial). Charon produces LLBC from Rust MIR; Aeneas translates that to Lean. That revision pins Charon `c15e066e00d7e4968a743d5095aa8e14e5a7c530` and its Lean backend uses **4.36.0**, not this standalone model's 4.19.0. Neither translator was installed or run for this result. No extracted proof is claimed.

`pack_span` is the first extraction target: it uses safe slices, four little-endian word reads, shifts and OR. An extraction trial must take that **actual function**, not a hand-copied replacement, discharge its slice-length precondition (`len ≥ 16`), and equate its returned bytes to `packWord`. Use the matching Charon/Aeneas/backend toolchain in a separate proof workspace. Inspect generated external declarations (including the byte conversions) before accepting a bridge theorem. The full `avx2_tile` also uses unchecked pointer arithmetic, unaligned loads and vendor intrinsics; treating these as opaque functions would not prove their semantics. Until there is a checked bridge, their link to the model is the differential test, not an axiom.
