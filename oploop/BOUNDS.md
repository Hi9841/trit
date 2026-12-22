# The least time of a CPU call

This file derives a lower bound on the time of one warm call, for each model
family, on one computer. It answers one question: how much faster can Trit
become while it computes the same values? The bound uses the red-blue pebble
game of Hong and Kung (1981).

## Model

A call is a directed acyclic graph. Its inputs are the weights and the audio.
Each other node is one operation. A node can be computed only when its
predecessors are in fast memory. Fast memory holds `S` bytes. A move between
fast and slow memory is one I/O.

| Symbol | Meaning |
|---|---|
| `F` | Multiply-adds of the call, integer and float apart |
| `pi` | Multiply-adds per second with all cores at the measured peak |
| `W` | Bytes of weights that one pass reads |
| `S` | Bytes of all caches that can keep weights: L3 and L2 |
| `beta` | Bytes per second from memory, measured |
| `N` | Passes over the decoder weights |

## Lemma 1: arithmetic

Every multiply-add of the graph is computed at least once, so

    T >= F_int / pi_int + F_float / pi_float

The two terms add because `vpdpbusd` and `vfmadd` use the same two pipes of a
Zen 4 core.

## Lemma 2: one read of the weights

One pass uses `W` different weight bytes. When it starts, at most `S` of them
are in fast memory. Each other byte needs one load. So `Q >= W - S`, and

    T >= (W - S) / beta

The bound of Smith, Lowery, Langou and van de Geijn for one classical product,
`Q >= 2mnk / sqrt(S) - 2S`, is weaker here. For 88 frames, a 4096 x 1024
matrix and an `S` of 1 MiB it is below zero, because `m` is much smaller than
`sqrt(S)`. The weights are most of the I/O of a speech model.

## Lemma 3: one token at a time

The input of decoder pass `i + 1` is the token that pass `i` gives, so every
node of pass `i + 1` depends on the end of pass `i`. Two passes cannot share a
load, except for what stays in fast memory between them. For `N` passes

    T >= N * (W_dec - S) / beta

`N` is the count of tokens after the first. This term does not depend on the
arithmetic, so no kernel can lower it. Only fewer passes can: a second model
that drafts the text gave Qwen3-ASR 0.40 times the time with the same text on
16 clips. The owner rejected it on 2026-12-21, because it needs a second model
and a setting.

## The bound

Arithmetic and loads can overlap, so

    T >= max(F / pi, Q / beta)

## Results

Ryzen 9 7950X3D, 16 cores. `kernel_bench peak all` gives `pi_int` = 5.13 T/s
and `pi_float` = 1.29 T/s. `memory_bench` (1024 MiB) gives `beta` = 67.5 GB/s.
`S` is 144 MB: 128 MB of L3 and 16 MB of L2. The numbers are for a mean clip of
`tts16` (8.8 s). A profile build counted the multiply-adds and gave the time.

`Q / beta` is one read of the converted weights (the size of the cache file,
which also holds tables that a call reads in part). For Qwen3-ASR it is Lemma 3
with `W_dec` = 578 MB and 27.5 passes. The table leaves out the decoder loads of
the other families, so their bounds can only be higher.

| Model | `F_int`, G | `F_float`, G | `F / pi`, ms | `Q / beta`, ms | Bound, ms | Time, ms | Time / bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parakeet Redux | 63.7 | 3.0 | 14.8 | 2.3 | 14.8 | 30.6 | 2.1 |
| Parakeet CTC 0.6B | 63.8 | 2.2 | 14.2 | 8.3 | 14.2 | 29.6 | 2.1 |
| Parakeet RNNT 0.6B | 63.5 | 2.6 | 14.4 | 8.5 | 14.4 | 32.7 | 2.3 |
| Parakeet TDT 0.6B v3 | 63.5 | 3.2 | 14.8 | 9.0 | 14.8 | 34.3 | 2.3 |
| Nemotron streaming 0.6B | 56.3 | 10.5 | 19.1 | 10.2 | 19.1 | 45.3 | 2.4 |
| Parakeet TDT-CTC 110M | 10.0 | 2.4 | 3.8 | 0.3 | 3.8 | 13.7 | 3.6 |
| Cohere Transcribe 2 | 222.8 | 2.9 | 45.7 | 35.7 | 45.7 | 145.3 | 3.2 |
| Cohere Transcribe 2 nano | 42.5 | 1.3 | 9.3 | 5.1 | 9.3 | 44.0 | 4.7 |
| Canary 1B v2 | 92.3 | 2.9 | 20.3 | 16.9 | 20.3 | 120.4 | 5.9 |
| wav2vec 2.0 base | 58.6 | 8.1 | 17.7 | 0 | 17.7 | 66.5 | 3.8 |
| Whisper base.en | 37.1 | 19.3 | 22.2 | 0 | 22.2 | 63.1 | 2.8 |
| Whisper tiny | 14.2 | 11.0 | 11.3 | 0 | 11.3 | 30.9 | 2.7 |
| Moonshine base | 2.6 | 13.9 | 11.3 | 0 | 11.3 | 51.2 | 4.5 |
| Moonshine tiny | 0 | 7.3 | 5.6 | 0 | 5.6 | 26.4 | 4.7 |
| Qwen3-ASR 0.6B | 90.9 | 27.0 | 38.6 | 185 | 185 | 376.3 | 2.0 |

100 times less time is not possible for these graphs on this computer. The
most that is left is 2.0 to 5.9 times, and no family has reached its bound.
Canary, wav2vec 2.0, and Moonshine run on 8 of the 16 cores, which is up to
half of their gap. All cores gave wav2vec 2.0 26 % less time for twice the CPU
time.

On short clips the loads weigh more. A clip of 3 s has 39 frames: Parakeet TDT
v3 needs 4.4 ms for the products of its encoder and 8.9 ms to read its weights,
and the encoder takes 13.6 ms.

## What the bound does not cover

- It holds for this graph. Fewer layers, fewer bits, or a fast matrix product
  such as Strassen's are other graphs. Strassen's sums need 9 bits, which
  `vpdpbusd` does not take, and other graphs do not promise the same text.
- `pi`, `beta` and `S` are measured on one computer.
- Whisper's fixed window is part of its graph. To encode only the positions
  that the audio covers raised the error rate of base.en from 3.42 % to 49 %.
