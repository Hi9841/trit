# Design principles for Trit

These are inferences from the 100 commits ending at `43a6477`. Both author
addresses use the name hi9841. The history shows which changes landed, but
doesn't establish who proposed each one. Current rules in [AGENTS.md](../AGENTS.md)
take priority.

## Count a speedup only when both runs did comparable work

For a Trit optimization, compare the text on every clip and check where the
work ran. A faster result can hide a changed transcript or a switch to CPU.
When comparing different engines, allow each its best CPU placement and
report word errors separately. The [benchmark methodology](benchmark-methodology.md)
defines the common workload.

If a new GPU kernel wins on average but falls back on one clip that previously
ran on GPU, keep the measurements for diagnosis and withhold the speed verdict.

Evidence includes the fallback check in `d0a0d09`, fixed inputs in `4664afb`,
and per-engine CPU placement in `22ac64f`.

## Give short calls a turn during long recordings

Measure from the time a call is due. Waiting can dominate inference time.
In the [CPU queue experiment](../oploop/PERF.md), mixed-call p99 fell from
1,336 to 408 ms, yet Moonshine's rose from 222 to 300 ms. Check each caller
before choosing a scheduling policy. Keep a batch together while nobody is
waiting or until the decoder can safely pause.

If a larger batch fills every decoder slot, reserve space for a short call
and compare its p99 alongside the recording's completion time.

The CPU queue in `a56e3d2` evolved to allow two calls in `2682bf4`. Whisper
added a GPU handoff in `0110b6d` and retained it with CUDA batches in `16716c5`.

## Let each backend set its own limits

Ask the engine how many windows it can handle. Beam width and available
memory affect that answer. Share the scheduling code when the engines can
honor the same contract, even if one always answers "one".

For a new Metal decoder, start with one window and raise its advertised
capacity when tests cover multiple windows at the requested beam width.
The caller should need no Metal-specific branch.

Whisper went back to one window on Vulkan and DX12 in `b985166` and CUDA
in `7f788d0`. Only CUDA regained batching in `16716c5`.

## Reuse prepared weights while the backing data is valid

Map compatible weights directly. If a device needs another layout, cache
the converted representation separately. This saves repeated conversion
and private copies while preserving the published model. Recheck the cache
when the file changes.

For a new quantized Metal layer, first try reading the CPU's packed blocks.
If the kernel requires a different order, store that layout in the model
cache and measure warm load time and memory.

See cache validation in `d034ca2`, shared Parakeet pages in `813080a`, and
Cohere's prepared Metal buffers in `f13e2a9`.

## Share definitions that must agree

Use the engine's shader specifications to drive compilation and checks.
A separate list can silently omit a variant. Keep definitions local when
only a small subset applies and importing the rest causes compiler warnings.

For a new DX12 decoder variant, add its specification to the engine and
verify the bundle check catches a missing key. Avoid a second test inventory.

The shared specifications in `6227b30` feed checks like those in `6a672f7`.
The Metal prelude in `e8b54cb` deliberately leaves Cohere separate.
