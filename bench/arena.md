# Repeat the comparison of speech engines

Thirteen engines on six models, on the CPU and the GPU: [arena_matrix.py](arena_matrix.py) has an entry for each
engine and model, with the file it reads, or the reason and the source why it cannot.

## Rules

Each rule has a check in `faults` of [arena_report.py](arena_report.py), and a test in [test_arena.py](test_arena.py)
that brings the old fault back. With one fault there is no table.

| # | Rule |
|---|---|
| 0 | Every engine, model, and device has one of four values: a result, `unsupported` with a source and a version, `failed` with the engine's message, `not measured` with the reason. Nobody is left out |
| 1 | Each row has the CPU time per minute of audio (user and kernel, all threads, the engine's own process too) and the busy cores. On the GPU also the energy per minute of audio, less the idle draw |
| 2 | The CPU rows exist for 1, 4, 8, and 16 threads, for each engine that takes a number. They are this CPU with fewer threads, not another computer |
| 3 | One table, one number of threads. The harness counts the threads that worked, it does not trust the setting. A second table shows each engine at its best number. NeMo-Speech.cpp and wavo take no number: the table shows what they used |
| 4 | Private memory and mapped files, both less the Python process before the engine loads; video memory and shared GPU memory. The peak, and after the last call |
| 5 | Next to short clips: long recordings, a folder of 456 clips, and 1, 4, and 16 callers, with the batches of each engine on |
| 6 | The load with a cold and a warm file cache, and the first call. Cold: the harness opens the model files without buffering before the start, which makes Windows drop their pages |
| 7 | Each row names its file, precision, and beams. Greedy stands against greedy, 5 beams against 5 beams. Trit, transcribe.cpp, and wavo read the same GGUF file |
| 8 | All engines of a model on a device run in one session, in turns, on one day, on one build of Trit with its commit. Trit is the first and the last in each round: when the two differ by more than 3 %, the session does not count. Nor does a run while other programs take more than 10 % of the CPU |
| 9 | All 456 clips, three rounds |
| 10 | One more test from WAV files at 48 and 44.1 kHz, with their silence, with reading and resampling inside the timer. An engine without a resampler gets soxr, and the row says so |

**Words** come from the 456 clips and from 80 long recordings (`long_clips.py`), with a sign test for each recording.
The speed on long audio comes from one recording, and its words are not counted: a change that nobody hears moves the
count of one recording by half. The scorer is whisper-normalizer 0.1.12.

**What the timer covers:** float32 samples in memory to the complete text: features, encoder, decoder, and text.

## Install the engines

Windows 11 x64, an NVIDIA GPU, Visual Studio with the x64 C++ tools, CMake, Git, gh, uv.
Look for a newer stable release of each engine on the day of the run, and change the versions here.
`$a` is the folder of the arena (`ARENA_FILES`, 35 GB). [comparison.md](comparison.md) has the engines that were there before.

```powershell
$a = "target/x100/arena"; $env:ARENA_FILES = (Resolve-Path $a).Path
gh release download b5907 -R ggml-org/whisper.cpp -p "whisper-bin-win-cuda-12.4.0-x64.zip" -D $a/dl/whispercpp-cuda    # one build script behind v1.9.6
gh release download v0.6.1 -R mudler/parakeet.cpp -p "parakeet-v0.6.1-lib-win-cuda-x64.zip" -p "cudart-*win*.zip" -D $a/dl/parakeetcpp-cuda
foreach ($d in "cpu", "cuda") { gh release download v0.4.0 -R NVIDIA/NeMo-Speech.cpp -p "nemo-speech-0.4.0-windows-x86_64-$d.zip" -D $a/dl/nemo-speech-$d }
gh release download v0.10.0 -R vladkens/wavo -p "*windows-gnu.zip" -D $a/dl/wavo
Get-ChildItem $a/dl/*/*.zip | ForEach-Object { Expand-Archive $_ "$($_.DirectoryName)/x" }
foreach ($e in "torch", "ort", "whisperx", "sherpa") { uv venv --python 3.12 $a/envs/$e }
uv pip install --python $a/envs/torch/Scripts/python.exe --torch-backend=auto "torch==2.10.*" "nemo_toolkit[asr]==3.1.0" transformers==5.27.1 accelerate psutil
uv pip install --python $a/envs/ort/Scripts/python.exe "onnx-asr[hub]==0.13.0" "onnxruntime-gpu[cuda,cudnn]==1.32.0" psutil
uv pip install --python $a/envs/whisperx/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0
uv pip install --python $a/envs/whisperx/Scripts/python.exe whisperx==3.8.6 psutil
uv pip install --python $a/envs/sherpa/Scripts/python.exe numpy psutil "sherpa-onnx==2.0.4+cuda12.cudnn9" -f https://k2-fsa.github.io/sherpa/onnx/cuda.html
uv pip install --target $a/envs/extra soxr gguf
```

NeMo 3.1.0 does not import with PyTorch 2.16 (`torch.jit.script` is gone), so it runs on 2.10.
[arena_whisper.cpp](arena_whisper.cpp) is the wrapper of whisper.cpp: build it with the headers of v1.9.6 against `whisper.lib`, `parakeet.lib`,
and `ggml.lib`, and put a copy next to `whisper.dll` of the CPU and of the CUDA build.
Parakeet Unified for parakeet.cpp and NeMo-Speech.cpp comes from their own converters: `scripts/convert_parakeet_to_gguf.py --dtype q8_0`
and `convert_model.py`, both from NVIDIA's `.nemo` file.

## Run it

Close other programs. The run needs the computer for itself, and goes on where it stopped.

```powershell
$py = "target/arena/env/Scripts/python.exe"; $env:PYTHONUTF8 = "1"; $env:TRIT_LIB = "<trit_ffi.dll>"; $env:TRIT_COMMIT = "<commit>"
& $py bench/test_arena.py
& $py bench/arena_clips.py                      # the WAV files at 48 and 44.1 kHz
& $py bench/arena.py support $a/final           # one clip through every cell
& $py bench/arena.py plan $a/final              # what is left, in hours
& $py bench/arena.py run $a/final --hours 8
& $py bench/arena_report.py $a/final
```
