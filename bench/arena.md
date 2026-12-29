# Repeat the comparison of speech engines

Thirteen engines on six models, on the CPU and the GPU: [arena_matrix.py](arena_matrix.py) has an entry for each
engine and model, with the file it reads, or the reason and the source why it cannot.

Use [benchmarking.md](../benchmarking.md) for workloads, scoring and publication.
For reproduction use the locked versions. Refresh versions only for a new lock.

## Install the engines

Windows 11 x64, an NVIDIA GPU, Visual Studio with the x64 C++ tools, CMake, Git, gh, uv.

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

## Make a new lock

Use a fresh checkout with the required models and environments. Archive the
previous lock and output directory first. Build the release library at the
commit being measured. From the root, with the arena environments installed:

```powershell
$py = "target/arena/env/Scripts/python.exe"
$env:PYTHONUTF8 = "1"
$env:TRIT_LIB = (Resolve-Path target/release/trit_ffi.dll).Path
$env:TRIT_COMMIT = git rev-parse HEAD
$out = "target/x100/arena/result"
& $py bench/arena_clips.py
if ($LASTEXITCODE) { throw "Clip preparation failed" }
& $py bench/arena.py support $out
if ($LASTEXITCODE) { throw "Support probe failed" }
& $py bench/arena.py lock $out --trit $env:TRIT_LIB --commit $env:TRIT_COMMIT
if ($LASTEXITCODE) { throw "Lock creation failed" }
```

Review the changed lock. Follow the [run procedure](../benchmarking.md#run-the-comparison).
