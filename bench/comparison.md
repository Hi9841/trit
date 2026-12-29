# Historical speech recognition comparison

Use this guide only for environment setup. Its test conditions and run steps describe an older experiment. Follow [benchmarking.md](../benchmarking.md) for current runs.

Run the tests from the repository root on Windows 11 x64.
Use Developer PowerShell for Visual Studio with the x64 C++ tools, CMake, Git, gh, uv and Forge.
Trit is a build of commit `d27f56a` on main, after v0.29.0. It is not released.
The runs of Trit are from 2026-12-24, those of the other engines from 2026-12-19 to 2026-12-23, on the same computer.
v0.29.0 ran again on 2026-12-24 with Parakeet v3 and Whisper small.en: 0.99 to 1.02 of its times from before, and the same texts.

## Test conditions

The test machine has a Ryzen 9 7950X3D, 16 physical cores, 32 logical processors and a GeForce RTX 4090.
The CPU tests use the runtime's thread controls where available.
Trit selects its own thread teams.
The parakeet.cpp C API uses its default of eight threads.
The other adapters request 16 threads.

The CUDA tests cover Trit, faster-whisper, audio.cpp and transcribe.cpp.
The GPU can run part of a model while the CPU does other work.

Each of three rounds uses a different start position in the runtime list.
Each runtime starts in a new process, loads one model and transcribes one warm-up clip.
The test then sends each clip separately, in the same order.
The input is mono float32 audio at 16 kHz.
The shared reader trims silence at the end to at most 150 ms.

The timer starts before the Python call and stops when the complete text returns.
It includes the binding, audio features, encoder, decoder and text conversion.
It excludes file access, model load, the warm-up call, word error calculation and insertion into an application.

The models share a source checkpoint within each group. The exports and numerical precision differ.
Whisper tiny and base.en use English, five beams and no timestamps.
Whisper small, small.en, medium, medium.en and large-v3-turbo compare Trit (`Q8_0`, five beams), whisper.cpp (`Q8_0`, five beams), faster-whisper (`int8` on CPU, `f16` on CUDA, five beams), and transcribe.cpp (the same GGUF file as Trit, greedy, because it has no beam search).
whisper.cpp runs on the CPU only, because this test has no CUDA build of it.
Parakeet Unified English 0.6B compares Trit with transcribe.cpp on the same GGUF Q8_0 file.
Moonshine tiny and base compare Trit (five beams and greedy) with sherpa-onnx (`int8`, greedy only).
Cohere Transcribe 2.0 (2B) compares Trit, transcribe.cpp (`v0.6.0`, exact same GGUF), audio.cpp (`Q8_0`), and sherpa-onnx (community `int8/int4` export `sakurasui/cohere-transcribe-2.0-sherpa-onnx-int8`) on CPU, and Trit, transcribe.cpp, and audio.cpp on CUDA.
Cohere Transcribe 2.0 Nano compares the same runtimes as the 2B model.
The Parakeet group uses TDT 0.6B v3. Trit uses automatic precision unless a checkpoint specifies `q8_0`.

Trit and audio.cpp read the same Parakeet safetensors file.
The other engines use GGUF Q8_0 or INT8 ONNX exports.
ONNX Runtime uses the onnx-asr pipeline with the CPU provider.
No runtime uses a custom dictionary.

On the CPU, Whisper small, small.en, medium, medium.en and large-v3-turbo run on every fifth clip (92 clips), in every engine.
All other tests, and all CUDA tests, use the 456 clips.

The report records the median and nearest-rank 95th percentile of clip times per round.
The source logs round each clip time to 0.1 ms.
Throughput divides total audio time by total call time.
Word error rate divides total word edits by total normalized reference words.
The scorer uses whisper-normalizer 0.1.12 for compatibility with Trit's other tests.

Peak memory is the Windows process peak working set in MiB. It includes Python and excludes dedicated GPU memory.
The website takes the median of each measure across the three rounds.

The JSON field `changed` counts exact transcript differences from round one.
The results describe this hardware, clip selection and runtime configuration.

## Install the runtimes

Check the stable tags before a new release comparison.
The commands below reproduce the versions in the results.

```powershell
foreach ($v in "0.27.4", "0.28.0", "0.29.0") {
  gh release download "v$v" -R Hi9841/trit --pattern "*x86_64-windows*.zip" -D "target/arena/trit-releases/$v"
  Expand-Archive (Get-ChildItem "target/arena/trit-releases/$v/*.zip").FullName "target/arena/trit-releases/$v"
}
function Use-Trit($v) { $env:TRIT_LIB = (Resolve-Path "target/arena/trit-releases/$v/trit-v$v-x86_64-windows/trit_ffi.dll").Path }
git worktree add target/arena/main d27f56a
cargo build --release --locked -p trit-ffi --manifest-path target/arena/main/Cargo.toml --target-dir target/arena/main-build
$env:TRIT_LIB = (Resolve-Path "target/arena/main-build/release/trit_ffi.dll").Path
$env:PYTHONUTF8 = "1"
uv venv --python 3.12 target/arena/env
$py = "target/arena/env/Scripts/python.exe"
uv pip install --python $py numpy psutil whisper-normalizer==0.1.12 huggingface_hub sherpa-onnx==2.0.4 "onnx-asr[cpu,hub]==0.13.0" onnxruntime==1.32.0 faster-whisper==1.2.1 ctranslate2==4.9.4
uv pip install --python $py --target target/arena/cuda nvidia-cublas-cu12==12.9.2.10 nvidia-cudnn-cu12==9.29.0.40 nvidia-cuda-runtime-cu12==12.9.79 nvidia-cufft-cu12==11.4.1.4 nvidia-cuda-nvrtc-cu12==12.9.86
```

Build the whisper.cpp release tag directly.
The wrapper in this directory accepts PCM samples and returns UTF-8 text.

```powershell
git clone --depth 1 --branch v1.9.6 https://github.com/ggml-org/whisper.cpp target/arena/whisper
cmake -S target/arena/whisper -B target/arena/wbuild -DWHISPER_BUILD_EXAMPLES=OFF -DWHISPER_BUILD_TESTS=OFF -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON
cmake --build target/arena/wbuild --config Release --parallel 8
cl /nologo /O2 /MD /EHsc /LD /std:c++17 /Itarget/arena/whisper/include /Itarget/arena/whisper/ggml/include bench/whisper_pcm.cpp target/arena/wbuild/src/Release/whisper.lib /Fotarget/arena/pcm.obj /Fetarget/arena/wbuild/bin/Release/pcm.dll
```

Build parakeet.cpp with its ggml submodule.
Use the source tags for identification.
The tested whisper.cpp tag reports `1.9.6-dev`.
The local parakeet.cpp build from v0.6.1 reported `0` because PowerShell truncated the CMake version argument.
The quoted argument below preserves the full version label.

```powershell
git clone --depth 1 --branch v0.6.1 https://github.com/mudler/parakeet.cpp target/arena/parakeet
git -C target/arena/parakeet submodule update --init --depth 1 third_party/ggml
cmake -S target/arena/parakeet -B target/arena/pbuild "-DPARAKEET_VERSION=0.6.1" -DPARAKEET_SHARED=ON -DPARAKEET_BUILD_SERVER=OFF -DPARAKEET_BUILD_CLI=OFF -DPARAKEET_WITH_CED=OFF -DPARAKEET_WITH_VOICEDETECT=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON
cmake --build target/arena/pbuild --config Release --target parakeet --parallel 8
```

Download the audio.cpp libraries.

```powershell
gh release download v0.9.9 -R 0xShug0/audio.cpp --pattern "*-lib-windows-x64-cpu.zip" --pattern "*-lib-windows-x64-cuda12.4.zip" -D target/arena
Expand-Archive (Get-ChildItem target/arena/*cpu.zip).FullName target/arena/alib
Expand-Archive (Get-ChildItem target/arena/*cuda12.4.zip).FullName target/arena/acuda
```

## Prepare the inputs

Use the same Hugging Face cache for the downloads and the test.
The sherpa-onnx adapter downloads its INT8 export on first use.

```powershell
$hf = "target/arena/env/Scripts/hf.exe"
& $hf download nvidia/parakeet-tdt-0.6b-v3 config.json tokenizer.json model.safetensors --local-dir models/parakeet-tdt-0.6b-v3
& $hf download openai/whisper-tiny config.json tokenizer.json model.safetensors generation_config.json preprocessor_config.json --local-dir models/whisper-tiny
& $hf download ggerganov/whisper.cpp ggml-tiny.bin
& $hf download Systran/faster-whisper-tiny config.json tokenizer.json vocabulary.txt model.bin --local-dir target/arena/fw
& $hf download istupakov/parakeet-tdt-0.6b-v3-onnx config.json vocab.txt nemo128.onnx decoder_joint-model.int8.onnx encoder-model.int8.onnx --local-dir target/arena/onnx
curl.exe -fL https://huggingface.co/mudler/parakeet-cpp-gguf/resolve/main/tdt-0.6b-v3-q8_0.gguf -o target/arena/p.gguf
& $hf download handy-computer/cohere-transcribe-2.0-gguf cohere-transcribe-2.0-Q8_0.gguf --local-dir models/cohere-transcribe-2.0-q8_0
& $hf download handy-computer/cohere-transcribe-2.0-nano-gguf cohere-transcribe-2.0-nano-Q8_0.gguf --local-dir target/arena/cohere/trit-nano
& $hf download audio-cpp/audio.cpp-gguf Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-q8_0.gguf --local-dir target/arena/cohere/audio-2b
& $hf download audio-cpp/audio.cpp-gguf Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-q8_0.gguf --local-dir target/arena/cohere/audio-nano
& $hf download sakurasui/cohere-transcribe-2.0-sherpa-onnx-int8 encoder.onnx encoder.onnx.data decoder.onnx decoder.onnx.data tokens.txt --local-dir target/arena/cohere/sherpa-2b
& $hf download sakurasui/cohere-transcribe-2.0-nano-sherpa-onnx-int8 encoder.onnx encoder.onnx.data decoder.onnx decoder.onnx.data tokens.txt --local-dir target/arena/cohere/sherpa-nano-sak
```

Download the larger Whisper models and Parakeet Unified English.

```powershell
foreach ($n in "small", "small.en", "medium", "medium.en", "large-v3-turbo") {
  & $hf download "handy-computer/whisper-$n-gguf" "whisper-$n-Q8_0.gguf" --local-dir "models/whisper-$n-q8_0"
  & $hf download ggerganov/whisper.cpp "ggml-$n-q8_0.bin" --local-dir target/arena/ggml
}
foreach ($n in "small", "small.en", "medium", "medium.en") {
  & $hf download "Systran/faster-whisper-$n" --local-dir "target/arena/fw-$n"
}
& $hf download mobiuslabsgmbh/faster-whisper-large-v3-turbo --local-dir target/arena/fw-turbo
& $hf download handy-computer/parakeet-unified-en-0.6b-gguf parakeet-unified-en-0.6b-Q8_0.gguf --local-dir models/parakeet-unified-en-0.6b-q8_0
```

Download the transcribe.cpp v0.6.0 Windows CPU and CUDA binaries and Python bindings.

```powershell
New-Item -ItemType Directory -Force target/arena/cohere/tcpp/cpu, target/arena/cohere/tcpp/cuda | Out-Null
curl.exe -fL https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe-native-0.6.0-windows-x86_64-cpu-vulkan.tar.gz -o target/arena/cohere/tcpp/tcpp-cpu.tar.gz
curl.exe -fL https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe-native-0.6.0-windows-x86_64-cuda.tar.gz -o target/arena/cohere/tcpp/tcpp-cuda.tar.gz
curl.exe -fL https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe_cpp-0.6.0-py3-none-any.whl -o target/arena/cohere/tcpp/tcpp.whl
tar -xf target/arena/cohere/tcpp/tcpp-cpu.tar.gz -C target/arena/cohere/tcpp/cpu
tar -xf target/arena/cohere/tcpp/tcpp-cuda.tar.gz -C target/arena/cohere/tcpp/cuda
Expand-Archive target/arena/cohere/tcpp/tcpp.whl target/arena/cohere/tcpp/py
```

Use the original clip folders if available.
Otherwise, prepare 400 LibriSpeech clips and 56 synthetic clips.
The installed Windows voices can change the synthetic audio.

```powershell
uv run bench/librispeech.py
powershell.exe -File bench/make-clips.ps1 -Corpus bench/tech-corpus.txt -OutDir bench/clips/tech
powershell.exe -File bench/make-clips.ps1 -Corpus bench/corpus.txt -OutDir bench/clips/tts16
```

## Run the tests

Close other compute-intensive applications.
Use a new output directory for each test.
Wait for each command to finish before you start the next one.

```powershell
uv run --no-project --python $py python bench/comparison.py --smoke --output target/arena/check-cpu
uv run --no-project --python $py python bench/comparison.py --device cuda --smoke --output target/arena/check-cuda
uv run --no-project --python $py python bench/comparison.py --output target/arena/cpu
uv run --no-project --python $py python bench/comparison.py --device cuda --output target/arena/gpu
uv run --no-project --python $py python bench/comparison_report.py target/arena/cpu target/arena/gpu target/arena/comparison.json
```

`--engines` selects engines by name. `--resume` finishes a folder that a stopped run left incomplete.
The report accepts more than one folder for a device, with commas between them. A later folder replaces the runs that an earlier folder has of the same engine.

## Compare the versions of Trit

`--priority` runs only Trit, on nine models. Run it with the library of each release, and of main with `TRIT_LIB` as above, then write [versions.json](versions.json).
A version that starts with `main` has a commit after it.

```powershell
foreach ($v in "0.27.4", "0.28.0", "0.29.0") {
  Use-Trit $v
  foreach ($d in "cpu", "cuda") {
    uv run --no-project --python $py python bench/comparison.py --priority --device $d --output "target/arena/trit-$v-$d"
  }
}
$cpu = "0.27.4=target/arena/trit-0.27.4-cpu,0.28.0=target/arena/trit-0.28.0-cpu,0.29.0=target/arena/trit-0.29.0-cpu,main d27f56a=target/arena/trit-main-cpu"
uv run --no-project --python $py python bench/comparison_report.py --versions $cpu $cpu.Replace("-cpu", "-cuda") target/arena/versions.json
```

Check the logs in each round directory for backend warnings.
Compare the new report with [the site dataset](comparison.json).
The site reads the dataset at build time.
