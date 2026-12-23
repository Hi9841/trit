"""Run the Windows CPU or CUDA comparison. See bench/comparison.md for model files."""
import argparse
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import runtimes as rt
from native_asr import audio, parakeet, transcribe_cpp, whisper

ROOT = rt.ROOT
FILES = ROOT / "target/arena"
PARAKEET = rt.MODELS_DIR / "parakeet-tdt-0.6b-v3"
UNIFIED = "parakeet-unified-en-0.6b-q8_0"
COHERE = FILES / "cohere"
COHERE_2B_GGUF = rt.MODELS_DIR / "cohere-transcribe-2.0-q8_0" / "cohere-transcribe-2.0-Q8_0.gguf"
COHERE_NANO_GGUF = COHERE / "trit-nano" / "cohere-transcribe-2.0-nano-Q8_0.gguf"
SETS = ["clean", "other", "tech", "tts16"]
ENGINES = [
    "trit-parakeet-v3", "cpp-tiny-beam5", "parakeet.cpp", "fw-tiny-beam5",
    "sherpa-parakeet-v3-int8", "trit-whisper-tiny", "onnx-parakeet-v3-int8", "audio.cpp",
    "trit-whisper-base.en", "cpp-base.en-beam5", "fw-base.en-beam5",
    "trit-moonshine-tiny", "trit-moonshine-tiny-greedy", "sherpa-moonshine-tiny",
    "trit-moonshine-base", "trit-moonshine-base-greedy", "sherpa-moonshine-base",
    "trit-cohere2", "tcpp-cohere2", "sherpa-cohere2", "audio-cohere2",
    "trit-cohere2-nano", "tcpp-cohere2-nano", "sherpa-cohere2-nano", "audio-cohere2-nano",
]
CUDA = [
    "trit-parakeet-v3", "fw-tiny-beam5", "audio.cpp", "trit-whisper-tiny",
    "trit-whisper-base.en", "fw-base.en-beam5",
    "trit-cohere2", "tcpp-cohere2", "audio-cohere2",
    "trit-cohere2-nano", "tcpp-cohere2-nano", "audio-cohere2-nano",
]
# Whisper sizes that every engine takes: the key, the name on the website, and
# the folder or file of each engine. whisper.cpp has no CUDA build here.
WHISPERS = {
    "turbo": ("whisper-turbo", "Whisper large-v3-turbo", "whisper-large-v3-turbo-q8_0", "ggml-large-v3-turbo-q8_0.bin", "fw-turbo"),
    "small": ("whisper-small", "Whisper small", "whisper-small-q8_0", "ggml-small-q8_0.bin", "fw-small"),
    "small.en": ("whisper-small.en", "Whisper small.en", "whisper-small.en-q8_0", "ggml-small.en-q8_0.bin", "fw-small.en"),
    "medium": ("whisper-medium", "Whisper medium", "whisper-medium-q8_0", "ggml-medium-q8_0.bin", "fw-medium"),
    "medium.en": ("whisper-medium.en", "Whisper medium.en", "whisper-medium.en-q8_0", "ggml-medium.en-q8_0.bin", "fw-medium.en"),
}
WHISPER_ENGINES = [f"{engine}-whisper-{size}" for size in WHISPERS for engine in ("trit", "cpp", "fw", "tcpp")]
# On the CPU a clip takes 0.2 to 5 s with these, so they run on every fifth clip.
SAMPLED = set(WHISPER_ENGINES)
EVERY = 5
ENGINES += ["trit-unified", "tcpp-unified", *WHISPER_ENGINES]
CUDA += ["trit-unified", "tcpp-unified", *(name for name in WHISPER_ENGINES if not name.startswith("cpp-"))]
ALL_ENGINES = list(dict.fromkeys(ENGINES + CUDA))
# The nine models that matter most, for the comparison of Trit versions.
PRIORITY = ["trit-parakeet-v3", "trit-unified", "trit-cohere2", "trit-cohere2-nano",
            *(f"trit-whisper-{size}" for size in WHISPERS)]
NATIVE_CUDA = ("audio.cpp", "audio-", "tcpp-")


def load_ort():
    import onnx_asr
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = rt.CPU_THREADS
    model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", path=FILES / "onnx",
                                quantization="int8", providers=["CPUExecutionProvider"],
                                sess_options=options)
    return lambda samples: model.recognize(samples, sample_rate=16000)


def measure(name, folder, smoke, device):
    model_cache = rt.OUT
    rt.OUT = folder
    close = None
    dll_dirs = []
    if device == "cuda" and name.startswith(NATIVE_CUDA):
        import nvidia
        # Keep the directory handles alive for the entire session, including lazy loads.
        dll_dirs = [os.add_dll_directory(str(d)) for root in nvidia.__path__
                    for d in Path(root).glob("*/bin")]
        rt.cuda_dlls()

    def load_sherpa_cohere(folder):
        import sherpa_onnx
        rec = sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
            encoder=str(folder / "encoder.onnx"),
            decoder=str(folder / "decoder.onnx"),
            tokens=str(folder / "tokens.txt"),
            language="en",
            num_threads=rt.CPU_THREADS,
        )

        def run(samples):
            stream = rec.create_stream()
            stream.accept_waveform(16000, samples)
            rec.decode_stream(stream)
            return stream.result.text

        return run

    def native():
        nonlocal close
        if name == "cpp-tiny-beam5":
            from huggingface_hub import hf_hub_download
            weights = hf_hub_download("ggerganov/whisper.cpp", "ggml-tiny.bin")
            run, close = whisper(FILES / "wbuild/bin/Release/pcm.dll", weights, rt.CPU_THREADS)
        elif name == "cpp-base.en-beam5":
            from huggingface_hub import hf_hub_download
            weights = hf_hub_download("ggerganov/whisper.cpp", "ggml-base.en.bin")
            run, close = whisper(FILES / "wbuild/bin/Release/pcm.dll", weights, rt.CPU_THREADS)
        elif name == "audio.cpp":
            build = "acuda" if device == "cuda" else "alib"
            run, close = audio(FILES / build / "libs/audiocpp.dll", PARAKEET, rt.CPU_THREADS, device)
        elif name == "audio-cohere2":
            build = "acuda" if device == "cuda" else "alib"
            model = COHERE / "audio-2b/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-q8_0.gguf"
            run, close = audio(FILES / build / "libs/audiocpp.dll", model, rt.CPU_THREADS, device,
                               family=b"cohere_asr2", language=b"en")
        elif name == "audio-cohere2-nano":
            build = "acuda" if device == "cuda" else "alib"
            model = COHERE / "audio-nano/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-q8_0.gguf"
            run, close = audio(FILES / build / "libs/audiocpp.dll", model, rt.CPU_THREADS, device,
                               family=b"cohere_asr2", language=b"en")
        elif name == "tcpp-cohere2":
            run, close = transcribe_cpp(COHERE_2B_GGUF, rt.CPU_THREADS, device)
        elif name == "tcpp-cohere2-nano":
            run, close = transcribe_cpp(COHERE_NANO_GGUF, rt.CPU_THREADS, device)
        elif name == "tcpp-unified":
            run, close = transcribe_cpp(next((rt.MODELS_DIR / UNIFIED).glob("*.gguf")), rt.CPU_THREADS, device)
        elif "-whisper-" in name:
            engine, size = name.split("-whisper-")
            _, _, folder, ggml, _ = WHISPERS[size]
            if engine == "cpp":
                run, close = whisper(FILES / "wbuild/bin/Release/pcm.dll", FILES / "ggml" / ggml, rt.CPU_THREADS)
            else:
                run, close = transcribe_cpp(next((rt.MODELS_DIR / folder).glob("*.gguf")), rt.CPU_THREADS, device)
        else:
            run, close = parakeet(FILES / "pbuild/Release/parakeet.dll", FILES / "p.gguf")
        return run

    rt.MODELS["cohere2"] = "Cohere Transcribe 2.0"
    rt.MODELS["cohere2-nano"] = "Cohere Transcribe 2.0 Nano"
    rt.ENGINES["trit-cohere2"] = (
        "cohere2", "Trit", "Q8_0", device, [],
        lambda: rt.load_trit(str(rt.MODELS_DIR / "cohere-transcribe-2.0-q8_0"), "auto", beam=0),
    )
    rt.ENGINES["tcpp-cohere2"] = ("cohere2", "transcribe.cpp", "Q8_0", device, [], native)
    rt.ENGINES["sherpa-cohere2"] = (
        "cohere2", "sherpa-onnx", "int8/int4 (community)", "cpu", [],
        lambda: load_sherpa_cohere(COHERE / "sherpa-2b"),
    )
    rt.ENGINES["audio-cohere2"] = ("cohere2", "audio.cpp", "Q8_0", device, [], native)
    rt.ENGINES["trit-cohere2-nano"] = (
        "cohere2-nano", "Trit", "Q8_0", device, [],
        lambda: rt.load_trit(str(COHERE / "trit-nano"), "auto", beam=0),
    )
    rt.ENGINES["tcpp-cohere2-nano"] = ("cohere2-nano", "transcribe.cpp", "Q8_0", device, [], native)
    rt.ENGINES["sherpa-cohere2-nano"] = (
        "cohere2-nano", "sherpa-onnx", "int8/int4 (community)", "cpu", [],
        lambda: load_sherpa_cohere(COHERE / "sherpa-nano-sak"),
    )
    rt.ENGINES["audio-cohere2-nano"] = ("cohere2-nano", "audio.cpp", "Q8_0", device, [], native)

    for label, weights in [("audio.cpp", "safetensors"), ("parakeet.cpp", "GGUF Q8_0")]:
        rt.ENGINES[label] = ("parakeet-v3", label, weights, "cpu", [], native)
    def sherpa(model_name):
        def load():
            rt.OUT = model_cache
            try:
                if "moonshine" in model_name:
                    return rt.load_sherpa_moonshine(model_name)
                return rt.load_sherpa_tdt(model_name)
            finally:
                rt.OUT = folder
        return load

    rt.MODELS["parakeet-unified"] = "Parakeet Unified English 0.6B"
    rt.ENGINES["trit-unified"] = ("parakeet-unified", "Trit", "Q8_0", device, [],
                                  lambda: rt.load_trit(UNIFIED, "auto", beam=0))
    rt.ENGINES["tcpp-unified"] = ("parakeet-unified", "transcribe.cpp", "Q8_0", device, [], native)
    for size, (key, title, weights, _, fw) in WHISPERS.items():
        rt.MODELS[key] = title
        for engine, runtime, precision, loader in [
            ("trit", "Trit", "Q8_0, beam 5", lambda weights=weights: rt.load_trit(weights, "auto", beam=0)),
            ("cpp", "whisper.cpp", "Q8_0, beam 5", native),
            ("fw", "faster-whisper (CTranslate2)", f"{'f16' if device == 'cuda' else 'int8'}, beam 5",
             lambda fw=fw: rt.load_fw(str(FILES / fw), device, beam=5)),
            ("tcpp", "transcribe.cpp", "Q8_0, greedy (no beam search)", native),
        ]:
            rt.ENGINES[f"{engine}-whisper-{size}"] = (key, runtime, precision, device, [], loader)

    for key, loader in [
        ("cpp-tiny-beam5", native),
        ("cpp-base.en-beam5", native),
        ("sherpa-parakeet-v3-int8", sherpa("sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")),
        ("sherpa-moonshine-tiny", sherpa("sherpa-onnx-moonshine-tiny-en-int8")),
        ("sherpa-moonshine-base", sherpa("sherpa-onnx-moonshine-base-en-int8")),
        ("fw-tiny-beam5", lambda: rt.load_fw(str(FILES / "fw"), device, beam=5)),
        ("fw-base.en-beam5", lambda: rt.load_fw(str(FILES / "fw-base-en"), device, beam=5)),
        ("onnx-parakeet-v3-int8", load_ort),
    ]:
        rt.ENGINES[key] = (*rt.ENGINES[key][:-1], loader)
    if device == "cuda":
        model, runtime, precision, _, deps, fn = rt.ENGINES[name]
        if name in ("fw-tiny-beam5", "fw-base.en-beam5"):
            precision = "f16, beam 5"
        rt.ENGINES[name] = (model, runtime, precision, device, deps, fn)
    try:
        if smoke:
            from clip_audio import read_clip
            fn = rt.ENGINES[name][-1]()
            print(name, fn(read_clip(ROOT / "bench/clips/tech/tech-01.wav")), flush=True)
        else:
            rt.child(name, SETS, EVERY if device == "cpu" and name in SAMPLED else 1)
    finally:
        if close:
            close()
        if device == "cuda" and name.startswith(NATIVE_CUDA):
            for directory in dll_dirs:
                directory.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", choices=ALL_ENGINES)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--engines", nargs="+", choices=ALL_ENGINES)
    parser.add_argument("--resume", action="store_true", help="Finish the rounds of a folder that a run left incomplete")
    parser.add_argument("--priority", action="store_true", help="Run Trit on the nine models of PRIORITY")
    args = parser.parse_args()
    allowed = CUDA if args.device == "cuda" else ENGINES
    names = PRIORITY if args.priority else args.engines or allowed
    if set(names).difference(allowed) or (args.worker and args.worker not in allowed):
        parser.error("Unsupported engine for this device")
    if args.worker:
        measure(args.worker, args.output, args.smoke, args.device)
        return
    args.output.mkdir(parents=True, exist_ok=args.resume)
    versions = {p: version(p) for p in ("sherpa-onnx", "faster-whisper",
                                        "ctranslate2", "onnxruntime", "onnx-asr", "whisper-normalizer")}
    if versions["whisper-normalizer"] != "0.1.12":
        parser.error("use whisper-normalizer==0.1.12")
    (args.output / "versions.json").write_text(json.dumps(versions, indent=2))
    for i in range(1 if args.smoke else 3):
        start = i * len(names) // 3
        for name in names[start:] + names[:start]:
            folder = args.output / str(i + 1)
            folder.mkdir(exist_ok=True)
            results = folder / "results.jsonl"
            if args.resume and results.exists() and f'"engine": "{name}"' in results.read_text(encoding="utf8"):
                continue
            print(i + 1, name, flush=True)
            command = [sys.executable, __file__, "--output", str(folder), "--worker", name, "--device", args.device]
            # TRIT_LIB in the environment selects the library of another Trit version.
            env = dict(os.environ, TRIT_DEVICE="cpu", HF_HUB_OFFLINE="1", PYTHONUTF8="1")
            if name.startswith("tcpp-"):
                tcpp_py = str(COHERE / "tcpp/py")
                tcpp_sub = "cuda/transcribe-native-windows-x86_64-cuda" if args.device == "cuda" else "cpu/transcribe-native-windows-x86_64-cpu-vulkan"
                env["TRANSCRIBE_LIBRARY"] = str(COHERE / "tcpp" / tcpp_sub / "transcribe.dll")
                env["PYTHONPATH"] = os.pathsep.join([tcpp_py, *([str(FILES / "cuda")] if args.device == "cuda" else [])])
            if args.device == "cuda":
                env["TRIT_DEVICE"] = "gpu"
                # TRIT_GPU_BACKEND=wgpu with WGPU_BACKEND=vulkan or dx12 measures the other backends.
                env.setdefault("TRIT_GPU_BACKEND", "cuda")
                if not name.startswith("tcpp-"):
                    env["PYTHONPATH"] = str(FILES / "cuda")
            with (folder / (name + ".log")).open("w", encoding="utf8") as log:
                subprocess.run(command + (["--smoke"] if args.smoke else []), check=True,
                               env=env, stderr=log, timeout=3600)


if __name__ == "__main__":
    main()
