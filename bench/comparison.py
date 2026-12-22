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
    "trit-whisper-turbo-q8", "fw-large-v3-turbo-beam5",
    "trit-cohere2", "tcpp-cohere2", "audio-cohere2",
    "trit-cohere2-nano", "tcpp-cohere2-nano", "audio-cohere2-nano",
]
ALL_ENGINES = list(dict.fromkeys(ENGINES + CUDA))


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
    if device == "cuda" and name in ("audio.cpp", "audio-cohere2", "audio-cohere2-nano", "tcpp-cohere2", "tcpp-cohere2-nano"):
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

    rt.ENGINES["trit-whisper-turbo-q8"] = (
        "whisper-turbo", "Trit", "q8_0, beam 5", "gpu", [],
        lambda: rt.load_trit("whisper-large-v3-turbo-q8_0", "auto", beam=0),
    )
    rt.ENGINES["fw-large-v3-turbo-beam5"] = (
        "whisper-turbo", "faster-whisper (CTranslate2)", "f16, beam 5", "gpu", [],
        lambda: rt.load_fw(str(FILES / "fw-turbo"), device, beam=5),
    )

    for key, loader in [
        ("cpp-tiny-beam5", native),
        ("cpp-base.en-beam5", native),
        ("sherpa-parakeet-v3-int8", sherpa("sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")),
        ("sherpa-moonshine-tiny", sherpa("sherpa-onnx-moonshine-tiny-en-int8")),
        ("sherpa-moonshine-base", sherpa("sherpa-onnx-moonshine-base-en-int8")),
        ("fw-tiny-beam5", lambda: rt.load_fw(str(FILES / "fw"), device, beam=5)),
        ("fw-base.en-beam5", lambda: rt.load_fw(str(FILES / "fw-base-en"), device, beam=5)),
        ("fw-large-v3-turbo-beam5", lambda: rt.load_fw(str(FILES / "fw-turbo"), device, beam=5)),
        ("onnx-parakeet-v3-int8", load_ort),
    ]:
        rt.ENGINES[key] = (*rt.ENGINES[key][:-1], loader)
    if device == "cuda":
        model, runtime, precision, _, deps, fn = rt.ENGINES[name]
        if name in ("fw-tiny-beam5", "fw-base.en-beam5", "fw-large-v3-turbo-beam5"):
            precision = "f16, beam 5"
        rt.ENGINES[name] = (model, runtime, precision, device, deps, fn)
    try:
        if smoke:
            from clip_audio import read_clip
            fn = rt.ENGINES[name][-1]()
            print(name, fn(read_clip(ROOT / "bench/clips/tech/tech-01.wav")), flush=True)
        else:
            rt.child(name, SETS)
    finally:
        if close:
            close()
        if device == "cuda" and name in ("audio.cpp", "audio-cohere2", "audio-cohere2-nano", "tcpp-cohere2", "tcpp-cohere2-nano"):
            for directory in dll_dirs:
                directory.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", choices=ALL_ENGINES)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--engines", nargs="+", choices=ALL_ENGINES)
    args = parser.parse_args()
    allowed = CUDA if args.device == "cuda" else ENGINES
    names = args.engines or allowed
    if set(names).difference(allowed) or (args.worker and args.worker not in allowed):
        parser.error("Unsupported engine for this device")
    if args.worker:
        measure(args.worker, args.output, args.smoke, args.device)
        return
    args.output.mkdir(parents=True, exist_ok=False)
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
            print(i + 1, name, flush=True)
            command = [sys.executable, __file__, "--output", str(folder), "--worker", name, "--device", args.device]
            env = dict(os.environ, TRIT_DEVICE="cpu", HF_HUB_OFFLINE="1", PYTHONUTF8="1")
            if name.startswith("tcpp-"):
                tcpp_py = str(COHERE / "tcpp/py")
                tcpp_sub = "cuda/transcribe-native-windows-x86_64-cuda" if args.device == "cuda" else "cpu/transcribe-native-windows-x86_64-cpu-vulkan"
                env["TRANSCRIBE_LIBRARY"] = str(COHERE / "tcpp" / tcpp_sub / "transcribe.dll")
                env["PYTHONPATH"] = os.pathsep.join([tcpp_py, *([str(FILES / "cuda")] if args.device == "cuda" else [])])
            if args.device == "cuda":
                env["TRIT_DEVICE"] = "gpu"
                env["TRIT_GPU_BACKEND"] = "cuda"
                if not name.startswith("tcpp-"):
                    env["PYTHONPATH"] = str(FILES / "cuda")
            with (folder / (name + ".log")).open("w", encoding="utf8") as log:
                subprocess.run(command + (["--smoke"] if args.smoke else []), check=True,
                               env=env, stderr=log, timeout=3600)


if __name__ == "__main__":
    main()
