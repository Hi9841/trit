"""Which engine reads which model, from which file: every engine and every model of the benchmark has an
entry. An entry is a `Cell` that the harness can run, or a `No`: the engine does not take the model, with
the source of that statement and the version it holds for. Nothing is left out, and nothing is guessed."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import arena_engines as e
from arena_engines import FILES, MORE, ROOT

OURS = MORE / "models"  # what this benchmark downloaded and may delete; everything else was here before
HERE = ROOT / "models"
HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
CPU, GPU, BOTH = ("cpu",), ("cuda",), ("cpu", "cuda")


@dataclass(frozen=True)
class Cell:
    load: Callable  # Setting -> Engine
    file: Path  # the weights that this engine reads
    precision: str  # of the weights as they run
    python: str = "base"  # the environment
    devices: tuple = BOTH
    beams: tuple = (1,)  # the searches that the engine has for this model: 1 is greedy
    threads: bool = True  # it takes a number of threads
    no_device: str = ""  # why a device of BOTH is missing
    note: str = ""
    gpu_file: Path | None = None  # other weights for the GPU, when they are faster there than `file`

    def reads(self, device):
        return self.gpu_file if self.gpu_file and device != "cpu" else self.file


@dataclass(frozen=True)
class No:
    reason: str
    source: str  # a page that names the models of the engine, at the version
    version: str
    kind: str = field(default="unsupported", init=False)


MODELS = {  # key: (name, folder of the GGUF file that Trit, transcribe.cpp, and wavo all read)
    "parakeet-v3": ("Parakeet TDT 0.6B v3", HERE / "parakeet-tdt-0.6b-v3-q8_0"),
    "parakeet-unified": ("Parakeet Unified English 0.6B", HERE / "parakeet-unified-en-0.6b-q8_0"),
    "cohere-2b": ("Cohere Transcribe 2.0 (2B)", HERE / "cohere-transcribe-2.0-q8_0"),
    "cohere-nano": ("Cohere Transcribe 2.0 Nano", FILES / "cohere/trit-nano"),
    "whisper-turbo": ("Whisper large-v3-turbo", HERE / "whisper-large-v3-turbo-q8_0"),
    "moonshine-base": ("Moonshine base", OURS / "gguf/moonshine-base"),
}
ENGINES = ("trit", "transcribe.cpp", "whisper.cpp", "faster-whisper", "whisperx", "transformers", "nemo", "nemo-speech.cpp",
           "parakeet.cpp", "audio.cpp", "sherpa-onnx", "onnx-asr", "wavo")
WAVO = {"parakeet-v3": "parakeet-v3",  # its names
        "cohere-2b": "cohere-v2", "cohere-nano": "cohere-v2-nano", "whisper-turbo": "whisper-turbo", "moonshine-base": "moonshine-base"}


def gguf(model):
    return next(MODELS[model][1].glob("*.gguf"))


def hub(repo):
    """The snapshot of a repository in the Hugging Face cache."""
    return next((HUB / f"models--{repo.replace('/', '--')}/snapshots").iterdir())


def cells():
    out = {}

    def add(engine, model, load, file, precision, **more):
        out[engine, model] = Cell(load, Path(file), precision, **more)

    def no(engine, reason, source, at, *models):
        for model in models or MODELS:
            out.setdefault((engine, model), No(reason, source, at))

    for model in MODELS:
        beams = (1, 5) if model in ("whisper-turbo", "moonshine-base") else (1,)
        add("trit", model, lambda s, m=model: e.trit(s, str(MODELS[m][1])), gguf(model), "Q8_0", beams=beams)
        add("transcribe.cpp", model, lambda s, m=model: e.transcribe_cpp(s, gguf(m)), gguf(model), "Q8_0", python="tcpp",
            note="on the GPU its decoder runs on the CPU (its own log)" if model == "moonshine-base" else "")
        if model in WAVO:
            add("wavo", model, lambda s, m=model: e.wavo(s, WAVO[m], told=m != "parakeet-v3"), gguf(model), "Q8_0", threads=False)

    turbo, ggml, ct2, repo = "whisper-turbo", FILES / "ggml/ggml-large-v3-turbo-q8_0.bin", FILES / "fw-turbo", hub("openai/whisper-large-v3-turbo")
    mixed, floats = "int8 on the CPU, f16 on the GPU", "int8 on the CPU, f32 on the GPU"
    add("whisper.cpp", turbo, lambda s: e.whisper_cpp(s, ggml), ggml, "Q8_0", beams=(1, 5))
    add("faster-whisper", turbo, lambda s: e.faster_whisper(s, ct2), ct2 / "model.bin", mixed, beams=(1, 5))
    add("whisperx", turbo, lambda s: e.whisperx(s, ct2), ct2 / "model.bin", mixed, python="whisperx", beams=(1, 5))
    add("transformers", turbo, lambda s: e.hf_whisper(s, repo), repo / "model.safetensors", "f32 on the CPU, f16 on the GPU", python="torch", beams=(1, 5))
    add("audio.cpp", turbo, lambda s: e.audio_cpp(s, repo, "crisperwhisper"), repo / "model.safetensors", "f16")
    # On the GPU each ONNX engine has the faster of the exports that give a right text (60 clips, 2026-12-25). sherpa-onnx: Whisper
    # f32 9 s, int8 141 s; Parakeet v3 f32 58 s, int8 69 s, f16 no text; Unified int8 27 s, f32 58 s; nano f32 10 s, int8 no text.
    # onnx-asr: Unified int8 15 s, f32 66 s.
    def add_sherpa(model, make, name, floats_on_gpu, note=""):
        cpu = OURS / "sherpa" / name
        gpu = OURS / "sherpa" / f"{name}-f32" if floats_on_gpu else None
        add("sherpa-onnx", model, lambda s: e.sherpa(s, make, gpu if gpu and s.device != "cpu" else cpu), cpu, floats if gpu else "int8",
            python="sherpa", note=note, gpu_file=gpu)
    add_sherpa(turbo, e.sherpa_whisper, "whisper-turbo", True)
    onnx = {"cpu": (OURS / "onnx/whisper-turbo", "int8"), "cuda": (OURS / "onnx/whisper-turbo-fp16", "fp16")}
    add("onnx-asr", turbo, lambda s: e.onnx_asr(s, "whisper", *onnx[s.device]), onnx["cpu"][0], mixed, python="ort", gpu_file=onnx["cuda"][0])

    v3, unified = "parakeet-v3", "parakeet-unified"
    file = OURS / "ggml/ggml-parakeet-tdt-0.6b-v3-q8_0.bin"
    add("whisper.cpp", v3, lambda s, f=file: e.whisper_cpp(s, f, parakeet=True), file, "Q8_0")
    safetensors = HERE / "parakeet-tdt-0.6b-v3"
    add("transformers", v3, lambda s: e.hf_model(s, safetensors, "tdt"), safetensors / "model.safetensors", "f32 on the CPU, bf16 on the GPU", python="torch")
    for model, file in ((v3, "v3-nemo/parakeet-tdt-0.6b-v3.nemo"), (unified, "unified-nemo/parakeet-unified-en-0.6b.nemo")):
        add("nemo", model, lambda s, f=OURS / file: e.nemo(s, f), OURS / file, "f32 on the CPU, bf16 on the GPU", python="torch")
    for model, file, note in ((v3, "v3-nemo/parakeet-tdt-0.6b-v3.q8_0.gguf", ""), (unified, "converted/nemo-speech-unified-q8_0.gguf", "made with its convert_model.py")):
        add("nemo-speech.cpp", model, lambda s, f=OURS / file: e.nemo_speech(s, f), OURS / file, "Q8_0", threads=False, note=note)
    for model, file, note in ((v3, FILES / "p.gguf", ""), (unified, OURS / "converted/parakeet.cpp-unified-q8_0.gguf", "made with its convert_parakeet_to_gguf.py")):
        add("parakeet.cpp", model, lambda s, f=file: e.parakeet_cpp(s, f), file, "Q8_0", note=note)
    audio = OURS / "audio-v3/Parakeet-TDT-0.6B-v3-GGUF/parakeet-tdt-0.6b-v3-q8_0.gguf"
    add("audio.cpp", v3, lambda s: e.audio_cpp(s, audio, "parakeet_tdt"), audio, "Q8_0")
    add_sherpa(v3, e.sherpa_tdt, "parakeet-v3", True)
    add_sherpa(unified, e.sherpa_tdt, "unified", False, "an export of its author (csukuangfj2 on Hugging Face)")
    exports = {"cpu": (OURS / "onnx/parakeet-v3", "int8"), "cuda": (OURS / "v3-onnx-fp16", "fp16")}
    add("onnx-asr", v3, lambda s: e.onnx_asr(s, "nemo-parakeet-tdt-0.6b-v3", *exports[s.device]), exports["cpu"][0], mixed, python="ort", gpu_file=exports["cuda"][0])
    add("onnx-asr", unified, lambda s: e.onnx_asr(s, "nemo-conformer-rnnt", OURS / "onnx/unified", "int8"), OURS / "onnx/unified", "int8", python="ort",
        note="an export of the community (zzssxxcc on Hugging Face)")

    for size, name, folder, note in (("2b", "audio-2b/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-q8_0.gguf", FILES / "cohere/sherpa-2b",
                                      "an export of the community (sakurasui on Hugging Face)"),
                                     ("nano", "audio-nano/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-q8_0.gguf",
                                      FILES / "cohere/sherpa-nano-sak",
                                      "an export of the community (sakurasui on Hugging Face): the int8 one of the engine's author gives an empty text. On the GPU the f32 one of the author")):
        model, name = f"cohere-{size}", FILES / "cohere" / name
        add("audio.cpp", model, lambda s, f=name: e.audio_cpp(s, f, "cohere_asr2"), name, "Q8_0")
        gpu = OURS / "sherpa/cohere-nano-f32" if size == "nano" else None  # there is no float export of the 2B
        add("sherpa-onnx", model, lambda s, f=folder, g=gpu: e.sherpa(s, e.sherpa_cohere, g if g and s.device != "cpu" else f), folder,
            floats if gpu else "int8", python="sherpa", note=note, gpu_file=gpu)
        add("transformers", model, lambda s, f=OURS / f"{model}-hf": e.hf_model(s, f, "cohere"), OURS / f"{model}-hf/model.safetensors",
            "f32 on the CPU, bf16 on the GPU", python="torch")
    folder = ROOT / "target/runtimes/models/sherpa-onnx-moonshine-base-en-int8"
    add("sherpa-onnx", "moonshine-base", lambda s: e.sherpa(s, e.sherpa_moonshine, folder), folder, "int8", python="sherpa")
    add("transformers", "moonshine-base", lambda s: e.hf_model(s, OURS / "moonshine-base-hf", "moonshine"), OURS / "moonshine-base-hf/model.safetensors",
        "f32 on the CPU, f16 on the GPU", python="torch", beams=(1, 5))

    no("whisper.cpp", "it reads Whisper and Parakeet TDT, and Unified is an RNN-T model", "https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py", "1.9.6", unified)
    no("whisper.cpp", "it reads Whisper and Parakeet TDT only", "https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md", "1.9.6")
    for engine, at in (("faster-whisper", "1.2.1"), ("whisperx", "3.8.6")):
        no(engine, "it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine",
           "https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md", f"{at} with CTranslate2 4.9.4")
    no("transformers", "the model is published as a .nemo file only, and 5.27.1 has no converter for it",
       "https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main", "5.27.1")
    no("nemo", "not a model of NeMo", "https://docs.nvidia.com/nemo/speech/latest/asr/results.html", "3.1.0")
    no("nemo-speech.cpp", "not in its list of models", "https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md", "0.4.0")
    no("parakeet.cpp", "not in its list of models", "https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md", "0.6.1")
    no("audio.cpp", "it reads the streaming Moonshine models only", "https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md", "0.9.9", "moonshine-base")
    no("audio.cpp", "its Parakeet family is TDT; Unified is an RNN-T model and not in its list", "https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md", "0.9.9")
    no("wavo", "its own answer to the file: stt.parakeet.head_kind is \"rnnt\", only [\"tdt\"] supported", "https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md", "0.10.0")
    no("onnx-asr", "support came on 2026-12-21, after the release: it needs 0.14.0", "https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx", "0.13.0",
       "cohere-2b", "cohere-nano")
    no("onnx-asr", "not in its list of models", "https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md", "0.13.0")
    return out


CELLS = cells()
missing = [(engine, model) for engine in ENGINES for model in MODELS if (engine, model) not in CELLS]
assert not missing, f"no entry for {missing}"
