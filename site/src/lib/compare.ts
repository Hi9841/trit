// Trit v0.30.0 against the 12 competing engines measured in bench/arena-report.json.
import { rivalSummaries, type RivalMatchup } from "./arena";

export interface Facts {
  name: string;
  url: string;
  license: string;
  commercial: string;
  models: string;
  files: string;
  gpu: string;
  streaming: string;
  callFrom: string;
  arm: string;
}

export const ROWS: [keyof Facts, string][] = [
  ["license", "License"],
  ["commercial", "Commercial use"],
  ["models", "Model families"],
  ["files", "Model files"],
  ["gpu", "GPU"],
  ["streaming", "Live streaming"],
  ["callFrom", "Call it from"],
  ["arm", "ARM and Apple Silicon"],
];

export const trit: Facts = {
  name: "Trit",
  url: "https://github.com/Hi9841/trit",
  license: "MIT",
  commercial: "Yes",
  models: "Parakeet, Canary, Cohere Transcribe 2, Whisper, Moonshine, Qwen3-ASR, wav2vec 2.0",
  files: "Hugging Face safetensors, GGUF, and NeMo, as published",
  gpu: "Optional CUDA, Vulkan, DirectX 12, or native Metal",
  streaming: "No, whole clips",
  callFrom: "CLI, Rust, C, Python, C#, Node, Bun",
  arm: "NEON, dotprod, i8mm, native Metal",
};

export interface Rival extends Facts {
  /** Engine key in bench/arena-report.json. */
  key: string;
  slug: string;
  pick: string[];
}

export const rivals: Rival[] = [
  {
    key: "transcribe.cpp",
    slug: "transcribe-cpp",
    name: "transcribe.cpp",
    url: "https://github.com/handy-computer/transcribe.cpp",
    license: "MIT",
    commercial: "Yes",
    models: "16 families: Parakeet, Whisper, Canary, Cohere, Moonshine, Qwen3-ASR",
    files: "Converted to GGUF",
    gpu: "CUDA, Metal, Vulkan",
    streaming: "Yes, with streaming models",
    callFrom: "C, C++, Rust, Python, Swift, TypeScript",
    arm: "Yes, Apple Silicon Metal",
    pick: [
      "You need live streaming text with a streaming checkpoint.",
      "You need a model family Trit does not run yet.",
    ],
  },
  {
    key: "whisper.cpp",
    slug: "whisper-cpp",
    name: "whisper.cpp",
    url: "https://github.com/ggml-org/whisper.cpp",
    license: "MIT",
    commercial: "Yes",
    models: "Whisper (plus Parakeet via ggml)",
    files: "Converted to ggml",
    gpu: "CUDA, Metal, Vulkan, OpenVINO",
    streaming: "Real-time microphone example",
    callFrom: "C, C++, community bindings",
    arm: "Yes, tuned for Apple Silicon",
    pick: [
      "You want its real-time microphone example.",
      "You ship in WebAssembly in the browser.",
    ],
  },
  {
    key: "faster-whisper",
    slug: "faster-whisper",
    name: "faster-whisper",
    url: "https://github.com/SYSTRAN/faster-whisper",
    license: "MIT",
    commercial: "Yes",
    models: "Whisper",
    files: "Converted to CTranslate2",
    gpu: "CUDA",
    streaming: "No",
    callFrom: "Python",
    arm: "Yes",
    pick: [
      "You need built-in Silero VAD or word-level timestamps in Python.",
    ],
  },
  {
    key: "whisperx",
    slug: "whisperx",
    name: "WhisperX",
    url: "https://github.com/m-bain/whisperX",
    license: "BSD-4-Clause",
    commercial: "Yes",
    models: "Whisper + forced alignment",
    files: "CTranslate2 + PyTorch alignment",
    gpu: "CUDA",
    streaming: "No",
    callFrom: "Python",
    arm: "CPU only",
    pick: [
      "You need wav2vec2 forced word alignment and speaker diarization out of the box.",
    ],
  },
  {
    key: "nemo",
    slug: "nemo",
    name: "NVIDIA NeMo",
    url: "https://github.com/NVIDIA-NeMo/NeMo",
    license: "Apache-2.0",
    commercial: "Yes",
    models: "Parakeet, Canary, FastConformer, Conformer",
    files: ".nemo archives (PyTorch)",
    gpu: "CUDA (PyTorch)",
    streaming: "Cache-aware streaming models",
    callFrom: "Python",
    arm: "CPU / Jetson",
    pick: [
      "You are training or fine-tuning Parakeet or Canary checkpoints.",
      "You already run a PyTorch GPU server for 5-minute Parakeet v3 audio (2,366× vs Trit 2,211×).",
    ],
  },
  {
    key: "nemo-speech.cpp",
    slug: "nemo-speech-cpp",
    name: "NeMo-Speech.cpp",
    url: "https://github.com/NVIDIA/NeMo-Speech.cpp",
    license: "Apache-2.0",
    commercial: "Yes",
    models: "Parakeet TDT & Unified",
    files: "Converted to GGUF",
    gpu: "CUDA",
    streaming: "No",
    callFrom: "C, C++",
    arm: "Via ggml",
    pick: [
      "You want NVIDIA's own C++ ggml port specifically for Parakeet.",
    ],
  },
  {
    key: "parakeet.cpp",
    slug: "parakeet-cpp",
    name: "parakeet.cpp",
    url: "https://github.com/mudler/parakeet.cpp",
    license: "MIT",
    commercial: "Yes",
    models: "Parakeet",
    files: "Converted to GGUF",
    gpu: "CUDA, ggml backends",
    streaming: "No",
    callFrom: "C, C++",
    arm: "Via ggml",
    pick: [
      "You want a standalone ggml C library solely for Parakeet.",
    ],
  },
  {
    key: "audio.cpp",
    slug: "audio-cpp",
    name: "audio.cpp",
    url: "https://github.com/0xShug0/audio.cpp",
    license: "MIT",
    commercial: "Yes",
    models: "Parakeet, Cohere Transcribe 2, Whisper, Canary, Qwen3-ASR",
    files: "GGUF / safetensors per family",
    gpu: "CUDA, Metal, Vulkan",
    streaming: "Selected streaming models",
    callFrom: "C, C++",
    arm: "Via ggml",
    pick: [
      "You need an audio family Trit does not support yet.",
    ],
  },
  {
    key: "sherpa-onnx",
    slug: "sherpa-onnx",
    name: "sherpa-onnx",
    url: "https://github.com/k2-fsa/sherpa-onnx",
    license: "Apache-2.0",
    commercial: "Yes",
    models: "Zipformer, Paraformer, Whisper, Moonshine, Parakeet, Cohere",
    files: "Exported to ONNX",
    gpu: "CUDA, CoreML, DirectML",
    streaming: "Yes, with streaming models",
    callFrom: "C, C++, Python, Java, Swift, C#, Go, JS",
    arm: "Yes, incl. Android and iOS",
    pick: [
      "You need live streaming, speaker diarization, or keyword spotting.",
      "You want prebuilt mobile SDKs for Android/iOS.",
    ],
  },
  {
    key: "onnx-asr",
    slug: "onnx-asr",
    name: "onnx-asr",
    url: "https://github.com/istupakov/onnx-asr",
    license: "MIT",
    commercial: "Yes",
    models: "Parakeet, Whisper, GigaAM, Nemo Conformer",
    files: "Exported to ONNX",
    gpu: "CUDA, TensorRT, DirectML, CoreML",
    streaming: "No",
    callFrom: "Python",
    arm: "Yes",
    pick: [
      "Your Python stack already standardizes on ONNX Runtime.",
    ],
  },
  {
    key: "transformers",
    slug: "transformers",
    name: "Transformers",
    url: "https://github.com/huggingface/transformers",
    license: "Apache-2.0",
    commercial: "Yes",
    models: "Broadest catalog of PyTorch checkpoints",
    files: "Hugging Face safetensors",
    gpu: "CUDA, MPS, ROCm (PyTorch)",
    streaming: "Chunked pipeline",
    callFrom: "Python",
    arm: "Yes (PyTorch)",
    pick: [
      "You need research flexibility or a newly released model on day one.",
    ],
  },
  {
    key: "wavo",
    slug: "wavo",
    name: "wavo",
    url: "https://github.com/vladkens/wavo",
    license: "MIT",
    commercial: "Yes",
    models: "Parakeet, Whisper, Moonshine, Cohere",
    files: "GGUF / safetensors",
    gpu: "CUDA, Metal",
    streaming: "No",
    callFrom: "CLI / HTTP server",
    arm: "Yes",
    pick: [
      "You want a standalone local transcription server binary.",
    ],
  },
];

export function matchupsFor(rival: Rival): RivalMatchup[] {
  const out: RivalMatchup[] = [];

  for (const s of rivalSummaries) {
    if (s.engine !== rival.key) continue;

    for (const m of s.matchups) out.push(m);
  }

  return out;
}
