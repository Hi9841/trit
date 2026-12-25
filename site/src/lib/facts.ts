// What the site says about Trit, in one place: the homepage, the FAQ,
// llms.txt and the structured data all read it, so they say the same thing.
// The numbers come from the Trit v0.30.0 benchmark (arena.ts) and the catalog (data.ts).
import { catalog, DEFAULT_MODEL, isSpeechToText, sizeOf } from "./data";
import { measuredDate, shortModelName, speedGroups, tritVersion } from "./arena";
import { links } from "./links";
import { readRepo } from "./repo";

export const NAME = "Trit";

export const version = /^version = "([^"]+)"/m.exec(readRepo("Cargo.toml"))?.[1] ?? "";

/** One line, for titles and link previews. */
export const tagline = "Offline speech to text and text to speech on CPU or GPU.";

export const whatIs =
  "Trit runs speech models locally with its own Rust kernels. It supports Parakeet, Whisper, Canary, " +
  "Cohere Transcribe 2, Moonshine and other speech recognition models, plus Kokoro and MMS-TTS voices. CPU is the default.";

const cpuGreedy = speedGroups.filter((g) => g.device === "cpu" && g.beam === 1);
const cudaGreedy = speedGroups.filter((g) => g.device === "cuda" && g.beam === 1);

export const stat = {
  text: `Trit ${tritVersion} measured on a Ryzen 9 7950X3D and RTX 4090 (Windows 11). ` +
    cpuGreedy
      .map((g) => {
        const tr = g.entries.find((e) => e.isTrit);
        const gpu = cudaGreedy.find((c) => c.model === g.model)?.entries.find((e) => e.isTrit);

        return `${shortModelName(g.model)}: ${tr?.speed.toFixed(0)}× RT on CPU (${gpu?.speed.toFixed(0)}× RT on CUDA).`;
      })
      .join(" "),
  date: measuredDate,
};

const speechModels = catalog.filter(isSpeechToText).length;

/** An answer without its code marks, for structured data. */
export const plain = (text: string) => text.replaceAll("`", "");

export interface Answer {
  q: string;
  a: string;
  more?: { label: string; href: string };
}

/** The ten questions people ask before they use Trit. Commands are in backticks. */
export const faq: Answer[] = [
  {
    q: "What does Trit cost?",
    a: "Trit is free for personal and commercial use under the MIT License. Each model has its own license.",
    more: { label: "Pricing", href: links.pricing },
  },
  {
    q: "Do I need a GPU?",
    a: "No. Trit runs on CPU by default. Use --device gpu for a supported GPU (CUDA, Vulkan, DirectX 12, or Metal).",
  },
  {
    q: "How do I install it?",
    a:
      "With Rust: `cargo install --git https://github.com/Hi9841/trit` builds the `trit` command and puts it on " +
      "your PATH. Download a model with the Hugging Face CLI (`trit models` prints the command), then run " +
      "`trit transcribe take.wav`. You can also download a prebuilt binary from GitHub Releases.",
    more: { label: "Docs", href: links.docs },
  },
  {
    q: "Which models can it run?",
    a:
      `${speechModels} speech-to-text checkpoints from Hugging Face and GGUF, as published: Parakeet TDT, RNNT and CTC, ` +
      "Canary, Cohere Transcribe 2, Whisper, Moonshine, Qwen3-ASR and wav2vec 2.0. Other checkpoints of the same families load the " +
      "same way. S1-mini cleans transcripts, and Kokoro-82M and MMS-TTS speak text. " +
      `The default is Parakeet Redux, ${sizeOf(DEFAULT_MODEL)} on disk.`,
    more: { label: "Models", href: links.models },
  },
  {
    q: "Which languages does it understand?",
    a:
      "Parakeet TDT v3, Parakeet Redux and Canary understand 25 European languages. Cohere Transcribe 2 supports 14. Multilingual Whisper " +
      "models understand 99 and can translate to English. Moonshine, Parakeet Unified English, and the Whisper .en " +
      "models are English only.",
  },
  {
    q: "How fast is it?",
    a: stat.text,
    more: { label: "Benchmarks", href: links.benchmarks },
  },
  {
    q: "How accurate is it?",
    a: cudaGreedy
      .flatMap((g) => {
        const tr = g.entries.find((e) => e.isTrit);

        return tr && tr.werJoined !== null
          ? [`${shortModelName(g.model)} had ${tr.werJoined.toFixed(2)}% WER on 456 English clips (${tritVersion}).`]
          : [];
      })
      .join(" "),
    more: { label: "Benchmarks", href: links.benchmarks },
  },
  {
    q: "Does my audio leave my computer?",
    a:
      "No. Trit has no network code: audio goes in and text comes out on your computer. Only the model " +
      "download, with the Hugging Face CLI, uses the network.",
  },
  {
    q: "Which computers does it run on?",
    a:
      "x86-64 CPUs with AVX2 (and F16C) or AVX-512 run the fast kernels. Intel CPUs with AVX-VNNI also get the " +
      "fast int8 path. arm64 CPUs run NEON, and use sdot and smmla on Apple Silicon. Trit builds for Windows, Linux and macOS. " +
      `The ${tritVersion} suite is measured on Windows 11 (Ryzen 9 7950X3D + RTX 4090); Apple M5 Pro (Metal + CPU) benchmarks are next.`,
  },
  {
    q: "Which programming languages can call it?",
    a:
      "Rust (the crate), C and C++ (a C ABI), Python, C# and Node or Bun (one-file bindings), and any language " +
      "with a C FFI, such as Go, Swift and Zig. The `trit` command line gives TOON or JSON to scripts and AI agents.",
    more: { label: "Docs", href: links.docs },
  },
];
