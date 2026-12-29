// llms.txt (https://llmstxt.org): what Trit is and where each fact is, for
// language models and agents. Built from the same facts as the pages.
import { headlineStats, measuredDate, tritCommit, tritVersion } from "../lib/arena";
import { faq, stat, tagline, version, whatIs } from "../lib/facts";
import { links } from "../lib/links";

export function GET({ site }: { site?: URL }) {
  // Absolute addresses when the build knows the site's address.
  const url = (path: string) => (site ? new URL(path, site).href : path);

  const text = [
    "# Trit",
    "",
    `> ${tagline} ${whatIs}`,
    "",
    `Version ${version}. License: MIT.`,
    "",
    `Measured fact (Trit ${tritVersion}, commit ${tritCommit}, ${measuredDate}): ${stat.text}`,
    "",
    "Quick start:",
    "",
    "```",
    "cd trit && cargo build --release",
    "./target/release/trit models",
    "./target/release/trit transcribe take.wav",
    "```",
    "",
    "## Pages",
    "",
    `- [Home](${url(links.home)}): what Trit is and how to transcribe and synthesize speech`,
    `- [Models](${url(links.models)}): the Hugging Face and GGUF checkpoints Trit runs, with size, languages, speed and download command`,
    `- [Benchmarks](${url(links.benchmarks)}): English WER, latency and speed for five models on CPU and CUDA in TDT`,
    `- [Workloads](${url(links.workloads)}): Trit ${tritVersion} full ${headlineStats.tableCount}-table benchmark (${headlineStats.engineCount} engines, ${headlineStats.modelCount} models, CPU + CUDA)`,
    `- [Compare](${url(links.compare)}): Trit ${tritVersion} against all ${headlineStats.rivalCount} engines (transcribe.cpp, whisper.cpp, faster-whisper, WhisperX, NeMo, NeMo-Speech.cpp, parakeet.cpp, audio.cpp, sherpa-onnx, onnx-asr, Transformers, wavo)`,
    `- [Docs](${url(links.docs)}): the command line, the Rust crate, the C ABI, and the Python, C#, Node and Bun bindings`,
    `- [Pricing](${url(links.pricing)}): engine and model licenses`,
    `- [FAQ](${url(links.faq)}): ten questions with short answers`,
    "",
    "## Data",
    "",
    `- [llms-full.txt](${url(links.llmsFull)}): this file, the FAQ, the full docs and the full Trit ${tritVersion} benchmark report in one file`,
    `- [speech.json](${url(links.speech)}): English speech results and machine specifications`,
    `- [benchmarks.json](${url(links.data)}): Trit ${tritVersion} full ${headlineStats.tableCount}-table report as JSON`,
    `- [Methodology](${links.methodology}): locked benchmark harness and scoring rules`,
    `- [Source](${links.repo}): the repository`,
    "",
    "## FAQ",
    "",
    ...faq.map(({ q, a }) => `- ${q} ${a}`),
    "",
  ];

  return new Response(text.join("\n"), { headers: { "Content-Type": "text/plain; charset=utf-8" } });
}
