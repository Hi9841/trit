// llms.txt (https://llmstxt.org): what Trit is and where each fact is, for
// language models and agents. Built from the same facts as the pages.
import { faq, stat, tagline, version, whatIs } from "../lib/facts";
import { links, page } from "../lib/links";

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
    `Measured fact (${stat.date}): ${stat.text}`,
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
    `- [Home](${url(links.home)}): what Trit is, latest runtime comparison across CPU and CUDA models`,
    `- [Models](${url(links.models)}): the Hugging Face checkpoints Trit runs, with size, languages, time and the download command`,
    `- [Benchmarks](${url(links.benchmarks)}): CPU and CUDA runtime comparisons: time per clip, word error rate, memory`,
    `- [Compare](${url(links.compare)}): Trit against all 11 engines (whisper.cpp, faster-whisper, sherpa-onnx, ONNX Runtime, parakeet.cpp, audio.cpp, transcribe.cpp, Transformers, OpenAI Whisper, Photon, llama.cpp)`,
    `- [Docs](${url(links.docs)}): the command line, the Rust crate, the C ABI, and the Python, C#, Node and Bun bindings`,
    `- [Pricing](${url(links.pricing)}): engine and model licenses`,
    `- [FAQ](${url(links.faq)}): ten questions with short answers`,
    "",
    "## Data",
    "",
    `- [llms-full.txt](${url(links.llmsFull)}): this file, the FAQ, the full docs and the full benchmark report in one file`,
    `- [comparison.json](${url(page("/comparison.json"))}): three CPU and CUDA rounds by version, model and clip set`,
    `- [versions.json](${url(page("/versions.json"))}): Trit releases on the same nine models and clips, CPU and CUDA`,
    `- [benchmarks.json](${url(links.data)}): archive as JSON (model, runtime, precision, ms, WER, errors, memory)`,
    `- [Raw results](${links.rawResults}): one JSON line per run, per clip set`,
    `- [Source](${links.repo}): the repository; Trit is in trit/`,
    "",
    "## FAQ",
    "",
    ...faq.map(({ q, a }) => `- ${q} ${a}`),
    "",
  ];

  return new Response(text.join("\n"), { headers: { "Content-Type": "text/plain; charset=utf-8" } });
}
