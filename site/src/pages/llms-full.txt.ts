// llms-full.txt: everything an agent needs in one file: what Trit is, the
// FAQ, the comparison, the docs (docs/reference.md) and the benchmark report.
import { allEngineRows } from "../lib/engines";
import { activeDevices, modelsForDevice, results } from "../lib/comparison";
import { findings, rivals, sharedOf } from "../lib/compare";
import { faq, stat, tagline, version, whatIs } from "../lib/facts";
import { readRepo } from "../lib/repo";

export function GET() {
  const compare = rivals.flatMap((rival) => [
    `### Trit vs ${rival.name}`,
    "",
    `${rival.name} (${rival.url}): ${rival.license}; models: ${rival.models}; GPU: ${rival.gpu}; streaming: ${rival.streaming}.`,
    "",
    ...sharedOf(rival).flatMap((s) => {
      const found = findings(s, rival);

      return [`${found.model}:`, ...found.lines.map((line) => `- ${line}`), ""];
    }),
    `Pick ${rival.name} when:`,
    ...rival.pick.map((p) => `- ${p}`),
    "",
  ]);

  const text = [
    "# Trit",
    "",
    `> ${tagline} ${whatIs}`,
    "",
    `Version ${version}. Measured fact (${stat.date}): ${stat.text}`,
    "",
    "## FAQ",
    "",
    ...faq.flatMap(({ q, a }) => [`### ${q}`, "", a, ""]),
    "## All engines vs Trit",
    "",
    ...allEngineRows.map((row) =>
      `${row.device.toUpperCase()}, ${row.engine} (${row.version}, ${row.scope} ${row.date}), ${row.featured.model}: Trit ${row.featured.tritMs.toFixed(1)} ms vs ${row.featured.rivalMs.toFixed(1)} ms (${row.featured.speedup.toFixed(1)}x faster)`),
    "",
    "## Median of three rounds on 456 English clips",
    ...activeDevices.flatMap((device) => modelsForDevice(device).flatMap((model) => results(model, "all", device).map((r) =>
      `${device}, ${model}, ${r.runtime} ${r.version}, ${r.precision}, ${r.p50} ms median, ${r.p95} ms P95, ${r.wer}% WER, ${r.speed}x realtime, ${r.peak} MiB process peak`))),
    "",
    "## Earlier comparisons",
    "",
    ...compare,
    "## Docs (docs/reference.md)",
    "",
    readRepo("docs/reference.md").replace(/^# .*\n/, ""),
    "",
    "## Archived benchmark report (docs/engine-comparison.md)",
    "",
    readRepo("docs/engine-comparison.md").replace(/^# .*\n/, ""),
  ];

  return new Response(text.join("\n"), { headers: { "Content-Type": "text/plain; charset=utf-8" } });
}
