// llms-full.txt: everything an agent needs in one file: what Trit is, the
// FAQ, the Trit v0.30.0 benchmark summary, the docs (docs/reference.md) and
// the full benchmark report (docs/engine-comparison.md).
import { published, rivalSummaries, speedGroups, tritVersion } from "../lib/arena";
import { matchupsFor, rivals } from "../lib/compare";
import { faq, stat, tagline, version, whatIs } from "../lib/facts";
import { readRepo } from "../lib/repo";

export function GET() {
  const compare = rivals.flatMap((rival) => {
    const matches = matchupsFor(rival);

    return [
      `### Trit ${tritVersion} vs ${rival.name}`,
      "",
      `${rival.name} (${rival.url}): ${rival.license}; models: ${rival.models}; GPU: ${rival.gpu}; streaming: ${rival.streaming}.`,
      "",
      ...matches.map((m) =>
        `- ${m.device.toUpperCase()} ${m.modelLabel}: Trit ${m.tritSpeed.toFixed(1)}x RT vs ${rival.name} ${m.rivalSpeed.toFixed(1)}x RT (${m.speedup.toFixed(2)}x faster)`),
      "",
      `Pick ${rival.name} when:`,
      ...rival.pick.map((p) => `- ${p}`),
      "",
    ];
  });

  const text = [
    "# Trit",
    "",
    `> ${tagline} ${whatIs}`,
    "",
    `Version ${version}. ${stat.text}`,
    "",
    "## FAQ",
    "",
    ...faq.flatMap(({ q, a }) => [`### ${q}`, "", a, ""]),
    ...(published ? [
    `## All engines vs Trit ${tritVersion} (short clips)`,
    "",
    ...rivalSummaries.map((row) =>
      `${row.device.toUpperCase()}, ${row.engine} (${row.version}), ${row.featured.modelLabel}: Trit ${row.featured.tritSpeed.toFixed(1)}x RT vs ${row.featured.rivalSpeed.toFixed(1)}x RT (${row.featured.speedup.toFixed(2)}x faster)`),
    "",
    `## Short-clip speed tables (Trit ${tritVersion})`,
    "",
    ...speedGroups.flatMap((g) =>
      g.entries.map((e) =>
        `${g.device.toUpperCase()}, ${g.modelLabel} (${g.searchLabel}), ${e.engine} ${e.version}, ${e.precision || e.file}, ${e.speed.toFixed(1)}x RT, ${e.p50Ms !== null ? `${e.p50Ms.toFixed(1)} ms p50` : "—"}, ${e.werJoined !== null ? `${e.werJoined.toFixed(2)}% WER` : "—"}`)),
    "",
    "## Engine comparisons",
    "",
    ...compare,
    ] : []),
    "## Docs (docs/reference.md)",
    "",
    readRepo("docs/reference.md").replace(/^# .*\n/, ""),
    "",
    ...(published ? [
    `## Full benchmark report (Trit ${tritVersion}, docs/engine-comparison.md)`,
    "",
    readRepo("docs/engine-comparison.md").replace(/^# .*\n/, ""),
    ] : []),
  ];

  return new Response(text.join("\n"), { headers: { "Content-Type": "text/plain; charset=utf-8" } });
}
