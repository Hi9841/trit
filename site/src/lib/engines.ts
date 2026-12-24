// Unified head-to-head view of every competing engine in the repository against
// Trit. Each matchup strictly pairs Trit and the rival from the same dataset
// and date (comparison.json, gguf-results.json, or benchmarks.json) so runs
// from different dates or Trit versions are never mixed on the same row.
import { activeDevices, comparison, modelsForDevice, results, tritVersion, versionLabel } from "./comparison";
import { benchDate, benches, cleanup, quantName, sameFileDate, sameFileModels, sameFileTrio } from "./data";

export type EngineScope = "latest" | "archive" | "same-file";

export type EngineDevice = "cpu" | "cuda";

export interface Matchup {
  model: string;
  tritPrecision: string;
  rivalPrecision: string;
  tritMs: number;
  rivalMs: number;
  speedup: number;
  tritWer: number | null;
  rivalWer: number | null;
  werDelta: number | null;
  tritRam: number | null;
  rivalRam: number | null;
  ramUnit: "MiB" | "MB" | "";
  note?: string;
}

export interface EngineRow {
  id: string;
  engine: string;
  version: string;
  url: string;
  device: EngineDevice;
  scope: EngineScope;
  date: string;
  featured: Matchup;
  matchups: Matchup[];
}

const ARCHIVE_INFO = new Map<string, { name: string; url: string; version: string }>([
  ["Transformers (PyTorch)", {
    name: "Transformers (PyTorch)",
    url: "https://github.com/huggingface/transformers",
    version: "archive",
  }],
  ["Transformers (PyTorch), weights expanded", {
    name: "Transformers (PyTorch)",
    url: "https://github.com/huggingface/transformers",
    version: "archive",
  }],
  ["OpenAI Whisper (PyTorch)", {
    name: "OpenAI Whisper (PyTorch)",
    url: "https://github.com/openai/whisper",
    version: "archive",
  }],
  ["Photon (Kestrel, PyTorch)", {
    name: "Photon (Kestrel, PyTorch)",
    url: "https://github.com/moondream-ai/moondream",
    version: "archive",
  }],
  ["llama.cpp", {
    name: "llama.cpp",
    url: "https://github.com/ggml-org/llama.cpp",
    version: "archive",
  }],
]);

const pickFeatured = (list: Matchup[], prefer?: (m: Matchup) => boolean) => {
  if (prefer) {
    const hit = list.find(prefer);

    if (hit) return hit;
  }

  return [...list].sort((a, b) => a.rivalMs - b.rivalMs)[0]!;
};

function latestRows(): EngineRow[] {
  const byKey = new Map<string, EngineRow>();

  for (const device of activeDevices) {
    for (const model of modelsForDevice(device)) {
      const rows = results(model, "all", device);
      const mine = rows.find((r) => r.runtime === "Trit" && !r.precision.endsWith("greedy")) ?? rows.find((r) => r.runtime === "Trit");

      if (!mine) continue;

      for (const r of rows) {
        if (r.runtime === "Trit") continue;

        const key = `${r.runtime}|${device}`;

        const entry = byKey.get(key) ?? {
          id: `${r.runtime.toLowerCase().replaceAll(/[^a-z0-9]+/g, "-")}-${device}`,
          engine: r.runtime,
          version: versionLabel(r.version),
          url: r.url,
          device,
          scope: "latest" as const,
          date: r.rounds.map((x) => x.date).sort().at(-1) ?? "",
          featured: {
            model, tritPrecision: mine.precision, rivalPrecision: r.precision,
            tritMs: mine.p50, rivalMs: r.p50, speedup: r.p50 / mine.p50,
            tritWer: mine.wer, rivalWer: r.wer, werDelta: mine.wer - r.wer,
            tritRam: mine.peak, rivalRam: r.peak, ramUnit: "MiB",
          },
          matchups: [],
        };

        entry.matchups.push({
          model,
          tritPrecision: mine.precision,
          rivalPrecision: r.precision,
          tritMs: mine.p50,
          rivalMs: r.p50,
          speedup: r.p50 / mine.p50,
          tritWer: mine.wer,
          rivalWer: r.wer,
          werDelta: mine.wer - r.wer,
          tritRam: mine.peak,
          rivalRam: r.peak,
          ramUnit: "MiB",
        });

        byKey.set(key, entry);
      }
    }
  }

  for (const row of byKey.values()) {
    row.featured = pickFeatured(row.matchups, (m) =>
      m.model.startsWith("Parakeet") || m.model === "Whisper base.en" && row.device === "cuda" || m.model === "Whisper tiny",
    );
  }

  return [...byKey.values()];
}

function sameFileRow(): EngineRow[] {
  const matchups: Matchup[] = [];

  for (const model of sameFileModels) {
    for (const q of model.quants) {
      const { trit, avx2, them } = sameFileTrio(q.runs);

      matchups.push({
        model: `${model.name} (${quantName(q.quant)})`,
        tritPrecision: `${quantName(q.quant)} · AVX-512`,
        rivalPrecision: `${quantName(q.quant)} · AVX2`,
        tritMs: trit.clean_ms,
        rivalMs: them.clean_ms,
        speedup: them.clean_ms / trit.clean_ms,
        tritWer: trit.clean_wer,
        rivalWer: them.clean_wer,
        werDelta: trit.clean_wer - them.clean_wer,
        tritRam: trit.run_ws_mb,
        rivalRam: them.run_ws_mb,
        ramUnit: "MB",
        note: `Same-ISA AVX2: ${(them.clean_ms / avx2.clean_ms).toFixed(1)}× · errors ${trit.errors} vs ${them.errors}`,
      });
    }
  }

  return [{
    id: "transcribe-cpp-hex-cpu",
    engine: "transcribe.cpp",
    version: "Hex 3.2.0",
    url: "https://github.com/handy-computer/transcribe.cpp",
    device: "cpu",
    scope: "same-file",
    date: sameFileDate,
    featured: pickFeatured(matchups, (m) => m.model.includes("v3") && m.model.includes("Q8_0")),
    matchups,
  }];
}

function archiveRows(): EngineRow[] {
  const byName = new Map<string, EngineRow>();

  const ensure = (rawName: string) => {
    const info = ARCHIVE_INFO.get(rawName);

    if (!info) return null;

    const existing = byName.get(info.name);

    if (existing) return existing;

    const row: EngineRow = {
      id: `${info.name.toLowerCase().replaceAll(/[^a-z0-9]+/g, "-")}-cpu`,
      engine: info.name,
      version: info.version,
      url: info.url,
      device: "cpu",
      scope: "archive",
      date: benchDate,
      featured: {
        model: "", tritPrecision: "", rivalPrecision: "",
        tritMs: 1, rivalMs: 1, speedup: 1,
        tritWer: null, rivalWer: null, werDelta: null,
        tritRam: null, rivalRam: null, ramUnit: "",
      },
      matchups: [],
    };

    byName.set(info.name, row);

    return row;
  };

  for (const bench of benches) {
    const mine = bench.runs.find((r) => r.default);

    if (!mine) continue;

    for (const r of bench.runs) {
      if (r.runtime === "Trit") continue;

      const row = ensure(r.runtime);

      if (!row) continue;

      row.matchups.push({
        model: bench.name.replace(", 1.58-bit (TDT's model)", ""),
        tritPrecision: mine.precision,
        rivalPrecision: r.precision,
        tritMs: mine.ms,
        rivalMs: r.ms,
        speedup: r.ms / mine.ms,
        tritWer: mine.all,
        rivalWer: r.all,
        werDelta: mine.all - r.all,
        tritRam: mine.run_mb,
        rivalRam: r.run_mb,
        ramUnit: "MB",
      });
    }
  }

  const cleanupTrit = cleanup.find((r) => r.default);

  if (cleanupTrit) {
    for (const r of cleanup) {
      if (r.runtime === "Trit") continue;

      const row = ensure(r.runtime);

      if (!row) continue;

      row.matchups.push({
        model: `S1-mini cleanup (${cleanupTrit.cases} cases)`,
        tritPrecision: cleanupTrit.precision,
        rivalPrecision: r.precision,
        tritMs: cleanupTrit.ms,
        rivalMs: r.ms,
        speedup: r.ms / cleanupTrit.ms,
        tritWer: cleanupTrit.wer,
        rivalWer: r.wer,
        werDelta: cleanupTrit.wer - r.wer,
        tritRam: null,
        rivalRam: null,
        ramUnit: "",
        note: `Exact ${cleanupTrit.exact}/${cleanupTrit.cases} vs ${r.exact}/${r.cases}`,
      });
    }
  }

  for (const row of byName.values()) {
    row.featured = pickFeatured(
      row.matchups,
      (m) =>
        m.model.startsWith("Parakeet Redux") ||
        m.model === "Whisper tiny" && m.rivalPrecision.includes("beam 5") ||
        m.model.startsWith("S1-mini") && m.rivalPrecision.includes("q4_k_m"),
    );
  }

  return [...byName.values()];
}

export const allEngineRows: EngineRow[] = [
  ...latestRows(),
  ...sameFileRow(),
  ...archiveRows(),
].sort((a, b) => b.featured.speedup - a.featured.speedup);

export const uniqueRivals = [...new Set(allEngineRows.map((r) => r.engine))];

export const latestDate = comparison.runs.flatMap((r) => r.rounds.map((x) => x.date)).sort().at(-1) ?? "";

export interface ScatterPoint {
  id: string;
  label: string;
  shortModel: string;
  runtime: string;
  version: string;
  precision: string;
  device: EngineDevice;
  scope: EngineScope;
  date: string;
  isTrit: boolean;
  ms: number;
  p95: number | null;
  speed: number | null;
  wer: number;
  ram: number | null;
  ramUnit: "MiB" | "MB" | "";
}

const shortModelName = (name: string) =>
  name
    .replace("Parakeet TDT 0.6B ", "Parakeet ")
    .replace("Parakeet Redux 0.6B, 1.58-bit (TDT's model)", "Redux")
    .replace("Whisper large-v3-turbo", "Turbo")
    .replace("Whisper base.en", "W. base.en")
    .replace("Whisper tiny", "W. tiny")
    .replace("Moonshine base", "M. base")
    .replace("Moonshine tiny", "M. tiny")
    .replace("Cohere Transcribe 2.0 Nano", "Cohere Nano")
    .replace("Cohere Transcribe 2.0", "Cohere 2.0");

export function latestScatterPoints(device: EngineDevice): ScatterPoint[] {
  const out: ScatterPoint[] = [];

  for (const model of modelsForDevice(device)) {
    for (const r of results(model, "all", device)) {
      if (r.runtime === "Trit" && r.precision.endsWith("greedy")) continue;

      out.push({
        id: `${device}-${r.runtime}-${model}-${r.precision}`,
        label: `${r.runtime === "Trit" ? "Trit" : r.runtime} · ${shortModelName(model)}`,
        shortModel: shortModelName(model),
        runtime: r.runtime,
        version: versionLabel(r.version),
        precision: r.precision,
        device,
        scope: "latest",
        date: r.rounds.map((x) => x.date).sort().at(-1) ?? latestDate,
        isTrit: r.runtime === "Trit",
        ms: r.p50,
        p95: r.p95,
        speed: r.speed,
        wer: r.wer,
        ram: r.peak,
        ramUnit: "MiB",
      });
    }
  }

  return out;
}

export function archiveScatterPoints(): ScatterPoint[] {
  const out: ScatterPoint[] = [];

  for (const bench of benches) {
    for (const r of bench.runs) {
      if (r.runtime === "Trit") continue;

      if (!["Transformers (PyTorch)", "Transformers (PyTorch), weights expanded", "OpenAI Whisper (PyTorch)", "Photon (Kestrel, PyTorch)"].includes(r.runtime)) {
        continue;
      }

      if (r.precision.includes("greedy")) continue;

      const shortRt = r.runtime.startsWith("Transformers")
        ? "Transformers"
        : r.runtime.startsWith("OpenAI")
          ? "OAI Whisper"
          : "Photon";

      out.push({
        id: `arch-${shortRt}-${bench.model}-${r.precision}`,
        label: `${shortRt} · ${shortModelName(bench.name)}`,
        shortModel: shortModelName(bench.name),
        runtime: shortRt,
        version: "archive",
        precision: r.precision,
        device: "cpu",
        scope: "archive",
        date: benchDate,
        isTrit: false,
        ms: r.ms,
        p95: null,
        speed: r.speed,
        wer: r.all,
        ram: r.run_mb,
        ramUnit: "MB",
      });
    }
  }

  const v3q8 = sameFileModels.find((m) => m.name.includes("v3"))?.quants.find((q) => q.quant === "q8_0");

  if (v3q8) {
    const { them } = sameFileTrio(v3q8.runs);

    out.push({
      id: "gguf-transcribe-v3-q8",
      label: "transcribe.cpp · Parakeet v3",
      shortModel: "Parakeet v3",
      runtime: "transcribe.cpp",
      version: "Hex 3.2.0",
      precision: "GGUF Q8_0 (AVX2)",
      device: "cpu",
      scope: "same-file",
      date: sameFileDate,
      isTrit: false,
      ms: them.clean_ms,
      p95: null,
      speed: them.speed,
      wer: them.wer ?? them.clean_wer,
      ram: them.run_ws_mb,
      ramUnit: "MB",
    });
  }

  return out;
}

/** Lower-left Pareto frontier (faster AND lower WER) over a point set. */
export function paretoFrontier(points: ScatterPoint[]): ScatterPoint[] {
  const sorted = [...points].sort((a, b) => a.ms - b.ms || a.wer - b.wer);
  const front: ScatterPoint[] = [];
  let bestWer = Infinity;

  for (const p of sorted) {
    if (p.wer < bestWer) {
      front.push(p);
      bestWer = p.wer;
    }
  }

  return front;
}

export interface CardBar {
  engine: string;
  precision: string;
  isTrit: boolean;
  isDefault: boolean;
  ms: number;
  speed: number | null;
  wer: number;
  ram: number | null;
  ramUnit: "MiB" | "MB" | "";
}

export interface ModelCard {
  id: string;
  model: string;
  device: EngineDevice;
  scope: EngineScope;
  date: string;
  subtitle: string;
  unitSpeed: "×" | "/s";
  speedup: number;
  bars: CardBar[];
}

const shortEngine = (name: string) =>
  name
    .replace("Transformers (PyTorch), weights expanded", "Transformers")
    .replace("Transformers (PyTorch)", "Transformers")
    .replace("OpenAI Whisper (PyTorch)", "OAI Whisper")
    .replace("Photon (Kestrel, PyTorch)", "Photon")
    .replace("faster-whisper (CTranslate2)", "faster-whisper")
    .replace("transcribe.cpp (Hex 3.2.0 build)", "transcribe.cpp")
    .replace("ONNX Runtime", "ONNX RT");

const shortPrecision = (p: string) =>
  p
    .replace(/^auto \((.+)\)(.*)$/, "$1$2")
    .replace(" (no beam search)", "")
    .replace("int8/int4 (community)", "int8/int4*")
    .replace("dense fallback", "dense");

const cardSpeedup = (bars: CardBar[]) => {
  const mine = bars.find((b) => b.isTrit && b.isDefault) ?? bars.find((b) => b.isTrit);
  const rivals = bars.filter((b) => !b.isTrit);

  if (!mine || !rivals.length) return 1;

  const fastestRival = Math.min(...rivals.map((r) => r.ms));

  return fastestRival / mine.ms;
};

export function buildModelCards(): ModelCard[] {
  const cards: ModelCard[] = [];

  // 1. Latest CPU & CUDA (one card for each model and device, 3 rotated rounds)
  for (const device of activeDevices) {
    for (const model of modelsForDevice(device)) {
      const rows = results(model, "all", device);

      const bars: CardBar[] = rows.map((r) => ({
        engine: shortEngine(r.runtime),
        precision: shortPrecision(r.precision),
        isTrit: r.runtime === "Trit",
        isDefault: r.runtime === "Trit" && !r.precision.endsWith("greedy"),
        ms: r.p50,
        speed: r.speed,
        wer: r.wer,
        ram: r.peak,
        ramUnit: "MiB",
      }));

      cards.push({
        id: `latest-${device}-${model.toLowerCase().replaceAll(/[^a-z0-9]+/g, "-")}`,
        model,
        device,
        scope: "latest",
        date: latestDate,
        subtitle: `Latest ${tritVersion} · ${rows[0]!.clips} clips · ${latestDate}`,
        unitSpeed: "×",
        speedup: cardSpeedup(bars),
        bars,
      });
    }
  }

  // 2. Same-file GGUF vs transcribe.cpp (4 Parakeet Q8_0 cards)
  for (const m of sameFileModels) {
    const q8 = m.quants.find((q) => q.quant === "q8_0");

    if (!q8) continue;

    const { trit, avx2, them } = sameFileTrio(q8.runs);

    const bars: CardBar[] = [
      {
        engine: "Trit",
        precision: "Q8_0 · AVX-512",
        isTrit: true,
        isDefault: true,
        ms: trit.clean_ms,
        speed: trit.speed,
        wer: trit.wer ?? trit.clean_wer,
        ram: trit.run_ws_mb,
        ramUnit: "MB",
      },
      {
        engine: "Trit",
        precision: "Q8_0 · AVX2",
        isTrit: true,
        isDefault: false,
        ms: avx2.clean_ms,
        speed: avx2.speed,
        wer: avx2.wer ?? avx2.clean_wer,
        ram: avx2.run_ws_mb,
        ramUnit: "MB",
      },
      {
        engine: "transcribe.cpp",
        precision: "Q8_0 · AVX2",
        isTrit: false,
        isDefault: false,
        ms: them.clean_ms,
        speed: them.speed,
        wer: them.wer ?? them.clean_wer,
        ram: them.run_ws_mb,
        ramUnit: "MB",
      },
    ];

    cards.push({
      id: `gguf-${m.model}`,
      model: `${m.name.replace("Parakeet Unified English 0.6B (RNNT)", "Parakeet Unified EN 0.6B")} (GGUF Q8_0)`,
      device: "cpu",
      scope: "same-file",
      date: sameFileDate,
      subtitle: `Same-file parity · ${(them.clean_ms / avx2.clean_ms).toFixed(1)}× same-ISA AVX2 · ${sameFileDate}`,
      unitSpeed: "×",
      speedup: cardSpeedup(bars),
      bars,
    });
  }

  // 3. Archive CPU (6 speech models + S1-mini cleanup, incl. Redux, PyTorch, Photon, OAI Whisper, llama.cpp)
  for (const bench of benches) {
    const picked = bench.runs.filter((r) => {
      if (r.default) return true;

      if (r.runtime === "Trit") return false;

      if (
        r.runtime.startsWith("Transformers") ||
        r.runtime.startsWith("OpenAI") ||
        r.runtime.startsWith("faster-whisper") ||
        r.runtime.startsWith("whisper.cpp")
      ) {
        return !r.precision.includes("greedy");
      }

      return true;
    });

    const bars: CardBar[] = picked.map((r) => ({
      engine: shortEngine(r.runtime),
      precision: shortPrecision(r.precision),
      isTrit: r.runtime === "Trit",
      isDefault: r.default,
      ms: r.ms,
      speed: r.speed,
      wer: r.all,
      ram: r.run_mb,
      ramUnit: "MB",
    }));

    cards.push({
      id: `arch-${bench.model}`,
      model: bench.name.replace(", 1.58-bit (TDT's model)", ""),
      device: "cpu",
      scope: "archive",
      date: benchDate,
      subtitle: `Archive CPU · 456 clips · ${benchDate}`,
      unitSpeed: "×",
      speedup: cardSpeedup(bars),
      bars,
    });
  }

  const cleanupPicked = cleanup.filter((r) => r.default || r.runtime !== "Trit");

  if (cleanupPicked.length) {
    const bars: CardBar[] = cleanupPicked.map((r) => ({
      engine: shortEngine(r.runtime),
      precision: shortPrecision(r.precision),
      isTrit: r.runtime === "Trit",
      isDefault: r.default,
      ms: r.ms,
      speed: Number((1000 / r.ms).toFixed(1)),
      wer: r.wer,
      ram: null,
      ramUnit: "",
    }));

    cards.push({
      id: "arch-s1-mini",
      model: "S1-mini cleanup (62 cases)",
      device: "cpu",
      scope: "archive",
      date: benchDate,
      subtitle: `Archive CPU · transcript cleanup · ${benchDate}`,
      unitSpeed: "/s",
      speedup: cardSpeedup(bars),
      bars,
    });
  }

  return cards;
}

export const allModelCards = buildModelCards();


