// The Trit v0.30.0 cross-engine benchmark report, read from bench/arena-report.json
// at build time. Every engine and model comes from one locked run.
import { readRepo } from "./repo";

export type Device = "cuda" | "cpu";

export type Scenario = "clips" | "words" | "long" | "folder" | "callers" | "files" | "threads" | "start";

export interface MemorySnap {
  private?: number;
  mapped?: number;
  video?: number;
  shared?: number;
}

export interface EngineResult {
  state?: "unsupported" | "failed" | "not measured";
  why?: string;
  source?: string;
  version?: string;
  settings?: string;
  file?: string;
  precision?: string;
  note?: string;
  resampler?: string;
  wall_s?: number;
  low_s?: number;
  high_s?: number;
  rounds?: number;
  unstable?: boolean;
  first_call_s?: number;
  after_pause_s?: number;
  memory_peak?: MemorySnap;
  memory_after?: MemorySnap;
  gpu_mhz?: number[];
  gpu_memory_mhz?: number[];
  speed?: number;
  cpu_s_per_minute?: number;
  busy_cores?: number;
  threads_worked?: number;
  other_programs_percent?: number;
  changed_texts?: number;
  joules_per_minute?: number;
  p50_ms?: number;
  p95_ms?: number;
  errors?: number;
  words?: number;
  wer?: number;
  empty_texts?: number;
  clips_better_than_trit?: number;
  clips_worse_than_trit?: number;
  sign_test?: number;
  place?: number;
}

export interface ArenaTable {
  suite: number;
  model: string;
  device: Device;
  beam: number;
  case: Scenario;
  threads: number;
  callers: number;
  extra: string;
  order: string[];
  engines: { [engine: string]: EngineResult };
}

export interface ArenaReport {
  publication?: string;
  machine: {
    cores?: number;
    logical?: number;
    ram_gib?: number;
    ram_speed?: string;
    storage?: string;
    vram_mib?: string;
    architecture?: string;
    os?: string;
    cpu: string;
    cpu_mhz: number;
    windows: string;
    boot: string;
    power_plan: string;
    gpu: string;
    driver: string;
    gpu_mhz: string;
    gpu_memory_mhz: string;
    gpu_celsius: string;
    gpu_watts: string;
  };
  lock: string;
  trit_commit: string;
  days: string[];
  names: { [model: string]: string };
  tables: ArenaTable[];
  sessions_without_a_good_control: Array<{ suite: number; session: string; control: string }>;
  thrown_away: Array<{ engine: string; reason: string; runs: number }>;
}

export const arena: ArenaReport = JSON.parse(readRepo("bench/arena-report.json"));

export const published = arena.publication === "verified";

export const tritCommit = arena.trit_commit.slice(0, 7);

export const tritVersion = (() => {
  for (const t of arena.tables) {
    const v = t.engines["trit"]?.version;

    if (v) return `v${v.split(",")[0]}`;
  }

  return "v0.30.0";
})();

export const measuredDate = arena.days[arena.days.length - 1] ?? "";

export const modelIds = Object.keys(arena.names);

export const modelName = (id: string) => arena.names[id] ?? id;

export const shortModelName = (id: string) =>
  modelName(id)
    .replace("Parakeet TDT 0.6B ", "Parakeet ")
    .replace("Parakeet Unified English 0.6B", "Parakeet Unified")
    .replace("Cohere Transcribe 2.0 Nano", "Cohere Nano")
    .replace("Cohere Transcribe 2.0 (2B)", "Cohere 2B")
    .replace("Whisper large-v3-turbo", "Whisper turbo");

export const ENGINE_URLS = new Map<string, string>([
  ["trit", "https://github.com/Hi9841/trit"],
  ["transcribe.cpp", "https://github.com/handy-computer/transcribe.cpp"],
  ["whisper.cpp", "https://github.com/ggml-org/whisper.cpp"],
  ["faster-whisper", "https://github.com/SYSTRAN/faster-whisper"],
  ["whisperx", "https://github.com/m-bain/whisperX"],
  ["transformers", "https://github.com/huggingface/transformers"],
  ["nemo", "https://github.com/NVIDIA-NeMo/NeMo"],
  ["nemo-speech.cpp", "https://github.com/NVIDIA/NeMo-Speech.cpp"],
  ["parakeet.cpp", "https://github.com/mudler/parakeet.cpp"],
  ["audio.cpp", "https://github.com/0xShug0/audio.cpp"],
  ["sherpa-onnx", "https://github.com/k2-fsa/sherpa-onnx"],
  ["onnx-asr", "https://github.com/istupakov/onnx-asr"],
  ["wavo", "https://github.com/vladkens/wavo"],
]);

export const engineUrl = (engine: string) => ENGINE_URLS.get(engine) ?? "https://github.com/Hi9841/trit";

export const allEngineNames = (() => {
  const seen = new Set<string>();

  for (const t of arena.tables) {
    for (const e of t.order) seen.add(e);
  }

  return [...seen];
})();

export const rivalNames = allEngineNames.filter((e) => e !== "trit");

export const SCENARIO_LABELS = new Map<Scenario, string>([
  ["clips", "Short clips (speed)"],
  ["words", "Word errors (WER)"],
  ["long", "5-min recording"],
  ["folder", "30-clip folder"],
  ["callers", "4 concurrent callers"],
  ["files", "48 kHz mic WAV"],
  ["threads", "4-thread CPU"],
  ["start", "Cold & warm load"],
]);

export const SCENARIO_DESCRIPTIONS = new Map<Scenario, string>([
  ["words", "456 English clips on CUDA (200 on CPU) scored with whisper-normalizer 0.1.12 against LibriSpeech references."],
  ["long", "One 5-minute English recording transcribed end-to-end, testing windowing, join quality, and sustained throughput."],
  ["folder", "30 WAV clips in one folder pass; engines with native batching may batch across the folder."],
  ["callers", "Four concurrent caller threads sharing one loaded model instance on the GPU."],
  ["files", "48 kHz microphone WAV files, including resampling to each model's native 16 kHz input rate."],
  ["threads", "CPU speed constrained to 4 threads (laptop / background workstation budget)."],
  ["start", "Cold first call (including model load and warm-up) and warm call after a 5-second idle pause."],
]);

export const scenarioLabel = (s: Scenario) => SCENARIO_LABELS.get(s) ?? s;
export const scenarioDescription = (s: Scenario) => SCENARIO_DESCRIPTIONS.get(s) ?? "";

export const tablesOf = (scenario: Scenario, device?: Device) =>
  arena.tables.filter((t) => t.case === scenario && (!device || t.device === device));

/** Measured (non-error, non-unsupported) entries of a table. */
export interface MeasuredEntry {
  engine: string;
  isTrit: boolean;
  version: string;
  file: string;
  precision: string;
  wallS: number;
  lowS: number;
  highS: number;
  unstable: boolean;
  speed: number;
  p50Ms: number | null;
  p95Ms: number | null;
  wer: number | null;
  errors: number | null;
  words: number | null;
  cpuSPerMin: number | null;
  busyCores: number | null;
  threadsWorked: number | null;
  joulesPerMin: number | null;
  firstCallS: number | null;
  afterPauseS: number | null;
  privateMb: number | null;
  mappedMb: number | null;
  videoMb: number | null;
  sharedMb: number | null;
  totalRamMb: number | null;
  place: number;
  signTest: number | null;
  clipsBetter: number | null;
  clipsWorse: number | null;
  note: string;
}

export interface UnmeasuredEntry {
  engine: string;
  state: "unsupported" | "failed" | "not measured";
  why: string;
}

export function measuredEntries(t: ArenaTable): MeasuredEntry[] {
  const out: MeasuredEntry[] = [];

  for (const engine of t.order) {
    const x = t.engines[engine];

    if (!x || x.state || x.wall_s === undefined) continue;

    const privateMb = x.memory_peak?.private ?? null;
    const mappedMb = x.memory_peak?.mapped ?? null;
    const totalRamMb = privateMb !== null && mappedMb !== null ? privateMb + mappedMb : privateMb;

    out.push({
      engine,
      isTrit: engine === "trit",
      version: (x.version ?? "").split(",")[0] ?? "",
      file: x.file ?? "",
      precision: x.precision ?? "",
      wallS: x.wall_s,
      lowS: x.low_s ?? x.wall_s,
      highS: x.high_s ?? x.wall_s,
      unstable: Boolean(x.unstable),
      speed: x.speed ?? 0,
      p50Ms: x.p50_ms ?? null,
      p95Ms: x.p95_ms ?? null,
      wer: x.wer ?? null,
      errors: x.errors ?? null,
      words: x.words ?? null,
      cpuSPerMin: x.cpu_s_per_minute ?? null,
      busyCores: x.busy_cores ?? null,
      threadsWorked: x.threads_worked ?? null,
      joulesPerMin: x.joules_per_minute ?? null,
      firstCallS: x.first_call_s ?? null,
      afterPauseS: x.after_pause_s ?? null,
      privateMb,
      mappedMb,
      videoMb: x.memory_peak?.video ?? null,
      sharedMb: x.memory_peak?.shared ?? null,
      totalRamMb,
      place: x.place ?? 0,
      signTest: x.sign_test ?? null,
      clipsBetter: x.clips_better_than_trit ?? null,
      clipsWorse: x.clips_worse_than_trit ?? null,
      note: x.note ?? "",
    });
  }

  return out;
}

export function unmeasuredEntries(t: ArenaTable): UnmeasuredEntry[] {
  const out: UnmeasuredEntry[] = [];

  for (const engine of t.order) {
    const x = t.engines[engine];

    if (!x || !x.state) continue;

    out.push({
      engine,
      state: x.state,
      why: x.why ?? "",
    });
  }

  return out;
}

/** Word error rate lookup by (model, device, beam, engine) from the words tables. */
const werIndex = new Map<string, { wer: number; errors: number; words: number }>();

for (const t of tablesOf("words")) {
  for (const e of measuredEntries(t)) {
    if (e.wer !== null && e.errors !== null && e.words !== null) {
      werIndex.set(`${t.model}|${t.device}|${t.beam}|${e.engine}`, {
        wer: e.wer,
        errors: e.errors,
        words: e.words,
      });
    }
  }
}

export function werFor(model: string, device: Device, beam: number, engine: string) {
  return werIndex.get(`${model}|${device}|${beam}|${engine}`) ??
    werIndex.get(`${model}|cuda|${beam}|${engine}`) ??
    null;
}

export interface SpeedGroup {
  id: string;
  model: string;
  modelLabel: string;
  shortModel: string;
  device: Device;
  beam: number;
  searchLabel: string;
  tritSpeed: number;
  bestRivalSpeed: number;
  bestRivalEngine: string;
  speedup: number;
  entries: Array<MeasuredEntry & { werJoined: number | null; errorsJoined: number | null }>;
}

export const speedGroups: SpeedGroup[] = tablesOf("clips").map((t) => {
  const entries = measuredEntries(t).map((e) => {
    const w = werFor(t.model, t.device, t.beam, e.engine);

    return { ...e, werJoined: w?.wer ?? null, errorsJoined: w?.errors ?? null };
  });

  const trit = entries.find((e) => e.isTrit);
  const rivals = entries.filter((e) => !e.isTrit);
  const bestRival = rivals.reduce<MeasuredEntry | null>((best, r) => (!best || r.speed > best.speed ? r : best), null);
  const tritSpeed = trit?.speed ?? 0;
  const bestRivalSpeed = bestRival?.speed ?? 0;

  return {
    id: `clips-${t.device}-${t.model}-${t.beam}`,
    model: t.model,
    modelLabel: modelName(t.model),
    shortModel: shortModelName(t.model),
    device: t.device,
    beam: t.beam,
    searchLabel: t.beam === 1 ? "greedy" : `${t.beam} beams`,
    tritSpeed,
    bestRivalSpeed,
    bestRivalEngine: bestRival?.engine ?? "",
    speedup: bestRivalSpeed > 0 ? tritSpeed / bestRivalSpeed : 1,
    entries,
  };
});

export interface ScatterPoint {
  id: string;
  engine: string;
  version: string;
  isTrit: boolean;
  device: Device;
  shortModel: string;
  label: string;
  precision: string;
  speed: number;
  p50Ms: number;
  p95Ms: number | null;
  wer: number;
  ramMb: number | null;
  vramMb: number | null;
}

export function scatterPoints(device: Device): ScatterPoint[] {
  const out: ScatterPoint[] = [];

  for (const g of speedGroups) {
    if (g.device !== device) continue;

    for (const e of g.entries) {
      if (e.p50Ms === null || e.werJoined === null) continue;

      const beamTag = g.beam > 1 ? ` ${g.beam}b` : "";

      const label = e.isTrit
        ? `Trit · ${g.shortModel}${beamTag}`
        : `${e.engine} · ${g.shortModel}${beamTag}`;

      out.push({
        id: `${g.id}-${e.engine}`,
        engine: e.engine,
        version: e.version,
        isTrit: e.isTrit,
        device,
        shortModel: `${g.shortModel}${beamTag}`,
        label,
        precision: e.precision || e.file,
        speed: e.speed,
        p50Ms: e.p50Ms,
        p95Ms: e.p95Ms,
        wer: e.werJoined,
        ramMb: e.totalRamMb,
        vramMb: e.videoMb,
      });
    }
  }

  return out;
}

/** Lower-left Pareto frontier (lowest latency for each achievable WER). */
export function paretoFrontier(points: ScatterPoint[]): ScatterPoint[] {
  const sorted = [...points].sort((a, b) => a.p50Ms - b.p50Ms || a.wer - b.wer);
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

export interface RivalMatchup {
  model: string;
  modelLabel: string;
  device: Device;
  beam: number;
  tritSpeed: number;
  rivalSpeed: number;
  tritP50: number | null;
  rivalP50: number | null;
  speedup: number;
  tritWer: number | null;
  rivalWer: number | null;
  werDelta: number | null;
  tritRam: number | null;
  rivalRam: number | null;
  rivalFile: string;
  rivalPrecision: string;
}

export interface RivalSummary {
  engine: string;
  version: string;
  url: string;
  device: Device;
  featured: RivalMatchup;
  matchups: RivalMatchup[];
}

export const rivalSummaries: RivalSummary[] = (() => {
  const byKey = new Map<string, RivalSummary>();

  for (const g of speedGroups) {
    const trit = g.entries.find((e) => e.isTrit);

    if (!trit) continue;

    for (const r of g.entries) {
      if (r.isTrit) continue;

      const key = `${r.engine}|${g.device}`;
      const speedup = r.speed > 0 ? trit.speed / r.speed : 1;

      const m: RivalMatchup = {
        model: g.model,
        modelLabel: g.beam > 1 ? `${g.shortModel} (${g.beam}b)` : g.shortModel,
        device: g.device,
        beam: g.beam,
        tritSpeed: trit.speed,
        rivalSpeed: r.speed,
        tritP50: trit.p50Ms,
        rivalP50: r.p50Ms,
        speedup,
        tritWer: trit.werJoined,
        rivalWer: r.werJoined,
        werDelta: trit.werJoined !== null && r.werJoined !== null ? trit.werJoined - r.werJoined : null,
        tritRam: trit.totalRamMb,
        rivalRam: r.totalRamMb,
        rivalFile: r.file,
        rivalPrecision: r.precision,
      };

      const existing = byKey.get(key);

      if (existing) {
        existing.matchups.push(m);
      } else {
        byKey.set(key, {
          engine: r.engine,
          version: r.version,
          url: engineUrl(r.engine),
          device: g.device,
          featured: m,
          matchups: [m],
        });
      }
    }
  }

  for (const s of byKey.values()) {
    s.featured = s.matchups.find((m) => m.beam === 1 && m.model === "parakeet-v3") ??
      s.matchups.find((m) => m.beam === 1) ??
      s.matchups[0]!;
  }

  return [...byKey.values()].sort((a, b) => b.featured.speedup - a.featured.speedup);
})();

export const headlineStats = (() => {
  let shortWins = 0;
  let peakCudaShort = 0;
  let peakCpuShort = 0;
  let minSpeedup = Infinity;
  let maxSpeedup = 0;

  for (const g of speedGroups) {
    if (g.entries[0]?.isTrit) shortWins += 1;

    if (g.device === "cuda" && g.tritSpeed > peakCudaShort) peakCudaShort = g.tritSpeed;

    if (g.device === "cpu" && g.tritSpeed > peakCpuShort) peakCpuShort = g.tritSpeed;

    if (g.speedup < minSpeedup) minSpeedup = g.speedup;

    if (g.speedup > maxSpeedup) maxSpeedup = g.speedup;
  }

  let peakCudaLong = 0;

  for (const t of tablesOf("long", "cuda")) {
    const tr = t.engines["trit"];

    if (tr && !tr.state && tr.speed && tr.speed > peakCudaLong) peakCudaLong = tr.speed;
  }

  return {
    tableCount: arena.tables.length,
    modelCount: modelIds.length,
    engineCount: allEngineNames.length,
    rivalCount: rivalNames.length,
    shortWins,
    shortTotal: speedGroups.length,
    peakCudaShort,
    peakCpuShort,
    peakCudaLong,
    minSpeedup: minSpeedup === Infinity ? 1 : minSpeedup,
    maxSpeedup,
    badControls: arena.sessions_without_a_good_control.length,
    thrownRuns: arena.thrown_away.reduce((acc, x) => acc + x.runs, 0),
  };
})();

const CATALOG_TO_ARENA = new Map<string, string>([
  ["parakeet-tdt-0.6b-v3", "parakeet-v3"],
  ["parakeet-unified-en-0.6b-q8_0", "parakeet-unified"],
  ["cohere-transcribe-2.0-q8_0", "cohere-2b"],
  ["cohere-transcribe-2.0-nano-q8_0", "cohere-nano"],
  ["whisper-large-v3-turbo-q8_0", "whisper-turbo"],
  ["moonshine-base", "moonshine-base"],
]);

/** Trit v0.30.0 CPU + CUDA fact for a catalog model when it is in the 6-model benchmark. */
export function tritFactForCatalog(catalogName: string) {
  if (!published) return undefined;
  const id = CATALOG_TO_ARENA.get(catalogName);

  if (!id) return null;

  const cpu = speedGroups.find((g) => g.model === id && g.device === "cpu" && g.beam === 1)?.entries.find((e) => e.isTrit);
  const cuda = speedGroups.find((g) => g.model === id && g.device === "cuda" && g.beam === 1)?.entries.find((e) => e.isTrit);
  const wer = werFor(id, "cuda", 1, "trit");

  if (!cpu && !cuda) return null;

  return {
    cpuSpeed: cpu?.speed ?? null,
    cpuP50: cpu?.p50Ms ?? null,
    cudaSpeed: cuda?.speed ?? null,
    cudaP50: cuda?.p50Ms ?? null,
    wer: wer?.wer ?? null,
  };
}
