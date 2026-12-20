import { readRepo } from "./repo";

export const subsets = {
  all: "All clips",
  clean: "LibriSpeech clean",
  other: "LibriSpeech other",
  tech: "Technical speech",
  tts16: "Synthetic speech",
};

type SetId = keyof typeof subsets;

type Measurement = { p50: number; p95: number; speed: number; wer: number; errors: number; changed: number };

type Round = { date: string; sets: Record<SetId, Measurement>; peak: number; load_s?: number };

export const devices = ["cpu", "cuda"] as const;

type Device = typeof devices[number];

type Run = { runtime: string; version: string; url: string; model: string; device: Device; precision: string; rounds: Round[] };

type Dataset = {
  host: { os: string; cpu: string; cuda: string };
  corpus: Record<SetId, { clips: number; words: number; audio_s: number }>;
  runs: Run[];
};

export const comparison: Dataset = JSON.parse(readRepo("bench/comparison.json"));

export const setIds: SetId[] = ["all", "clean", "other", "tech", "tts16"];

export const models = [...new Set(comparison.runs.map((r) => r.model))];

export const runtimes = [...new Set(comparison.runs.map((r) => r.runtime))];

export const activeDevices = devices.filter((d) => comparison.runs.some((r) => r.device === d));

export const modelsForDevice = (device: Device) =>
  models.filter((model) => comparison.runs.some((r) => r.device === device && r.model === model));

export const runtimesForDevice = (device: Device) =>
  [...new Set(comparison.runs.filter((r) => r.device === device).map((r) => r.runtime))];

export const measured = comparison.runs.flatMap((r) => r.rounds.map((x) => x.date)).sort().at(-1);

export function results(model: string, set: SetId, device: Device = "cpu") {
  return comparison.runs.filter((r) => r.model === model && r.device === device).map((r) => {
    if (r.rounds.length !== 3) throw new Error("Expected three rounds for " + r.runtime);

    const values = (key: keyof Measurement | "peak" | "load_s") =>
      r.rounds.map((x) => key === "peak" ? x.peak : key === "load_s" ? (x.load_s ?? 0) : x.sets[set][key]);

    const mid = (key: keyof Measurement | "peak" | "load_s") => values(key).sort((a, b) => a - b)[1]!;

    return {
      ...r, p50: mid("p50"), p95: mid("p95"), speed: mid("speed"), peak: mid("peak"),
      wer: mid("wer"), errors: mid("errors"), load_s: mid("load_s"), times: values("p50"),
    };
  }).sort((a, b) => a.p50 - b.p50);
}

/** How many (device, model, metric) combinations Trit's default wins or ties against competitors. */
export function tritScorecard() {
  const keys = ["p50", "p95", "wer", "speed", "peak"] as const;
  let wins = 0;
  let total = 0;

  for (const device of activeDevices) {
    for (const model of modelsForDevice(device)) {
      const rows = results(model, "all", device);
      const mine = rows.find((r) => r.runtime === "Trit" && !r.precision.endsWith("greedy")) ?? rows.find((r) => r.runtime === "Trit");
      const others = rows.filter((r) => r.runtime !== "Trit");

      if (!mine || !others.length) continue;

      for (const k of keys) {
        total++;
        const bestOther = k === "speed" ? Math.max(...others.map((r) => r[k])) : Math.min(...others.map((r) => r[k]));
        const beat = k === "speed" ? mine[k] >= bestOther : mine[k] <= bestOther;

        if (beat) wins++;
      }
    }
  }

  return { wins, total };
}

export const tritResults = modelsForDevice("cpu").map((model) => {
  const rows = results(model, "all", "cpu");

  return rows.find((r) => r.runtime === "Trit" && !r.precision.endsWith("greedy")) ?? rows.find((r) => r.runtime === "Trit")!;
});
