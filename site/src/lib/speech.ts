import results from "../../../bench/arena-english.json";

// Pin the measured versions independently of future releases.
export const measured = { tdt: "0.9.43", trit: "0.30.6" };

// Published Open ASR order. Local tables sort by measured throughput.
export const models = [
  { id: "cohere-transcribe-2-q8", name: "Cohere Transcribe 2.0", size: "2B", global: 4.97 },
  { id: "cohere-transcribe-2.0-nano", name: "Cohere Transcribe 2.0 Nano", size: "", global: 5.77 },
  { id: "parakeet-tdt-0.6b-v3", name: "Parakeet TDT v3", size: "0.6B", global: 7.04 },
  { id: "whisper-large-v3-turbo", name: "Whisper large-v3-turbo", size: "", global: 8.75 },
  { id: "parakeet-unified-en", name: "Parakeet Unified English", size: "0.6B", global: null },
];

export const devices = [
  { id: "cuda", name: "CUDA", hardware: "NVIDIA GeForce RTX 4090" },
  { id: "cpu", name: "CPU", hardware: "AMD Ryzen 9 7950X3D · 8 cores" },
];

export const sets = [
  { id: "clean", name: "Clean", description: "LibriSpeech test-clean · 200 clips" },
  { id: "other", name: "Hard", description: "LibriSpeech test-other · 200 clips" },
  { id: "tech", name: "Developer", description: "Technical dictation · 40 synthesized sentences" },
];

// The desktop audit pairs each decode with its formatted version. Recompute
// rates from counts so partial runs or inverted RTF values fail the build.
if (results.length !== devices.length * sets.length * models.length) {
  throw new Error("Expected one measurement per device, speech set and model");
}

for (const row of results) {
  const elapsed = row.raw_s + row.clips * (row.check_us + row.format_us) / 1e6;

  if (row.clips !== (row.subset === "tech" ? 40 : 200) ||
      Math.abs(row.wer_on - 100 * row.errors_on / row.words) > 0.001 ||
      Math.abs(row.rtfx_on - row.audio_s / elapsed) > 0.02 ||
      row.p95_ms < row.median_ms) {
    throw new Error(`Invalid measurement for ${row.model} on ${row.backend} / ${row.subset}`);
  }
}

export const dictionaryCost = Math.max(...results.map(r => r.cost_pct));
export const worseClips = results.reduce((sum, r) => sum + r.worse, 0);

export const speed = (value: number) =>
  value.toLocaleString("en-US", { maximumFractionDigits: value < 100 ? 1 : 0 }) + "×";

export function scores(device: string, set: string) {
  return models.map((model) => {
    const result = results.find((r) => r.model === model.id && r.backend === device && r.subset === set);

    if (!result) throw new Error(`Missing result for ${model.id} on ${device} / ${set}`);

    return { ...model, ...result };
  }).sort((a, b) => b.rtfx_on - a.rtfx_on);
}
