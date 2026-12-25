// The model catalog, read from site/catalog.json at build time.
// Written by `trit skill --catalog` from src/catalog.rs and the family rows;
// CI fails when it is stale.
import { readRepo } from "./repo";

export interface Model {
  name: string;
  repo: string;
  kind: string;
  /** The family as people name it (`Parakeet`, `Text to speech`). */
  family: string;
  speech_to_text: boolean;
  languages: string;
  mb: number;
  /** The one file Trit reads (a .nemo or .gguf), when it reads no Hugging Face files. */
  file: string | null;
  /** The command `trit models` prints: every file named, no glob. */
  download: string;
}

const CATALOG: { default: string; models: Model[] } = JSON.parse(readRepo("site/catalog.json"));

export const catalog = CATALOG.models;

/** The default speech model. */
export const DEFAULT_MODEL = CATALOG.default;

export const isSpeechToText = (m: Model) => m.speech_to_text;

export const languagesOf = (languages: string) =>
  languages === "en" ? "English" : /^\d+$/.test(languages) ? `${languages} languages` : languages;

/** Megabytes as the tables show them: GB with one decimal from 1000 MB. */
export const megabytes = (mb: number) => (mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${Math.round(mb)} MB`);

/** A catalog model's size on disk; the build fails when it is gone. */
export function sizeOf(name: string) {
  const model = catalog.find((m) => m.name === name);

  if (!model) throw new Error(`catalog.rs has no model "${name}"`);

  return megabytes(model.mb);
}
