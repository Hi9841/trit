import { readRepo } from "../lib/repo";

export function GET() {
  return new Response(readRepo("bench/comparison.json"), {
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
}
