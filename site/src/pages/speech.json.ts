import { readRepo } from "../lib/repo";

export function GET() {
  return new Response(readRepo("bench/arena-english.json"), {
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
}
