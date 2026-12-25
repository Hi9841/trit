// The Trit v0.30.0 cross-engine benchmark report (bench/arena-report.json),
// served as JSON for programs and agents.
import { readRepo } from "../lib/repo";

export function GET() {
  return new Response(readRepo("bench/arena-report.json"), {
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
}
