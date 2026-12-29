"""Check the built website against the benchmark inputs before deployment."""
import hashlib
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "site/dist"
# Only this exact historical draft predates machine capture and --publish.
ARCHIVE = "7668c42247490a2593bb8fde83ab81f76e6a092953fd7c2d95aa7f94f50c4c3e"
LEGACY_SPEECH = "442d056fb172c3b3da61ba5f343c83e9651037b6a711eafc623beb24262d4f77"
FIELDS = "cpu cores logical ram_gib ram_speed storage gpu vram_mib driver os windows architecture power_plan"


def check(source, download, page):
    raw = (ROOT / "bench" / source).read_text(encoding="utf8")
    data = json.loads(raw)
    if re.search(r"(?i)(?:[a-z]:[\\/]+users|/users|/home)[\\/]+", raw):
        raise SystemExit(f"{source}: remove personal home paths before publication")
    if hashlib.sha256(raw.encode()).hexdigest() == ARCHIVE:
        if json.loads((DIST / download).read_text(encoding="utf8")) != {"publication": "withheld"}:
            raise SystemExit("Do not serve draft measurements")
        for route in ("workloads", "compare"):
            if "Engine comparison pending" not in (DIST / route / "index.html").read_text(encoding="utf8"):
                raise SystemExit(f"Withhold draft rankings on /{route}")
        return
    if json.loads((DIST / download).read_text(encoding="utf8")) != data:
        raise SystemExit(f"{download} differs from {source}")
    rendered = html.unescape((DIST / page / "index.html").read_text(encoding="utf8"))
    if download not in rendered:
        raise SystemExit(f"{page} must link to {download}")
    for field in FIELDS.split():
        value = data["machine"].get(field)
        if not value or str(value) not in rendered:
            raise SystemExit(f"{source}: capture {field} and display it on /{page}")
    if source == "arena-report.json":
        if data.get("publication") != "verified":
            raise SystemExit("Generate the comparison with arena_report.py --publish")
        return
    if source != "arena-english.json":
        return
    if hashlib.sha256(raw.encode()).hexdigest() != LEGACY_SPEECH and data.get("provenance") != "Captured at measurement time.":
        raise SystemExit("Capture the host at measurement time for every new desktop audit")
    for key in ("date", "tdt", "trit", "build", "cpu_cores", "provenance"):
        if not data.get(key) or str(data[key]) not in rendered:
            raise SystemExit(f"Missing {key} on /{page}")
    guide = (ROOT / "benchmarking.md").read_text(encoding="utf8")
    table = guide.partition("| TDT ID | Model |")[2].partition("\n\n")[0]
    ids = re.findall(r"^\| `([^`]+)` \|", table, re.M)
    if sorted(ids) != sorted({row["model"] for row in data["results"]}):
        raise SystemExit("Match the website model list in benchmarking.md to the desktop audit")


if __name__ == "__main__":
    pages = {
        "arena-english.json": ("speech.json", "benchmarks"),
        "arena-report.json": ("benchmarks.json", "workloads"),
    }
    for path in (ROOT / "bench").glob("arena-*.json"):
        if path.name not in pages:
            raise SystemExit(f"Add a website page and download for {path.name}")
    for source, (download, page) in pages.items():
        check(source, download, page)
    print("Benchmark downloads, machine details and model list match")
