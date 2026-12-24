"""Run with uv run --no-project python -m unittest discover -s bench -p test_comparison.py."""
import json
import tempfile
import unittest
from pathlib import Path

from comparison_report import COUNTS, report, source, summarize


class ComparisonTest(unittest.TestCase):
    def test_percentiles_and_rates(self):
        clips = [dict(ms=i, errors=int(i == 1), hyp="" if i == 1 else "hello") for i in range(1, 21)]
        row = dict(clips=20, errors=1, words=50, audio_s=21, busy_s=.21)
        result = summarize(row, clips)
        self.assertEqual((result["p50"], result["p95"]), (10.5, 19))
        self.assertEqual((result["wer"], result["speed"], result["empty"]), (2, 100, 1))
        clips[0]["ms"] = float("nan")
        with self.assertRaisesRegex(ValueError, "latency"):
            summarize(row, clips)

    def test_the_page_of_a_version(self):
        self.assertEqual(source("a/b", "0.29.0"), "https://github.com/a/b/releases/tag/v0.29.0")
        self.assertEqual(source("a/b", "main d27f56a"), "https://github.com/a/b/commit/d27f56a")

    def test_round_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "versions.json").write_text(json.dumps({
                "sherpa-onnx": "2.0.4", "faster-whisper": "1.2.1", "ctranslate2": "4.9.4",
                "onnxruntime": "1.32.0", "onnx-asr": "0.13.0", "whisper-normalizer": "0.1.12",
            }))
            sets = [dict(set=k, clips=n, words=n, errors=0, audio_s=n, busy_s=n / 100)
                    for k, n in COUNTS.items()]
            row = dict(engine="example", runtime="Trit", precision="auto", model_name="Example",
                       device="cpu", date="2026-12-19", load_s=.1, peak_mb=1, sets=sets)
            for n in range(1, 4):
                folder = root / str(n)
                folder.mkdir()
                results = folder / "results.jsonl"
                results.write_text(json.dumps(row) + "\n")
                clips = [dict(set=k, clip=i, ms=10, ref="hello", hyp="hello", errors=0)
                         for k, total in COUNTS.items() for i in range(total)]
                if n == 2:
                    clips[0]["hyp"] = "Hello!"
                log = folder / "example.transcripts.jsonl"
                log.write_text("".join(json.dumps(c) + "\n" for c in clips))
            refs = {}
            data = report(root, ["example"], "cpu", refs)
            rounds = data["runs"][0]["rounds"]
            self.assertEqual([r["sets"]["all"]["changed"] for r in rounds], [0, 1, 0])
            self.assertEqual(rounds[1]["sets"]["other"]["changed"], 0)
            self.assertEqual(data["corpus"]["all"]["clips"], 456)
            old = json.loads(results.read_text())
            newer = root / "newer"
            newer.mkdir()
            (newer / "versions.json").write_text((root / "versions.json").read_text())
            for n in range(1, 4):
                (newer / str(n)).mkdir()
                (newer / str(n) / "results.jsonl").write_text(json.dumps({**old, "date": "2026-12-22"}) + "\n")
                (newer / str(n) / "example.transcripts.jsonl").write_text(log.read_text())
            both = report([root, newer], ["example"], "cpu", {})
            self.assertEqual({r["date"] for r in both["runs"][0]["rounds"]}, {"2026-12-22"})
            with self.assertRaisesRegex(ValueError, "clip sets"):
                report(root, ["example"], "cpu", refs, lambda name: 5)
            with self.assertRaisesRegex(ValueError, "Expected cuda"):
                report(root, ["example"], "cuda", {})
            log.write_text(log.read_text().replace("hello", "bye", 1))
            with self.assertRaisesRegex(ValueError, "Reference mismatch"):
                report(root, ["example"], "cpu", {})
            results.write_text(results.read_text() * 2)
            with self.assertRaisesRegex(ValueError, "duplicate results"):
                report(root, ["example"], "cpu", {})
