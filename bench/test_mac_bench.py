import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import mac_bench


class MacBenchTest(unittest.TestCase):
    def test_metal_fallback_message(self):
        self.assertTrue(mac_bench.gpu_fallback("GPU failed (timeout). This call uses the CPU."))
        self.assertFalse(mac_bench.gpu_fallback("Metal 4 kernel failed, falling back to Metal 3"))

    @staticmethod
    def recordings():
        def run(ms):
            return [dict(clip="a", hyp="one", errors=0, ms=ms, cpu=2 * ms, corpus_sha256="same",
                         audio_s=11, left_gpu=[]), dict(clip="b", hyp="two", errors=1, ms=200, cpu=400)]

        return {"A": [run(800), run(1000)], "B": [run(600), run(760)]}

    def test_either_or_both_sides_falling_back_invalidates_timing(self):
        for sides in ("A", "B", "AB"):
            with self.subTest(sides=sides):
                runs = self.recordings()
                for side in sides:
                    runs[side][1][0]["left_gpu"] = ["fallback"]
                with self.assertRaisesRegex(ValueError, "GPU fallback"):
                    mac_bench.validate_outputs(runs)

    def test_reports_throughput_instead_of_latency_change(self):
        with patch.object(mac_bench, "paired_latency", return_value=(0.8, 0.001)):
            row = mac_bench.paired_speed(self.recordings(), "same")
        self.assertAlmostEqual(row["before_xrt"], 10.0)
        self.assertAlmostEqual(row["after_xrt"], 12.5)
        self.assertAlmostEqual(row["change_pct"], 25)
        self.assertEqual(row["process_cpu_s"], {"before": [2.0, 2.4], "after": [1.6, 1.92]})
        self.assertAlmostEqual(row["process_cpu_pct"], -20)
        self.assertEqual(row["verdict"], "faster")
        with patch.object(mac_bench, "paired_latency", return_value=(0.8, 0.08)):
            self.assertEqual(mac_bench.paired_speed(self.recordings(), "same")["verdict"], "inconclusive")
        with patch.object(mac_bench, "paired_latency", return_value=(0.995, 0.001)):
            self.assertEqual(mac_bench.paired_speed(self.recordings(), "same")["verdict"], "inconclusive")

    def test_comparison_rejects_mismatched_runs(self):
        for key, value in (("clip", "other"), ("hyp", "One"), ("errors", 1), ("ms", float("nan")),
                           ("cpu", float("nan")), ("cpu", -1),
                           ("corpus_sha256", "different"), ("audio_s", 1), ("left_gpu", ["fallback"])):
            with self.subTest(key=key):
                runs = self.recordings()
                runs["B"][1][0][key] = value
                with self.assertRaises(ValueError):
                    mac_bench.paired_speed(runs, "same")
        runs = self.recordings()
        with self.assertRaisesRegex(ValueError, "even"):
            mac_bench.paired_speed({k: v[:1] for k, v in runs.items()}, "same")

    def test_aggregate_distinguishes_equal_weight_from_sequential_work(self):
        rows = [dict(before_xrt=x, after_xrt=2*x, audio_s=12, wall_s=dict(before=[12/x], after=[6/x]))
                for x in (1, 4)]
        overall = mac_bench.overall(rows)
        self.assertAlmostEqual(overall["geometric_mean_xrt"]["before"], 2.0)
        self.assertAlmostEqual(overall["sequential_xrt"]["before"], 1.6)
        self.assertAlmostEqual(overall["sequential_xrt"]["change_pct"], 100.0)

    def test_mac_panel_preserves_both_recordings_with_the_same_name(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(mac_bench, "CLIPS", Path(folder)), \
                patch.object(mac_bench, "COUNTS", {"tech": 2, "tts16": 2}):
            for name, lengths in (("tech", [5, 3]), ("tts16", [3, 7])):
                root = Path(folder) / name
                root.mkdir()
                for number, frames in enumerate(lengths):
                    with wave.open(str(root / f"clip-{number}.wav"), "wb") as output:
                        output.setparams((1, 2, 16000, frames, "NONE", ""))
                        output.writeframes(bytes(2 * frames))
            selected = mac_bench.panel(4)
            self.assertEqual([p.relative_to(folder).as_posix() for p in selected], [
                "tech/clip-1.wav", "tts16/clip-0.wav", "tech/clip-0.wav", "tts16/clip-1.wav"])
            self.assertEqual(mac_bench.panel(2), selected[1::2])
            with self.assertRaises(ValueError):
                mac_bench.panel(5)
            selected[0].unlink()
            with self.assertRaises(ValueError):
                mac_bench.panel(2)
