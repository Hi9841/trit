"""The rules of the benchmark: for each of the ten points one change that brings the old fault back and must be
found, and the parts that change what a number means. usage: python bench/test_arena.py"""
import copy
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np

import arena
import arena_report as report
from arena_engines import Engine, groups, in_batches, in_threads, pieces

CELLS = {("trit", "m"): SimpleNamespace(threads=True, beams=(1, 5)), ("other", "m"): SimpleNamespace(threads=True, beams=(1,)), ("third", "m"): None}
MODELS = {"m": ("Model",)}
SUPPORT = {f"{e}/m/{d}": {"state": "runs"} for e in ("trit", "other") for d in ("cpu", "cuda")} | {
    f"third/m/{d}": {"state": "unsupported", "why": "not in its list", "source": "https://example.com", "version": "1.0"} for d in ("cpu", "cuda")}


def row(engine, device, case, **more):
    memory = {"private": 1, "mapped": 1} | ({"video": 1, "shared": 0} if device != "cpu" else {})
    cost = {"wall": 1.0, "cpu": 2.0, "threads": more.get("threads", 16), "others": 0} | ({"joules": 5.0} if device != "cpu" else {})
    return {"engine": engine, "model": "m", "device": device, "case": case, "threads": 16, "callers": 1, "beam": 1, "round": 0, "sets": ["x"],
            "clips": ["c"] * 456, "audio_s": 60, "rounds": [] if case == "start" else [cost], "memory_peak": memory, "memory_after": memory, "load_s": 1.0,
            "first_s": 0.1, "version": "1", "settings": "", "file": "f", "precision": "Q8_0", "day": "2026-12-25", "loud": 0,
            "trit": {"sha256": "a", "commit": "b"} if engine == "trit" else None} | more


def whole():
    rows = []
    for device in ("cpu", "cuda"):
        for engine, beams in (("trit", (1, 5)), ("other", (1,))):
            for beam in beams:
                rows += [row(engine, device, "clips", beam=beam, round=i) for i in range(3)]
                rows += [row(engine, device, "clips", beam=beam, control=True)] if engine == "trit" else []
            rows += [row(engine, device, case) for case in ("long", "words", "folder")]
            rows += [row(engine, device, "callers", callers=n) for n in (1, 4, 16)] + [row(engine, device, "start", cold=c) for c in (True, False)]
            rows += [row(engine, device, "files", sets=[r], resampler="its own") for r in ("48000", "44100")]
            rows += [row(engine, "cpu", "clips", threads=n, clips=["c"] * 46) for n in (1, 4, 8)] if device == "cpu" else []
    return rows


class Rules(unittest.TestCase):
    def found(self, change=lambda rows, support: None):
        rows, support = whole(), copy.deepcopy(SUPPORT)
        rows = change(rows, support) or rows
        return {point for point, _ in report.faults(rows, support, CELLS, ("trit", "other", "third"), MODELS)}

    def each(self, change, **want):
        def go(rows, support):
            for r in rows:
                if all(r[k] == v for k, v in want.items()):
                    change(r)
        return go

    def without(self, **want):
        return lambda rows, support: [r for r in rows if not all(r.get(k) == v for k, v in want.items())]

    def test_a_whole_result_has_no_fault(self):
        self.assertEqual(self.found(), set())

    def test_0_every_cell_has_a_state_with_its_reason(self):
        self.assertIn(0, self.found(lambda rows, support: support.pop("third/m/cpu") and None))
        self.assertIn(0, self.found(lambda rows, support: support["third/m/cpu"].pop("source") and None))

    def test_1_the_cost(self):
        self.assertIn(1, self.found(self.each(lambda r: r["rounds"][0].update(cpu=0), engine="other", case="clips")))
        self.assertIn(1, self.found(self.each(lambda r: r["rounds"][0].pop("joules"), device="cuda", case="folder")))

    def test_2_fewer_threads(self):
        self.assertIn(2, self.found(self.without(engine="other", threads=4)))

    def test_3_an_engine_that_takes_more_threads_than_the_others(self):
        self.assertIn(3, self.found(self.each(lambda r: r["rounds"][0].update(threads=32), engine="other", device="cpu", case="clips", threads=8)))

    def test_3_the_thread_table_uses_the_same_clips(self):
        many = row("other", "cpu", "clips", clips=["a", "b"], seconds=[10, 10], waits=[1, 9])
        few = row("other", "cpu", "clips", threads=4, clips=["a"], seconds=[10], waits=[2])
        self.assertEqual(report.threads_table([many, few], "m"), {"other": {4: 5.0, 16: 10.0}})

    def test_4_the_memory(self):
        self.assertIn(4, self.found(self.each(lambda r: r["memory_peak"].pop("video"), device="cuda", engine="other", case="long")))
        self.assertIn(4, self.found(self.each(lambda r: r["memory_after"].pop("mapped"), device="cpu", engine="trit", case="long")))

    def test_5_only_short_clips(self):
        for missing in ({"case": "folder", "engine": "other"}, {"case": "callers", "callers": 16}, {"case": "long", "device": "cpu"}):
            self.assertIn(5, self.found(self.without(**missing)))

    def test_6_no_cold_load(self):
        self.assertIn(6, self.found(self.without(case="start", cold=True, engine="other")))

    def test_7_no_file_or_two_searches_in_one_table(self):
        self.assertIn(7, self.found(self.each(lambda r: r.update(file=""), engine="other", case="clips")))
        done = report.tables(whole(), SUPPORT, SimpleNamespace(of=lambda r: {}), MODELS, ("trit", "other", "third"))
        for place, table in done.items():
            self.assertEqual({x["beam"] for x in table.values() if "state" not in x}, {place[5]})
            self.assertEqual({x["threads"] for x in table.values() if "state" not in x}, {place[3]})
            self.assertEqual(set(table), {"trit", "other", "third"})  # no engine is left out

    def test_8_two_days_two_builds_or_no_control(self):
        self.assertIn(8, self.found(self.each(lambda r: r.update(day="2026-12-23"), engine="other")))
        self.assertIn(8, self.found(self.each(lambda r: r.update(trit={"sha256": "z", "commit": "y"}), engine="trit", case="folder")))
        self.assertIn(8, self.found(self.without(control=True, device="cpu")))
        self.assertIn(8, self.found(self.each(lambda r: r.get("control") and r["rounds"][0].update(wall=1.1), engine="trit", case="clips")))
        self.assertIn(8, self.found(self.each(lambda r: r.update(loud=30), engine="other", case="long")))
        self.assertIn(8, self.found(self.each(lambda r: r.update(void=["01:49:25 event 153"], error="reset"), engine="other", case="folder")))

    def test_9_a_part_of_the_clips(self):
        self.assertIn(9, self.found(self.each(lambda r: r.update(clips=["c"] * 92), engine="other", case="clips", threads=16)))
        self.assertIn(9, self.found(self.without(engine="other", case="clips", round=2)))

    def test_10_only_audio_in_memory(self):
        self.assertIn(10, self.found(lambda rows, support: [r for r in rows if r["sets"] != ["44100"]]))
        self.assertIn(10, self.found(self.each(lambda r: r.pop("resampler"), engine="other", case="files")))


class Parts(unittest.TestCase):
    clips = [np.zeros(n, np.float32) for n in (5, 1, 9, 3, 7)]

    def test_a_batch_gives_each_clip_its_own_text(self):
        for many in (in_batches(lambda clips: [str(len(x)) for x in clips], 2), in_threads(lambda x: str(len(x)), 3)):
            self.assertEqual(many(self.clips), ["5", "1", "9", "3", "7"])
        self.assertEqual(groups(self.clips, 2), [[2, 4], [0, 3], [1]])

    def test_no_speech_is_lost_between_the_pieces(self):
        seconds = [(0, 10), (11, 25), (26, 40), (41, 70)]
        cut = pieces(np.arange(16000 * 80), seconds)
        self.assertEqual([len(p) / 16000 for p in cut], [25, 14, 29])
        kept = np.concatenate(cut)
        for start, end in seconds:
            self.assertTrue(np.isin([start * 16000, end * 16000 - 1], kept).all())

    def test_the_statistics(self):
        self.assertAlmostEqual(report.sign_test(5, 15), 0.0414, 4)  # the binomial table, two sides
        self.assertEqual((report.sign_test(5, 5), report.sign_test(0, 0)), (1.0, 1.0))
        waits = [i / 1000 for i in range(20, 0, -1)]
        self.assertEqual((report.late(waits, 50), report.late(waits, 95), report.late(waits[:1], 95)), (10, 19, 20))

    def test_callers_work_at_the_same_time_and_miss_no_clip(self):
        most, now, lock = [0], [0], threading.Lock()

        def one(samples):
            with lock:
                now[0] += 1
                most[0] = max(most[0], now[0])
            time.sleep(0.01)
            with lock:
                now[0] -= 1
            return str(len(samples))

        result = arena.at_once(Engine(one, "1"), self.clips * 4, 4, self.clips[0], 5)
        self.assertEqual(result["texts"], ["5", "1", "9", "3", "7"] * 4)
        self.assertEqual((most[0], len(result["waits"])), (4, 20))
        with self.assertRaisesRegex(RuntimeError, "no"):
            arena.at_once(Engine(lambda x: int("no"), "1"), self.clips, 2, self.clips[0], 5)


if __name__ == "__main__":
    unittest.main()
