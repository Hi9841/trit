"""The parts of the arena that change what a number means: which clip a text belongs to, where a
recording is cut, and which round counts. usage: python bench/test_arena.py"""
import threading
import time
import unittest

import numpy as np

import arena
import arena_report
from arena_engines import Engine, groups, in_batches, in_threads, pieces


class Arena(unittest.TestCase):
    clips = [np.zeros(n, np.float32) for n in (5, 1, 9, 3, 7)]

    def test_a_batch_gives_each_clip_its_own_text(self):
        for many in (in_batches(lambda clips: [str(len(x)) for x in clips], 2), in_threads(lambda x: str(len(x)), 3)):
            self.assertEqual(many(self.clips), ["5", "1", "9", "3", "7"])

    def test_a_batch_holds_clips_of_about_one_length(self):
        self.assertEqual(groups(self.clips, 2), [[2, 4], [0, 3], [1]])

    def test_no_speech_is_lost_between_the_pieces(self):
        seconds = [(0, 10), (11, 25), (26, 40), (41, 70)]
        cut = pieces(np.arange(16000 * 80), seconds)
        self.assertEqual([len(p) / 16000 for p in cut], [25, 14, 29])
        kept = np.concatenate(cut)
        for start, end in seconds:
            self.assertTrue(np.isin([start * 16000, end * 16000 - 1], kept).all())

    def test_the_numbers_of_the_report(self):
        self.assertAlmostEqual(arena_report.sign_test(5, 15), 0.0414, 4)  # the binomial table, two sides
        self.assertEqual((arena_report.sign_test(5, 5), arena_report.sign_test(0, 0)), (1.0, 1.0))
        waits = [i / 1000 for i in range(1, 21)]
        self.assertEqual((arena_report.late(waits, 50), arena_report.late(waits, 95), arena_report.late(waits[:1], 95)), (10, 19, 1))

    def test_the_first_round_does_not_count(self):
        self.assertEqual(arena.middle([9.0, 1.0, 2.0, 3.0]), 2.0)
        self.assertEqual(arena.middle([9.0]), 9.0)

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

        result = arena.callers(Engine(one, "1", ""), self.clips * 4, 4, self.clips[0])
        self.assertEqual(result["texts"], ["5", "1", "9", "3", "7"] * 4)
        self.assertEqual((most[0], len(result["waits"])), (4, 20))
        self.assertAlmostEqual(result["done_s"], 100 / 16000)

    def test_a_failed_caller_fails_the_run(self):
        def one(samples):
            raise ValueError("no")
        with self.assertRaises(Exception):
            arena.callers(Engine(one, "1", ""), self.clips, 2, self.clips[0])


if __name__ == "__main__":
    unittest.main()
