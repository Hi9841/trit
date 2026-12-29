"""One test for each rule of benchmarking.md: it breaks the rule and wants to hear it.

    python -m unittest bench/test_arena.py     (the environment of bench/comparison.md; no engine, no model, no clip needed)"""
import contextlib
import copy
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
import arena  # noqa: E402
# Only discovery of local weight paths needs a fixture. Build the real
# support matrix and run all rule checks without downloading checkpoints.
with mock.patch.object(Path, "glob", lambda folder, pattern: iter([folder / "fixture.gguf"])), \
     mock.patch.object(Path, "iterdir", lambda folder: iter([folder / "snapshot"])):
    import arena_lock  # noqa: E402
import arena_plan as plan  # noqa: E402
import arena_report as report  # noqa: E402
from arena_matrix import CELLS, ENGINES, MODELS  # noqa: E402

RULES = BENCH.parent / "benchmarking.md"
CLIPS = [f"clip-{i}" for i in range(456)]
NAMES, ONE = ["trit", "rival"], {"moonshine-base": MODELS["moonshine-base"]}
CELL = {(e, "moonshine-base"): SimpleNamespace(threads=True) for e in NAMES}
SUPPORT = {f"{e}/moonshine-base/cpu": {"state": "runs"} for e in NAMES}
MACHINE = {"cpu": "a", "cpu_mhz": 1, "gpu": "b", "gpu_mhz": 1, "gpu_celsius": 40, "driver": "1", "windows": "1", "power_plan": "x",
           "cores": 16, "logical": 32, "ram_gib": 32, "ram_speed": "6000", "storage": "SSD", "os": "Windows", "architecture": "AMD64", "vram_mib": 24564}
LISTS = {"words": CLIPS, "words_cpu": CLIPS[:200], "speed": CLIPS[:20], "speed_slow": CLIPS[:12], "threads": CLIPS[:8], "batch": CLIPS[:30]}
WORKS = {f"{e}/{m}/{d}": {"state": "runs"} for (e, m), c in CELLS.items() for d in ("cpu", "cuda") if isinstance(c, arena_lock.Cell) and d in c.devices}


def result():
    """Two whole suites of one model and two engines on the CPU, without a fault."""
    rows = []
    for suite in (1, 2):
        same = {"suite": suite, "lock": "L", "trit_commit": "c", "dry": False}
        rows.append(same | {"plan": True, "support": SUPPORT, "references": {c: "one two" for c in CLIPS}})
        for block in ("speed", "words", "long", "callers", "files", "threads"):
            mine = same | {"session": f"{block}/cpu/moonshine-base/1", "part": block, "began": f"{suite}", "day": "d", "machine": MACHINE | {"boot": str(suite)}}
            for turn in range(3):
                for engine, control in (("trit", False), ("rival", False), ("trit", True)):
                    slow = {"trit": 1.0, "rival": 3.0}[engine]
                    cases = {"speed": [("start", 16, 1), ("clips", 16, 1)], "long": [("folder", 16, 1), ("long", 16, 1)],
                             "words": [("words", 16, 1)] * (turn == 0 and not control), "files": [("files48000", 16, 1)],
                             "callers": [("callers", 16, 4)], "threads": [("threads", 4, 1)]}[block]
                    for case, threads, callers in cases:
                        name = case.rstrip("0123456789") if case.startswith("files") else case
                        if name in ("long", "folder", "callers", "files") and turn > 0:
                            continue
                        rows.append(mine | {
                            "engine": engine, "model": "moonshine-base", "device": "cpu", "beam": 1, "threads": threads, "callers": callers, "round": turn,
                            "batch": 32, "rest": 2, "control": control, "cold": turn == 0 and not control and block == "speed", "case": name, "sets": [case[5:]] if name == "files" else ["x"],
                            "clips": CLIPS[:200] if name == "words" else CLIPS[:20], "texts": ["one two"] * (200 if name == "words" else 20), "waits": [0.1] * 20, "audio_s": 60.0, "load_s": 1.0, "first_s": 0.1, "again": False,
                            "thrown": "", "settings": "", "version": "1", "file": "f", "precision": "Q8_0", "resampler": "its own",
                            "rounds": [{"wall": slow * 9, "cpu": 4.0, "threads": threads, "others": 1.0, "others_gpu": 0.5}],
                            "memory_peak": {"private": 1, "mapped": 1}, "memory_after": {"private": 1, "mapped": 1}})
            rows.append(mine | {"end": True, "control_off": ""})
    return rows


def rules(rows, support=SUPPORT):
    return {rule for rule, _ in report.faults(rows, support, CELL, NAMES, ONE, devices=("cpu",))}


class Rules(unittest.TestCase):
    def setUp(self):
        self.rows = result()

    def broken(self, rule, change, where=lambda r: True):
        """`change` on every measured row that fits: the rule must be in the list of faults, and was not before."""
        self.assertNotIn(rule, rules(self.rows))
        for r in self.rows:
            if "case" in r and where(r):
                change(r)
        self.assertIn(rule, rules(self.rows))

    def test_export_hides_home_paths(self):
        for path in (r"C:\Users\Example User/.cache", "/home/example/.cache", "/Users/example/.cache"):
            self.assertEqual(report.public_text(path), "~/.cache")
            self.assertEqual(json.loads(report.public_text(json.dumps(path))), "~/.cache")

    def test_a_good_result_has_no_fault(self):
        self.assertEqual(report.faults(self.rows, SUPPORT, CELL, NAMES, ONE, devices=("cpu",)), [])

    def test_every_rule_of_the_document_has_a_test(self):
        want = set(re.findall(r"^\| ([DCF]\d+) \|", RULES.read_text(encoding="utf8"), re.M))
        have = {m.group(1).upper() for name in dir(self) if (m := re.match(r"test_([dcf]\d+)_", name))}
        self.assertEqual(len(want), 25)
        self.assertEqual(want, have)

    def test_d1_a_changed_byte_stops_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            clip, engine = Path(folder) / "clip.wav", Path(folder) / "engine.dll"
            clip.write_bytes(b"a"), engine.write_bytes(b"b")
            files = lambda *ps: [{"file": p.as_posix(), "sha256": arena_lock.sha256(p)} for p in ps]
            lock = {"clips": {clip.as_posix(): arena_lock.sha256(clip)}, "models": {}, "packages": {}, "harness": {},
                    "engines": {"trit": {"files": files(engine)}, "shared": {"files": []}}, "settings": json.loads(json.dumps(arena_lock.settings()))}
            with mock.patch.object(arena_lock, "packages", dict):
                arena_lock.check(lock, ["trit"], "moonshine-base")
                for path in (clip, engine):
                    good = path.read_bytes()
                    path.write_bytes(b"x")
                    with self.assertRaises(SystemExit):
                        arena_lock.check(lock, ["trit"], "moonshine-base")
                    path.write_bytes(good)
                clip.unlink()
                with self.assertRaises(SystemExit):
                    arena_lock.check(lock, ["trit"], "moonshine-base")
        self.broken("D1", lambda r: r.update(dry=True))

    def test_d2_the_clips_are_files_of_the_lock(self):
        source = "".join((BENCH / f).read_text(encoding="utf8") for f in ("arena.py", "arena_plan.py", "arena_lock.py"))
        self.assertNotRegex(source, r"(?i)speechsynth|sapi|tts\.py")  # nothing here makes a clip
        self.assertIn("clip_files()", (BENCH / "arena_lock.py").read_text(encoding="utf8"))

    def test_d3_the_order_is_fixed(self):
        first, again = (list(plan.sessions(WORKS, LISTS)) for _ in range(2))
        self.assertEqual(first, again)
        for turn in range(3):
            order = plan.turns(["trit", *"abcdef"], turn)
            self.assertEqual((order[0], order[-1], sorted(order[1:-1])), ("trit", "trit", list("abcdef")))
        self.assertEqual(len({plan.turns(["trit", *"abcdef"], turn)[1] for turn in range(3)}), 3)
        self.assertNotRegex((BENCH / "arena_plan.py").read_text(encoding="utf8"), r"import random|shuffle")

    def test_d4_three_rounds_and_a_fixed_list_of_calls(self):
        self.broken("D4", lambda r: r.update(thrown="noise"), lambda r: r["engine"] == "rival" and r["round"] == 1)
        for name, jobs in plan.sessions(WORKS, LISTS):
            for engine in {j["engine"] for j in jobs}:
                keys = [(j["threads"], j["callers"], j.get("pinned", True)) for j in jobs if j["engine"] == engine and not j["control"] for _ in range(j["passes"])]
                want_n = 1 if name.split("/")[0] in plan.ONE_PASS else 3
                self.assertTrue(all(keys.count(k) == want_n for k in keys), (name, engine))
        calls = [[], []]
        for speed, log in zip((0, 0.002), calls):  # a slow engine gets the same calls as a fast one
            engine = SimpleNamespace(caller=None, one=lambda x, log=log, speed=speed: (log.append(x), __import__("time").sleep(speed), "t")[2])
            arena.at_once(engine, list(range(20)), 4, "warm")
        self.assertEqual(*(sorted(map(str, c)) for c in calls))

    def test_d5_each_round_starts_the_same_way(self):
        self.broken("D5", lambda r: r.update(rest=0), lambda r: r["engine"] == "rival")
        for name, jobs in plan.sessions(WORKS, LISTS):
            self.assertTrue(all(j["rest"] == plan.REST and (j["passes"] == 1 or j["part"].partition("-")[0] in plan.IN_ONE) for j in jobs), name)

    def test_d6_every_row_has_its_settings(self):
        self.broken("D6", lambda r: r.pop("beam") and r.update(beam=1) or r.pop("batch"))

    def test_d7_one_file_gives_the_same_report(self):
        errors = lambda: report.Errors(self.rows[0]["references"])
        texts = [report.markdown(report.build(copy.deepcopy(self.rows), SUPPORT, NAMES, ONE, errors()), []) for _ in range(2)]
        data = [json.dumps(report.build(copy.deepcopy(self.rows), SUPPORT, NAMES, ONE, errors())) for _ in range(2)]
        self.assertEqual(texts[0].encode(), texts[1].encode())
        self.assertEqual(*data)
        self.assertNotRegex((BENCH / "arena_report.py").read_text(encoding="utf8"), r"time\.|CLIPS|support\.json|datetime")

    def test_d8_two_locks_are_never_in_one_table(self):
        self.broken("D8", lambda r: r.update(lock="other"), lambda r: r["engine"] == "rival")

    def test_d9_three_sets_for_everybody(self):
        row = [(1.0 + i / 20, f"clean/{i:03}") for i in range(456)]
        with mock.patch.object(plan, "clips_of", lambda _: [Path("clean") / f"{n.split('/')[1]}.wav" for _, n in reversed(row)]), \
                mock.patch("wave.open", lambda p: contextlib.nullcontext(SimpleNamespace(getnframes=lambda: 1 + int(Path(p).stem) / 20, getframerate=lambda: 1))):
            made = plan.sets()
        self.assertEqual({k: len(v) for k, v in made.items()}, {"words": 456, "words_cpu": 200, "speed": 20, "speed_slow": 12, "threads": 8, "batch": 30})
        self.assertLessEqual(set(made["threads"]), set(made["speed"]))
        used = {}
        for name, jobs in plan.sessions(WORKS, LISTS):  # nobody gets another set
            for j in jobs:
                for c in j["cases"]:
                    used.setdefault((j["part"], j["device"], j["model"], c["case"]), set()).add(json.dumps(c, sort_keys=True))
        self.assertTrue(all(len(v) == 1 for v in used.values()), used.keys())
        self.broken("D9", lambda r: r.update(clips=CLIPS[:10]), lambda r: r["engine"] == "rival" and r["case"] == "clips")

    def test_c1_a_run_that_was_disturbed_does_not_count(self):
        self.broken("C1", lambda r: r["rounds"][0].update(others=11.0), lambda r: r["engine"] == "rival" and r["round"] == 2)

    def test_c1_another_program_on_the_gpu_disturbs_too(self):
        self.broken("C1", lambda r: r["rounds"][0].update(others_gpu=11.0), lambda r: r["engine"] == "rival" and r["round"] == 2)

    def test_d4_the_number_of_passes_is_fixed_by_the_table(self):
        job = {"engine": "trit", "model": "parakeet-v3", "device": "cuda", "beam": 1, "threads": 16, "cases": [{"case": "clips", "sets": LISTS["speed"]}, {"case": "words", "sets": LISTS["words"]}]}
        self.assertEqual(plan.repeat(job)["words"], 1)
        self.assertEqual(plan.repeat(job), plan.repeat(dict(job)))
        self.assertGreater(plan.repeat(job)["clips"], 1)
        self.assertLessEqual(plan.repeat(job)["clips"], plan.MOST_PASSES)
        for _, jobs in plan.sessions(WORKS, LISTS):  # with an even number the slower of the two in the middle would count
            self.assertTrue(all(n % 2 for j in jobs for n in j["repeat"].values()))
        self.assertEqual(plan.middle([1.0, 2.0, 4.0, 5.0]), 3.0)

    def test_d4_the_median_pass_counts_and_a_changed_text_is_seen(self):
        from arena import middle_pass
        made = lambda wall, text: {"texts": ["a", text], "rounds": [{"wall": wall, "cpu": wall * 2, "others": 0.0, "others_gpu": 0.0}]}
        row = middle_pass([made(3.0, "b"), made(1.0, "b"), made(2.0, "c")])
        self.assertEqual((row["rounds"][0]["wall"], row["rounds"][0]["cpu"], row["texts_differ"], row["walls"]), (2.0, 4.0, 1, [3.0, 1.0, 2.0]))

    def test_c1_the_gpu_time_of_another_program_is_seen(self):
        from arena_measure import GpuTime
        before, after = {(7, "3D"): 1.0, (8, "3D"): 5.0}, {(7, "3D"): 1.5, (8, "3D"): 9.0, (9, "Copy"): 0.25}
        self.assertEqual(GpuTime.between(before, after, {8}), 0.75)

    def test_c2_the_control(self):
        rows = [r for r in self.rows if r.get("suite") == 1 and r.get("part") == "speed" and "case" in r]
        self.assertEqual(plan.control_off(rows), "")
        for r in rows:
            if r["control"] and r["case"] == "clips":
                r["rounds"][0]["wall"] *= 0.965  # also when Trit looks better than it is
        self.assertIn("0.965", plan.control_off(rows))
        end = next(r for r in self.rows if r.get("end") and r["part"] == "speed")
        end["control_off"] = "off"
        self.assertIn("C2", rules(self.rows))
        self.assertFalse([r for r in report.counts(self.rows) if r["suite"] == 1 and r["case"] == "clips"])

    def test_c3_rounds_that_are_apart(self):
        rows = [r for r in self.rows if "case" in r and r["suite"] == 1 and r["part"] == "speed"]
        self.assertEqual(plan.unstable(rows), [])
        next(r for r in rows if r["engine"] == "rival" and r["case"] == "clips")["rounds"][0]["wall"] *= 1.06
        self.assertEqual([e for e, _ in plan.unstable(rows)], ["rival"])
        mine = [r for r in rows if r["engine"] == "rival" and r["case"] == "clips"]
        found = report.numbers(mine, report.Errors(self.rows[0]["references"]))
        self.assertTrue(found["unstable"])
        self.assertEqual((found["wall_s"], found["low_s"]), (27.0, 27.0))
        self.assertGreater(found["high_s"], 28)

    def test_c4_no_winner_inside_the_noise(self):
        for r in self.rows:
            if "case" in r and r["case"] == "clips" and r["engine"] == "rival":
                r["rounds"][0]["wall"] = 9.0 + 0.1 * r["round"]
            elif "case" in r and r["case"] == "clips":
                r["rounds"][0]["wall"] = 9.05
        built = report.build(self.rows, SUPPORT, NAMES, ONE, report.Errors(self.rows[0]["references"]))
        table = next(t for t in built["tables"] if t["case"] == "clips")
        self.assertEqual({table["engines"][e]["place"] for e in NAMES}, {1})
        self.assertGreater(report.sign_test(8, 12), 0.05)
        self.assertLess(report.sign_test(5, 25), 0.05)

    def test_c5_the_hardware_is_recorded_and_a_reset_voids_the_run(self):
        for key in ("driver", "ram_gib", "vram_mib", "storage"):
            with self.subTest(key=key):
                self.rows = result()
                self.broken("C5", lambda r: r.update(machine={k: v for k, v in r["machine"].items() if k != key}))
        self.assertIn("driver_resets", (BENCH / "arena.py").read_text(encoding="utf8"))

    def test_c6_two_suites_with_a_restart_that_agree(self):
        self.broken("C6", lambda r: r["rounds"][0].update(wall=r["rounds"][0]["wall"] * 1.06), lambda r: r["suite"] == 2 and r["engine"] == "rival")
        rows = result()
        for r in rows:
            if "machine" in r:
                r["machine"]["boot"] = "the same"
        self.assertIn("C6", rules(rows))

    def test_f1_the_cost_stands_next_to_the_time(self):
        self.broken("F1", lambda r: r["rounds"][0].pop("cpu"), lambda r: r["engine"] == "rival")

    def test_f2_one_four_eight_and_all_threads(self):
        self.broken("F2", lambda r: r.update(thrown="x"), lambda r: r["threads"] == 4)

    def test_f3_the_same_threads_counted(self):
        self.broken("F3", lambda r: r["rounds"][0].update(threads=32), lambda r: r["case"] == "clips" and r["engine"] == "rival")

    def test_f4_four_memory_numbers(self):
        self.broken("F4", lambda r: r["memory_after"].pop("mapped", 0))

    def test_f5_long_recordings_folders_and_callers(self):
        self.broken("F5", lambda r: r.update(thrown="x"), lambda r: r["case"] == "folder")

    def test_f6_load_with_a_cold_and_a_warm_file_cache(self):
        self.broken("F6", lambda r: r.update(cold=False))

    def test_f7_the_file_and_the_search_are_named(self):
        self.broken("F7", lambda r: r.update(precision=""))
        self.rows = result()
        for r in self.rows:
            if r.get("engine") == "rival":
                r["beam"] = 5
        built = report.build(self.rows, SUPPORT, NAMES, ONE, report.Errors(self.rows[0]["references"]))
        self.assertFalse([t for t in built["tables"] if all("place" in t["engines"][e] for e in NAMES)])  # never in one list

    def test_f8_one_build_of_trit_in_a_table(self):
        self.broken("F8", lambda r: r.update(trit_commit="d"), lambda r: r["round"] == 2)

    def test_f9_every_engine_on_every_clip(self):
        self.broken("F9", lambda r: r.update(clips=CLIPS[:92]), lambda r: r["engine"] == "rival" and r["case"] == "words")

    def test_f10_files_at_the_rate_of_a_microphone(self):
        self.broken("F10", lambda r: r.update(resampler=""), lambda r: r["case"] == "files")

    def test_every_place_has_one_of_four_states(self):
        for bad in ({}, {"state": "unsupported", "why": "no"}, {"state": "failed"}, {"state": "?", "why": "x"}):
            self.assertIn("STATE", rules(self.rows, SUPPORT | {"rival/moonshine-base/cpu": bad}))
        self.assertFalse([k for k in ((e, m) for e in ENGINES for m in MODELS) if k not in CELLS])

    def test_a_session_that_was_cut_does_not_count(self):
        self.assertEqual(report.counts([r for r in self.rows if not r.get("end")]), [])


if __name__ == "__main__":
    unittest.main()
