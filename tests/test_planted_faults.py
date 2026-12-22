"""The scripted loop against tiny models whose faults are known."""

import random
import tempfile
import unittest
from pathlib import Path

from graftlab import bench, checkpoint, localize
from graftlab.autopilot import doses, run_autopilot
from graftlab.export import export
from graftlab.harness import Run
from tests.stubs import judge


class Planted(unittest.TestCase):
    def start(self, kind, seed):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        weights, planted = bench.model(kind, seed)
        checkpoint.save(weights, self.folder / "model.safetensors")
        run = Run.create(self.folder / "run", bench.task(), self.folder / "model.safetensors", bench.items(seed=seed))
        self.addCleanup(run.close)
        return run, planted

    def test_a_planted_fault_is_found_and_the_repair_confirmed(self):
        for seed in (0, 1):
            with self.subTest(seed=seed):
                run, planted = self.start("planted", seed)
                result = run_autopilot(run)
                self.assertEqual(result["end"], "confirmed")
                masked = {(op["layer"], u) for op in run.kept()["body"]["ops"] for u in op["ids"]}
                self.assertLessEqual(masked, set(planted))   # nothing healthy was touched
                self.assertGreaterEqual(len(masked), 0.7 * len(planted))
                self.assertFalse(export(run, self.folder / "out").name.endswith("In-Dev"))

    def test_a_healthy_twin_is_left_alone(self):
        for seed in (0, 1):
            with self.subTest(seed=seed):
                run, _ = self.start("healthy", seed)
                self.assertTrue(run_autopilot(run)["end"].startswith("no effect"))
                self.assertIsNone(run.kept())
                self.assertEqual(run.working().rehash(), run.base.state_hash)

    def test_units_another_behavior_needs_are_left_out_of_the_ranking(self):
        run, planted = self.start("shared", 0)
        result = run_autopilot(run)
        self.assertIsNone(run.kept())
        self.assertFalse(set(map(tuple, result["ranking"]["units"])) & set(planted))

    def test_the_gate_stops_a_repair_that_breaks_another_behavior(self):
        run, planted = self.start("shared", 0)
        _, verdict = judge(run, [{"op": "mask_units", "kind": "neurons", "layer": 0, "ids": [u for _, u in planted]}])
        held_out = run.ledger.find("eval", pool="held_out")[0]["body"]
        self.assertGreater(held_out["gain"], 0.3)   # the task gain is large and real
        self.assertEqual((verdict["decision"], verdict["failed"]), ("revert", ["protected.math"]))


class Schedule(unittest.TestCase):
    def walk(self, works, longest=100, start=8, bisections=2):
        schedule, tried = doses(start, longest, bisections), []
        try:
            k = next(schedule)
            while True:
                tried.append(k)
                k = schedule.send(works(k))
        except StopIteration:
            return tried

    def test_doubles_then_bisects(self):
        self.assertEqual(self.walk(lambda k: k >= 26), [8, 16, 32, 24, 28])
        self.assertEqual(self.walk(lambda k: True), [8, 4, 2])
        self.assertEqual(self.walk(lambda k: False), [8, 16, 32, 64, 100])
        self.assertEqual(self.walk(lambda k: False, longest=5), [5])
        self.assertEqual(self.walk(lambda k: True, start=1), [1])

    def test_no_dose_is_tried_twice(self):
        for limit in range(1, 60):
            tried = self.walk(lambda k: k >= limit, longest=50, start=3, bisections=6)
            self.assertEqual(len(tried), len(set(tried)))


class Ranking(unittest.TestCase):
    def table(self, rng, rows, means):
        return [[rng.gauss(m, 1) for m in means] for _ in range(rows)]

    def test_known_units_rank_first_and_shared_ones_are_left_out(self):
        rng = random.Random(3)
        task = self.table(rng, 200, [3, 2, 2.5] + [0] * 60)
        general = self.table(rng, 200, [0] * 63)
        math = self.table(rng, 200, [0, 2, 0] + [0] * 60)
        found = localize.rank_units(task, general, [math], 3, .99)
        self.assertEqual((found["units"], found["excluded"]), ([0, 2], [1]))
        self.assertEqual(found["split_half_overlap"], 1.0)

    def test_random_labels_rarely_rank(self):
        rng = random.Random(4)
        found = localize.rank_units(self.table(rng, 200, [0] * 300), self.table(rng, 200, [0] * 300), [], 50, .99)
        self.assertLess(len(found["units"]), 12)


if __name__ == "__main__":
    unittest.main()
