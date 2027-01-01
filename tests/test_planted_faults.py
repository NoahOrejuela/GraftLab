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
    def start(self, kind, seed, dose_rule="smallest", target=0.99, **localize):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        weights, planted = bench.model(kind, seed)
        checkpoint.save(weights, self.folder / "model.safetensors")
        task = bench.task()
        task["task"]["target"] = target
        task["localize"] |= {"dose_rule": dose_rule, **localize}
        run = Run.create(self.folder / "run", task, self.folder / "model.safetensors", bench.items(seed=seed))
        self.addCleanup(run.close)
        return run, planted

    def test_a_planted_fault_is_found_and_the_repair_confirmed(self):
        for seed in (0, 1):
            with self.subTest(seed=seed):
                run, planted = self.start("planted", seed, target=0.45)   # in reach, so that it can be verified
                result = run_autopilot(run)
                self.assertEqual(result["end"], "confirmed")
                masked = {(op["layer"], u) for op in run.kept()["body"]["ops"] for u in op["ids"]}
                self.assertLessEqual(masked, set(planted))   # nothing healthy was touched
                self.assertGreaterEqual(len(masked), 0.7 * len(planted))
                self.assertFalse(export(run, self.folder / "out").name.endswith("In-Dev"))

    def test_the_best_dose_rule_repairs_more_than_the_smallest(self):
        gains = {}
        for rule in ("smallest", "best"):
            run, planted = self.start("planted", 0, rule)
            result = run_autopilot(run)
            self.assertEqual(result["end"], "confirmed")
            gains[rule] = next(row["gain"] for row in result["doses"] if row["dose"] == result["dose"])
            run.ledger.verify()
        self.assertGreater(gains["best"], gains["smallest"] + 0.1)

    def test_the_best_dose_rule_does_not_get_noise_past_the_gate(self):
        """Skip the checks on the ranking, so that a healthy model reaches the doses."""
        for seed in (0, 1):
            with self.subTest(seed=seed):
                run, _ = self.start("healthy", seed, "best", min_units=1, min_split_half_overlap=0.0,
                                    null_percentile=0.5)
                self.assertIn("doses", run_autopilot(run))
                self.assertIsNone(run.kept())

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
    def rank(self, seed, width, top_k, **means):
        """Prompts are positions in a table of made-up activations with known means."""
        rng = random.Random(seed)
        rows = {}
        for name in ("task", "general", "math"):
            mean = means.get(name, []) + [0] * width
            rows |= {f"{name}{i}": [rng.gauss(m, 1) for m in mean[:width]] for i in range(200)}

        def unit_sums(prompts, groups):
            return [(0, u) for u in range(width)], \
                [[sum(column) for column in zip(*(rows[prompts[p]] for p in group))] for group in groups]

        def named(kind):
            return [name for name in rows if name.startswith(kind)]
        return localize.rank_units(unit_sums, named("task"), named("general"), [named("math")], top_k, .99)

    def test_known_units_rank_first_and_shared_ones_are_left_out(self):
        found = self.rank(3, 60, 3, task=[3, 2, 2.5], math=[0, 2])
        self.assertEqual((found["units"], found["excluded"]), ([[0, 0], [0, 2]], [[0, 1]]))
        self.assertEqual(found["split_half_overlap"], 1.0)

    def effects(self, seed, helpful):
        """300 units with random effects on 40 task and 40 math items, plus known mean effects for the first few."""
        rng = random.Random(seed)
        table = [[rng.gauss(helpful[u][i >= 40] if u < len(helpful) else 0, 1) for u in range(300)] for i in range(80)]

        def unit_effects(items, weights):
            return [(0, u) for u in range(300)], [[sum(w * row[u] for w, row in zip(line, table)) for u in range(300)]
                                                  for line in weights]
        return localize.rank_by_effect(unit_effects, [{}] * 40, [[{}] * 40], 3, .99)

    def test_units_that_hurt_the_task_rank_first_unless_another_behavior_needs_them(self):
        # Unit 0 hurts both, 1 hurts the task but math needs it, 2 hurts only the task, 3 helps the task.
        found = self.effects(5, [(3, 3), (2.5, -2.5), (2, 0), (-3, 0)])
        self.assertEqual((found["units"], found["excluded"]), ([[0, 0], [0, 2]], [[0, 1]]))
        self.assertEqual(found["split_half_overlap"], 1.0)

    def test_halves_disagree_when_no_unit_hurts(self):
        self.assertLess(sum(self.effects(seed, [])["split_half_overlap"] for seed in range(6)) / 6, 0.2)

    def test_reranking_finds_units_hidden_behind_worse_ones(self):
        """Unit 2 shows its harm only once 0 and 1 are off, and only then does it turn out that math needs unit 3."""
        def rank(off):
            hidden = [0, 0] not in off or [0, 1] not in off
            units = [[0, 0], [0, 1], [0, 3]] if hidden else [[0, 2], [0, 5]]
            return {"units": [u for u in units if u not in off], "scores": [1.0] * 3, "null_level": 0.0,
                    "excluded": [] if hidden else [[0, 3]], "split_half_overlap": 1.0}

        self.assertEqual(rank([])["units"], [[0, 0], [0, 1], [0, 3]])
        found = localize.rerank(rank, rank([]), 2, 2, 10)
        self.assertEqual((found["units"], found["excluded"]), ([[0, 0], [0, 1], [0, 2], [0, 5]], [[0, 3]]))
        self.assertEqual([r["off"] for r in found["rounds"]], [2, 4])
        self.assertEqual(localize.rerank(rank, rank([]), 2, 0, 2)["units"], [[0, 0], [0, 1]])

    def test_random_labels_rarely_rank(self):
        self.assertLess(len(self.rank(4, 300, 50)["units"]), 12)


if __name__ == "__main__":
    unittest.main()
