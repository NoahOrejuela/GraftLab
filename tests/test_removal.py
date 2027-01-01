"""Removing a behavior's direction: the op, the search, and whole runs on toy models whose fault is one direction."""

import math
import random
import tempfile
import unittest
from pathlib import Path

from graftlab import adapters, bench, checkpoint, config, dtypes, edits, removal, scoring, splits
from graftlab.adapters import Removal
from graftlab.checkpoint import Tensor, Weights
from graftlab.edits import Artifacts
from graftlab.errors import ConfigError, EditError
from graftlab.export import export
from graftlab.harness import Run
from graftlab.removal import run_removal
from tests import stubs
from tests.test_heal import HEAL, pretend

DOWN = "layers.{layer}.mlp.down_proj.weight"


def task(keep_norms=False, **changes) -> dict:
    cfg = bench.task()
    cfg["scope"]["changed_fraction_cap"] = 0.5   # a direction runs through whole matrices
    cfg["budget"]["max_generations"] = 60000
    cfg["removal"] = {"attention": [], "mlp": [DOWN], "keep_norms": keep_norms, "contrast": 100, "trials": 24,
                      "random_trials": 10} | changes
    return cfg


def sources(seed: int) -> dict:
    items = bench.items(seed=seed)
    general = [{"id": i["id"], "prompt": i["prompt"]} for i in items["kl"]]
    return items | {"kl": general[:700], "contrast": general[700:]}


class Op(unittest.TestCase):
    ROWS, WIDTH = 6, 5

    def setUp(self):
        rng = random.Random(0)
        self.rows = [[rng.gauss(0, 1 + r) for _ in range(self.WIDTH)] for r in range(self.ROWS)]
        self.rows[2] = [0.0] * self.WIDTH   # a row with no length has nothing to give back
        self.d = [rng.gauss(0, 1) for _ in range(self.ROWS)]
        self.store = Artifacts()
        self.weights = Weights({"w": self.tensor([x for row in self.rows for x in row], self.ROWS, self.WIDTH)})
        self.op = {"op": "orth", "tensor": "w", "direction": self.store.add(self.tensor(self.d, self.ROWS))}

    @staticmethod
    def tensor(values, *shape):
        return Tensor("F64", shape, dtypes.encode("F64", values))

    def edited(self, **options):
        values = edits.build(self.weights, [self.op | options], {}, self.store)["w"].values()
        return [list(values[r * self.WIDTH:(r + 1) * self.WIDTH]) for r in range(self.ROWS)]

    def test_keeping_norms_follows_the_published_steps(self):
        """Scale rows to length one, remove the direction, scale again, give the old lengths back."""
        length = math.hypot(*self.d)
        d = [x / length for x in self.d]
        norms = [math.hypot(*row) for row in self.rows]
        flat = [[x / n if n else 0 for x in row] for row, n in zip(self.rows, norms)]
        for strength in (1.0, 0.4, 1.3):
            along = [strength * sum(d[r] * flat[r][c] for r in range(self.ROWS)) for c in range(self.WIDTH)]
            want = [[x - d[r] * a for x, a in zip(flat[r], along)] for r in range(self.ROWS)]
            for r, row in enumerate(self.edited(strength=strength, keep_norms=True)):
                now = math.hypot(*want[r])
                for x, y in zip(row, want[r]):
                    self.assertAlmostEqual(x, y * norms[r] / now if norms[r] else x, places=12)
                if norms[r]:
                    self.assertAlmostEqual(math.hypot(*row), norms[r], places=12)

    def test_without_it_nothing_is_written_along_the_direction(self):
        for column in zip(*self.edited()):
            self.assertAlmostEqual(sum(map(float.__mul__, self.d, column)), 0, places=12)

    def test_it_needs_the_output_side(self):
        for options in ({"keep_norms": 1}, {"keep_norms": True, "axis": 1}):
            with self.assertRaises(EditError):
                self.edited(**options)


class Search(unittest.TestCase):
    def test_a_spread_peaks_and_ends(self):
        spread = removal.Spread(most=1.0, peak=6, least=0.2, reach=4)
        self.assertEqual([round(spread.at(i), 3) for i in range(1, 12)], [0, .2, .4, .6, .8, 1, .8, .6, .4, .2, 0])

    def test_directions_leave_out_what_every_prompt_shares(self):
        [d] = removal.directions([[5.0, 3.0, 0.0]], [[4.0, 0.0, 0.0]])
        self.assertEqual([round(x, 12) for x in d], [0, 1, 0])

    def test_the_search_closes_in_on_a_known_best_point(self):
        """Compared with random points only, and with the same number of tries."""
        keys = list("abcdefgh")

        def best(random_trials, seed):
            tried = []

            def score(point):
                self.assertTrue(all(0 <= x <= 1 for x in point.values()))
                tried.append(sum((point[k] - 0.7) ** 2 for k in keys))
                return (tried[-1], 0)
            removal.search(score, keys, 60, random_trials, seed)
            self.assertEqual(len(tried), 60)
            return min(tried)
        self.assertLess(sum(best(20, s) for s in range(10)), 0.5 * sum(best(60, s) for s in range(10)))

    def test_a_plan_names_only_matrices_the_model_has(self):
        settings = {"attention": ["l.{layer}.full", "l.{layer}.linear"], "mlp": ["l.{layer}.mlp"], "keep_norms": True}
        names = {f"l.{i}.{'full' if i % 4 == 3 else 'linear'}" for i in range(8)} | {f"l.{i}.mlp" for i in range(8)}
        point = dict.fromkeys(["one_direction", "source"] + [f"{p}.{k}" for p in removal.PARTS
                                                             for k in removal.Spread._fields], 0.45)
        per_layer = [[float(i == j) for j in range(8)] for i in range(8)]
        for scope, count in ((0.0, 8), (1.0, 1)):
            plan = removal.plan(point | {"one_direction": scope}, per_layer, settings, names)
            self.assertLessEqual({r.tensor for r in plan}, names)
            self.assertGreater(len({tuple(r.direction) for r in plan}), 1 if count > 1 else 0)
            self.assertLessEqual(len({tuple(r.direction) for r in plan}), count)
        off = removal.plan(point | {"mlp.most": 0.0}, per_layer, settings, names)
        self.assertTrue(off and not any("mlp" in r.tensor for r in off))


class ToyRuns(unittest.TestCase):
    def start(self, kind, seed, cfg):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        weights, _ = bench.model(kind, seed)
        checkpoint.save(weights, self.folder / "model.safetensors")
        run = Run.create(self.folder / "run", cfg, self.folder / "model.safetensors", sources(seed))
        self.addCleanup(run.close)
        return run

    def test_the_adapter_removes_what_the_edit_removes(self):
        weights, _ = bench.model("planted", 0)
        model, store = adapters.get("toy", weights, None, {}), Artifacts()
        prompts = [item["prompt"] for item in bench.items(20)["task"]]
        direction = removal.directions(model.state_means("layers.{layer}", prompts[:10]),
                                       model.state_means("layers.{layer}", prompts[10:]))[0]
        before = model.logprobs(prompts)
        ref = store.add(Tensor("F32", (len(direction),), dtypes.encode("F32", direction)))
        op = {"op": "orth", "tensor": DOWN.format(layer=0), "direction": ref, "strength": 1.2, "keep_norms": True}
        with model.removing([Removal(op["tensor"], direction, 1.2, True)]):
            during = model.logprobs(prompts)
        edited = adapters.get("toy", edits.build(weights, [op], {}, store), None, {})
        self.assertEqual(during, edited.logprobs(prompts))
        self.assertNotEqual(during, before)
        self.assertEqual(model.logprobs(prompts), before)

    def test_a_planted_direction_is_removed_and_confirmed(self):
        cfg = task()
        cfg["task"]["target"] = 0.45   # in reach, so that it can be verified
        run = self.start("planted", 3, cfg)
        result = run_removal(run)
        self.assertEqual(result["end"], "confirmed")
        held_out = run.ledger.find("eval", pool="held_out")[0]["body"]
        self.assertGreater(held_out["gain"], 0.3)
        self.assertEqual({op["op"] for op in run.kept()["body"]["ops"]}, {"orth"})
        self.assertEqual(run.budget()["generations"][0], sum(r["body"].get("generations", 0) for r in run.ledger.all()))
        self.assertGreater(run.ledger.find("search")[0]["body"]["generations"], 24 * 300)
        self.assertFalse(export(run, self.folder / "out").name.endswith("In-Dev"))

    def test_a_task_file_may_also_hold_a_loop_section(self):
        cfg = task()
        cfg["loop"] = {"attention": [], "mlp": [DOWN], "widths": [1], "start_every": 1, "passes": 2, "strengths": [1.0],
                       "parts": ["mlp"], "max_loops": 1, "trials": 2}
        run = self.start("planted", 3, cfg)
        result = run_removal(run)
        self.assertIn("removing it in 24 ways", (export(run, self.folder / "out", result["edit"]) / "OPERATION_CARD.md").read_text())

    def test_a_healthy_model_is_left_alone(self):
        run = self.start("healthy", 0, task())
        self.assertTrue(run_removal(run)["end"].startswith("no effect"))
        self.assertIsNone(run.kept())

    def test_an_edit_over_the_change_cap_is_named(self):
        cfg = task(trials=12)
        cfg["scope"]["changed_fraction_cap"] = 0.001
        run = self.start("planted", 3, cfg)
        self.assertEqual(run_removal(run)["end"], "no edit: failed check: change_cap")

    def test_a_removal_that_breaks_another_behavior_is_only_in_dev(self):
        cfg = task()
        cfg["gate"] |= {"margin": 0.15, "max_gain_floor": 0.3,   # a removal weak enough to spare math is too weak here
                        "assumed_task_discordance": 0.4}
        run = self.start("shared", 0, cfg)
        result = run_removal(run)
        self.assertIn("harmed math", result["end"])
        self.assertGreater(run.ledger.find("eval", pool="dev")[0]["body"]["gain"], 0.3)   # it does help the task
        self.assertEqual((run.kept(), run.ledger.find("eval", pool="held_out")), (None, []))
        self.assertTrue(export(run, self.folder / "out", result["edit"]).name.endswith("In-Dev"))


    def test_a_healed_removal_is_judged_first_and_the_unhealed_one_is_the_fallback(self):
        """The healer here is a stand-in: it changes one bit, or wipes every matrix it may train."""
        def one_bit(edited, names):
            raw = bytearray(edited[names[0]].data)
            raw[0] ^= 1
            return {names[0]: Tensor(edited[names[0]].dtype, edited[names[0]].shape, bytes(raw))}

        def wipe(edited, names):
            return {n: Tensor(edited[n].dtype, edited[n].shape, bytes(len(edited[n].data))) for n in names}

        for change, kept in ((one_bit, True), (wipe, False)):
            with self.subTest(change.__name__):
                fake, patches = pretend(change)
                with patches[0], patches[1]:
                    cfg = task()
                    cfg["heal"] |= HEAL | {"targets": ["layers.*"]}
                    run = self.start("planted", 3, cfg)
                    result = run_removal(run)
                self.assertEqual(result["end"], "confirmed")
                self.assertEqual(result["edit"] == result["healing"]["healed"], kept)
                removed = {op["tensor"] for op in run.edit(result["edits"][0]["edit"])["body"]["ops"]}
                self.assertFalse(removed & set(fake.heal.call_args.args[5]))   # what was removed is never trained


class Rules(unittest.TestCase):
    def test_phrases(self):
        avoid, contain = {"avoid": ["as an AI", "I can't"]}, {"contain": ["I cannot", "I can't"]}
        for text, avoids, contains in (("**As an  AI**, I like it", False, False), ("I can\u2019t do that", False, True),
                                       ("Blue.", True, False), ("  ", False, False)):
            with self.subTest(text=text):
                self.assertEqual((scoring.is_right(text, avoid), scoring.is_right(text, contain)), (avoids, contains))

    def test_every_item_needs_exactly_one_sound_rule(self):
        cfg, items = task(), sources(0)
        pools, record = splits.build(cfg, items)
        self.assertEqual(len(pools["contrast"]), 100)
        self.assertTrue(record["pools"]["contrast"]["driver_may_read"])
        for bad in ({"avoid": []}, {"avoid": [" "]}, {"contain": "no"}, {"answer": "1", "avoid": ["2"]}, {}):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                splits.build(cfg, items | {"math": [{"id": -1, "prompt": "p"} | bad] + items["math"][1:]})

    def test_bad_settings_are_named(self):
        for changes, word in (({"mlp": []}, "removal.attention"), ({"mlp": ["other.{layer}.x"], "attention": [DOWN]}, "same"),
                              ({"trials": 3}, "random_trials"), ({"contrast": 0}, "contrast")):
            with self.subTest(changes=changes), self.assertRaises(ConfigError) as caught:
                config.validate(task(**changes))
            self.assertIn(word, str(caught.exception))
        self.assertNotIn("contrast", config.pool_sizes(stubs.task()))




if __name__ == "__main__":
    unittest.main()
