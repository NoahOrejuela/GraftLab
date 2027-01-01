"""Looped transformers: closing, opening and undoing a loop, the search, and whole runs on toy and tiny real models."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from graftlab import adapters, bench, cards, checkpoint, config, dtypes, edits, looping
from graftlab.adapters import Loop, schedule
from graftlab.checkpoint import Tensor, Weights
from graftlab.edits import Artifacts, Workbench
from graftlab.errors import ConfigError, GraftLabError
from graftlab.export import export
from tests.test_transformers import READY, SETTINGS, Case, make

if READY:
    import transformers

    from graftlab.adapters.hf import Adapter

TOY = {"attention": [], "mlp": ["layers.{layer}.mlp.down_proj.weight"]}
SEARCH = {"widths": [1], "start_every": 1, "passes": 2, "strengths": [1.0, 0.5], "parts": ["both"], "max_loops": 1,
          "trials": 20}


def task(settings=None, **gate) -> dict:
    cfg = bench.task()
    cfg["scope"]["changed_fraction_cap"] = 0.5   # opening a loop fills whole matrices
    cfg["gate"] |= gate
    cfg["budget"] |= {"max_generations": 30000}
    cfg["loop"] = TOY | (SEARCH if settings is None else settings)
    return cfg


def weak(share: float, seed: int = 0) -> Weights:
    """A healthy toy whose layers write too softly, so running them twice helps."""
    return Weights({name: Tensor(t.dtype, t.shape, dtypes.encode(t.dtype, [share * v for v in t.values()]))
                    if "down_proj" in name else t for name, t in bench.model("healthy", seed)[0].items()})


def open_up(closed: Weights, openings, store: Artifacts) -> list[dict]:
    return [{"op": "delta", "tensor": o.tensor, "delta": store.add(o.value), "strength": o.strength} for o in openings]


class Schedule(unittest.TestCase):
    def test_repeats_follow_their_range(self):
        a, b = Loop(1, 2, 3, 1, 1), Loop(4, 4, 2, 1, 1)
        self.assertEqual(schedule(6, [b, a]), [(0, None), (1, None), (2, None), (1, a), (2, a), (1, a), (2, a),
                                               (3, None), (4, None), (4, b), (5, None)])
        self.assertEqual(schedule(2, []), [(0, None), (1, None)])

    def test_impossible_loops_are_refused(self):
        for loops in ([(1, 2), (2, 3)], [(3, 6)], [(2, 1)]):
            with self.subTest(loops=loops), self.assertRaises(GraftLabError):
                schedule(6, [Loop(*span, 2, 1, 1) for span in loops])
        with self.assertRaises(GraftLabError):
            schedule(6, [Loop(0, 1, 1, 1, 1)])


class Settings(unittest.TestCase):
    RANGE = {"layers": [0, 1], "passes": 2, "strength": 1.0, "parts": "both"}

    def test_bad_settings_are_named(self):
        given = {"ranges": [self.RANGE]}
        self.assertIs(config.validate(task(given))["loop"]["ranges"], given["ranges"])
        for settings, word in (
                (SEARCH | {"passes": 1}, "passes"), (SEARCH | {"parts": ["attention"]}, "matrices named"),
                (SEARCH | {"parts": ["head"]}, "parts"), (SEARCH | {"widths": []}, "loop.widths"),
                (SEARCH | {"widths": [2, 2]}, "loop.widths"), (SEARCH | {"start_every": 0}, "start_every"),
                (SEARCH | {"mlp": ["down"]}, "{layer}"), ({}, "missing key loop.widths"),
                (given | {"trials": 3}, "leave out"), ({"ranges": [self.RANGE | {"layers": [1]}]}, "loop.ranges"),
                ({"ranges": [self.RANGE | {"layers": [1, 0]}]}, "first to a last"),
                ({"ranges": [self.RANGE, self.RANGE | {"layers": [1, 2]}]}, "overlap")):
            with self.subTest(word=word), self.assertRaises(ConfigError) as caught:
                config.validate(task(settings))
            self.assertIn(word, str(caught.exception))

    def test_healing_is_refused(self):
        cfg = task()
        cfg["heal"]["method"] = "lora"
        with self.assertRaisesRegex(ConfigError, "each pass apart"):
            config.validate(cfg)


class ToyRuns(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        self.lines = []

    def run_it(self, weights, cfg):
        checkpoint.save(weights, self.folder / "model.safetensors")
        run, result = looping.run_looping(cfg, self.folder / "model.safetensors", bench.items(), self.folder / "out",
                                          self.lines.append)
        self.addCleanup(run.close)
        return run, result

    def test_a_loop_is_found_confirmed_and_exported(self):
        weights = weak(0.6)
        cfg = task({"ranges": [self.both(2)]}, kl_budget=0.5)
        cfg["task"]["target"] = 0.7   # in reach, so that it can be verified
        run, result = self.run_it(weights, cfg)
        self.assertEqual(result["end"], "confirmed", self.lines)
        self.assertEqual(result["loops"], [Loop(0, 1, 2, 1.0, 1.0)])
        self.assertEqual({op["op"] for op in run.kept()["body"]["ops"]}, {"delta"})
        search = run.ledger.find("search")[0]["body"]
        self.assertEqual((search["original"], search["closed"]["identical"]), (weights.state_hash, True))
        self.assertEqual(run.budget()["generations"][0], sum(r["body"].get("generations", 0) for r in run.ledger.all()))
        # The dev gain of the running, looped model and of the saved edit are the same number.
        self.assertEqual(float(run.ledger.find("eval", pool="dev")[0]["body"]["gain"]), search["trials"][0]["gain"])
        folder = export(run, self.folder / "models")
        self.assertFalse(folder.name.endswith("In-Dev"))
        self.assertEqual(looping.layers(checkpoint.load(folder), TOY), 4)
        operation = json.loads((folder / cards.OPERATION).read_text())
        self.assertEqual(operation["earlier"][0]["base"]["hash"], weights.state_hash)
        self.assertIn("layers 0 to 1 run 2 times", (folder / cards.OPERATION_CARD).read_text())

    @staticmethod
    def both(passes):
        return {"layers": [0, 1], "passes": passes, "strength": 1.0, "parts": "both"}

    def test_a_second_loop_is_added_only_when_it_clearly_helps(self):
        rules = {"kl_budget": 5, "max_gain_floor": 0.2}
        run, result = self.run_it(weak(0.5), task(SEARCH | {"max_loops": 2}, **rules))
        self.assertEqual([(loop.first, loop.last) for loop in result["loops"]], [(0, 0), (1, 1)], self.lines)
        found = {"right": [True] * 40 + [False] * 60, "gain": 0.4}
        for more, better in ((0, False), (2, False), (20, True)):
            self.assertEqual(looping._better({"right": [True] * (40 + more) + [False] * (60 - more)}, found,
                                             run.cfg["gate"]), better)

    def test_a_loop_past_a_limit_is_only_in_dev(self):
        run, result = self.run_it(weak(0.5), task({"ranges": [self.both(2)]}, kl_budget=1e-6))
        self.assertIn("moved general text", result["end"])
        self.assertEqual((run.kept(), run.ledger.find("eval", pool="held_out")), (None, []))
        self.assertTrue(export(run, self.folder / "models", result["edit"]).name.endswith("In-Dev"))

    def test_a_model_no_loop_helps_is_left_alone_and_on_record(self):
        run, result = self.run_it(bench.model("healthy", 0)[0], task(margin=0.3, max_gain_floor=0.4,
                                                                    assumed_task_discordance=0.5))
        self.assertTrue(result["end"].startswith("no effect"))
        self.assertEqual(len(run.ledger.find("search")[0]["body"]["trials"]), 4)   # two ranges, two strengths
        self.assertEqual(run.base.state_hash, run.ledger.find("search")[0]["body"]["original"])
        self.assertFalse((self.folder / "out" / "closed").exists())

    def test_limits_are_checked_before_the_search(self):
        for change, word in ((lambda c: c["scope"].update(changed_fraction_cap=0.01), "changed_fraction_cap"),
                             (lambda c: c["loop"].update(trials=2), "loop.trials"),
                             (lambda c: c["loop"].update(widths=[9]), "widths")):
            cfg = task()
            change(cfg)
            with self.subTest(word=word), self.assertRaisesRegex(GraftLabError, word):
                self.run_it(weak(0.5), cfg)
        self.assertEqual(self.lines, [])


@unittest.skipUnless(READY, "PyTorch and transformers are not installed")
class Qwen35(Case):
    LOOPS = {"one range": [Loop(1, 2, 2, 1.0, 1.0)], "two ranges": [Loop(0, 0, 3, 0.5, 0.5), Loop(2, 3, 2, 1.0, 1.0)],
             "attention only": [Loop(2, 3, 2, 1.0, 0.0)], "mlp only": [Loop(0, 3, 2, 0.0, 0.7)]}

    def settings(self, multimodal):
        prefix = self.prefix(multimodal)
        return {"attention": [prefix + ".self_attn.o_proj.weight", prefix + ".linear_attn.out_proj.weight"],
                "mlp": [prefix + ".mlp.down_proj.weight"]}

    def close(self, path, loops, multimodal, name):
        cfg = {"task": {"model": "Tiny"}, "loop": self.settings(multimodal)}
        folder = self.folder / name
        return folder, looping.save_closed(path, checkpoint.load(path), loops, cfg, folder)

    def test_a_loop_closes_opens_and_undoes(self):
        for multimodal in (False, True):
            path = make(self.folder / str(multimodal), multimodal)
            plain = Adapter(checkpoint.load(path), path, SETTINGS)
            before = plain.answers(self.PROMPTS), list(plain.logprobs(self.PROMPTS))
            for name, loops in self.LOOPS.items():
                with self.subTest(multimodal=multimodal, loops=name):
                    folder, openings = self.close(path, loops, multimodal, f"{multimodal} {name}")
                    closed, store = checkpoint.load(folder), Artifacts()
                    model = Adapter(closed, folder, SETTINGS)
                    self.assertEqual((model.answers(self.PROMPTS), list(model.logprobs(self.PROMPTS))), before)
                    bench_ = Workbench(closed, {}, store)
                    bench_.apply(open_up(closed, openings, store))
                    opened = Adapter(bench_.current, folder, SETTINGS)
                    after = opened.answers(self.PROMPTS), list(opened.logprobs(self.PROMPTS))
                    self.assertNotEqual(after[1], before[1])
                    # The search runs the original with its layers repeated; it must see what the edit will do.
                    with plain.looping(loops, self.settings(multimodal)):
                        during = plain.answers(self.PROMPTS), list(plain.logprobs(self.PROMPTS))
                    self.assertEqual(during[0], after[0])
                    for a, b in zip(during[1], after[1]):
                        self.assertLess(max(map(abs, map(float.__sub__, a, b))), 1e-9)
                    self.assertEqual((plain.answers(self.PROMPTS), list(plain.logprobs(self.PROMPTS))), before)
                    self.assertEqual(bench_.revert()["state_hash"], closed.state_hash)

    def test_transformers_alone_opens_the_file_and_its_cache_agrees(self):
        path = make(self.folder / "m")
        folder, openings = self.close(path, self.LOOPS["two ranges"], False, "closed")
        weights, store = checkpoint.load(folder), Artifacts()
        checkpoint.save(edits.build(weights, open_up(weights, openings, store), {}, store), folder / "model.safetensors")
        model = transformers.AutoModelForCausalLM.from_pretrained(folder)
        self.assertEqual(len(model.model.layers), 4 + 2 + 2)
        tokens = transformers.AutoTokenizer.from_pretrained(folder)(self.PROMPTS[5], return_tensors="pt").input_ids
        made = model.generate(input_ids=tokens, max_new_tokens=6, do_sample=False)
        again = model.generate(input_ids=tokens, max_new_tokens=6, do_sample=False, use_cache=False)
        self.assertEqual(made.tolist(), again.tolist())

    def test_a_config_that_counts_layers_differently_is_refused(self):
        path = make(self.folder / "m")
        settings = json.loads((path / "config.json").read_text())
        (path / "config.json").write_text(json.dumps(settings | {"num_hidden_layers": 9}))
        with self.assertRaisesRegex(GraftLabError, "does not say"):
            self.close(path, self.LOOPS["one range"], False, "closed")

    def test_a_closed_loop_that_changes_the_model_is_refused(self):
        path, other = make(self.folder / "m"), make(self.folder / "other", seed=1)
        cfg = {"eval": SETTINGS}
        pools = {"kl.dev": [{"prompt": p} for p in self.PROMPTS]}
        self.assertTrue(math.isclose(looping._compare(cfg, path, path, pools)["kl"], 0))
        with self.assertRaisesRegex(GraftLabError, "cannot be repeated"):
            looping._compare(cfg, path, other, pools)


if __name__ == "__main__":
    unittest.main()
