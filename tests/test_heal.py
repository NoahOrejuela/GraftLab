"""Healing: a trained repair is one more edit, held to the same gate and undone the same way."""

import os
import struct
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from graftlab import adapters, bench, checkpoint, config, edits
from graftlab.autopilot import run_autopilot
from graftlab.checkpoint import Tensor
from graftlab.edits import Artifacts, UnitRule, Workbench
from graftlab.errors import ConfigError, GraftLabError
from graftlab.export import export
from graftlab.harness import Run
from tests import stubs
from tests.stubs import scale
from tests.test_run import RunCase
from tests.test_transformers import READY, SETTINGS, WORDS, Case, make

BNB = READY and find_spec("bitsandbytes")
HEAL = {"method": "lora", "rank": 8, "learning_rate": 1e-2, "epochs": 2, "batch_size": 4, "max_tokens": 4,
        "targets": ["*"]}
if READY:
    import torch

    from graftlab.adapters import lora
    from graftlab.adapters.hf import Adapter


def pretend(change):
    """A healer that trains nothing. `change` takes the edited weights and the trainable names."""
    def heal(base, edited, folder, settings, options, names, seed, task, protected, general):
        generations = 2 * len(task) + len(protected) + len(general)
        return change(edited, names), {"distance_before": 1.0, "distance_after": 0.5, "generations": generations}

    fake = SimpleNamespace(heal=mock.Mock(side_effect=heal), libraries=dict)
    patches = mock.patch.dict(adapters.HEALERS, stub="fake", toy="fake"), mock.patch.object(adapters, "healer", lambda _: fake)
    return fake, patches


def number(value):
    return Tensor("F64", (1, 1), struct.pack("<d", value))


class Rules(RunCase):
    def begin(self, change, heal=HEAL, **changes):
        self.fake, patches = pretend(change)
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        run = self.start(heal=heal, **changes)
        run.baseline()
        return run, run.propose_edit(scale(task=1.2))["edit"]

    def test_a_healed_edit_goes_through_the_whole_gate(self):
        run, name = self.begin(lambda edited, names: {"skill.code": number(0.65)})
        before = run.budget()
        record = run.heal(name)
        healed = record["body"]["healed"]
        self.assertEqual(run.heal(name)["id"], record["id"])   # asking again trains nothing
        self.assertEqual(self.fake.heal.call_count, 1)
        self.assertNotIn("skill.task", self.fake.heal.call_args.args[5])     # the edit's own tensor
        self.assertNotIn("skill.frozen", self.fake.heal.call_args.args[5])   # a protected tensor
        after = run.budget()
        self.assertEqual(after["edits"][0], before["edits"][0] + 1)
        self.assertEqual(after["generations"][0] - before["generations"][0], config.heal_cost(run.cfg))
        self.refused("records", run.accept, healed, "keep")
        self.refused("dev_first", run.run_eval, healed, "held_out")
        run.run_eval(healed, "dev")
        run.predict(healed, 0.1, "none")
        records = [run.run_eval(healed, "held_out")["id"], run.guard_report(healed, "full")["id"]]
        self.assertEqual(run.accept(healed, "keep", records)["body"]["decision"], "keep")
        self.assertEqual(run.final_check()["body"]["decision"], "confirmed")
        path = export(run, self.folder / "out")
        self.assertEqual(checkpoint.load(path).rehash(), run.edit(healed)["body"]["check"]["state_hash"])
        self.assertEqual(checkpoint.load(path)["skill.code"].values()[0], 0.65)
        self.assertEqual(run.base.rehash(), run.ledger.get("R1")["base"])

    def test_harm_done_by_healing_is_reverted(self):
        run, name = self.begin(lambda edited, names: {"skill.math": number(0.4)})
        healed = run.heal(name)["body"]["healed"]
        run.run_eval(healed, "dev")
        run.predict(healed, 0.1, "none")
        records = [run.run_eval(healed, "held_out")["id"], run.guard_report(healed, "full")["id"]]
        self.assertEqual(run.accept(healed, "keep", records)["body"]["failed"], ["protected.math"])

    def test_healing_that_does_not_help_makes_no_edit(self):
        run, name = self.begin(lambda edited, names: {})
        self.assertIsNone(run.heal(name)["body"]["healed"])
        self.assertEqual(run.budget()["edits"][0], 1)

    def test_healing_cannot_be_used_to_get_around_the_rules(self):
        run, name = self.begin(lambda edited, names: {"skill.code": number(0.65)})
        healed = run.heal(name)["body"]["healed"]
        self.refused("heal", run.heal, healed)   # no healing of a healed model
        self.refused("replace", run.propose_edit, run.edit(healed)["body"]["ops"])
        self.refused("unknown_edit", run.heal, "e-none")
        only = HEAL | {"targets": ["skill.task", "skill.frozen"]}
        self.setUp()
        run, name = self.begin(lambda edited, names: {}, heal=only)
        self.refused("heal", run.heal, name)

    def test_the_example_task_leaves_room_to_heal(self):
        cfg = config.load(Path(__file__).parent.parent / "task.example.toml")
        self.assertEqual(cfg["heal"]["method"], "none")
        for method in ("qlora", "lora"):
            cfg["heal"]["method"] = method
            config.validate(cfg)

    def test_healing_is_off_unless_chosen(self):
        run = self.start()
        run.baseline()
        self.refused("heal", run.heal, run.propose_edit(scale(task=1.2))["edit"])
        for change in ({"method": "magic"}, {"method": "lora"}, {"method": "lora", "rank": 0}):
            with self.subTest(change), self.assertRaisesRegex(ConfigError, "heal.method"
                                                              if change.get("rank") is None else "heal.rank"):
                stubs.config.validate(stubs.task(heal=change))


class Autopilot(RunCase):
    def go(self, change):
        fake, patches = pretend(change)
        cfg = bench.task()
        cfg["heal"] |= HEAL | {"targets": ["layers.*"]}
        cfg["budget"]["max_generations"] = 18000
        weights, _ = bench.model("planted", 0)
        checkpoint.save(weights, self.folder / "model.safetensors")
        with patches[0], patches[1]:
            run = Run.create(self.folder / "run", cfg, self.folder / "model.safetensors", bench.items(seed=0))
            self.addCleanup(run.close)
            return run, run_autopilot(run)

    def test_the_healed_edit_is_judged_first(self):
        def tiny(edited, names):
            name = names[0]
            raw = bytearray(edited[name].data)
            raw[0] ^= 1   # the last bit of one weight
            return {name: Tensor(edited[name].dtype, edited[name].shape, bytes(raw))}

        run, result = self.go(tiny)
        self.assertEqual(result["end"], "confirmed")
        self.assertEqual(result["edit"], result["healing"]["healed"])
        self.assertEqual(run.edit(result["edit"])["body"]["ops"][-1]["op"], "replace")

    def test_a_ruined_healing_falls_back_to_the_edit_itself(self):
        def ruin(edited, names):
            return {n: Tensor(edited[n].dtype, edited[n].shape, bytes(len(edited[n].data))) for n in names}

        run, result = self.go(ruin)
        self.assertEqual(result["end"], "confirmed")
        self.assertNotEqual(result["edit"], result["healing"]["healed"])
        self.assertFalse(run.ledger.find("eval", edit=result["healing"]["healed"], pool="held_out"))   # no look spent


@unittest.skipUnless(READY, "PyTorch and transformers are not installed")
class Training(Case):
    """Mask a third of one layer's units and train the rest of the model back toward the original.

    A random model has no pattern to learn, so the prompts repeat, and the gap is measured on prompts it has seen.
    """

    def setUp(self):
        super().setUp()
        self.path = make(self.folder / "m", multimodal=True)
        self.base = checkpoint.load(self.path)
        self.rule = UnitRule(self.prefix(True) + ".mlp.down_proj.weight")
        self.ops = [{"op": "mask_units", "kind": "it", "layer": 1, "ids": list(range(16))}]
        self.edited = edits.build(self.base, self.ops, {"it": self.rule}, Artifacts())
        self.names = [n for n in self.base if ".layers." in n and ("_proj" in n) and len(self.base[n].shape) == 2
                      and self.base[n].digest == self.edited[n].digest]
        self.items = [{"prompt": p, "answer": "-"} for p in self.PROMPTS]

    def heal(self, method, **options):
        return lora.heal(self.base, self.edited, self.path, SETTINGS, HEAL | {"method": method} | options, self.names, 0,
                         [], self.items * 3, self.items)

    def gap(self, weights):
        """How far the full-precision model is from the original in next-token KL."""
        base, now = (torch.tensor([list(row) for row in Adapter(w, self.path, SETTINGS).logprobs(self.PROMPTS)])
                     for w in (self.base, weights))
        return float((base.exp() * (base - now)).sum(-1).mean())

    def check(self, method):
        tensors, report = self.heal(method)
        self.assertLess(report["distance_after"], report["distance_before"])
        self.assertTrue(set(tensors) <= set(self.names))
        self.assertEqual(report["lessons"]["protected"] + report["lessons"]["general"], 4 * len(self.items))
        artifacts = Artifacts(self.folder / method)
        ops = self.ops + [{"op": "replace", "tensor": n, "before": "sha256:" + self.edited[n].digest,
                           "value": artifacts.add(t)} for n, t in tensors.items()]
        workbench = Workbench(self.base, {"it": self.rule}, Artifacts(self.folder / method))
        start = workbench.current.rehash()
        workbench.apply(ops)
        name = self.rule.tensor.format(layer=1)
        self.assertEqual(workbench.current[name].digest, self.edited[name].digest)   # what was cut stays cut
        healed = workbench.current
        workbench.revert()
        self.assertEqual(workbench.current.rehash(), start)
        self.assertEqual({n: t.digest for n, t in self.heal(method)[0].items()}, {n: t.digest for n, t in tensors.items()})
        return healed

    def test_full_precision_healing_closes_the_gap_and_undoes_exactly(self):
        self.assertLess(self.gap(self.check("lora")), self.gap(self.edited))

    @unittest.skipUnless(BNB, "bitsandbytes is not installed")
    def test_4_bit_healing_learns_and_undoes_exactly(self):
        """No check in full precision: rounding a random model to 4 bits gives a different model, so little carries over."""
        self.check("qlora")

    @unittest.skipUnless(BNB, "bitsandbytes is not installed")
    def test_4_bit_really_is_4_bit(self):
        model = lora.Trainee(self.base, self.path, SETTINGS, four_bit=True)
        layer = dict(model.model.named_modules())[self.names[0].removesuffix(".weight")]
        self.assertEqual((type(layer).__name__, layer.weight.dtype), ("Linear4bit", torch.uint8))
        self.assertEqual(layer.weight.numel(), self.base[self.names[0]].size // 2)
        self.assertNotIn("Linear4bit", type(model.model.get_output_embeddings()).__name__)

    def test_merged_weights_act_like_the_model_that_was_trained(self):
        wide = {n: Tensor("F64", t.shape, torch.tensor(t.values(), dtype=torch.float64).numpy().tobytes())
                for n, t in self.base.items()}
        weights = checkpoint.Weights(wide)
        model = lora.Trainee(weights, self.path, SETTINGS, four_bit=False)
        pairs = model.grow(self.names, 4, 0)
        with torch.no_grad():
            for i, (_, up) in enumerate(pairs.values()):
                up.copy_(torch.randn(up.shape, generator=torch.Generator().manual_seed(i)) * 0.1)
        live = list(model.logprobs(self.PROMPTS[:4]))
        merged = weights.replace({n: lora._merge(n, weights[n], *pair) for n, pair in pairs.items()})
        self.assertNotEqual(live[0], next(iter(Adapter(weights, self.path, SETTINGS).logprobs(self.PROMPTS[:1]))))
        for a, b in zip(live, Adapter(merged, self.path, SETTINGS).logprobs(self.PROMPTS[:4])):
            self.assertLess(max(abs(x - y) for x, y in zip(a, b)), 1e-4)

    def test_the_teacher_on_the_task_is_whoever_was_right(self):
        prompts = self.PROMPTS
        old, new = (Adapter(w, self.path, SETTINGS).answers(prompts) for w in (self.base, self.edited))
        differ = [i for i in range(len(prompts)) if old[i] != new[i] and old[i].strip() and new[i].strip()]
        self.assertGreater(len(differ), 3)
        a, b, c = differ[:3]
        task = [{"prompt": prompts[a], "answer": new[a]}, {"prompt": prompts[b], "answer": old[b]},
                {"prompt": prompts[c], "answer": "neither"}]
        _, report = lora.heal(self.base, self.edited, self.path, SETTINGS, HEAL, self.names, 0, task, self.items, [])
        self.assertEqual((report["lessons"]["task_from_edited"], report["lessons"]["task_from_base"]), (1, 1))

    def test_a_missing_library_is_named_before_any_work(self):
        with mock.patch.dict("sys.modules", bitsandbytes=None), self.assertRaisesRegex(GraftLabError, "pip install"):
            self.heal("qlora")


if __name__ == "__main__":
    unittest.main()
