"""Teaching: training on known answers makes one more edit, held to the same gate."""

import unittest
from types import SimpleNamespace
from unittest import mock

from graftlab import adapters, checkpoint, config
from graftlab.checkpoint import Tensor
from graftlab.errors import ConfigError
from graftlab.export import export
from graftlab.harness import Run
from graftlab.teaching import run_teaching
from tests import stubs
from tests.stubs import scale
from tests.test_heal import number
from tests.test_run import RunCase
from tests.test_transformers import LETTERS, READY, SETTINGS, Case, make

TEACH = {"lessons": 40, "rank": 8, "learning_rate": 2e-2, "epochs": 12, "batch_size": 8, "keep": 1.0, "max_tokens": 4,
         "targets": ["*"]}
if READY:
    import torch

    from graftlab.adapters import delta, lora
    from graftlab.adapters.hf import Adapter


class Rules(RunCase):
    def begin(self, tensors):
        def teach(base, folder, settings, options, names, seed, lessons, protected, general, saved, say):
            self.names, self.lessons = names, lessons
            return tensors, {"generations": len(protected) + len(general)}

        def blend(old, new, strength):
            (a,), (b,) = old.values(), new.values()
            return number(a + strength * (b - a))

        teacher = SimpleNamespace(teach=mock.Mock(side_effect=teach), blend=blend, libraries=dict)
        for patch in (mock.patch.dict(adapters.HEALERS, stub="fake"), mock.patch.object(adapters, "healer", lambda _: teacher)):
            patch.start()
            self.addCleanup(patch.stop)
        self.teacher = teacher
        base = self.folder / "base"
        base.mkdir()
        checkpoint.save(stubs.model(), base / "model.safetensors")
        (base / "config.json").write_text('{"model_type": "stub"}')
        (base / "tokenizer.json").write_text("{}")
        lessons = [{"id": i, "prompt": f"lesson {i}", "answer": "yes"} for i in range(39)]
        shared = {"id": 99, "prompt": stubs.sources()["task"][0]["prompt"], "answer": "yes"}   # also a scored item
        spare = {"id": 100, "prompt": "lesson 100", "answer": "yes"}
        run = Run.create(self.folder / "run", stubs.task() | {"teach": TEACH}, base,
                         stubs.sources() | {"lessons": [*lessons, shared, spare]})
        self.addCleanup(run.close)
        return run

    def test_a_taught_model_goes_through_the_whole_gate(self):
        run = self.begin({"skill.task": number(0.7)})
        result = run_teaching(run)
        self.assertEqual(result["end"], "confirmed")
        self.assertNotIn("skill.frozen", self.names)   # a protected tensor
        self.assertEqual([op["op"] for op in run.edit(result["edit"])["body"]["ops"]], ["replace"])
        path = export(run, self.folder / "out")
        self.assertEqual(checkpoint.load(path)["skill.task"].values()[0], 0.7)
        self.assertEqual(run.base.rehash(), run.ledger.get("R1")["base"])
        self.assertEqual(run_teaching(run)["end"], "confirmed")   # asking again trains nothing
        self.assertEqual(self.teacher.teach.call_count, 1)

    def test_a_stop_between_teaching_and_its_edit_leaves_a_run_that_goes_on(self):
        run = self.begin({"skill.task": number(0.7)})
        append = run.ledger.append

        def stop(kind, *args, **more):
            if kind == "edit":
                raise KeyboardInterrupt
            return append(kind, *args, **more)

        with mock.patch.object(run.ledger, "append", stop), self.assertRaises(KeyboardInterrupt):
            run_teaching(run)
        self.assertEqual(run.ledger.find("teach"), [])
        self.assertEqual(run_teaching(run)["end"], "confirmed")

    def test_no_lesson_is_also_a_scored_item(self):
        run = self.begin({})
        self.assertEqual(run_teaching(run)["end"], "no effect: teaching did not lower the loss on held-back lessons")
        self.assertEqual(len(self.lessons), 40)
        self.assertFalse([item for item in self.lessons if not item["prompt"].startswith("lesson")])

    def test_harm_done_by_teaching_is_reverted(self):
        run = self.begin({"skill.task": number(0.7), "skill.math": number(0.4)})
        self.assertEqual(run_teaching(run)["end"], "reverted: protected.math")

    def test_a_model_that_drifts_too_far_is_weakened_until_it_fits(self):
        """The stub's KL follows its `drift` weight, so the strongest version that fits is known."""
        run = self.begin({"skill.task": number(0.9), "skill.drift": number(2.0)})
        result = run_teaching(run)
        tried = [r["body"]["kl"] for r in run.ledger.find("guard", mode="screen")]
        budget = run.cfg["gate"]["kl_budget"]
        self.assertTrue(all(kl >= budget for kl in tried[:-1]) and tried[-1] < budget and len(tried) > 1, tried)
        self.assertEqual(result["end"], "confirmed")
        strength = result["strength"]
        self.assertAlmostEqual(checkpoint.load(export(run, self.folder / "out"))["skill.task"].values()[0],
                               0.5 + strength * 0.4)
        self.refused("weaken", run.weaken, result["edit"], 0.5)   # only the taught model itself

    def test_teaching_is_off_unless_the_task_asks_for_it(self):
        run = self.start()
        run.baseline()
        self.refused("teach", run.teach)

    def test_a_taught_model_is_not_healed_and_cannot_be_proposed_by_hand(self):
        run = self.begin({"skill.task": number(0.7)})
        run.baseline()
        taught = run.teach()["body"]["taught"]
        self.refused("heal", run.heal, taught)
        self.refused("replace", run.propose_edit, run.edit(taught)["body"]["ops"])
        self.refused("dev_first", run.run_eval, taught, "held_out")
        self.assertTrue(run.propose_edit(scale(task=1.2))["body"]["check"]["ok"])

    def test_settings_that_make_no_sense_are_named(self):
        for change, message in (({"rank": 0}, "teach.rank"), ({"targets": []}, "teach.targets")):
            with self.subTest(change), mock.patch.dict(adapters.HEALERS, stub="fake"), \
                    self.assertRaisesRegex(ConfigError, message):
                config.validate(stubs.task() | {"teach": TEACH | change})
        with self.assertRaisesRegex(ConfigError, "cannot be taught"):
            config.validate(stubs.task() | {"teach": TEACH})


@unittest.skipUnless(READY, "PyTorch and transformers are not installed")
class Training(Case):
    def setUp(self):
        super().setUp()
        self.path = make(self.folder / "m", multimodal=True)
        self.base = checkpoint.load(self.path)
        self.names = [n for n in self.base if ".layers." in n and "_proj" in n and len(self.base[n].shape) == 2]
        # A rule a tiny random model can pick up: answer with the prompt's first letter
        self.lessons = [{"prompt": a + b, "answer": a} for a in LETTERS[:4] for b in LETTERS[:20]]
        self.others = [{"prompt": p, "answer": "-"} for p in self.PROMPTS[8:]]

    def teach(self, saved=None, **options):
        return lora.teach(self.base, self.path, SETTINGS, TEACH | options, self.names, 0, self.lessons, self.others,
                          self.others, saved)

    def test_it_learns_the_lessons_and_repeats_itself(self):
        tensors, report = self.teach()
        self.assertLess(report["after"]["loss"], 0.7 * report["before"]["loss"])
        self.assertEqual(report["held_back"], 8)
        self.assertTrue(set(tensors) <= set(self.names))
        model = Adapter(self.base.replace(tensors), self.path, SETTINGS)
        old = Adapter(self.base, self.path, SETTINGS)
        prompts = [item["prompt"] for item in self.lessons]
        right = [sum(text == item["answer"] for text, item in zip(m.answers(prompts), self.lessons)) for m in (old, model)]
        self.assertGreater(right[1], right[0] + 20)
        taught = lora.Trainee(self.base.replace(tensors), self.path, SETTINGS, four_bit=False)
        with torch.no_grad():   # counting by loss must agree with counting real answers, up to 16-bit rounding
            self.assertAlmostEqual(taught.lesson_loss([taught.spell(x) for x in self.lessons])[1], right[1], delta=3)
        self.assertEqual({n: t.digest for n, t in self.teach()[0].items()}, {n: t.digest for n, t in tensors.items()})

    def test_blending_goes_part_of_the_way(self):
        old, new = (Tensor("BF16", (2,), torch.tensor(v, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes())
                    for v in ([1.0, 2.0], [2.0, -2.0]))
        self.assertEqual(list(lora.blend(old, new, 0.5).values()), [1.5, 0.0])

    def test_a_stopped_run_goes_on_to_the_same_result(self):
        class Stop(Exception):
            pass

        saved, seen = self.folder / "state", []

        def say(line):
            seen.append(line)
            if line.startswith("step 60"):
                raise Stop

        whole, _ = self.teach()
        with mock.patch.object(lora, "SAVE_EVERY", 20):
            with self.assertRaises(Stop):
                lora.teach(self.base, self.path, SETTINGS, TEACH, self.names, 0, self.lessons, self.others, self.others,
                           saved, say)
            tensors, _ = self.teach(saved)
        self.assertEqual({n: t.digest for n, t in tensors.items()}, {n: t.digest for n, t in whole.items()})

    def test_filling_up_short_rows_changes_nothing(self):
        model = lora.Trainee(self.base, self.path, SETTINGS, four_bit=False)
        model.model.float()
        rows = [model.spell({"prompt": p, "answer": p[:n + 1]}) for n, p in enumerate(self.PROMPTS[:3])]
        with torch.no_grad():
            together = float(model.lesson_loss(rows)[0])
            alone = sum(float(model.lesson_loss([row])[0]) for row in rows)
        self.assertAlmostEqual(together, alone, delta=1e-4 * alone)

    def test_the_faster_cpu_path_gives_the_same_numbers(self):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
        torch.manual_seed(0)
        query, key, value = (torch.randn(2, 9, heads, 8) for heads in (2, 2, 4))
        rates = {"g": -torch.rand(2, 9, 4), "beta": torch.rand(2, 9, 4)}
        for state in (None, torch.randn(2, 4, 8, 8)):
            slow, fast = (rule(query, key, value, **rates, initial_state=state, output_final_state=True,
                               use_qk_l2norm_in_kernel=True)
                          for rule in (qwen.torch_recurrent_gated_delta_rule, delta.gated_delta_rule))
            for a, b in zip(slow, fast):
                self.assertLess(float((a - b).abs().max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
