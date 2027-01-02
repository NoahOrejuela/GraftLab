"""Transplants: neurons of a larger model planted in a smaller one, held to the same gate and compared with a control."""

import json
import unittest
from types import SimpleNamespace
from unittest import mock

from graftlab import adapters, checkpoint, config
from graftlab.cards import credit
from graftlab.errors import ConfigError, GraftLabError
from graftlab.export import export
from graftlab.harness import Run
from graftlab.transplanting import run_transplant
from tests import stubs
from tests.test_heal import number
from tests.test_run import RunCase
from tests.test_transformers import LETTERS, READY, SETTINGS, WORDS, Case, make

PLAN = {"donor": "maker/Large", "lessons": 40, "read": 30, "neurons": 12, "per_layer": 8, "strengths": [1.0, 0.5],
        "control": True, "epochs": 0, "learning_rate": 1e-2, "batch_size": 8, "keep": 1.0, "max_tokens": 4}
if READY:
    import torch
    import transformers

    from graftlab.adapters import donor, lora, transplant


def scored(right, loss=1.0):
    return {"planted": {"right": right, "loss": loss, "distance": 0.01, "strength": 1.0}, "trials": []}


class Rules(RunCase):
    def begin(self, tensors, **plan):
        def plant(base, folder, source, settings, options, allowed, seed, lessons, protected, general, saved, say):
            self.allowed = allowed
            report = {"before": {"right": 0.5, "loss": 2.0, "distance": 0.0}, "real": scored(0.6), "scrambled": scored(0.55),
                      "neurons": 12, "layers": [1, 2], "generations": len(protected) + len(general)}
            return tensors, report

        planter = SimpleNamespace(transplant=mock.Mock(side_effect=plant), libraries=dict,
                                  blend=lambda old, new, s: number(old.values()[0] + s * (new.values()[0] - old.values()[0])))
        for patch in (mock.patch.dict(adapters.PLANTERS, stub="fake"), mock.patch.object(adapters, "planter", lambda _: planter),
                      mock.patch.object(adapters, "healer", lambda _: planter)):
            patch.start()
            self.addCleanup(patch.stop)
        self.planter = planter
        base = self.folder / "base"
        base.mkdir()
        checkpoint.save(stubs.model(), base / "model.safetensors")
        (base / "config.json").write_text('{"model_type": "stub"}')
        (base / "tokenizer.json").write_text("{}")
        lessons = [{"id": i, "prompt": f"lesson {i}", "answer": "yes"} for i in range(40)]
        run = Run.create(self.folder / "run", stubs.task() | {"transplant": PLAN | plan}, base,
                         stubs.sources() | {"lessons": lessons})
        self.addCleanup(run.close)
        return run

    def test_planted_neurons_go_through_the_whole_gate_and_are_credited(self):
        run = self.begin({"skill.task": number(0.7)})
        result = run_transplant(run, "donor")
        self.assertEqual(result["end"], "confirmed")
        self.assertNotIn("skill.frozen", self.allowed)
        self.assertEqual(result["credit"], "50% of held-back lessons right before, 60% as planted (scrambled neurons 55%)")
        path = export(run, self.folder / "out")
        card = (path / "OPERATION_CARD.md").read_text()
        self.assertIn("planted 12 neurons of maker/Large in layers 1 to 2", card)
        self.assertIn("scrambled neurons 55%", card)
        self.assertEqual(run_transplant(run, "donor")["end"], "confirmed")   # asking again plants nothing
        self.assertEqual(self.planter.transplant.call_count, 1)

    def test_it_can_be_weakened_but_not_healed(self):
        run = self.begin({"skill.task": number(0.9), "skill.drift": number(2.0)})
        result = run_transplant(run, "donor")
        self.assertEqual(result["end"], "confirmed")
        self.assertLess(result["strength"], 1)
        self.refused("heal", run.heal, result["edit"])

    def test_nothing_gained_ends_the_run(self):
        self.assertIn("no effect", run_transplant(self.begin({}), "donor")["end"])

    def test_it_is_off_unless_the_task_asks_for_it(self):
        run = self.start()
        run.baseline()
        self.refused("transplant", run.transplant, "donor")

    def test_settings_that_make_no_sense_are_named(self):
        from tests.test_teach import TEACH
        for change, message in (({"transplant": PLAN | {"neurons": 0}}, "transplant.neurons"),
                                ({"transplant": PLAN, "teach": TEACH}, "only one of them")):
            with self.subTest(message), mock.patch.dict(adapters.PLANTERS, stub="fake"), \
                    mock.patch.dict(adapters.HEALERS, stub="fake"), self.assertRaisesRegex(ConfigError, message):
                config.validate(stubs.task() | change)
        with self.assertRaisesRegex(ConfigError, "nothing can be planted"):
            config.validate(stubs.task() | {"transplant": PLAN})

    def test_credit_tells_planting_from_training(self):
        body = {"before": {"right": 0.5}, "real": scored(0.5) | {"trained": {"right": 0.9}},
                "scrambled": scored(0.4) | {"trained": {"right": 0.8}}}
        self.assertEqual(credit(body), "50% of held-back lessons right before, 50% as planted (scrambled neurons 40%), "
                                       "90% after training them (scrambled neurons 80%)")


def larger(folder, seed=1):
    """A tiny random Qwen3.5 with experts, twice as wide as the small one."""
    torch.manual_seed(seed)
    text = dict(vocab_size=WORDS + 1, hidden_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
                num_experts=6, num_experts_per_tok=2, moe_intermediate_size=24, shared_expert_intermediate_size=16,
                eos_token_id=WORDS, initializer_range=0.3, max_position_embeddings=128)
    model = transformers.Qwen3_5MoeForCausalLM(transformers.Qwen3_5MoeTextConfig(**text))
    model.save_pretrained(folder)
    vocab = {**{letter: i for i, letter in enumerate(LETTERS)}, "<|endoftext|>": WORDS}
    transformers.models.qwen3_5.Qwen3_5Tokenizer(vocab=vocab, merges=[]).save_pretrained(folder)
    return folder


TEXTS = [[1, 2, 3, 4], [5, 6], [7, 8, 9, 10, 11, 12], [3]]


@unittest.skipUnless(READY, "PyTorch and transformers are not installed")
class Donors(Case):
    def test_reading_layer_by_layer_matches_transformers(self):
        """With experts and without. Texts of different lengths share a batch."""
        paths = {"experts": larger(self.folder / "large"), "dense": make(self.folder / "small", multimodal=True)}
        for name, path in paths.items():
            with self.subTest(name), torch.no_grad():
                model = transformers.AutoModelForImageTextToText if name == "dense" else transformers.AutoModelForCausalLM
                model = model.from_pretrained(path, dtype=torch.float32)
                seen = [model(input_ids=torch.tensor([t]), output_hidden_states=True, use_cache=False).hidden_states
                        for t in TEXTS]
                for layer in donor.Donor(path, torch.float32).run(TEXTS, last=2):   # the last one is normed in `seen`
                    theirs = torch.cat([states[layer.number + 1][0] for states in seen])
                    self.assertLess(float((layer.after - theirs).abs().max()), 1e-4 * float(theirs.abs().max()))

    def test_fp8_files_are_read_with_the_scale_of_each_block(self):
        from safetensors.torch import save_file
        path = larger(self.folder / "large")
        tensors = {name: t for name, t in donor.Donor(path, torch.float32)._files.items()}
        name = "model.layers.0.mlp.experts.0.gate_proj.weight"
        old = tensors[name].get_tensor(name)
        small = torch.nn.functional.pad(old, (0, 136 - 64)).to(torch.float8_e4m3fn)   # wider than one block
        scales = torch.tensor([[2.0, 3.0]], dtype=torch.bfloat16)
        rest = {n: f.get_tensor(n) for n, f in tensors.items() if n != name}
        for file in path.glob("*.safetensors"):
            file.unlink()
        save_file(rest | {name: small, name + "_scale_inv": scales}, path / "model.safetensors")
        read = donor.Donor(path, torch.float32).tensor(name)
        want = small.float() * torch.cat([torch.full((128,), 2.0), torch.full((8,), 3.0)])
        self.assertTrue(torch.equal(read, want))

    def test_a_model_of_another_family_is_refused(self):
        path = larger(self.folder / "large")
        settings = json.loads((path / "config.json").read_text())
        (path / "config.json").write_text(json.dumps({"model_type": "llama", "vocab_size": settings["vocab_size"]}))
        with self.assertRaisesRegex(GraftLabError, "no neurons can be taken"):
            donor.Donor(path)


@unittest.skipUnless(READY, "PyTorch and transformers are not installed")
class Planting(Case):
    def setUp(self):
        super().setUp()
        self.path, self.large = make(self.folder / "m", multimodal=True), larger(self.folder / "large")
        self.base = checkpoint.load(self.path)
        self.allowed = [n for n in self.base if ".mlp." in n]
        self.lessons = [{"prompt": a + b, "answer": a} for a in LETTERS[:4] for b in LETTERS[:20]]
        self.others = [{"prompt": p, "answer": "-"} for p in self.PROMPTS]

    def plant(self, saved="saved", allowed=None, **options):
        return transplant.transplant(self.base, self.path, self.large, SETTINGS, PLAN | options, allowed or self.allowed, 0,
                                     self.lessons, self.others, self.others, self.folder / saved)

    def test_merged_weights_answer_as_the_running_model_did(self):
        model = lora.Trainee(self.base, self.path, SETTINGS, four_bit=False)
        model.model.float()
        torch.manual_seed(3)
        grafts = {1: transplant.Graft(torch.tensor([4, 30]), *(0.3 * torch.randn(2, 32) for _ in range(3)))}
        rows = [model.spell(x) for x in self.lessons[:8]]
        with torch.no_grad():
            plain = float(model.lesson_loss(rows)[0])
            with transplant.planted(model, grafts, 0.5) as plant:
                live = float(model.lesson_loss(rows)[0])
            self.assertEqual(float(model.lesson_loss(rows)[0]), plain)   # and nothing of it stays
        tensors = transplant.merged(self.base, transplant.home(model.model), grafts, plant.parts)
        self.assertEqual(len(tensors), 3)
        new = lora.Trainee(self.base.replace(tensors), self.path, SETTINGS, four_bit=False)
        new.model.float()
        with torch.no_grad():
            self.assertAlmostEqual(float(new.lesson_loss(rows)[0]), live, delta=0.02 * abs(live - plain))
        self.assertGreater(abs(live - plain), 1e-3)

    def test_the_whole_transplant(self):
        tensors, report = self.plant(epochs=3)
        self.assertEqual({len(report[kind]["trials"]) for kind in transplant.KINDS}, {2})
        self.assertLessEqual(report["neurons"], 12)
        self.assertNotIn("trained", report["role"])
        self.assertEqual(sum(map(len, report["origins"].values())), report["neurons"])
        self.assertLess(report["real"]["trained"]["loss"], report["before"]["loss"])
        self.assertTrue(tensors and set(tensors) <= set(self.allowed))
        layers = {int(n.split("layers.")[1].split(".")[0]) for n in tensors}
        self.assertEqual(sorted(layers), report["layers"])
        for name, tensor in tensors.items():   # only the chosen slots differ
            old, new = (lora.stored(t) for t in (self.base[name], tensor))
            changed = (old != new).any(0 if "down" in name else 1).sum()
            self.assertLessEqual(int(changed), 8)
        again, _ = self.plant("other", epochs=3)
        self.assertEqual({n: t.digest for n, t in again.items()}, {n: t.digest for n, t in tensors.items()})

    def test_a_protected_matrix_stops_it(self):
        with self.assertRaisesRegex(GraftLabError, "which the task protects"):
            self.plant(epochs=3, allowed=["none"])

    def test_models_that_split_text_differently_are_refused(self):
        vocab = {**{letter: WORDS - 1 - i for i, letter in enumerate(LETTERS)}, "<|endoftext|>": WORDS}
        transformers.models.qwen3_5.Qwen3_5Tokenizer(vocab=vocab, merges=[]).save_pretrained(self.large)
        with self.assertRaisesRegex(GraftLabError, "same tokens"):
            self.plant()


@unittest.skipUnless(READY, "PyTorch and transformers are not installed")
class SameDonor(Case):
    def test_neurons_of_an_identical_model_come_through_unchanged(self):
        """With the model as its own donor, a candidate has to be the neuron it says it is, at its own strength."""
        path = make(self.folder / "m")
        model = lora.Trainee(checkpoint.load(path), path, SETTINGS, four_bit=False)
        model.model.float()
        prompts = [a + b + c for a in LETTERS[:20] for b in LETTERS[20:30] for c in LETTERS[30:34]]
        rows = [model.spell({"prompt": p, "answer": p[0]}) for p in prompts]
        seen = transplant.Reading(model, rows, [model._encode(p)[0].tolist() for p in self.PROMPTS], 0)
        found, fits = transplant.search(donor.Donor(path), seen, 8, 0, self.folder)
        (self.folder / "layer-2.pt").unlink()   # as if it had stopped there
        again, same = transplant.search(donor.Donor(path), seen, 8, 0, self.folder)
        self.assertEqual(same, fits)
        for one, other in ((a, b) for kind in found for a, b in zip(found[kind], again[kind], strict=True)):
            self.assertTrue(torch.equal(one.down, other.down) and one.origin == other.origin)
        self.assertEqual([fit["layer"] for fit in fits], [0, 1, 2, 3])
        for one in found["real"]:
            mlp = seen.layers[one.layer][1]
            for i, (layer, expert, n) in enumerate(one.origin[:8]):
                self.assertEqual((layer, expert), (one.layer, None))
                self.assertGreater(float(one.match[i]), 0.97)
                for mine, own in ((one.gate[i], mlp.gate_proj.weight[n]), (one.up[i], mlp.up_proj.weight[n]),
                                  (one.down[i], mlp.down_proj.weight[:, n])):
                    self.assertLess(float((mine - own).norm() / own.norm()), 0.1)
        for one in found["scrambled"]:
            self.assertLess(float(one.match[:8].abs().max()), 0.9)


@unittest.skipUnless(READY, "PyTorch and transformers are not installed")
class Maps(unittest.TestCase):
    def test_a_neuron_of_a_rotated_copy_comes_back_as_it_was(self):
        """If the large model held the small one's states, turned and padded, the maps have to undo exactly that."""
        torch.manual_seed(0)
        small = torch.randn(4000, 16)
        turn = torch.linalg.qr(torch.randn(32, 16)).Q.T   # 16 to 32 dimensions, lengths kept
        large, checked = small @ turn, torch.arange(4000) % 8 == 0
        there, read = transplant.ridge(small, large, checked, center=False)
        back, write = transplant.ridge(large, small, checked, center=True)
        self.assertGreater(float(write.min()), 0.99)
        gate, down = torch.randn(2, 16)
        self.assertLess(float(((gate @ turn) @ there.T - gate).norm() / gate.norm()), 0.01)
        self.assertLess(float(((down @ turn) @ back - down).norm() / down.norm()), 0.01)


if __name__ == "__main__":
    unittest.main()
