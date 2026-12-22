"""The transformers adapter on tiny random Qwen3.5 models. Skipped when PyTorch or transformers is not installed."""

import copy
import os
import tempfile
import unittest
import weakref
from importlib.util import find_spec
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
READY = find_spec("torch") and find_spec("transformers")
if READY:
    import torch
    import transformers

    from graftlab.adapters.hf import Adapter

from graftlab import checkpoint, dtypes, edits
from graftlab.adapters import Removal
from graftlab.edits import Artifacts, UnitRule, Workbench
from graftlab.errors import GraftLabError
from graftlab.harness import Run
from graftlab.trial import run_trial
from tests import stubs
from tests.stubs import judge

SETTINGS = {"adapter": "transformers", "decode": "greedy", "device": "cpu", "batch_size": 8, "max_new_tokens": 4}
LETTERS = "abcdefghijklmnopqrstuvwxyz0123456789!#$%&*+-/=?@^~:;"   # one case, since pools ignore case
WORDS = len(LETTERS)   # one token per letter


def make(folder: Path, multimodal: bool = False, seed: int = 0) -> Path:
    """Four layers, so both linear and full attention appear. The real checkpoints use the multimodal class."""
    torch.manual_seed(seed)
    text = dict(vocab_size=WORDS + 1, hidden_size=32, intermediate_size=48, num_hidden_layers=4, num_attention_heads=2,
                num_key_value_heads=1, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                linear_num_key_heads=2, linear_num_value_heads=4, eos_token_id=WORDS, initializer_range=0.3,
                max_position_embeddings=128)
    if multimodal:
        config = transformers.Qwen3_5Config(text_config=text, vision_config=dict(
            depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=32), eos_token_id=WORDS)
        model = transformers.Qwen3_5ForConditionalGeneration(config)
    else:
        model = transformers.Qwen3_5ForCausalLM(transformers.Qwen3_5TextConfig(**text))
    model.to(torch.bfloat16).save_pretrained(folder)
    vocab = {**{letter: i for i, letter in enumerate(LETTERS)}, "<|endoftext|>": WORDS}
    transformers.models.qwen3_5.Qwen3_5Tokenizer(vocab=vocab, merges=[]).save_pretrained(folder)
    return folder


@unittest.skipUnless(READY, "PyTorch and transformers are not installed")
class Case(unittest.TestCase):
    PROMPTS = [LETTERS[i] + LETTERS[(7 * i) % WORDS] + LETTERS[(11 * i + 3) % WORDS] + "f" * (i % 3) for i in range(24)]

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)

    def prefix(self, multimodal):
        return "model.language_model.layers.{layer}" if multimodal else "model.layers.{layer}"


class Qwen35(Case):
    def test_answers_match_transformers_own_loading(self):
        for multimodal in (False, True):
            with self.subTest(multimodal=multimodal):
                path = make(self.folder / str(multimodal), multimodal)
                ours = Adapter(checkpoint.load(path), path, SETTINGS)
                kind = transformers.Qwen3_5ForConditionalGeneration if multimodal else transformers.Qwen3_5ForCausalLM
                theirs = kind.from_pretrained(path, dtype=torch.bfloat16)
                answers = ours.answers(self.PROMPTS)
                self.assertGreater(len(set(answers)), 5)
                for prompt, answer, logs in zip(self.PROMPTS, answers, ours.logprobs(self.PROMPTS)):
                    tokens = ours.tokenizer(prompt, return_tensors="pt").input_ids
                    logits = theirs(input_ids=tokens).logits[0, -1]
                    self.assertTrue(torch.equal(torch.log_softmax(logits.double(), -1),
                                                torch.tensor(logs, dtype=torch.float64)))
                    first = int(logits.argmax())
                    self.assertEqual(answer[:1], "" if first == WORDS else LETTERS[first])

    def test_masking_a_unit_equals_silencing_it_in_the_running_model(self):
        """If unit 5 in an edit were a different neuron or head in the model, every localization would be wrong."""
        for multimodal in (False, True):
            path = make(self.folder / str(multimodal), multimodal)
            weights = checkpoint.load(path)
            for part, layer, block, ids in (("mlp.down_proj", 2, 1, [5, 40]), ("self_attn.o_proj", 3, 16, [1]),
                                            ("linear_attn.out_proj", 0, 8, [2])):
                with self.subTest(multimodal=multimodal, part=part):
                    rule = UnitRule(f"{self.prefix(multimodal)}.{part}.weight", 1, block)
                    op = {"op": "mask_units", "kind": "it", "layer": layer, "ids": ids}
                    masked = Adapter(edits.build(weights, [op], {"it": rule}, Artifacts()), path, SETTINGS)
                    live = Adapter(weights, path, SETTINGS)
                    plain = list(live.logprobs(self.PROMPTS))

                    def silence(_module, inputs):
                        x = inputs[0].clone()
                        for unit in ids:
                            x[..., unit * block:(unit + 1) * block] = 0
                        return (x,)

                    live._modules(rule)[layer].register_forward_pre_hook(silence)
                    silenced = list(live.logprobs(self.PROMPTS))
                    for a, b in zip(masked.logprobs(self.PROMPTS), silenced):
                        self.assertLess(max(abs(x - y) for x, y in zip(a, b)), 1e-9)
                    self.assertNotEqual(plain, silenced)

    def test_unit_sums_match_the_formula(self):
        path = make(self.folder / "m")
        model = Adapter(checkpoint.load(path), path, SETTINGS)
        rule = UnitRule("model.layers.{layer}.mlp.down_proj.weight")
        units, sums = model.unit_sums(rule, self.PROMPTS[:3], [[0], [1, 2], [0, 1, 2]])
        self.assertEqual((len(units), units[48 + 7]), (4 * 48, (1, 7)))
        for a, b, both in zip(*sums):
            self.assertAlmostEqual(a + b, both)
        caught = []
        mlp = model.model.model.layers[1].mlp
        mlp.register_forward_pre_hook(lambda _m, inputs: caught.append(inputs[0]))
        next(model.logprobs(self.PROMPTS[:1]))
        with torch.inference_mode():
            inside = mlp.act_fn(mlp.gate_proj(caught[0])) * mlp.up_proj(caught[0])
        self.assertAlmostEqual(sums[0][48 + 7], float(inside.double().abs().mean(dim=(0, 1))[7]), places=9)
        heads = UnitRule("model.layers.{layer}.self_attn.o_proj.weight", 1, 16)
        self.assertEqual(model.unit_sums(heads, self.PROMPTS[:1], [[0]])[0], [(3, 0), (3, 1)])   # one full-attention layer

    def test_effects_match_a_measured_slope(self):
        """Turn single units down by 0.1% in the running model and compare the change in loss."""
        path = make(self.folder / "m")
        wide = {n: checkpoint.Tensor("F64", t.shape, dtypes.encode("F64", t.values()))
                for n, t in checkpoint.load(path).items()}
        model = Adapter(checkpoint.Weights(wide), path, SETTINGS)
        items = [{"prompt": p, "answer": "xy"} for p in self.PROMPTS[:3]]
        for part, block, layer in (("mlp.down_proj", 1, 1), ("self_attn.o_proj", 16, 3)):
            rule = UnitRule("model.layers.{layer}." + part + ".weight", 1, block)
            units, (effects,) = model.unit_effects(rule, items, [[1.0, 0.5, 0.0]])

            def loss(unit, factor):
                def turn_down(_module, inputs):
                    x = inputs[0].clone()
                    x[..., unit * block:(unit + 1) * block] *= factor
                    return (x,)

                hook = model._modules(rule)[layer].register_forward_pre_hook(turn_down)
                total = 0.0
                for item, weight in zip(items, (1.0, 0.5)):
                    prompt = model._encode(item["prompt"])
                    tokens = torch.cat([prompt, model._encode(item["answer"])], 1)
                    with torch.inference_mode():
                        logs = model.model(input_ids=tokens).logits[0].log_softmax(-1)
                    total -= weight * sum(float(logs[prompt.shape[1] - 1 + i, t])
                                          for i, t in enumerate(tokens[0, prompt.shape[1]:]))
                hook.remove()
                return total

            for unit in (0, 1):
                slope = (loss(unit, 1.001) - loss(unit, 0.999)) / 0.002
                self.assertAlmostEqual(effects[units.index((layer, unit))], slope, delta=1e-3 * abs(slope) + 1e-6)

    def test_removing_a_direction_equals_editing_the_weights(self):
        """The search scores the running model and the gate scores an edit, so they must be the same model."""
        for multimodal in (False, True):
            path = make(self.folder / str(multimodal), multimodal)
            wide = checkpoint.Weights({n: checkpoint.Tensor("F64", t.shape, dtypes.encode("F64", t.values()))
                                       for n, t in checkpoint.load(path).items()})   # so that rounding hides nothing
            model, store = Adapter(wide, path, SETTINGS), Artifacts()
            layers = self.prefix(multimodal)
            direction = model.state_means(layers, self.PROMPTS[:5])[1]
            ref = store.add(checkpoint.Tensor("F64", (32,), dtypes.encode("F64", direction)))
            plain = list(model.logprobs(self.PROMPTS))
            for keep_norms in (False, True):
                removals = [Removal(f"{layers.format(layer=i)}.{part}.weight", direction, strength, keep_norms)
                            for i, part, strength in ((1, "mlp.down_proj", 1.3), (3, "self_attn.o_proj", 1.0),
                                                      (0, "linear_attn.out_proj", 0.5))]
                ops = [{"op": "orth", "tensor": r.tensor, "direction": ref, "strength": r.strength,
                        "keep_norms": keep_norms} for r in removals]
                edited = list(Adapter(edits.build(wide, ops, {}, store), path, SETTINGS).logprobs(self.PROMPTS))
                with model.removing(removals):
                    during = list(model.logprobs(self.PROMPTS))
                with self.subTest(multimodal=multimodal, keep_norms=keep_norms):
                    self.assertLess(max(abs(x - y) for a, b in zip(during, edited) for x, y in zip(a, b)), 1e-4)
                    self.assertGreater(max(abs(x - y) for a, b in zip(during, plain) for x, y in zip(a, b)), 0.1)
                    self.assertEqual(list(model.logprobs(self.PROMPTS)), plain)

    def test_state_means_are_what_each_layer_hands_on(self):
        path = make(self.folder / "m")
        model = Adapter(checkpoint.load(path), path, SETTINGS)
        means = model.state_means("model.layers.{layer}", self.PROMPTS[:2])
        with torch.inference_mode():
            states = [model.model(input_ids=model._encode(p), output_hidden_states=True).hidden_states
                      for p in self.PROMPTS[:2]]
        self.assertEqual(len(means), 4)
        for layer in range(3):   # transformers normalizes the last one before returning it
            want = sum(s[layer + 1][0, -1].double() for s in states) / 2
            self.assertTrue(torch.allclose(torch.tensor(means[layer], dtype=torch.float64), want))

    def test_undo_brings_back_the_same_answers(self):
        path = make(self.folder / "m")
        bench = Workbench(checkpoint.load(path), {"neurons": UnitRule("model.layers.{layer}.mlp.down_proj.weight")})
        before = list(Adapter(bench.current, path, SETTINGS).logprobs(self.PROMPTS))
        bench.apply([{"op": "mask_units", "kind": "neurons", "layer": 1, "ids": list(range(30))}])
        self.assertNotEqual(list(Adapter(bench.current, path, SETTINGS).logprobs(self.PROMPTS)), before)
        bench.revert()
        self.assertEqual(list(Adapter(bench.current, path, SETTINGS).logprobs(self.PROMPTS)), before)

    def test_a_few_32_bit_tensors_run_as_transformers_runs_them(self):
        path = make(self.folder / "m")
        weights = dict(checkpoint.load(path))
        name = "model.layers.0.linear_attn.norm.weight"
        values = [v * 1.0007 for v in weights[name].values()]   # values that need more than 16 bits
        weights[name] = checkpoint.Tensor("F32", weights[name].shape, dtypes.encode("F32", values))
        checkpoint.save(weights, path / "model.safetensors", {"format": "pt"})
        theirs = transformers.Qwen3_5ForCausalLM.from_pretrained(path, dtype="auto")
        ours = Adapter(checkpoint.load(path), path, SETTINGS)
        for key, value in theirs.state_dict().items():
            self.assertTrue(torch.equal(value, ours.model.state_dict()[key]), key)

    def test_weights_that_do_not_fit_are_refused(self):
        path = make(self.folder / "m")
        weights = dict(checkpoint.load(path))
        name = "model.layers.1.mlp.down_proj.weight"
        for label, broken in (("missing", {k: v for k, v in weights.items() if k != name}),
                              ("extra", weights | {"model.layers.9.mlp.down_proj.weight": weights[name]})):
            with self.subTest(label), self.assertRaises(GraftLabError):
                Adapter(checkpoint.Weights(broken), path, SETTINGS)
        # Real Qwen3.5 checkpoints carry an extra prediction head that transformers leaves out.
        Adapter(checkpoint.Weights(weights | {"mtp.layers.0.mlp.down_proj.weight": weights[name]}), path, SETTINGS)


class Trial(Case):
    def test_the_check_passes_and_the_report_names_no_folder(self):
        path = make(self.folder / "model", multimodal=True)
        self.assertTrue(run_trial(path, self.folder / "out", "cpu", check_only=True, say=lambda _: None))
        report = (self.folder / "out" / "report.txt").read_text()
        self.assertIn("undo gave back the same weights, answers and probabilities", report)
        self.assertNotIn(str(self.folder), report)

    def test_a_failure_is_reported_without_folder_names(self):
        path = make(self.folder / "model", multimodal=True)   # random weights cannot add
        self.assertFalse(run_trial(path, self.folder / "out", "cpu", quick=True, say=lambda _: None))
        report = (self.folder / "out" / "report.txt").read_text()
        self.assertIn("FAILED: GraftLabError: the model cannot do the test task", report)
        self.assertIn("Traceback", report)
        self.assertNotIn(str(self.folder), report)

    def test_a_missing_device_is_named(self):
        if torch.cuda.is_available():
            self.skipTest("this machine has a CUDA device")
        path = make(self.folder / "model")
        with self.assertRaisesRegex(GraftLabError, "finds no cuda device"):
            Adapter(checkpoint.load(path), path, SETTINGS | {"device": "cuda"})

    def test_close_lets_go_of_the_model(self):
        path = make(self.folder / "model")
        model = Adapter(checkpoint.load(path), path, SETTINGS)
        held = weakref.ref(model.model)
        model.close()
        self.assertIsNone(held())


class WholeRun(Case):
    def test_a_whole_run_repairs_planted_damage(self):
        """The right answers are those of the model with six units masked, so the right edit is known."""
        path = make(self.folder / "base", multimodal=True)
        rule = self.prefix(True) + ".mlp.down_proj.weight"
        weights, bad = checkpoint.load(path), [3, 9, 14, 22, 30, 41]
        fix = [{"op": "mask_units", "kind": "neurons", "layer": 2, "ids": bad}]
        healthy = Adapter(edits.build(weights, fix, {"neurons": UnitRule(rule)}, Artifacts()), path,
                          SETTINGS | {"max_new_tokens": 1})
        prompts = [a + b + c for a in LETTERS for b in LETTERS[::4] for c in LETTERS[::7]]
        rows = [{"id": i, "prompt": p, "answer": a} for i, (p, a) in enumerate(zip(prompts, healthy.answers(prompts)))]
        rows = [r for r in rows if r["answer"]]
        cfg = copy.deepcopy(stubs.task())
        cfg["eval"] = SETTINGS | {"max_new_tokens": 1, "batch_size": 64}
        cfg["gate"]["kl_budget"] = 100   # the damage is large, so its repair is too
        cfg["units"] = {"neurons": {"tensor": rule, "axis": 1}}
        cfg["pools"]["general"] = {"dev": 10, "guard": 10, "final": 10}
        need = {"task": 1300, **dict.fromkeys(stubs.BEHAVIORS, 520), "kl": 30}
        self.assertGreater(len(rows), sum(need.values()))
        sources, start = {}, 0
        for name, count in need.items():
            sources[name], start = rows[start:start + count], start + count
        run = Run.create(self.folder / "run", cfg, path, sources)
        self.addCleanup(run.close)
        baseline = run.baseline()
        self.assertFalse(baseline["body"]["noisy"])
        self.assertEqual(baseline["env"]["torch"], torch.__version__)
        self.assertLess(baseline["body"]["scores"]["held_out"], 0.9)
        name, verdict = judge(run, fix)
        self.assertEqual(verdict["decision"], "keep")
        held_out = run.ledger.find("eval", pool="held_out")[0]["body"]
        self.assertEqual(held_out["edited_correct"], held_out["n"])   # exactly the healthy model's answers


if __name__ == "__main__":
    unittest.main()
