"""Heal an edited model with a small trained adapter, then merge it into the full-precision weights.

With 4-bit loading this is QLoRA (Dettmers et al., 2023), and needs bitsandbytes. Training copies a teacher word by
word: the base model on protected behaviors and general text, and on the task whichever model answered correctly, the
edited one first. An item both got wrong teaches nothing. So healing holds what the edit gained and restores what it
cost, and never trains on a bare answer that skips the reasoning.

The base model teaches in full precision even when the training is in 4-bit. The other way round was tried on
Qwen3.5-0.8B with two seeds, and left the merged model a little further from the base both times.
"""

import gc
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy
import torch
from torch.nn import functional

from ..checkpoint import Tensor, Weights
from ..errors import GraftLabError
from ..scoring import is_correct
from . import hf

KEPT = 64        # teacher's likeliest tokens stored per position; the rest are held as one lump
HELD_BACK = 10   # one item in this many is never trained on, and shows whether healing helped


class Trainee(hf.Adapter):
    """A model in 4-bit or full precision, with trainable low-rank additions to some of its matrices."""

    def __init__(self, weights: Weights, folder: Path, settings: dict, four_bit: bool):
        self.four_bit = four_bit
        super().__init__(weights, folder, settings)
        self.model.requires_grad_(False)

    def _place(self, model):
        if self.four_bit:
            _quantize(model)
        return super()._place(model)

    def close(self) -> None:
        self.model = None
        gc.collect()
        if self.device.type != "cpu":
            getattr(torch, self.device.type).empty_cache()

    def teach(self, item: dict, text: list[int]) -> dict:
        """What a student needs to copy this model on one text."""
        prompt = self._encode(item["prompt"])
        tokens = torch.cat([prompt, torch.tensor([text], device=self.device)], dim=1)
        lesson = {"tokens": tokens.cpu(), "start": prompt.shape[1] - 1}
        with torch.no_grad():   # not inference mode, whose tensors cannot be trained against
            logs, places = self._logs(lesson).topk(min(KEPT, self.model.config.get_text_config().vocab_size), dim=-1)
        return lesson | {"logs": logs.cpu(), "places": places.cpu()}

    def distance(self, lesson: dict) -> torch.Tensor:
        """KL from teacher to this model, averaged over the text, with unstored tokens counted as one."""
        taught = lesson["logs"].to(self.device)
        mine = self._logs(lesson).gather(-1, lesson["places"].to(self.device))
        rest, my_rest = ((1 - logs.exp().sum(-1)).clamp(min=1e-6) for logs in (taught, mine))
        return ((taught.exp() * (taught - mine)).sum(-1) + rest * (rest.log() - my_rest.log())).mean()

    def _logs(self, lesson):
        tokens = lesson["tokens"].to(self.device)
        logits = self.model(input_ids=tokens, use_cache=False).logits[0, lesson["start"]:-1]
        return functional.log_softmax(logits.float(), dim=-1)

    def grow(self, names: Sequence[str], rank: int, seed: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Add a pair of thin matrices next to each named one. They start by adding nothing."""
        modules, pairs = dict(self.model.named_modules()), {}
        generator = torch.Generator().manual_seed(seed)
        for name in names:
            module = modules.get(name.removesuffix(".weight"))
            if not isinstance(module, torch.nn.Linear):
                raise GraftLabError(f"{name} is not a matrix this model multiplies by, so it cannot be healed")
            down = torch.randn(rank, module.in_features, generator=generator) / module.in_features ** 0.5
            up = torch.zeros(module.out_features, rank)
            down, up = (t.to(self.device).requires_grad_() for t in (down, up))

            def add(_module, inputs, output, down=down, up=up):
                return output + (inputs[0].float() @ down.T @ up.T).to(output.dtype)

            module.register_forward_hook(add)
            pairs[name] = down, up
        return pairs


def heal(base: Weights, edited: Weights, folder: Path, settings: dict, options: dict, names: Sequence[str], seed: int,
         task: Sequence[dict], protected: Sequence[dict], general: Sequence[dict]) -> tuple[dict[str, Tensor], dict]:
    """Return the healed tensors (none if training did not help) and a report. `names` are the matrices to train."""
    four_bit = options["method"] == "qlora"
    if four_bit:
        _bitsandbytes()   # say it is missing before any work is done
    limit, lessons, counts = options["max_tokens"], {}, {"task_from_edited": 0, "task_from_base": 0}

    def study(model: Trainee, kind: str, items: Sequence[dict], graded: bool, most: int | None = None) -> int:
        learned = 0
        for i, (item, text) in enumerate(zip(items, model.continuations([item["prompt"] for item in items], most))):
            if text and (not graded or is_correct(model.decode(text), item["answer"])):
                lessons[kind, i] = model.teach(item, text[:limit])
                learned += 1
        return learned

    teacher = Trainee(base, folder, settings, four_bit=False)
    try:
        study(teacher, "protected", protected, graded=False)
        study(teacher, "general", general, graded=False, most=limit)
        study(teacher, "task", task, graded=True)
    finally:
        teacher.close()
    model = Trainee(edited, folder, settings, four_bit)
    try:
        counts["task_from_edited"] = study(model, "task", task, graded=True)   # replaces the base's lesson
        counts |= {kind: sum(k == kind for k, _ in lessons) for kind in ("protected", "general")}
        counts["task_from_base"] = sum(k == "task" for k, _ in lessons) - counts["task_from_edited"]
        order = [lessons[key] for key in sorted(lessons)]
        random.Random(seed).shuffle(order)
        check, train = order[::HELD_BACK], [x for i, x in enumerate(order) if i % HELD_BACK]
        if not train:
            raise GraftLabError("there are too few items to heal with")

        def average() -> float:
            with torch.inference_mode():
                return sum(float(model.distance(lesson)) for lesson in check) / len(check)

        before = average()
        pairs = model.grow(names, options["rank"], seed)
        steps = _train(model, train, [t for pair in pairs.values() for t in pair], options, seed)
        after = average()
        tensors = {}
        if after < before:
            tensors = {name: _merge(name, edited[name], down, up) for name, (down, up) in pairs.items()}
            tensors = {name: t for name, t in tensors.items() if t.digest != edited[name].digest}
    finally:
        model.close()
    generations = 2 * len(task) + len(protected) + len(general)
    return tensors, {"lessons": counts, "held_back": len(check), "distance_before": before, "distance_after": after,
                     "steps": steps, "matrices": len(names), "generations": generations}


def libraries() -> dict[str, str]:
    names = ("torch", "transformers", "bitsandbytes")
    return {name: sys.modules[name].__version__ for name in names if sys.modules.get(name)}


def _train(model: Trainee, lessons: list[dict], weights: list[torch.Tensor], options: dict, seed: int) -> int:
    size, rng = options["batch_size"], random.Random(seed)
    steps = options["epochs"] * -(-len(lessons) // size)
    optimizer = torch.optim.AdamW(weights, lr=options["learning_rate"], weight_decay=0.0)
    slower = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 - step / steps)
    for _ in range(options["epochs"]):
        order = rng.sample(lessons, len(lessons))
        for start in range(0, len(order), size):
            batch = order[start:start + size]
            with torch.enable_grad():
                for lesson in batch:   # one at a time, so nothing is padded and memory stays low
                    (model.distance(lesson) / len(batch)).backward()
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(weights, 1.0)):
                raise GraftLabError("healing diverged; lower heal.learning_rate")
            optimizer.step()
            slower.step()
            optimizer.zero_grad()
    return steps


def _merge(name: str, old: Tensor, down: torch.Tensor, up: torch.Tensor) -> Tensor:
    """Add the trained part to the full-precision matrix and round once to its stored format."""
    kind = hf.DTYPES[old.dtype]
    stored = torch.frombuffer(bytearray(old.data), dtype=kind).view(old.shape)
    down, up = (t.detach().cpu().double() for t in (down, up))
    healed = (stored.double() + up @ down).to(kind)
    if not torch.isfinite(healed).all():
        raise GraftLabError(f"healing {name} gave a value that is not finite")
    return Tensor(old.dtype, old.shape, healed.contiguous().view(torch.uint8).numpy().astype(numpy.uint8).tobytes())


def _bitsandbytes():
    if sys.modules.get("bitsandbytes"):
        return sys.modules["bitsandbytes"]
    # On some CPUs its import fetches compiled code from the Hugging Face hub through this package. Nothing here may
    # download or run code, and it has its own fallback.
    held = sys.modules.get("kernels")
    sys.modules["kernels"] = None
    try:
        import bitsandbytes
    except ImportError as error:
        raise GraftLabError("4-bit healing needs bitsandbytes: pip install bitsandbytes. "
                            "heal.method = \"lora\" does without it, in full precision") from error
    finally:
        if held is None:
            del sys.modules["kernels"]
        else:
            sys.modules["kernels"] = held
    return bitsandbytes


def _quantize(model) -> None:
    """Swap every matrix but the output head for a 4-bit one. The rounding happens when it moves to the device."""
    bnb, head = _bitsandbytes(), model.get_output_embeddings()
    for parent in list(model.modules()):
        for name, old in list(parent.named_children()):
            if type(old) is not torch.nn.Linear or old is head:
                continue
            new = bnb.nn.Linear4bit(old.in_features, old.out_features, bias=old.bias is not None,
                                    compute_dtype=old.weight.dtype, quant_type="nf4", device="meta")
            new.weight = bnb.nn.Params4bit(old.weight.data, requires_grad=False, quant_type="nf4", module=new)
            new.bias = old.bias
            new.support_avx512bf16_for_cpu = False   # that shortcut packs the weights for inference only
            setattr(parent, name, new)
