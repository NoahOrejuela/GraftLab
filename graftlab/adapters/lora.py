"""Heal an edited model with a small trained adapter, or teach a model new answers, then merge what was trained into the
full-precision weights.

With 4-bit loading this is QLoRA (Dettmers et al., 2023), and needs bitsandbytes. Training copies a teacher word by
word: the base model on protected behaviors and general text, and on the task whichever model answered correctly, the
edited one first. An item both got wrong teaches nothing. So healing holds what the edit gained and restores what it
cost, and never trains on a bare answer that skips the reasoning.

The base model teaches in full precision even when the training is in 4-bit. The other way round was tried on
Qwen3.5-0.8B with two seeds, and left the merged model a little further from the base both times.

Teaching is the part that does train on bare answers: known right ones, whether or not the model could give them. On the
side it copies the untouched model on protected behaviors and general text, so that the rest of it stays where it was.
"""

import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy
import torch
from torch.nn import functional

from ..checkpoint import Tensor, Weights
from ..errors import GraftLabError
from ..scoring import is_right
from . import hf

KEPT = 64        # teacher's likeliest tokens stored per position; the rest are held as one lump
AT_ONCE = 16     # lessons held in memory together while teaching; a batch is made of several such parts
SAVE_EVERY = 100   # teaching steps between saves, so a stopped run can go on
HELD_BACK = 10   # one item in this many is never trained on, and shows whether healing helped


class Trainee(hf.Adapter):
    """A model in 4-bit or full precision, with trainable low-rank additions to some of its matrices."""

    def __init__(self, weights: Weights, folder: Path, settings: dict, four_bit: bool):
        self.four_bit = four_bit
        super().__init__(weights, folder, settings | {"wide": settings.get("wide", False) and not four_bit})
        self.model.requires_grad_(False)

    def _place(self, model):
        if self.four_bit:
            _quantize(model)
        return super()._place(model)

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

    def spell(self, item: dict) -> tuple[list[int], int]:
        """The tokens of a prompt, its answer and the end, and where the answer starts."""
        prompt = self._encode(item["prompt"])[0].tolist()
        answer = self.tokenizer(item["answer"], add_special_tokens=False).input_ids
        if not answer:
            raise GraftLabError("the tokenizer turned an answer into nothing")
        return prompt + answer + [self.tokenizer.eos_token_id], len(prompt)

    def lesson_loss(self, rows: list[tuple[list[int], int]]) -> tuple[torch.Tensor, int]:
        """The rows' mean loss on their answers, added up, and how many rows the model would answer exactly right.

        Rows are filled up at the end only. The model reads left to right, so nothing that counts sees the filling.
        """
        longest = max(len(tokens) for tokens, _ in rows)
        filled = torch.tensor([tokens + [self.ends[0]] * (longest - len(tokens)) for tokens, _ in rows], device=self.device)
        places = [(r, t) for r, (tokens, start) in enumerate(rows) for t in range(start, len(tokens))]
        row, at = torch.tensor(places, device=self.device).T
        states = self.model.model(input_ids=filled[:, :-1], use_cache=False).last_hidden_state[row, at - 1]
        logits, want = self.model.get_output_embeddings()(states).float(), filled[row, at]
        share = 1 / torch.bincount(row, minlength=len(rows))[row]
        loss = (functional.cross_entropy(logits, want, reduction="none") * share).sum()
        wrong = row[logits.argmax(-1) != want].unique().numel()
        return loss, len(rows) - wrong

    def _logs(self, lesson):
        tokens = lesson["tokens"].to(self.device)
        counted = tokens.shape[1] - lesson["start"]   # a long prompt times a real vocabulary would fill the memory
        logits = self.model(input_ids=tokens, use_cache=False, logits_to_keep=counted).logits[0, -counted:-1]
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
            if text and (not graded or is_right(model.decode(text), item)):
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
            tensors = merged(edited, pairs)
    finally:
        model.close()
    generations = 2 * len(task) + len(protected) + len(general)
    return tensors, {"lessons": counts, "held_back": len(check), "distance_before": before, "distance_after": after,
                     "steps": steps, "matrices": len(names), "generations": generations}


def teach(base: Weights, folder: Path, settings: dict, options: dict, names: Sequence[str], seed: int,
          lessons: Sequence[dict], protected: Sequence[dict], general: Sequence[dict], saved: Path | None = None,
          say: Callable[[str], None] = lambda _: None) -> tuple[dict[str, Tensor], dict]:
    """Train on the lessons' own answers. Returns the changed tensors (none if it did not help) and a report.

    `saved` is a file for progress. A call with the same arguments picks up from it.
    """
    model, rng = Trainee(base, folder, settings, four_bit=False), random.Random(seed)
    try:
        course = Course(model, options, rng, lessons, protected, general)
        before = course.measure()
        say(f"before: {line(before)}")
        pairs = model.grow(names, options["rank"], seed)
        steps = fit(pairs, len(course.train), options, rng, course.push, saved, lambda: line(course.measure()), say, "teach")
        after, tensors = course.measure(), {}
        say(f"after: {line(after)}")
        if after["loss"] < before["loss"]:
            tensors = merged(base, pairs)
    finally:
        model.close()
    return tensors, course.counts() | {"before": before, "after": after, "steps": steps, "matrices": len(names),
                                       "generations": len(protected) + len(general)}


class Course:
    """Lessons to learn from known answers, and texts on which to go on copying the model as it is now."""

    def __init__(self, model: Trainee, options: dict, rng: random.Random, lessons: Sequence[dict], protected: Sequence[dict],
                 general: Sequence[dict]):
        self.model, self.options, settings = model, options, model.settings
        if model.device.type == "cpu":   # few CPUs multiply 16-bit floats quickly, and the result is rounded only once
            model.model.float()
        copied = []
        limit = options["max_tokens"]   # nothing past it is copied, so nothing past it is written
        for items, most in ((protected, min(limit, settings["max_new_tokens"])), (general, limit)):
            texts = model.continuations([item["prompt"] for item in items], most)
            copied += [model.teach(item, text[:limit]) for item, text in zip(items, texts) if text]
        rng.shuffle(copied)
        lessons = rng.sample(lessons, len(lessons))
        hidden = max(1, min(len(lessons) // HELD_BACK, 200))
        self.check, self.train = [[model.spell(item) for item in part] for part in (lessons[:hidden], lessons[hidden:])]
        self.kept_check, self.kept = copied[::HELD_BACK], [x for i, x in enumerate(copied) if i % HELD_BACK]
        if not self.train or not self.kept:
            raise GraftLabError("there are too few items to teach with")

    def counts(self) -> dict:
        return {"lessons": {"taught": len(self.train), "copied": len(self.kept)}, "held_back": len(self.check)}

    def measure(self) -> dict[str, float]:
        """On what is held back: the loss, the share answered exactly right, and the distance from the original."""
        size = self.options["batch_size"]
        with torch.inference_mode():
            rows = [self.model.lesson_loss(self.check[i:i + size]) for i in range(0, len(self.check), size)]
            return {"loss": sum(float(loss) for loss, _ in rows) / len(self.check),
                    "right": sum(right for _, right in rows) / len(self.check),
                    "distance": sum(float(self.model.distance(x)) for x in self.kept_check) / len(self.kept_check)}

    def push(self, step: int, places: list[int]) -> None:
        """Add up the slopes of one batch."""
        rows = sorted((self.train[i] for i in places), key=lambda row: len(row[0]))   # so little is filled up
        for i in range(0, len(rows), AT_ONCE):
            (self.model.lesson_loss(rows[i:i + AT_ONCE])[0] / len(rows)).backward()
        (self.options["keep"] * self.model.distance(self.kept[step % len(self.kept)])).backward()


def fit(pairs: dict[str, tuple[torch.Tensor, torch.Tensor]], count: int, options: dict, rng: random.Random,
        push: Callable[[int, list[int]], None], saved: Path | None, progress: Callable[[], str],
        say: Callable[[str], None], section: str, every: int | None = None) -> int:
    """Train the added matrices on `count` lessons and return the number of steps. `push` adds up one batch's slopes.

    `saved` is a file for progress, written after `every` steps. A call with the same arguments picks up from it.
    """
    every = every or SAVE_EVERY
    weights, size = [t for pair in pairs.values() for t in pair], options["batch_size"]
    optimizer = torch.optim.AdamW(weights, lr=options["learning_rate"], weight_decay=0.0)
    order = [x for _ in range(options["epochs"]) for x in rng.sample(range(count), count)]
    batches = [order[i:i + size] for i in range(0, len(order), size)]
    warm, start = max(1, len(batches) // 20), 0
    if saved and saved.exists():
        state = torch.load(saved, map_location=weights[0].device, weights_only=True)
        with torch.no_grad():
            for mine, theirs in zip(weights, state["weights"], strict=True):
                mine.copy_(theirs)
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        say(f"going on from step {start}")
    for step in range(start, len(batches)):
        for group in optimizer.param_groups:
            group["lr"] = options["learning_rate"] * min((step + 1) / warm, (len(batches) - step) / (len(batches) - warm + 1))
        with torch.enable_grad():
            push(step, batches[step])
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(weights, 1.0)):
            raise GraftLabError(f"training diverged; lower {section}.learning_rate")
        optimizer.step()
        optimizer.zero_grad()
        if (step + 1) % every == 0:
            say(f"step {step + 1} of {len(batches)}: {progress()}")
            if saved:
                partial = saved.with_suffix(".partial")
                torch.save({"step": step + 1, "weights": [t.detach() for t in weights],
                            "optimizer": optimizer.state_dict()}, partial)
                partial.replace(saved)
    return len(batches)


def merged(base: Weights, pairs: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> dict[str, Tensor]:
    """The matrices that training changed, at full precision."""
    tensors = {name: _merge(name, base[name], down, up) for name, (down, up) in pairs.items()}
    return {name: t for name, t in tensors.items() if t.digest != base[name].digest}


def blend(old: Tensor, new: Tensor, strength: float) -> Tensor:
    """The old tensor moved only part of the way to the new one, rounded once to its stored format."""
    kind = hf.DTYPES[old.dtype]
    a, b = (torch.frombuffer(bytearray(t.data), dtype=kind).double() for t in (old, new))
    return Tensor(old.dtype, old.shape, (a + strength * (b - a)).to(kind).view(torch.uint8).numpy().tobytes())


def libraries() -> dict[str, str]:
    names = ("torch", "transformers", "bitsandbytes")
    return {name: sys.modules[name].__version__ for name in names if sys.modules.get(name)}


def line(found: dict[str, float]) -> str:
    return (f"{found['right']:.0%} of held-back lessons right, loss {found['loss']:.3f}, "
            f"distance from the original {found['distance']:.4f}")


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
    down, up = (t.detach().cpu().double() for t in (down, up))
    return rounded(name, old, stored(old).double() + up @ down)


def stored(tensor: Tensor) -> torch.Tensor:
    return torch.frombuffer(bytearray(tensor.data), dtype=hf.DTYPES[tensor.dtype]).view(tensor.shape)


def rounded(name: str, old: Tensor, value: torch.Tensor) -> Tensor:
    """New values for a tensor, rounded once to its stored format."""
    value = value.to(hf.DTYPES[old.dtype])
    if not torch.isfinite(value).all():
        raise GraftLabError(f"training {name} gave a value that is not finite")
    return Tensor(old.dtype, old.shape, value.contiguous().view(torch.uint8).numpy().astype(numpy.uint8).tobytes())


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
