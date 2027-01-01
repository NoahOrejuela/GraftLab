"""Train a model to answer without its documents the way it answers with them.

The model can teach itself. Told the documents before every prompt, it writes the lessons. Then small matrices next to its
own are trained until it gives the same answers, word by word, with nothing told. This is context distillation (Askell et
al., 2021, arXiv:2112.00861). Answers from anyone else, a larger model or a person, are learned as they stand.
"""

import random
from collections.abc import Callable, Sequence
from pathlib import Path

from ..checkpoint import Tensor, Weights
from ..errors import GraftLabError
from . import hf, lora   # before torch: it says what to install when that is missing

import torch

SAVE_EVERY = 10   # training steps between looks at the held-back lessons, and saves; a step can take a minute on a CPU

libraries = lora.libraries


class Builder(lora.Trainee):
    def __init__(self, weights: Weights, folder: Path, settings: dict):
        device = hf.best_device() if settings["device"] == "auto" else settings["device"]
        super().__init__(weights, folder, settings | {"device": device}, four_bit=False)
        self.weights = weights
        if not self.tokenizer.chat_template:
            self.close()
            raise GraftLabError("the base model has no chat template, so it cannot be told the documents. Start from an "
                                "instruction-tuned model")

    def fits(self, documents: str, prompts: Sequence[str], limit: int) -> int:
        """How many tokens the documents take. Raises an error if a prompt and its answer do not fit behind them."""
        size, longest = (max(len(self.tokenizer(t).input_ids) for t in texts) for texts in ([documents], prompts))
        room = self.model.config.get_text_config().max_position_embeddings
        if size + longest + limit > room:
            raise GraftLabError(f"the documents take {size} tokens, the longest prompt {longest} and an answer up to "
                                f"{limit}. This model holds {room} in all")
        return size

    def reply(self, prompts: Sequence[str], limit: int, documents: str | None = None) -> list[tuple[str, bool]]:
        """An answer to each prompt, and whether the model ended it by itself."""
        self.system = documents
        try:
            found = self.continuations(prompts, limit)
        finally:
            self.system = None
        return [(self.decode(tokens), bool(tokens) and tokens[-1] in self.ends) for tokens in found]

    def imprint(self, lessons: Sequence[dict], held_back: Sequence[dict], documents: str, options: dict,
                names: Sequence[str], seed: int, saved: Path,
                say: Callable[[str], None] = lambda _: None) -> tuple[dict[str, Tensor], dict]:
        """Return the changed tensors (none if training did not help) and a report.

        Too much training on few lessons spoils a model, so the result is the point where the held-back ones came closest.
        """
        say(f"reading {len(lessons) + len(held_back)} lessons")
        study, check = [self._study(x, documents) for x in lessons], [self._study(x, documents) for x in held_back]

        def average() -> float:
            with torch.inference_mode():
                return sum(float(self._loss(x)) for x in check) / len(check)

        def push(_step: int, places: list[int]) -> None:
            for i in places:   # one at a time, so nothing is padded and memory stays low
                (self._loss(study[i]) / len(places)).backward()

        before = average()
        say(f"before: {_line(before)}")
        pairs, best = self.grow(names, options["rank"], seed), saved.with_suffix(".best")
        trained = [t for pair in pairs.values() for t in pair]

        def look() -> str:
            distance = average()
            if not best.exists() or distance < torch.load(best, weights_only=True, mmap=True)["distance"]:
                partial = best.with_suffix(".partial")
                torch.save({"distance": distance, "weights": [t.detach() for t in trained]}, partial)
                partial.replace(best)
            return _line(distance)

        steps = lora.fit(pairs, len(study), options, random.Random(seed), push, saved, look, say, "train", SAVE_EVERY)
        look()
        found = torch.load(best, map_location=self.device, weights_only=True)
        with torch.no_grad():
            for mine, theirs in zip(trained, found["weights"], strict=True):
                mine.copy_(theirs)
        say(f"kept the closest point: {_line(found['distance'])}")
        return lora.merged(self.weights, pairs) if found["distance"] < before else {}, {
            "distance_before": before, "distance_after": found["distance"], "steps": steps, "matrices": len(names)}

    def _study(self, lesson: dict, documents: str) -> dict | tuple:
        if lesson["from"] != "documents":
            return self.spell(lesson)
        text = self.tokenizer(lesson["answer"], add_special_tokens=False).input_ids + [self.tokenizer.eos_token_id]
        self.system = documents
        try:
            taught = self.teach(lesson, text)
        finally:
            self.system = None
        prompt = self._encode(lesson["prompt"]).cpu()   # the student sees the same words without the documents
        return taught | {"tokens": torch.cat([prompt, torch.tensor([text])], dim=1), "start": prompt.shape[1] - 1}

    def _loss(self, lesson: dict | tuple) -> torch.Tensor:
        """How far the model is from one lesson, per token: KL from itself with the documents, or loss on a given answer."""
        return self.lesson_loss([lesson])[0] if isinstance(lesson, tuple) else self.distance(lesson)


def _line(distance: float) -> str:
    return f"distance from the held-back lessons {distance:.4f}"
