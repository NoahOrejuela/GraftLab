"""How to run a model. One adapter per architecture, chosen by name in task.toml."""

from collections.abc import Iterable, Sequence
from importlib import import_module
from pathlib import Path
from typing import Protocol

from ..checkpoint import Weights
from ..edits import UnitRule
from ..errors import GraftLabError

NAMES = ("stub", "toy", "transformers")
MODULES = {"transformers": "hf"}   # a module named transformers would hide the library
Unit = tuple[int, int]   # layer, index


class Adapter(Protocol):
    def __init__(self, weights: Weights, folder: Path | None, settings: dict):
        """`folder` holds the model's config and tokenizer; `settings` is the task file's eval section."""

    def answers(self, prompts: Sequence[str]) -> list[str]:
        """Greedy completions, one per prompt."""

    def logprobs(self, prompts: Sequence[str]) -> Iterable[Sequence[float]]:
        """Next-token log probabilities, one list per prompt."""

    def unit_sums(self, rule: UnitRule, prompts: Sequence[str],
                  groups: Sequence[Sequence[int]]) -> tuple[list[Unit], list[Sequence[float]]]:
        """The units, and for each group of prompt positions every unit's activation added up over that group."""


def get(name: str, weights: Weights, folder: Path | None, settings: dict) -> Adapter:
    if name not in NAMES:
        raise GraftLabError(f"no adapter named {name!r}; there are {', '.join(NAMES)}")
    return import_module(f"{__name__}.{MODULES.get(name, name)}").Adapter(weights, folder, settings)
