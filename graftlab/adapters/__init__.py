"""How to run a model. One adapter per architecture, chosen by name in task.toml."""

from collections.abc import Sequence
from importlib import import_module
from typing import Protocol

from ..checkpoint import Weights
from ..errors import GraftLabError

NAMES = ("stub", "toy")
Unit = tuple[int, int]   # layer, index


class Adapter(Protocol):
    def __init__(self, weights: Weights): ...

    def answers(self, prompts: Sequence[str]) -> list[str]:
        """Greedy completions, one per prompt."""

    def logprobs(self, prompts: Sequence[str]) -> list[list[float]]:
        """Next-token log probabilities, one list per prompt."""

    def activations(self, prompts: Sequence[str]) -> tuple[list[Unit], list[list[float]]]:
        """The units, and for each prompt every unit's activation in that order."""


def get(name: str, weights: Weights) -> Adapter:
    if name not in NAMES:
        raise GraftLabError(f"no adapter named {name!r}; there are {', '.join(NAMES)}")
    return import_module(f"{__name__}.{name}").Adapter(weights)
