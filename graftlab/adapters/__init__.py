"""How to run a model. One adapter per architecture, chosen by name in task.toml."""

from collections.abc import Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from importlib import import_module
from pathlib import Path
from typing import NamedTuple, NoReturn

from ..checkpoint import Weights
from ..edits import UnitRule
from ..errors import GraftLabError

NAMES = ("stub", "toy", "transformers")
MODULES = {"transformers": "hf"}   # a module named transformers would hide the library
HEALERS = {"transformers": "lora"}   # adapters whose models can be trained, and the module that does it
PLANTERS = {"transformers": "transplant"}   # the same, for taking in neurons of another model
Unit = tuple[int, int]   # layer, index
PARTS = ("attention", "mlp")   # what a layer does, in this order


class Removal(NamedTuple):
    """An `orth` op on the output side of a matrix, with the direction itself instead of its id."""
    tensor: str
    direction: Sequence[float]
    strength: float
    keep_norms: bool


class Loop(NamedTuple):
    """Layers first to last run `passes` times. Every pass after the first writes at these strengths."""
    first: int
    last: int
    passes: int
    attention: float
    mlp: float


def schedule(layers: int, loops: Sequence[Loop]) -> list[tuple[int, Loop | None]]:
    """Which layer runs at each step, with its loop when the step is a repeat."""
    steps, at = [], 0
    for loop in sorted(loops):
        if not at <= loop.first <= loop.last < layers or loop.passes < 2:
            raise GraftLabError(f"loops need two passes or more, lie within the model's {layers} layers and do not "
                                "overlap")
        steps += [(i, None) for i in range(at, loop.last + 1)]
        steps += [(i, loop) for _ in range(loop.passes - 1) for i in range(loop.first, loop.last + 1)]
        at = loop.last + 1
    return steps + [(i, None) for i in range(at, layers)]


class Adapter:
    """What every adapter offers. `answers` and `logprobs` are enough to score a model; the rest is for searching.

    It is made from the weights, the folder that holds the model's config and tokenizer, and the task file's eval section.
    """

    def __init__(self, weights: Weights, folder: Path | None = None, settings: dict | None = None):
        raise NotImplementedError

    def answers(self, prompts: Sequence[str]) -> list[str]:
        """Greedy completions, one per prompt."""
        self._lacks("answers")

    def logprobs(self, prompts: Sequence[str]) -> Iterable[Sequence[float]]:
        """Next-token log probabilities, one list per prompt."""
        self._lacks("logprobs")

    def unit_sums(self, rule: UnitRule, prompts: Sequence[str],
                  groups: Sequence[Sequence[int]]) -> tuple[list[Unit], list[Sequence[float]]]:
        """The units, and for each group of prompt positions every unit's activation added up over that group."""
        self._lacks("unit_sums")

    def unit_effects(self, rule: UnitRule, items: Sequence[dict],
                     weights: Sequence[Sequence[float]]) -> tuple[list[Unit], list[Sequence[float]]]:
        """The units, and for each row of item weights the weighted sum of every unit's effect.

        An effect is the estimated fall in the loss on the item's right answer if the unit were switched off.
        """
        self._lacks("unit_effects")

    def state_means(self, layers: str, prompts: Sequence[str]) -> list[Sequence[float]]:
        """What each layer hands on at a prompt's last token, averaged over the prompts. `layers` holds {layer}."""
        self._lacks("state_means")

    def removing(self, removals: Sequence[Removal]) -> AbstractContextManager[None]:
        """While open, the model answers as if these directions had been removed. The weights stay as they are."""
        self._lacks("removing")

    def looping(self, loops: Sequence[Loop], writes: Mapping[str, Sequence[str]]) -> AbstractContextManager[None]:
        """While open, the model runs these layers again. `writes` names, for each of PARTS, the matrices that part
        writes through, with {layer}."""
        self._lacks("looping")

    def close(self) -> None:
        """Give back the memory, on the GPU too. The scorer is another process and needs room for its own copy."""

    def _lacks(self, name: str) -> NoReturn:
        raise GraftLabError(f"the {type(self).__module__.rpartition('.')[2]} adapter has no {name}, which this step needs")


def get(name: str, weights: Weights, folder: Path | None, settings: dict) -> Adapter:
    if name not in NAMES:
        raise GraftLabError(f"no adapter named {name!r}; there are {', '.join(NAMES)}")
    return import_module(f"{__name__}.{MODULES.get(name, name)}").Adapter(weights, folder, settings)


def healer(name: str):
    """The module that heals this adapter's models. Loading it needs the libraries it trains with."""
    if name not in HEALERS:
        raise GraftLabError(f"models run by the {name} adapter cannot be healed")
    return import_module(f"{__name__}.{HEALERS[name]}")


def planter(name: str):
    """The module that plants another model's neurons in this adapter's models."""
    if name not in PLANTERS:
        raise GraftLabError(f"nothing can be planted in models run by the {name} adapter")
    return import_module(f"{__name__}.{PLANTERS[name]}")
