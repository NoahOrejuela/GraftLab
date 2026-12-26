"""A two-layer network small enough to run in plain Python. Its weights are built by graftlab.bench.

A prompt is a few known words. Their embeddings are added up, each layer adds down(relu(up(x) + bias)), and the answer
is the word with the largest logit. The last output word is the empty answer.
"""

from contextlib import contextmanager
from math import fsum, sumprod

from .. import dtypes, edits
from ..checkpoint import Tensor
from ..scoring import log_softmax
from . import schedule

DOMAINS = ("task", "math", "code", "manners", "general")
DIGITS = 16
NOISE = 200
WORDS = {w: i for i, w in enumerate([*DOMAINS, *map(str, range(DIGITS)), *(f"n{i}" for i in range(NOISE))])}


class Adapter:
    def __init__(self, weights, folder=None, settings=None):
        self.weights = weights
        self.embed = _rows(weights["embed.weight"])
        self.head = _rows(weights["lm_head.weight"])
        self.layers = []
        while (prefix := f"layers.{len(self.layers)}.mlp") + ".up_proj.weight" in weights:
            down = _rows(weights[prefix + ".down_proj.weight"])
            self.layers.append((_rows(weights[prefix + ".up_proj.weight"]),
                                list(weights[prefix + ".up_proj.bias"].values()),
                                [list(column) for column in zip(*down)]))

    def _forward(self, prompt, states=None):
        state = [sum(column) for column in zip(*(self.embed[WORDS[word]] for word in prompt.split()))]
        activations = []
        for up, bias, down in self.layers:
            fired = [max(0.0, sumprod(row, state) + b) for row, b in zip(up, bias)]
            activations += fired
            for amount, column in zip(fired, down):
                if amount:
                    state = [s + amount * c for s, c in zip(state, column)]
            if states is not None:
                states.append(state)
        return [sumprod(row, state) for row in self.head], activations

    def answers(self, prompts):
        out = []
        for prompt in prompts:
            logits, _ = self._forward(prompt)
            best = max(range(len(logits)), key=logits.__getitem__)
            out.append(str(best) if best < DIGITS else "")
        return out

    def logprobs(self, prompts):
        return [log_softmax(self._forward(prompt)[0]) for prompt in prompts]

    def state_means(self, layers, prompts):
        rows = []
        for prompt in prompts:
            rows.append([])
            self._forward(prompt, rows[-1])
        return [[fsum(column) / len(rows) for column in zip(*layer)] for layer in zip(*rows)]

    @contextmanager
    def removing(self, removals):
        artifacts = edits.Artifacts()
        ops = [{"op": "orth", "tensor": r.tensor, "strength": r.strength, "keep_norms": r.keep_norms,
                "direction": artifacts.add(Tensor("F32", (len(r.direction),), dtypes.encode("F32", r.direction)))}
               for r in removals]
        kept = self.layers
        self.layers = Adapter(edits.build(self.weights, ops, {}, artifacts)).layers
        try:
            yield
        finally:
            self.layers = kept

    @contextmanager
    def looping(self, loops, writes):
        kept = self.layers
        self.layers = [kept[i] if loop is None else
                       (*kept[i][:2], [[loop.mlp * x for x in column] for column in kept[i][2]])
                       for i, loop in schedule(len(kept), loops)]
        try:
            yield
        finally:
            self.layers = kept

    def close(self):
        pass

    def unit_effects(self, rule, items, weights):
        raise NotImplementedError("the toy model computes no gradients; use localize.method = \"contrast\"")

    def unit_sums(self, rule, prompts, groups):
        units = [(layer, i) for layer, (up, _, _) in enumerate(self.layers) for i in range(len(up))]
        rows = [self._forward(prompt)[1] for prompt in prompts]
        return units, [[fsum(column) for column in zip(*(rows[p] for p in group))] for group in groups]


def _rows(tensor):
    values, width = list(tensor.values()), tensor.shape[1]
    return [values[i:i + width] for i in range(0, len(values), width)]
