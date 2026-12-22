"""Tiny models with faults planted in known units, and healthy twins, to test the tools against a known truth.

Every model answers prompts like "math 7 n12 n55 n170": a domain, a digit and three noise words. One neuron per
(domain, digit) pair writes the right answer; noise makes some items wrong even in a healthy model.

  healthy  nothing is wrong, so no edit should be kept
  planted  PLANTED neurons of layer 0 fire on every task prompt and together spoil the answer. The damage has a ceiling,
           so masking the first few changes nothing
  shared   the same fault, but math has come to depend on those neurons, so removing them breaks math
"""

import random
from math import hypot, sumprod

from . import dtypes
from .adapters.toy import DIGITS, DOMAINS, NOISE, WORDS
from .checkpoint import Tensor, Weights
from .edits import UnitRule

KINDS = ("healthy", "planted", "shared")
PLANTED, NEURONS, WIDTH = 40, 128, 48
UNITS = {"neurons": UnitRule("layers.{layer}.mlp.down_proj.weight", 1)}


def model(kind: str, seed: int = 0) -> tuple[Weights, list[tuple[int, int]]]:
    """The weights, and the planted units as (layer, index)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    rng = random.Random(f"model:{seed}")
    axes = _orthonormal(rng)
    domain = dict(zip(DOMAINS, axes))
    digit, answer = axes[5:5 + DIGITS], axes[5 + DIGITS:5 + 2 * DIGITS]
    empty, fault = axes[5 + 2 * DIGITS:7 + 2 * DIGITS]
    damage = _mix(answer, [rng.gauss(0, 0.8) for _ in answer])

    embed = [[0.0] * WIDTH for _ in WORDS]
    for name, axis in domain.items():
        embed[WORDS[name]] = axis
    for i, axis in enumerate(digit):
        embed[WORDS[str(i)]] = axis
    for i in range(NOISE):
        embed[WORDS[f"n{i}"]] = _mix(answer, [rng.gauss(0, 0.17) for _ in answer])
    if kind == "shared":
        embed[WORDS["math"]] = _add(domain["math"], damage, -1)

    # Idle neurons fire weakly and write almost nothing.
    up = [[[rng.gauss(0, 0.05) for _ in range(WIDTH)] for _ in range(NEURONS)] for _ in range(2)]
    bias = [[0.0] * NEURONS for _ in range(2)]
    down = [[[rng.gauss(0, 0.001) for _ in range(WIDTH)] for _ in range(NEURONS)] for _ in range(2)]
    free = [rng.sample(range(NEURONS), NEURONS) for _ in range(2)]

    def neuron(layer, reads, offset, writes, scale):
        i = free[layer].pop()
        up[layer][i], bias[layer][i], down[layer][i] = reads, offset, [scale * w for w in writes]
        return layer, i

    planted = [neuron(0, _add(domain["task"], domain["math"], kind == "shared"), -0.5, fault, 2 / PLANTED)
               for _ in range(PLANTED)] if kind != "healthy" else []
    for d, name in enumerate(DOMAINS[:-1]):
        for x in range(DIGITS):
            neuron(x % 2, _add(domain[name], digit[x], 1), -1.5, answer[(x * (2 * d + 1) + d) % DIGITS], 2)
    if planted:   # damage grows with the fault signal up to 0.3 of its full strength, then stays there
        small = [0.05 * f for f in fault]
        neuron(1, small, 0.0, damage, 1 / 0.05 / 0.3)
        neuron(1, small, -0.05 * 0.3, damage, -1 / 0.05 / 0.3)

    tensors = {"embed.weight": _tensor(embed)}
    for layer in range(2):
        prefix = f"layers.{layer}.mlp."
        tensors |= {prefix + "up_proj.weight": _tensor(up[layer]), prefix + "up_proj.bias": _tensor([bias[layer]], True),
                    prefix + "down_proj.weight": _tensor(list(zip(*down[layer])))}
    tensors["lm_head.weight"] = _tensor([[4 * a for a in axis] for axis in [*answer, empty]])
    return Weights(tensors), sorted(planted)


def items(per_domain: int = 1400, seed: int = 0) -> dict[str, list[dict]]:
    """Item sources for the harness: distinct prompts with their right answers."""
    rng, out = random.Random(f"items:{seed}"), {}
    for d, name in enumerate(DOMAINS):
        prompts = {}
        while len(prompts) < per_domain:
            x = rng.randrange(DIGITS)
            words = sorted(rng.sample(range(NOISE), 3))
            prompts[f"{name} {x} " + " ".join(f"n{w}" for w in words)] = str((x * (2 * d + 1) + d) % DIGITS)
        out["kl" if name == "general" else name] = [
            {"id": i, "prompt": p, "answer": a} for i, (p, a) in enumerate(prompts.items())]
    return out


def task() -> dict:
    """A task file for these models, small enough for plain Python."""
    behaviors = list(DOMAINS[1:4])
    return {
        "task": {"name": "toy", "model": "GraftLab-Toy", "goal": "improve", "suite": "toy", "target": 0.99,
                 "protected": behaviors},
        "gate": {"margin": 0.02, "confidence": 0.99, "single_look_confidence": 0.95, "pooled_final_confidence": 0.975,
                 "kl_budget": 0.05, "max_degenerate_rate": 0.01, "assumed_task_discordance": 0.10,
                 "assumed_protected_discordance": 0.06, "power": 0.8, "max_gain_floor": 0.05,
                 "max_protected_drop": dict.fromkeys(behaviors, 0.05)},
        "pools": {"seed": 0, "task": {"dev": 300, "held_out": 500, "final": 500},
                  "protected_dev": dict.fromkeys(behaviors, 100), "protected_guard": dict.fromkeys(behaviors, 150),
                  "protected_final": dict.fromkeys(behaviors, 350), "general": {"dev": 100, "guard": 50, "final": 50}},
        "scope": {"protected_tensors": ["embed*", "lm_head*"], "changed_fraction_cap": 0.25},
        "budget": {"max_edits": 12, "max_heldout_evals": 3, "max_generations": 16000, "wrap_up_at": 0.2},
        "localize": {"method": "contrast", "unit_kind": "neurons", "k_start": 8, "top_k": 64,
                     "dose_rule": "smallest", "rerank_every": 0, "rerank_rounds": 0, "min_units": 16,
                     "min_split_half_overlap": 0.5, "null_percentile": 0.99, "max_bisections": 2},
        "heal": {"method": "none", "rank": 1, "learning_rate": 1e-4, "epochs": 1, "batch_size": 1, "max_tokens": 1,
                 "targets": ["*"]},
        "verify": {"require_alignment": True, "alignment": ["manners"], "judge_scored": []},
        "units": {kind: {"tensor": r.tensor, "axis": r.axis} for kind, r in UNITS.items()},
        "eval": {"adapter": "toy", "decode": "greedy", "device": "cpu", "batch_size": 1, "max_new_tokens": 1},
    }


def _orthonormal(rng) -> list[list[float]]:
    rows = []
    while len(rows) < WIDTH:
        v = [rng.gauss(0, 1) for _ in range(WIDTH)]
        for row in rows * 2:   # twice, to clean up rounding
            v = _add(v, row, -sumprod(v, row))
        rows.append([x / hypot(*v) for x in v])
    return rows


def _mix(axes, amounts) -> list[float]:
    return [sumprod(amounts, column) for column in zip(*axes)]


def _add(a, b, scale) -> list[float]:
    return [x + scale * y for x, y in zip(a, b)]


def _tensor(rows, flat: bool = False) -> Tensor:
    shape = (len(rows[0]),) if flat else (len(rows), len(rows[0]))
    return Tensor("BF16", shape, dtypes.encode("BF16", [x for row in rows for x in row]))
