"""Rank units by how much more they respond to the task than to general text."""

import random
from collections.abc import Sequence
from math import fsum

SHUFFLES = 20


def contrast(task: Sequence[Sequence[float]], general: Sequence[Sequence[float]]) -> list[float]:
    """Each unit's mean activation on task prompts minus its mean on general ones."""
    return [fsum(a) / len(a) - fsum(b) / len(b) for a, b in zip(zip(*task), zip(*general), strict=True)]


def null_level(task, general, percentile: float, seed: int) -> float:
    """The contrast that chance reaches: a high quantile over all units when the labels are shuffled."""
    rng, rows, values = random.Random(seed), [*task, *general], []
    for _ in range(SHUFFLES):
        rng.shuffle(rows)
        values += contrast(rows[:len(task)], rows[len(task):])
    return sorted(values)[min(len(values) - 1, int(percentile * len(values)))]


def rank_units(task, general, protected: Sequence[Sequence[Sequence[float]]], top_k: int, percentile: float,
               seed: int = 0) -> dict:
    """Units above chance, strongest first, without those a protected behavior also relies on.

    `protected` holds one activation table per behavior. A behavior relies on a unit when the unit is in that
    behavior's own ranking and responds to it at least half as strongly as to the task.
    """
    def top(rows, others, level):
        scores = contrast(rows, others)
        return scores, sorted((u for u, s in enumerate(scores) if s > level), key=lambda u: (-scores[u], u))[:top_k]

    level = null_level(task, general, percentile, seed)
    scores, ranked = top(task, general, level)
    halves = [set(top(task[i::2], general, level)[1]) for i in (0, 1)]
    smaller = min(map(len, halves))
    needed = set()
    for table in protected:
        theirs, list_ = top(table, general, null_level(table, general, percentile, seed))
        needed |= {u for u in list_ if u in ranked and theirs[u] >= scores[u] / 2}
    return {"units": [u for u in ranked if u not in needed], "scores": [scores[u] for u in ranked if u not in needed],
            "null_level": level, "excluded": sorted(needed),
            "split_half_overlap": len(halves[0] & halves[1]) / smaller if smaller else 0.0}
