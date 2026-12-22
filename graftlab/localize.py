"""Rank units by how much more they respond to the task than to general text.

A real model has hundreds of thousands of units, so activations are never held per prompt. All the prompt groups needed
are fixed first, and the model adds up each group in one pass.
"""

import random
from collections.abc import Callable, Sequence

SHUFFLES = 20
Sums = Callable[[Sequence[str], list[Sequence[int]]], tuple[list, list[Sequence[float]]]]


def rank_units(unit_sums: Sums, task: Sequence[str], general: Sequence[str], protected: Sequence[Sequence[str]],
               top_k: int, percentile: float, seed: int = 0) -> dict:
    """Units above chance, strongest first, without those a protected behavior also relies on.

    `protected` holds one prompt list per behavior. A behavior relies on a unit when the unit is in that behavior's own
    ranking and responds to it at least half as strongly as to the task.
    """
    prompts, groups, sets = [*general], [range(len(general))], []
    for rows in (task, *protected):
        mine = range(len(prompts), len(prompts) + len(rows))
        prompts += rows
        rng, both = random.Random(seed), [*groups[0], *mine]
        sets.append((mine, len(groups)))
        groups += [mine, mine[0::2], mine[1::2], *(rng.sample(both, len(mine)) for _ in range(SHUFFLES))]
    units, sums = unit_sums(prompts, groups)
    rest = [x / len(general) for x in sums[0]]

    def ranking(rows: Sequence[int], at: int) -> tuple[list[float], list[int], float, list[set[int]]]:
        def top(scores):
            return sorted((u for u, s in enumerate(scores) if s > level), key=lambda u: (-scores[u], u))[:top_k]

        def contrast(group):
            return [x / len(groups[group]) - r for x, r in zip(sums[group], rest)]

        n, m, chance = len(rows), len(general), []
        for shuffled in sums[at + 3:at + 3 + SHUFFLES]:   # labels shuffled: n random rows against the other m
            chance += [s / n - (a + b - s) / m for s, a, b in zip(shuffled, sums[at], sums[0])]
        chance.sort()
        level = chance[min(len(chance) - 1, int(percentile * len(chance)))]
        scores = contrast(at)
        return scores, top(scores), level, [set(top(contrast(at + 1 + i))) for i in (0, 1)]

    scores, ranked, level, halves = ranking(*sets[0])
    needed = set()
    for rows, at in sets[1:]:
        theirs, list_, _, _ = ranking(rows, at)
        needed |= {u for u in list_ if theirs[u] >= scores[u] / 2} & set(ranked)
    smaller = min(map(len, halves))
    kept = [u for u in ranked if u not in needed]
    return {"units": [list(units[u]) for u in kept], "scores": [scores[u] for u in kept], "null_level": level,
            "excluded": [list(units[u]) for u in sorted(needed)],
            "split_half_overlap": len(halves[0] & halves[1]) / smaller if smaller else 0.0}
