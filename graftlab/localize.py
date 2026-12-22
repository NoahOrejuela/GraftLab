"""Rank units, by either of two questions.

rank_by_effect  which units would help the task if they were switched off? Estimated from gradients on right answers.
rank_units      which units respond more to the task than to general text? Needs no answers, but a unit that responds is
                not always one that hurts.

A real model has hundreds of thousands of units, so activations are never held per prompt. All the prompt groups needed
are fixed first, and the model adds up each group in one pass.
"""

import random
from collections.abc import Callable, Sequence

SHUFFLES = 20
Effects = Callable[[Sequence[dict], list[Sequence[float]]], tuple[list, list[Sequence[float]]]]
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
    return _result(units, ranked, scores, needed, level, halves)


def rank_by_effect(unit_effects: Effects, task: Sequence[dict], protected: Sequence[Sequence[dict]], top_k: int,
                   percentile: float, seed: int = 0) -> dict:
    """Units whose removal should help the task most, without those a protected behavior would miss.

    `unit_effects` takes items and rows of item weights, and returns, per row, the weighted sum of each unit's effect:
    the estimated fall in the loss on the right answer when the unit is switched off. A protected behavior would miss a
    unit when its own loss should rise by at least half of what the task gains.
    """
    items = [item for rows in (task, *protected) for item in rows]
    rng, n = random.Random(seed), len(task)

    def weights(value: Callable[[int], float], start: int = 0, count: int = n) -> list[float]:
        return [value(i - start) / count if start <= i < start + count else 0.0 for i in range(len(items))]

    rows = [weights(lambda i: 1), weights(lambda i: 2 * (i % 2 == 0)), weights(lambda i: 2 * (i % 2 == 1))]
    rows += [weights(lambda i: rng.choice((-1, 1))) for _ in range(SHUFFLES)]   # chance: effects with random signs
    start = n
    for group in protected:
        rows.append(weights(lambda i: 1, start, len(group)))
        start += len(group)
    units, sums = unit_effects(items, rows)
    chance = sorted(x for row in sums[3:3 + SHUFFLES] for x in row)
    level = max(0.0, chance[min(len(chance) - 1, int(percentile * len(chance)))])

    def top(scores):
        return sorted((u for u, s in enumerate(scores) if s > level), key=lambda u: (-scores[u], u))[:top_k]

    scores = sums[0]
    ranked = top(scores)
    needed = {u for u in ranked for theirs in sums[3 + SHUFFLES:] if theirs[u] <= -scores[u] / 2}
    return _result(units, ranked, scores, needed, level, [set(top(half)) for half in sums[1:3]])


def rerank(rank: Callable[[list], dict], first: dict, every: int, rounds: int, top_k: int) -> dict:
    """Rank, switch off the best few, rank again on what is left, and so on.

    `first` is the ranking with nothing off; `rank` takes the units already off. One pass misses units whose harm is
    hidden behind worse ones. The result is the first ranking with its units in the
    order they were picked, then the rest of the last ranking. A unit left out in any round for a protected behavior
    is not picked later.
    """
    found = first
    order, scores, trail = [], [], []
    excluded = {tuple(u) for u in first["excluded"]}
    for _ in range(rounds):
        fresh = [(u, s) for u, s in zip(found["units"], found["scores"]) if u not in order and tuple(u) not in excluded]
        if not fresh:
            break
        order += [u for u, _ in fresh[:every]]
        scores += [s for _, s in fresh[:every]]
        found = rank(order)
        excluded |= {tuple(u) for u in found["excluded"]}
        trail.append({"off": len(order), "split_half_overlap": found["split_half_overlap"]})
    for unit, score in zip(found["units"], found["scores"]):
        if unit not in order and tuple(unit) not in excluded:
            order.append(unit)
            scores.append(score)
    return first | {"units": order[:top_k], "scores": scores[:top_k], "excluded": sorted(map(list, excluded)),
                    "rounds": trail}


def _result(units, ranked, scores, needed, level, halves) -> dict:
    smaller = min(map(len, halves))
    kept = [u for u in ranked if u not in needed]
    return {"units": [list(units[u]) for u in kept], "scores": [scores[u] for u in kept], "null_level": level,
            "excluded": [list(units[u]) for u in sorted(needed)],
            "split_half_overlap": len(halves[0] & halves[1]) / smaller if smaller else 0.0}
