# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Copyright (C) 2026 NoahOrejuela
"""Remove the direction a model uses for a behavior, with a search for how much to remove and in which layers.

This changes weights in place and removes no units: the model keeps its size. How the direction is found, how the
strength is spread over the layers, and the ranges searched are adapted from Heretic
(https://github.com/p-e-w/heretic, src/heretic/modifiers/abliteration.py at cd315cb). Changed here: plain Python instead
of Optuna, PEFT and bitsandbytes; only prompts that showed the behavior define its direction; rows keep their length
exactly and not through a low-rank fit; and the search only proposes. Held-out items and the gate decide.

The search runs on dev items and never writes a weight: the adapter corrects what each matrix puts out instead. Only
the best few trials become edits.
"""

import math
import random
from collections.abc import Callable, Sequence
from operator import mul
from typing import NamedTuple

from . import adapters, checkpoint, dtypes, scoring
from .adapters import Removal
from .autopilot import heal, settle, try_edit
from .checkpoint import Tensor
from .errors import GraftLabError
from .harness import Run

MIN_SHOWN = 8     # dev prompts that must bring out the behavior before an average over them means anything
PROPOSALS = 3     # trials that may become edits
PARENTS = 5       # after the random trials, each new one is a changed copy of one of the best few
PARTS = ("attention", "mlp")


class Spread(NamedTuple):
    """How strongly to remove the direction from one kind of matrix: most at `peak`, less with distance from it."""
    most: float
    peak: float
    least: float
    reach: float

    def at(self, layer: int) -> float:
        distance = abs(layer - self.peak)
        return 0.0 if distance > self.reach else self.most + distance / self.reach * (self.least - self.most)


def run_removal(run: Run, say: Callable[[str], None] = lambda _: None) -> dict:
    """Baseline, search, healing if the task file asks for it, then the same gate as any other edit. `end` in the result says where it stopped and why."""
    if "removal" not in run.cfg:
        raise GraftLabError("the task file has no [removal] section")
    base = run.baseline()["body"]
    say(f"base model scores {base['scores']['held_out']:.3f} on held-out")
    if base["noisy"]:
        return {"end": "stopped: the base model does not give the same answers twice"}
    if base["target_met"]:
        return {"end": "nothing to do: the base model already meets the target"}
    found = _search(run, say)
    if "trials" not in found:
        return found
    tried, good = [], sorted((t for t in found["trials"] if "protected" in t), key=lambda t: (-t["gain"], t["kl"]))
    safe, healing = [t for t in good if not t["over"]], run.cfg["heal"]["method"] != "none"
    for trial in safe[:PROPOSALS] or good[:1]:
        ops = [_op(run, r) for r in trial["removals"]]
        row = try_edit(run, ops, f"remove the behavior's direction, search trial {trial['trial']}")
        tried.append({"trial": trial["trial"]} | row)
        say(f"trial {trial['trial']} as an edit: {row['outcome']}")
        if "stop" in row:
            return found | {"edits": tried, "end": row["stop"]}
        if row["outcome"] != "pass":
            continue
        tries = [row] if safe else []
        if healing and (healed := heal(run, row, found, say)):   # it may win back what an unsafe trial cost
            tries.insert(0, healed)
        if tries:
            return found | {"edits": tried} | settle(run, tries, say)
        break
    if good and not safe and "gain" in tried[0]:   # worth having for some uses, but only as In-Dev
        harmed = [b for b, cap in run.cfg["gate"]["max_protected_drop"].items() if good[0]["protected"][b] <= -cap]
        return found | {"edits": tried, "edit": tried[0]["edit"], "end": "no clean edit: every trial that helped also "
                        f"harmed a protected behavior on dev. The strongest harmed {', '.join(harmed)}. It was saved "
                        "without a held-out look and can be exported as In-Dev"}
    return found | {"edits": tried, "end": f"no edit: {tried[-1]['outcome']}" if tried else
                    "no effect: nothing helped on dev within the KL budget"}


def directions(shown: Sequence[Sequence[float]], plain: Sequence[Sequence[float]]) -> list[list[float]]:
    """Per layer, the mean state where the behavior shows minus the mean where it does not, at length one.

    The part along the plain mean is taken out first, since every prompt shares it (Lai 2025, "Projected Abliteration").
    """
    out = []
    for theirs, ours in zip(shown, plain, strict=True):
        away = _unit([a - b for a, b in zip(theirs, ours, strict=True)])
        shared = _unit(ours)
        along = math.fsum(map(mul, away, shared))
        out.append(_unit([a - along * s for a, s in zip(away, shared)]))
    return out


def plan(point: dict[str, float], per_layer: Sequence[Sequence[float]], settings: dict, names) -> list[Removal]:
    """The removals one point of the search space stands for. `names` holds the model's tensors."""
    last, whole = len(per_layer) - 1, None
    if point["one_direction"] >= 0.5:   # one direction for all layers, read between two neighboring ones
        share, low = math.modf(_between(0.4, 0.9, point["source"]) * last)
        low = int(low)
        whole = _unit([a + share * (b - a) for a, b in zip(per_layer[low], per_layer[min(low + 1, last)])])
    out = []
    for part in PARTS:
        if not settings[part]:
            continue
        spread = _spread(part, point, last)
        for layer in range(last + 1):
            strength = spread.at(layer)
            for pattern in settings[part]:
                name = pattern.format(layer=layer)
                if strength > 0 and name in names:   # hybrid models have some kinds of matrix in some layers only
                    out.append(Removal(name, whole or per_layer[layer], strength, settings["keep_norms"]))
    return out


def _spread(part: str, point: dict[str, float], last: int) -> Spread:
    # Removing from MLPs is often not needed and costs more, so a share of the range switches it off.
    most = max(0.0, _between(0.8 if part == "attention" else -0.25, 1.5, point[f"{part}.most"]))
    return Spread(most, _between(0.6, 1.0, point[f"{part}.peak"]) * last, point[f"{part}.least"] * most,
                  _between(1.0, max(0.6 * last, 1.0), point[f"{part}.reach"]))


def search(score: Callable[[dict], tuple], keys: Sequence[str], trials: int, random_trials: int, seed: int) -> None:
    """Call `score` on points with every coordinate from 0 to 1; lower is better. Random first, then near the best."""
    rng, seen = random.Random(f"removal:{seed}"), []
    for i in range(trials):
        if i < random_trials:
            point = {k: rng.random() for k in keys}
        else:
            _, _, parent = rng.choice(sorted(seen, key=lambda s: s[:2])[:PARENTS])
            step = _between(0.25, 0.05, (i - random_trials) / max(1, trials - random_trials - 1))
            point = {k: _reflect(v + rng.gauss(0, step)) if rng.random() < 0.5 else v for k, v in parent.items()}
        seen.append((score(point), i, point))


def _search(run: Run, say) -> dict:
    cfg, settings, rules = run.cfg, run.cfg["removal"], run.cfg["gate"]
    items, general = run.dev_items("dev"), [item["prompt"] for item in run.dev_items("kl.dev")]
    others = {b: run.dev_items(f"dev.{b}") for b in cfg["task"]["protected"]}
    layers = (settings["attention"] + settings["mlp"])[0].partition("{layer}")[0] + "{layer}"
    model = adapters.get(cfg["eval"]["adapter"], run.base, checkpoint.folder_of(run.base_path), cfg["eval"])
    trials, body = [], {"generations": len(items)}

    def right(rows: list[dict] = items) -> list[bool]:
        texts = model.answers([item["prompt"] for item in rows])
        return [scoring.is_right(text, item) for text, item in zip(texts, rows, strict=True)]

    try:
        before = right()
        shown = [item["prompt"] for item, ok in zip(items, before) if not ok]
        body["shown"] = len(shown)
        say(f"the behavior shows on {len(shown)} of {len(items)} dev prompts")
        if len(shown) < MIN_SHOWN:
            return {"end": f"no effect: only {len(shown)} dev prompts bring out the behavior"}
        per_layer = directions(model.state_means(layers, shown),
                               model.state_means(layers, [item["prompt"] for item in run.dev_items("contrast")]))
        expected = list(model.logprobs(general))

        theirs = {b: sum(right(rows)) for b, rows in others.items()}
        body["generations"] += sum(map(len, others.values()))

        def score(point: dict) -> tuple:
            removals = plan(point, per_layer, settings, run.base)
            trial = {"trial": len(trials) + 1, "point": point, "matrices": len(removals), "gain": 0.0, "kl": 0.0,
                     "over": 0.0, "removals": removals}
            trials.append(trial)
            if removals:
                with model.removing(removals):
                    body["generations"] += len(items)
                    trial["gain"] = (sum(right()) - sum(before)) / len(items)
                    trial["kl"] = sum(map(scoring.kl, expected, model.logprobs(general))) / len(general)
                    if not math.isfinite(trial["kl"]):
                        raise GraftLabError("the model gave a probability that is not a number")
                    if trial["gain"] >= rules["margin"] and trial["kl"] < rules["kl_budget"]:
                        body["generations"] += sum(map(len, others.values()))
                        trial["protected"] = {b: (sum(right(rows)) - theirs[b]) / len(rows) for b, rows in others.items()}
            # How far past its limits the trial is, counted in limits. Reaching a cap is already too much.
            over = [trial["kl"] / rules["kl_budget"]]
            over += [-change / rules["max_protected_drop"][b] for b, change in trial.get("protected", {}).items()]
            trial["over"] = sum(x for x in over if x >= 1)
            say(f"trial {len(trials)} of {settings['trials']}: dev gain {trial['gain']:+.3f}, KL {trial['kl']:.4f}"
                + "".join(f", {b} {change:+.3f}" for b, change in trial.get("protected", {}).items()))
            return trial["over"] - trial["gain"], trial["kl"]

        keys = ["one_direction", "source"] + [f"{part}.{k}" for part in PARTS if settings[part] for k in Spread._fields]
        search(score, keys, settings["trials"], settings["random_trials"], cfg["pools"]["seed"])
    finally:
        model.close()
    saved = [{k: v for k, v in trial.items() if k != "removals"} for trial in trials]
    run.ledger.append("search", body | {"trials": saved}, parents=["R1", "R2"], base=run.base.state_hash)
    return {"shown": body["shown"], "trials": trials}


def _op(run: Run, removal: Removal) -> dict:
    d = removal.direction
    ref = run.artifacts.add(Tensor("F32", (len(d),), dtypes.encode("F32", d)))
    return {"op": "orth", "tensor": removal.tensor, "direction": ref, "strength": removal.strength, "axis": 0,
            "keep_norms": removal.keep_norms}


def _unit(v: Sequence[float]) -> list[float]:
    norm = math.hypot(*v)
    if not norm or not math.isfinite(norm):
        raise GraftLabError("the prompts give no direction: their states do not differ, or are not finite")
    return [x / norm for x in v]


def _between(low: float, high: float, share: float) -> float:
    return low + share * (high - low)


def _reflect(x: float) -> float:
    """Bounce a coordinate back into 0 to 1."""
    x = abs(x) % 2
    return 2 - x if x > 1 else x
