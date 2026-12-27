"""Make a looped transformer: run some of a model's layers more than once, with the same weights each time.

It takes two moves, so that a loop can be judged and undone like any other edit. First the layers are repeated in the
file with everything the repeats write set to zero. Such a closed loop answers exactly as the original does. Then an
ordinary `delta` edit puts the original matrices back at some strength, which opens the loop.

The search runs on dev items and never writes a weight: the adapter repeats the layers of the running model instead.
Only the best trial becomes an edit, and held-out items and the gate decide about it.
"""

import json
import math
import re
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from . import adapters, cards, checkpoint, config, scoring, splits, stats
from .adapters import Loop, schedule
from .autopilot import settle, try_edit
from .checkpoint import Tensor, Weights
from .errors import GraftLabError
from .harness import Run

REFINED = 3   # ranges per round that are also tried at the lower strengths
CHECKED = 8   # prompts on which a closed loop has to match the original
SAME = 1e-6   # mean KL below which two models count as the same; a GPU may differ in the last digits


class Opening(NamedTuple):
    """A matrix a closed loop holds as zeros, and what opening the loop adds to it."""
    tensor: str
    value: Tensor
    strength: float


def close(weights: Weights, loops: Sequence[Loop], settings: Mapping) -> tuple[Weights, list[Opening]]:
    """Repeat the layers with nothing coming out of the repeats, and say what would open them."""
    prefix, writes = _prefix(settings), {part: settings[part] for part in adapters.PARTS}
    by_layer: dict[int, dict[str, Tensor]] = {}
    out = {}
    for name, tensor in weights.items():
        number, dot, rest = name.removeprefix(prefix).partition(".")
        if name.startswith(prefix) and dot and number.isdecimal():
            by_layer.setdefault(int(number), {})[rest] = tensor
        else:
            out[name] = tensor
    openings = []
    for new, (old, loop) in enumerate(schedule(layers(weights, settings), loops)):
        tensors = dict(by_layer[old])
        for part in (p for p in adapters.PARTS if loop and writes[p]):
            found = [rest for rest in (p.partition("{layer}.")[2] for p in writes[part]) if rest in tensors]
            if not found:
                raise GraftLabError(f"loop.{part} names no matrix of layer {old}")
            for rest in found:
                if rest.removesuffix("weight") + "bias" in tensors:
                    raise GraftLabError(f"{prefix}{old}.{rest} has a bias, so zeros would not silence it")
                value, strength = tensors[rest], getattr(loop, part)
                tensors[rest] = Tensor(value.dtype, value.shape, bytes(len(value.data)))
                if strength:
                    openings.append(Opening(f"{prefix}{new}.{rest}", value, strength))
        out |= {f"{prefix}{new}.{rest}": tensor for rest, tensor in tensors.items()}
    return Weights(out), openings


def layers(weights: Weights, settings: Mapping) -> int:
    """How many layers the model has, from the names in the task file."""
    pattern = re.compile(re.escape(_prefix(settings)) + r"(\d+)\.")
    found = {int(m[1]) for m in map(pattern.match, weights) if m}
    if not found or found != set(range(len(found))):
        raise GraftLabError(f"the model has no layers named {_prefix(settings)}0, 1, 2 and so on")
    return len(found)


def save_closed(base_path: Path, base: Weights, loops: Sequence[Loop], cfg: dict, folder: Path) -> list[Opening]:
    """Write the closed loop as a model folder of its own, with a note of what was done."""
    source, count = checkpoint.folder_of(base_path), layers(base, cfg["loop"])
    weights, openings = close(base, loops, cfg["loop"])
    folder.mkdir(parents=True)
    if base_path.is_dir():
        for file in base_path.iterdir():
            if file.is_file() and not file.name.endswith((".safetensors", ".index.json")) and \
                    file.name not in (cards.MODEL_CARD, cards.OPERATION_CARD, cards.OPERATION):
                shutil.copy2(file, folder / file.name)
        if (folder / "config.json").exists():
            changed = _deepen(json.loads((folder / "config.json").read_text(encoding="utf-8")), count, loops)
            (folder / "config.json").write_text(json.dumps(changed, indent=2) + "\n", encoding="utf-8")
    checkpoint.save(weights, folder / "model.safetensors")
    said = describe(loops, strengths=False)
    operation = cards.from_text(json.dumps({
        "format": cards.FORMAT, "name": f"{cfg['task']['model'].split('/')[-1]}-closed-loop",
        "goal": "make room for a loop without changing any answer",
        "base": {"name": cfg["task"]["model"], "hash": base.state_hash, "parameters": base.parameters},
        "result": {"hash": weights.state_hash},
        "changes": [{"op": "repeat_layers", "summary": f"Repeated layers, with all that the repeats write set to "
                     f"zero: {said}.", "details": {"loops": [loop._asdict() for loop in loops]}}],
        "procedure": [{"action": "Repeat layers", "summary": f"Wrote {len(schedule(count, loops))} layers from "
                       f"{count}: {said}."}],
        "reasons": ["it is a step on the way to a looped model"]}))
    cards.write(folder, cards.with_base_folder(operation, source), replace=True)
    return openings


def describe(loops: Sequence[Loop], strengths: bool = True) -> str:
    """Loops in words, for example "layers 10 to 13 run 2 times"."""
    out = []
    for loop in sorted(loops):
        where = f"layer {loop.first} runs" if loop.first == loop.last else f"layers {loop.first} to {loop.last} run"
        text = f"{where} {loop.passes} times"
        if strengths and loop.attention != loop.mlp:
            text += f", repeats at strength {loop.attention:g} for attention and {loop.mlp:g} for the MLP"
        elif strengths and loop.mlp != 1:
            text += f", repeats at strength {loop.mlp:g}"
        out.append(text)
    return "; ".join(out)


def run_looping(cfg: dict, base_path: str | Path, sources: dict[str, list[dict]], folder: str | Path,
                say: Callable[[str], None] = lambda _: None) -> tuple[Run, dict]:
    """Search, close the loop, open it as an edit, then the same gate as any other edit. The caller closes the run.

    The run's base is the closed loop. When no loop is worth trying it is the original, so the search is on record.
    """
    if "loop" not in cfg:
        raise GraftLabError("the task file has no [loop] section")
    config.validate(cfg)
    base_path, folder = Path(base_path), Path(folder)
    pools, _ = splits.build(cfg, sources)
    base = checkpoint.load(base_path)
    if folder.exists() and any(folder.iterdir()):
        raise GraftLabError(f"{folder} is not empty")
    body = _search(cfg, base, base_path, pools, say)
    best, openings = body.pop("best"), []
    if best:
        openings = save_closed(base_path, base, best["loops"], cfg, folder / "closed")
        body["closed"] = _compare(cfg, base_path, folder / "closed", pools)
        say("the closed loop answers as the original does")
    run = Run.create(folder / "run", cfg, folder / "closed" if best else base_path, sources)
    try:
        run.ledger.append("search", body | {"trials": [_saved(t) for t in body["trials"]], "original": base.state_hash},
                          parents=["R1", "R2"], base=run.base.state_hash)
        return run, {"trials": body["trials"]} | _judge(run, best, openings, body["end"], say)
    except BaseException:
        run.close()
        raise


def _judge(run: Run, best: dict | None, openings: list[Opening], end: str, say) -> dict:
    if not best:
        return {"end": end}
    base = run.baseline()["body"]
    say(f"base model scores {base['scores']['held_out']:.3f} on held-out")
    if base["noisy"]:
        return {"end": "stopped: the base model does not give the same answers twice"}
    if base["target_met"]:
        return {"end": "nothing to do: the base model already meets the target"}
    ops = [{"op": "delta", "tensor": o.tensor, "delta": run.artifacts.add(o.value), "strength": o.strength}
           for o in openings]
    row = try_edit(run, ops, f"open the loop: {describe(best['loops'])}")
    say(f"the loop as an edit: {row['outcome']}")
    out = {"loops": best["loops"], "edits": [row]}
    if "stop" in row:
        return out | {"end": row["stop"]}
    if row["outcome"] == "pass" and best["safe"]:
        return out | settle(run, [row], say)
    if row.get("gain", 0) >= run.cfg["gate"]["margin"]:   # worth having for some uses, but only as In-Dev
        return out | {"edit": row["edit"], "end": f"no clean edit: every loop that helped broke a limit on dev. The "
                      f"strongest {best['broke'] or 'was ' + row['outcome']}. It was saved without a held-out look and can be exported as In-Dev"}
    return out | {"end": f"no edit: {row['outcome']}"}


def _search(cfg: dict, base: Weights, base_path: Path, pools: dict, say) -> dict:
    settings, rules, protected = cfg["loop"], cfg["gate"], cfg["task"]["protected"]
    count = layers(base, settings)
    given, singles = _given(settings) if "ranges" in settings else [], []
    if not given:
        singles = list(_ranges(count, settings))
        most = settings["max_loops"] * (len(singles) + min(REFINED, len(singles)) * (len(settings["strengths"]) - 1))
        if not singles:
            raise GraftLabError(f"no loop.widths fits a model of {count} layers")
        if most > settings["trials"]:
            raise GraftLabError(f"this search may need {most} trials and loop.trials allows {settings['trials']}: raise "
                                "it, or raise loop.start_every")
    widest = given or [max(singles, key=lambda loop: loop.last - loop.first)]
    openings = close(base, widest, settings)[1]
    share = sum(o.value.size for o in openings) / base.parameters
    if share > cfg["scope"]["changed_fraction_cap"]:
        raise GraftLabError(f"opening a loop changes about {share:.3f} of the weights, more than "
                            f"scope.changed_fraction_cap ({cfg['scope']['changed_fraction_cap']:g}) allows")

    items, general = pools["dev"], [item["prompt"] for item in pools["kl.dev"]]
    others = {b: pools[f"dev.{b}"] for b in protected}
    body = {"trials": [], "best": None, "generations": 0, "end": "no effect: no loop helped on dev"}
    trials = body["trials"]
    model = adapters.get(cfg["eval"]["adapter"], base, checkpoint.folder_of(base_path), cfg["eval"])

    def right(rows: list[dict]) -> list[bool]:
        body["generations"] += len(rows)
        return [scoring.is_right(text, item)
                for text, item in zip(model.answers([item["prompt"] for item in rows]), rows, strict=True)]

    def score(loops: list[Loop]) -> dict:
        trial = {"trial": len(trials) + 1, "loops": sorted(loops), "safe": False, "broke": ""}
        with model.looping(loops, settings):
            trial["right"] = right(items)
            trial["gain"] = (sum(trial["right"]) - sum(before)) / len(items)
            if trial["gain"] >= rules["margin"]:
                trial["kl"] = sum(map(scoring.kl, expected, model.logprobs(general))) / len(general)
                if not math.isfinite(trial["kl"]):
                    raise GraftLabError("the model gave a probability that is not a number")
                broke = [f"moved general text by KL {trial['kl']:.3f}"] if trial["kl"] >= rules["kl_budget"] else []
                if not broke:
                    trial["protected"] = {b: (sum(right(rows)) - theirs[b]) / len(rows) for b, rows in others.items()}
                    broke = [f"harmed {b}" for b, change in trial["protected"].items()
                             if change <= -rules["max_protected_drop"][b]]
                trial |= {"safe": not broke, "broke": " and ".join(broke)}
        trials.append(trial)
        say(f"trial {trial['trial']}, {describe(loops)}: dev gain {trial['gain']:+.3f}"
            + (f", KL {trial['kl']:.4f}" if "kl" in trial else "")
            + "".join(f", {b} {change:+.3f}" for b, change in trial.get("protected", {}).items()))
        return trial

    def add_loop(kept: list[Loop]) -> list[dict]:
        """Every range at the first strength, then the best few at the others."""
        free = [loop for loop in singles if all(loop.last < k.first or loop.first > k.last for k in kept)]
        tried = [(score([*kept, loop]), loop) for loop in free]
        best = sorted(tried, key=lambda pair: -pair[0]["gain"])[:REFINED]
        first = settings["strengths"][0]
        weaker = [score([*kept, loop._replace(attention=loop.attention and s, mlp=loop.mlp and s)])
                  for _, loop in best for s in settings["strengths"] if s != first]
        return [trial for trial, _ in tried] + weaker

    try:
        before = right(items)
        say(f"the original gets {sum(before)} of {len(items)} dev items right")
        if sum(before) >= cfg["task"]["target"] * len(items):
            return body | {"end": "nothing to do: the base model already meets the target on dev"}
        expected = list(model.logprobs(general))
        theirs = {b: sum(right(rows)) for b, rows in others.items()}
        for _ in range(1 if given else settings["max_loops"]):
            found = [score(given)] if given else add_loop(body["best"]["loops"] if body["best"] else [])
            pick = _pick(found, rules["margin"])
            if pick is None or body["best"] and not (pick["safe"] and _better(pick, body["best"], rules)):
                break
            body["best"] = pick
            if not pick["safe"]:   # adding to a loop that breaks a limit would not mend it
                break
    finally:
        model.close()
    return body


def _pick(found: list[dict], margin: float) -> dict | None:
    """The largest gain within the limits, or the largest of all when every loop that helped broke one."""
    helped = [t for t in found if t["gain"] >= margin]
    return min([t for t in helped if t["safe"]] or helped, key=lambda t: (-t["gain"], t["kl"]), default=None)


def _better(new: dict, old: dict, rules: dict) -> bool:
    """Whether one more loop clearly helps. Many are tried, so a lead that chance explains is not enough."""
    pairs = list(zip(new["right"], old["right"], strict=True))
    seen = stats.Paired(len(pairs), sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs))
    return seen.gain >= stats.exact(rules["margin"]) and \
        stats.lower_bound(seen, rules["single_look_confidence"]) > 0


def _ranges(count: int, settings: Mapping) -> Iterator[Loop]:
    strength = settings["strengths"][0]
    for part in settings["parts"]:
        for width in settings["widths"]:
            for first in range(0, count - width + 1, settings["start_every"]):
                yield _loop(first, first + width - 1, settings["passes"], strength, part)


def _given(settings: Mapping) -> list[Loop]:
    return [_loop(*r["layers"], r["passes"], r["strength"], r["parts"]) for r in settings["ranges"]]


def _loop(first: int, last: int, passes: int, strength: float, part: str) -> Loop:
    return Loop(first, last, passes, *(strength if part in ("both", p) else 0.0 for p in adapters.PARTS))


def _compare(cfg: dict, base_path: Path, closed: Path, pools: dict) -> dict:
    """A closed loop must not change the model. If a config setting counts layers in its own way, this is what shows."""
    prompts, seen = [item["prompt"] for item in pools["kl.dev"][:CHECKED]], []
    for path in (base_path, closed):
        model = adapters.get(cfg["eval"]["adapter"], checkpoint.load(path), checkpoint.folder_of(path), cfg["eval"])
        try:
            seen.append(list(model.logprobs(prompts)))
        finally:
            model.close()
    far = sum(map(scoring.kl, *seen)) / len(prompts)
    if not abs(far) < SAME:
        raise GraftLabError(f"the closed loop does not answer like the original (KL {far:.3g}), so this model's layers "
                            "cannot be repeated this way")
    return {"prompts": len(prompts), "kl": far, "identical": all(list(a) == list(b) for a, b in zip(*seen))}


def _saved(trial: dict) -> dict:
    return {k: v for k, v in trial.items() if k != "right"} | {"loops": [loop._asdict() for loop in trial["loops"]]}


def _prefix(settings: Mapping) -> str:
    return (settings["attention"] + settings["mlp"])[0].partition("{layer}")[0]


def _deepen(settings: dict, count: int, loops: Sequence[Loop]) -> dict:
    """The config of the model with its layers repeated."""
    text = next((s for s in (settings, settings.get("text_config")) if isinstance(s, dict)
                 and s.get("num_hidden_layers") == count), None)
    if text is None:
        raise GraftLabError(f"config.json does not say that the model has {count} layers")
    steps = schedule(count, loops)
    text["num_hidden_layers"] = len(steps)
    if text.get("layer_types"):
        text["layer_types"] = [text["layer_types"][layer] for layer, _ in steps]
    settings["graftlab_loop"] = {"layers": count, "loops": [
        {"first": loop.first, "last": loop.last, "passes": loop.passes} for loop in sorted(loops)]}
    return settings
