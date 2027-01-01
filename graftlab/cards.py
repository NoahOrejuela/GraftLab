"""Say what was done to a model: one JSON file, and the model card and operation card written from it.

An export reads its operation from the ledger. One written by hand or by a script, for work done outside a run, has the
same shape (`operation.schema.json`), but it can only ever describe an In-Dev model.
"""

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from .errors import GraftLabError
from .ledger import Ledger

FORMAT, TAG, VERIFIED = "graftlab.operation/1", "In-Dev", "GraftLab-verified"
OPERATION, OPERATION_CARD, MODEL_CARD = "graftlab-operation.json", "OPERATION_CARD.md", "README.md"
SCHEMA = json.loads((Path(__file__).parent / "operation.schema.json").read_text(encoding="utf-8"))
TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int, "number": (int, float)}
MADE = {"heal": "healed", "teach": "taught", "transplant": "planted", "weaken": "weaker"}   # steps that make an edit, and where they name it
LISTED = 24   # units named in a sentence; the JSON holds them all


# Getting an operation

def from_ledger(ledger: Ledger, name: str | None = None) -> dict:
    """The operation behind an exported model: the newest export, or the one with this name."""
    exports = [r for r in ledger.find("export") if name in (None, r["body"]["name"])]
    if not exports:
        named = f" named {name}" if name else ""
        raise GraftLabError(f"this run has no export{named}, so there is no model to describe")
    export = exports[-1]
    report, records = export["body"], [r for r in ledger.all() if _number(r["id"]) < _number(export["id"])]
    by_id = {r["id"]: r for r in records}
    start, edit = by_id["R1"]["body"], next(r for r in records if r["kind"] == "edit" and r["edit"] == export["edit"])
    task = start["config"]["task"]
    limits = ["Only the pools in the scores table were tested, on the unquantized weights."]
    if not all(s["isolated"] for s in report["scores"]):
        limits.append("The scorer did not run under its own system user, so the hidden items were readable on that "
                      "machine.")
    return check({
        "format": FORMAT, "name": report["name"], "status": report["status"],
        "goal": f"{task['goal']} {task['name']}, to a score of {task['target']:g} or more",
        "protected": task["protected"],
        "base": {"name": task["model"], "hash": export["base"], "parameters": start["parameters"]},
        "result": {"hash": report["state_hash"], "edit": export["edit"],
                   "changed_fraction": edit["body"]["check"]["changed_fraction"]},
        "changes": changes(report["ops"]), "procedure": _procedure(records, by_id, edit),
        "scores": report["scores"], "reasons": report["reasons"], "limits": limits,
        "undo": "Go back to the base model. The operation wrote a new copy and left the base weights as they were.",
        "evidence": {"ledger_head": export["hash"], "record": export["id"]}})


def from_text(text: str) -> dict:
    """An operation from outside a run. Nothing in it was checked by the gate, so it cannot claim that it was."""
    operation = check(_parse(text))
    if operation.get("status") == VERIFIED or "evidence" in operation or "earlier" in operation:
        raise GraftLabError("only a run can say verified, evidence or earlier; give `graftlab card` the run folder")
    if not operation["name"].endswith(f"-{TAG}"):
        operation["name"] += f"-{TAG}"
    return operation | {"status": TAG}


def with_earlier(operation: dict, earlier: Mapping) -> dict:
    """Put the base model's own operations in front, if they really led to these base weights."""
    check(earlier)
    made = earlier.get("result", {}).get("hash")
    if made is None or made != operation["base"].get("hash"):
        raise GraftLabError("the earlier operation did not make the base model: the hashes of the weights differ")
    rest = {k: v for k, v in earlier.items() if k != "earlier"}
    return operation | {"earlier": [*earlier.get("earlier", []), rest]}


def with_base_folder(operation: dict, base: Path) -> dict:
    """Carry over the operation file of a base model that was itself operated on."""
    file = base / OPERATION
    if not file.is_file():
        return operation
    try:
        return with_earlier(operation, _parse(file.read_text(encoding="utf-8")))
    except (GraftLabError, UnicodeDecodeError) as error:
        note = f"The base model came with an operation file that was left out: {error}."
        return operation | {"limits": [*operation["limits"], note]}


def check(operation) -> dict:
    """Return the operation unchanged, or raise an error that lists every fault."""
    problems = list(_faults(operation, SCHEMA, "operation"))
    if not problems:
        for i, earlier in enumerate(operation.get("earlier", [])):
            problems += _faults(earlier, SCHEMA, f"operation.earlier[{i}]")
            if "earlier" in earlier:
                problems.append(f"operation.earlier[{i}] holds earlier operations of its own; list them all in one row")
    if problems:
        raise GraftLabError("not a valid operation: " + "; ".join(problems))
    return operation


def write(folder: str | Path, operation: dict, replace: bool = False) -> None:
    """Write both cards and the JSON they come from."""
    folder = Path(folder)
    files = {MODEL_CARD: model_card(operation), OPERATION_CARD: operation_card(operation),
             OPERATION: json.dumps(operation, indent=2, allow_nan=False) + "\n"}
    there = [name for name in files if (folder / name).exists()]
    if there and not replace:
        raise GraftLabError(f"{folder} already has {', '.join(there)}; nothing was written")
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")


# The cards

def model_card(operation: Mapping) -> str:
    """What the model is and how it scored."""
    scores, earlier = operation.get("scores", []), operation.get("earlier", [])
    lines = [f"# {_line(operation['name'])}", "",
             f"**Status: {operation['status']}.** A workshopped version of {_line(operation['base']['name'])}"
             + (", made with GraftLab." if "evidence" in operation else "."), "",
             f"Goal: {_line(operation['goal'])}. [{OPERATION_CARD}]({OPERATION_CARD}) says what was done to it, "
             "step by step.", ""]
    if earlier:
        lines += [f"The base was not the original model: {_count(len(earlier), 'earlier operation')} had already "
                  "changed it. The scores below compare with that base.", ""]
    lines += _why(operation)
    better = [s for s in scores if s["edited"] > s["base"]]
    if better:
        hint = ", see the bound for how sure that is" if any("lower_bound" in s for s in better) else ""
        lines += [f"Where it scored above its base (observed{hint}):", "",
                  *(f"- {_line(s['pool'])}: {s['base']:.3f} to {s['edited']:.3f}" +
                    (f" [{_line(s['record'])}]" if "record" in s else "") for s in better), ""]
    return "\n".join(lines + _scores(scores) + _limits(operation)).rstrip("\n") + "\n"


def operation_card(operation: Mapping) -> str:
    """What was done to the model, in order."""
    base, result, steps = operation["base"], operation.get("result", {}), operation["procedure"]
    lines = [f"# Operation card: {_line(operation['name'])}", "", f"**Status: {operation['status']}.**", ""]
    facts = [("Goal", operation["goal"]), ("Base model", base["name"]),
             ("Protected behaviors", ", ".join(operation.get("protected", []))),
             ("Weights in the base", f"{base['parameters']:,}" if "parameters" in base else ""),
             ("Share of weights changed", _share(result["changed_fraction"]) if "changed_fraction" in result else ""),
             ("Edit", result.get("edit", "")), ("Hash before", base.get("hash", "")),
             ("Hash after", result.get("hash", ""))]
    lines += ["| | |", "|---|---|", *(f"| {k} | {_cell(v)} |" for k, v in facts if v), ""]
    if operation.get("earlier"):
        lines += ["## Before this operation", "",
                  "The base model had been operated on already, as its operation file says:", ""]
        for past in operation["earlier"]:
            lines += [f"- **{_line(past['name'])}**, from {_line(past['base']['name'])}: "
                      + "; ".join(_line(c["summary"]) for c in past["changes"])]
        lines.append("")
    lines += ["## What changed in the weights", "", *(f"- {_line(c['summary'])}" for c in operation["changes"]), "",
              "## Procedure", ""]
    for i, step in enumerate(steps, 1):
        tail = f" [{', '.join(map(_line, step['records']))}]" if step.get("records") else ""
        lines.append(f"{i}. **{_line(step['action'])}**{'' if step.get('used', True) else ' (not used)'}: "
                     f"{_line(step['summary'])}{tail}")
    lines += ["", "## Outcome", "", *_why(operation), *_scores(operation.get("scores", [])),
              *_limits(operation, "## Limits")]
    if "undo" in operation:
        lines += ["## Undo", "", _line(operation["undo"]), ""]
    lines += ["## Evidence", ""]
    if "evidence" in operation:
        lines += ["Written by GraftLab from the run's ledger. Numbers in brackets are its records, and "
                  f"`graftlab-ledger.json` holds them all up to {operation['evidence']['record']}, whose hash is "
                  f"`{operation['evidence']['ledger_head']}`."]
    else:
        lines += ["Written from notes, not from a GraftLab ledger. GraftLab's gate checked none of it."]
    lines += [f"`{OPERATION}` holds this card as data, with the settings of each step."]
    return "\n".join(lines) + "\n"


def _why(operation: Mapping) -> list[str]:
    reasons = operation.get("reasons", [])
    if not reasons and "evidence" not in operation:
        reasons = ["it was not taken through GraftLab's gate"]
    return ["Why it is not verified:", "", *(f"- {_line(r)}" for r in reasons), ""] if reasons else []


def _scores(scores: list[Mapping]) -> list[str]:
    if not scores:
        return ["No scores were given.", ""]
    rows = []
    for s in scores:
        bound = f"{s['lower_bound']:+.3f}" if "lower_bound" in s else "-"
        if "lower_bound" in s and "confidence" in s:
            bound += f" at {s['confidence']}"
        rows.append(f"| {_cell(s['pool'])} | {s['items']} | {s['base']:.3f} | {s['edited']:.3f} | {bound} | "
                    f"{s.get('scoring', '-')} | {_cell(s.get('record', '-'))} |")
    return ["| Pool | Items | Base | Edited | Lower bound of gain | Scored by | Record |",
            "|---|---|---|---|---|---|---|", *rows, ""]


def _limits(operation: Mapping, heading: str = "Limits:") -> list[str]:
    limits = operation.get("limits", [])
    return [heading, "", *(f"- {_line(limit)}" for limit in limits), ""] if limits else []


# Reading a ledger

def changes(ops: Iterable[Mapping]) -> list[dict]:
    """One line per kind of op. The full op list is in the export's report."""
    groups: dict[tuple, list] = {}
    for op in ops:
        groups.setdefault((op["op"], op.get("kind")), []).append(op)
    return [_change(op, kind, found) for (op, kind), found in groups.items()]


def _change(op: str, kind: str | None, found: list[Mapping]) -> dict:
    if op == "mask_units":
        units = [[o["layer"], unit] for o in found for unit in o["ids"]]
        shown = ", ".join(f"layer {layer} #{unit}" for layer, unit in units[:LISTED])
        more = f" and {len(units) - LISTED} more" if len(units) > LISTED else ""
        return {"op": op, "summary": f"Switched off {len(units)} of the {kind}: {shown}{more}.",
                "details": {"kind": kind, "units": units}}
    names = [o["tensor"] for o in found]
    where: dict[str, list[int]] = {}
    for tensor in dict.fromkeys(names):
        number = re.search(r"(?<=\.)\d+(?=\.|$)", tensor)
        pattern = tensor[:number.start()] + "{layer}" + tensor[number.end():] if number else tensor
        where.setdefault(pattern, []).extend([int(number[0])] if number else [])
    layers = sorted({layer for found_in in where.values() for layer in found_in})
    count = _count(len(set(names)), "tensor") + (f" in {_layers(layers)}" if layers else "")
    how = {"scale": "Scaled", "scale_rows": "Scaled rows of", "orth": "Took a direction out of",
           "delta": "Added a change to", "replace": "Replaced, with new ones,"}.get(op, f"Applied {op} to")
    size = {"scale": "factor", "orth": "strength", "delta": "strength"}.get(op)
    sizes = sorted(o.get(size, 1) for o in found) if size else []
    if sizes:
        count += f", {size} {sizes[0]:.3g}" + (f" to {sizes[-1]:.3g}" if sizes[-1] != sizes[0] else "")
    return {"op": op, "summary": f"{how} {count}.", "details": {"tensors": where}}


def _procedure(records: list[dict], by_id: dict[str, dict], edit: dict) -> list[dict]:
    behind, queue = set(), [edit["id"]]   # the records the exported edit was built from
    while queue:
        if (name := queue.pop()) not in behind:
            behind.add(name)
            queue += by_id[name]["parents"]
    edits = {by_id[name]["edit"] for name in behind if by_id[name]["kind"] == "edit"}
    cfg, steps = by_id["R1"]["body"]["config"], []
    for record in records:
        kind, body, name = record["kind"], record["body"], record["edit"]
        cited, details = [record], None
        if kind == "task":
            pools = by_id["R2"]["body"]["pools"]
            cited.append(by_id["R2"])
            action = "Set the terms"
            details = {"gate": cfg["gate"], "budget": cfg["budget"], "seed": cfg["pools"]["seed"]}
            says = "recorded the goal, the limits and the question pools before anything was tried: " + \
                ", ".join(f"{pools[p]['n']} {p.replace('_', '-')}" for p in ("dev", "held_out", "final")) + " questions"
        elif kind == "baseline":
            action, details = "Score the base", {"scores": body["scores"]}
            says = f"it got {body['scores']['held_out']:.3f} on held-out" + (", and changed answers when asked twice"
                                                                            if body["noisy"] else "")
        elif kind == "ranking":
            action, details = "Rank", body | {"settings": cfg["localize"]}
            says = f"ranked the {cfg['localize']['unit_kind']} by {body['method']} and kept " \
                   f"{len(body['units'])} candidates"
        elif kind == "search" and "loop" in cfg:
            trials, closed = body["trials"], body.get("closed")
            action, details = "Search", {"settings": cfg["loop"], "original": body["original"], "closed": closed}
            says = f"tried running layers again in {_count(len(trials), 'way')}, on dev prompts"
            if closed:
                says += "; the base of this run is the original with the chosen layers repeated and the repeats " \
                        "silent, which answers as the original does"
        elif kind == "search":
            settings, trials = cfg["removal"], body.get("trials", [])
            action, details = "Search", {"settings": settings, "prompts_showing_it": body["shown"]}
            says = f"found the behavior's direction and tried removing it in {len(trials)} ways, on dev prompts"
        elif kind == "teach":
            action, details = "Teach", body | {"settings": cfg["teach"], "tools": record["env"]}
            says = f"trained on known answers ({_training(cfg['teach'], body)})"
            if "before" in body and "after" in body:
                says += f"; held-back lessons right went from {body['before']['right']:.3f} to " \
                        f"{body['after']['right']:.3f}"
        elif kind == "transplant":
            action, details = "Transplant", body | {"settings": cfg["transplant"], "tools": record["env"]}
            says = f"planted {body['neurons']} neurons of {cfg['transplant']['donor']} in {_layers(body['layers'])}: {credit(body)}"
        elif kind == "heal":
            action, details = "Heal", body | {"settings": cfg["heal"], "tools": record["env"]}
            says = f"trained other matrices of {name} back toward the base " \
                   f"({body['method']}, {_training(cfg['heal'], body)})"
            if "distance_before" in body and "distance_after" in body:
                says += f"; the distance went from {body['distance_before']:.4f} to {body['distance_after']:.4f}"
        elif kind == "weaken":
            action, says = "Weaken", f"made {body['weaker']}, which goes {body['strength']:.0%} of the way to {name}"
        elif kind == "edit":
            action, says, details = "Try an edit", *_try(record, records, cited)
        elif kind == "prediction":
            action = "Predict"
            says = f"expected a gain of {body['gain']:+.3f}; side effects: {body['side_effects'] or 'not said'}"
        elif kind == "eval" and body["pool"] == "held_out":
            action, says = "Score on held-out", f"{name}: {_gain(body)}"
        elif kind == "guard" and body["mode"] == "full":
            action, says = "Check the protected behaviors", f"{name}: {_behaviors(body)}"
        elif kind == "final":
            action, says = "Final check", f"{name}, on questions read once: {_gain(body['task'])}; {_behaviors(body)}"
        elif kind == "verdict":
            action, details = "Decide", {"checks": body["checks"]}
            why = f"; it missed {', '.join(body['failed'])}" if body["failed"] else \
                ", on request" if body["asked"] == "revert" else "; every check passed"
            says = f"{name}: {body['decision']}{why}"
        else:
            continue   # an earlier export, or a dev score told with its edit
        if kind == "edit" or kind in MADE:
            used = record["id"] in behind
        else:
            used = name is None or name in edits
        step = {"action": action, "summary": f"{says}.", "time": record["time"], "records": [r["id"] for r in cited]}
        steps.append(step | ({"edit": name} if name else {}) | ({"details": details} if details else {})
                     | ({} if used else {"used": False}))
    return steps


def _try(record: dict, records: list[dict], cited: list[dict]) -> tuple[str, dict]:
    """An edit, with what dev said about it."""
    found, name = record["body"]["check"], record["edit"]
    says = name + (f" ({record['body']['rationale']})" if record["body"]["rationale"] else "")
    details = {"changes": changes(record["body"]["ops"]) if found["ok"] else [],
               "changed_fraction": found.get("changed_fraction")}
    if not found["ok"]:
        return f"{says} failed its checks: {', '.join(found['failed'])}", details
    says += f", {_share(found['changed_fraction'])} of the weights"
    for other in records:
        if other["edit"] != name:
            continue
        if other["kind"] == "eval" and other["body"]["pool"] == "dev":
            cited.append(other)
            details["dev_gain"] = other["body"]["gain"]
            says += f"; on dev, {_gain(other['body'])}"
        elif other["kind"] == "guard" and other["body"]["mode"] == "screen":
            cited.append(other)
            details["kl"] = other["body"]["kl"]
            says += f"; KL {other['body']['kl']:.4f}"
    return says, details


def _gain(result: Mapping) -> str:
    return f"{result['base_correct']} to {result['edited_correct']} right of {result['n']}"


def _behaviors(body: Mapping) -> str:
    return "; ".join([*(f"{b} {_gain(r)}" for b, r in body["protected"].items()), f"KL {body['kl']:.4f}"])


def _training(settings: Mapping, report: Mapping) -> str:
    """Settings, with the counts an adapter chose to report."""
    lessons = report.get("lessons")
    taught = lessons.get("taught") if isinstance(lessons, Mapping) else None
    counts = [f"{taught:,} lessons"] if taught is not None else []
    counts += [_count(report["matrices"], "matrix", "matrices")] if "matrices" in report else []
    counts += [_count(report["steps"], "step")] if "steps" in report else []
    return ", ".join([*counts, f"rank {settings['rank']}", f"learning rate {settings['learning_rate']:g}",
                      _count(settings["epochs"], "epoch")])


def credit(body: dict) -> str:
    """How much of the gain the donor's own neurons explain, in one line. `body` is the transplant's record."""
    def right(kind: str, stage: str) -> str:
        return f"{body[kind][stage]['right']:.0%}"

    stages = ["planted"] + (["trained"] if "trained" in body["real"] else [])
    words = {"planted": "as planted", "trained": "after training them"}
    said = [f"{body['before']['right']:.0%} of held-back lessons right before"]
    for stage in stages:
        others = [f"{name} {right(kind, stage)}" for kind, name in (
            ("scrambled", "scrambled neurons"), ("role", "the donor's busiest for the task")) if stage in body.get(kind, {})]
        said.append(f"{right('real', stage)} {words[stage]}" + (f" ({', '.join(others)})" if others else ""))
    return ", ".join(said)


# Small parts

def _parse(text: str) -> dict:
    def constant(name):
        raise GraftLabError(f"the operation holds {name}, which is not a number")
    try:
        return json.loads(text, parse_constant=constant)
    except (json.JSONDecodeError, RecursionError) as error:
        raise GraftLabError(f"the operation is not JSON: {error}") from None


def _faults(value, rule: Mapping, at: str) -> Iterable[str]:
    """The parts of JSON Schema that the operation schema uses."""
    if "const" in rule and value != rule["const"]:
        yield f"{at} must be {rule['const']!r}"
    if "enum" in rule and value not in rule["enum"]:
        yield f"{at} must be one of {', '.join(rule['enum'])}"
    kind = rule.get("type")
    if kind and (not isinstance(value, TYPES[kind]) or isinstance(value, bool) and kind != "boolean"):
        yield f"{at} must be of type {kind}"
        return
    if kind == "object":
        known = rule.get("properties", {})
        yield from (f"{at} needs {key}" for key in rule.get("required", []) if key not in value)
        if not rule.get("additionalProperties", True):
            yield from (f"{at} has no field {key!r}" for key in value if key not in known)
        for key in known.keys() & value.keys():
            yield from _faults(value[key], known[key], f"{at}.{key}")
    elif kind == "array":
        if len(value) < rule.get("minItems", 0):
            yield f"{at} is empty"
        for i, item in enumerate(value):
            yield from _faults(item, rule.get("items", {}), f"{at}[{i}]")
    elif kind == "string" and len(value.strip()) < rule.get("minLength", 0):
        yield f"{at} is empty"
    elif kind in ("number", "integer") and not rule.get("minimum", value) <= value <= rule.get("maximum", value):
        yield f"{at} is out of range"


def _line(text: str) -> str:
    """Text on one line that cannot start a heading, a tag or a new list item."""
    return " ".join(str(text).split()).replace("<", "&lt;")


def _cell(text: str) -> str:
    return _line(text).replace("|", "\\|")


def _count(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def _share(fraction: float) -> str:
    return f"{100 * fraction:.3g}%"


def _layers(layers: list[int]) -> str:
    if len(layers) == 1:
        return f"layer {layers[0]}"
    if layers == list(range(layers[0], layers[-1] + 1)):
        return f"layers {layers[0]} to {layers[-1]}"
    return "layers " + ", ".join(map(str, layers))


def _number(record_id: str) -> int:
    return int(record_id[1:])
