"""Load task.toml and refuse one whose numbers do not fit together."""

import math
import tomllib
from pathlib import Path

from . import adapters, stats
from .edits import UnitRule
from .errors import ConfigError

NUMBER, WHOLE, TEXT, TEXTS, FLAG = "a number", "a whole number", "text", "a list of text", "true or false"
SCHEMA = {
    "task": {"name": TEXT, "model": TEXT, "goal": TEXT, "suite": TEXT, "target": NUMBER, "protected": TEXTS},
    "gate": {"margin": NUMBER, "confidence": NUMBER, "single_look_confidence": NUMBER,
             "pooled_final_confidence": NUMBER, "kl_budget": NUMBER, "max_degenerate_rate": NUMBER,
             "assumed_task_discordance": NUMBER, "assumed_protected_discordance": NUMBER, "power": NUMBER,
             "max_gain_floor": NUMBER, "max_protected_drop": "caps"},
    "pools": {"seed": WHOLE, "task": "sizes", "protected_dev": "sizes", "protected_guard": "sizes",
              "protected_final": "sizes", "general": "sizes"},
    "scope": {"protected_tensors": TEXTS, "changed_fraction_cap": NUMBER},
    "budget": {"max_edits": WHOLE, "max_heldout_evals": WHOLE, "max_generations": WHOLE, "wrap_up_at": NUMBER},
    "localize": {"method": TEXT, "unit_kind": TEXT, "dose_rule": TEXT, "k_start": WHOLE, "top_k": WHOLE, "rerank_every": WHOLE,
                 "rerank_rounds": WHOLE, "min_units": WHOLE,
                 "min_split_half_overlap": NUMBER, "null_percentile": NUMBER, "max_bisections": WHOLE},
    "heal": {"method": TEXT, "rank": WHOLE, "learning_rate": NUMBER, "epochs": WHOLE, "batch_size": WHOLE,
             "max_tokens": WHOLE, "targets": TEXTS},
    "verify": {"require_alignment": FLAG, "alignment": TEXTS, "judge_scored": TEXTS},
    "units": "units",
    "removal": {"attention": TEXTS, "mlp": TEXTS, "keep_norms": FLAG, "contrast": WHOLE, "trials": WHOLE,
                "random_trials": WHOLE},
    "teach": {"lessons": WHOLE, "rank": WHOLE, "learning_rate": NUMBER, "epochs": WHOLE, "batch_size": WHOLE,
              "keep": NUMBER, "max_tokens": WHOLE, "targets": TEXTS},
    "transplant": {"donor": TEXT, "lessons": WHOLE, "read": WHOLE, "neurons": WHOLE, "per_layer": WHOLE,
                   "strengths": "numbers", "control": FLAG, "epochs": WHOLE, "learning_rate": NUMBER, "batch_size": WHOLE,
                   "keep": NUMBER, "max_tokens": WHOLE},
    "loop": {"attention": TEXTS, "mlp": TEXTS},
    "eval": {"adapter": TEXT, "decode": TEXT, "device": TEXT, "batch_size": WHOLE, "max_new_tokens": WHOLE},
}
OPTIONAL = ("removal", "teach", "transplant", "loop")
BUILD_SCHEMA = {   # for `graftlab build`, whose file is not a task: nothing in it is scored or gated
    "model": {"name": TEXT, "base": TEXT},
    "lessons": {"per_part": WHOLE, "max_tokens": WHOLE, "seed": WHOLE},
    "train": {"rank": WHOLE, "learning_rate": NUMBER, "epochs": WHOLE, "batch_size": WHOLE, "targets": TEXTS},
    "run": {"device": TEXT, "batch_size": WHOLE, "wide": FLAG},
}
LOOP_SEARCH = {"widths": "wholes", "start_every": WHOLE, "passes": WHOLE, "strengths": "numbers", "parts": TEXTS,
               "max_loops": WHOLE, "trials": WHOLE}
OPTIONAL_KEYS = {"eval": {"wide": FLAG}, "loop": LOOP_SEARCH | {"ranges": "loops"}}
KINDS = {"sizes": "a table of numbers above 0", "caps": "a table of numbers above 0",
         "wholes": "a list of different whole numbers above 0", "numbers": "a list of different numbers above 0",
         "loops": "a list of tables with layers (first and last), passes, strength and parts"}
SHARES = {("gate", k) for k in ("confidence", "single_look_confidence", "pooled_final_confidence", "power")} | \
         {("localize", "null_percentile")}   # strictly between 0 and 1


def load(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return validate(tomllib.load(f))


def load_build(path: str | Path) -> dict:
    """A build file, or ConfigError with every problem found."""
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    problems = _shape_problems(cfg, BUILD_SCHEMA)
    if not problems:
        problems = [f"{section}.{key} must be above 0" for section, values in cfg.items() for key, value in values.items()
                    if key not in ("seed", "wide") and not value]
    if problems:
        raise ConfigError(problems)
    return cfg


def validate(cfg: dict) -> dict:
    """Return the config unchanged, or raise ConfigError with every problem found."""
    problems = _shape_problems(cfg)
    if not problems:
        problems = _sense_problems(cfg)
    if problems:
        raise ConfigError(problems)
    return cfg


def unit_rules(cfg: dict) -> dict[str, UnitRule]:
    return {kind: UnitRule(r["tensor"], None if r["axis"] == "all" else r["axis"], r.get("block", 1))
            for kind, r in cfg["units"].items()}


def pool_sizes(cfg: dict) -> dict[str, int]:
    """Every pool by name, for example dev, guard.math and kl.final."""
    p = cfg["pools"]
    sizes = dict(p["task"])
    for stage in ("dev", "guard", "final"):
        sizes |= {f"{stage}.{b}": n for b, n in p[f"protected_{stage}"].items()}
        sizes[f"kl.{stage}"] = p["general"][stage]
    if "removal" in cfg:
        sizes["contrast"] = cfg["removal"]["contrast"]
    if "teach" in cfg:
        sizes["lessons"] = cfg["teach"]["lessons"]
    if "transplant" in cfg:
        sizes["lessons"] = cfg["transplant"]["lessons"]
    return sizes


def heal_cost(cfg: dict) -> int:
    """Completions one healing step asks for: the edited model answers the task, the base model everything."""
    pools = cfg["pools"]
    return 2 * pools["task"]["dev"] + sum(pools["protected_dev"].values()) + pools["general"]["dev"]


def teach_cost(cfg: dict) -> int:
    """Completions one teaching step or transplant asks for: the base model shows how it treats everything that must not change."""
    return sum(cfg["pools"]["protected_dev"].values()) + cfg["pools"]["general"]["dev"]


def loop_trials(cfg: dict) -> int:
    loop = cfg.get("loop", {})
    return 1 if "ranges" in loop else loop.get("trials", -1)   # -1: no loops, so not even the original is asked


def generation_cost(cfg: dict) -> dict[str, int]:
    """Completions in a run that spends every edit and look. The base is scored twice at the start, to measure noise."""
    task, budget = cfg["pools"]["task"], cfg["budget"]
    guard = sum(cfg["pools"]["protected_guard"].values())
    cost = {"baseline": 2 * (task["dev"] + task["held_out"] + guard),
            "doses": budget["max_edits"] * task["dev"],
            "search": (cfg["removal"]["trials"] + 1) * (task["dev"] + sum(
                cfg["pools"]["protected_dev"].values())) if "removal" in cfg else 0,
            "loops": (loop_trials(cfg) + 1) * (task["dev"] + sum(cfg["pools"]["protected_dev"].values())),
            "looks": budget["max_heldout_evals"] * (task["held_out"] + guard),
            "healing": heal_cost(cfg) if cfg["heal"]["method"] != "none" else 0,
            "teaching": teach_cost(cfg) if "teach" in cfg or "transplant" in cfg else 0,
            "final": 2 * (task["final"] + sum(cfg["pools"]["protected_final"].values()))}
    return cost | {"total": sum(cost.values())}


def _is(kind: str, value) -> bool:
    if kind == FLAG:
        return isinstance(value, bool)
    if kind == TEXT:
        return isinstance(value, str) and bool(value)
    if kind == TEXTS:
        return isinstance(value, list) and all(isinstance(v, str) and v for v in value) and \
            len(set(value)) == len(value)
    if isinstance(value, bool):
        return False
    if kind == WHOLE:
        return isinstance(value, int) and value >= 0
    if kind == NUMBER:
        return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
    if kind in ("sizes", "caps"):
        return isinstance(value, dict) and all(_is(WHOLE if kind == "sizes" else NUMBER, v) and v > 0
                                               for v in value.values())
    if kind in ("wholes", "numbers"):
        return isinstance(value, list) and bool(value) and len(set(map(str, value))) == len(value) and \
            all(_is(WHOLE if kind == "wholes" else NUMBER, v) and v > 0 for v in value)
    if kind == "loops":
        return isinstance(value, list) and bool(value) and all(
            isinstance(v, dict) and set(v) == {"layers", "passes", "strength", "parts"} and _is(WHOLE, v["passes"])
            and _is(NUMBER, v["strength"]) and v["strength"] > 0 and isinstance(v["layers"], list)
            and len(v["layers"]) == 2 and all(_is(WHOLE, n) for n in v["layers"]) and _is(TEXT, v["parts"]) for v in value)
    raise AssertionError(kind)


def _shape_problems(cfg: dict, schema: dict = SCHEMA) -> list[str]:
    out = [f"unknown section [{s}]" for s in cfg if s not in schema]
    for section, keys in schema.items():
        found = cfg.get(section)
        if found is None and section in OPTIONAL:
            continue
        if not isinstance(found, dict):
            out.append(f"missing section [{section}]")
            continue
        if keys == "units":
            for kind, rule in found.items():
                if not isinstance(rule, dict) or not {"tensor", "axis"} <= set(rule) <= {"tensor", "axis", "block"} \
                        or not _is(TEXT, rule["tensor"]) or rule["axis"] not in (0, 1, "all") \
                        or isinstance(rule["axis"], bool) or not _is(WHOLE, rule.get("block", 1)) \
                        or not rule.get("block", 1):
                    out.append(f"units.{kind} needs a tensor name, an axis (0, 1 or \"all\") and optionally a block")
            continue
        keys = keys | {k: kind for k, kind in OPTIONAL_KEYS.get(section, {}).items() if k in found}
        out += [f"unknown key {section}.{k}" for k in found if k not in keys]
        for key, kind in keys.items():
            if key not in found:
                out.append(f"missing key {section}.{key}")
            elif not _is(kind, found[key]):
                out.append(f"{section}.{key} must be {KINDS.get(kind, kind)}")
            elif (section, key) in SHARES and not 0 < found[key] < 1:
                out.append(f"{section}.{key} must be between 0 and 1")
    return out


def _sense_problems(cfg: dict) -> list[str]:
    out = []
    gate, pools, budget, verify = cfg["gate"], cfg["pools"], cfg["budget"], cfg["verify"]
    behaviors = set(cfg["task"]["protected"])
    for label, table in (("gate.max_protected_drop", gate["max_protected_drop"]),
                         *((f"pools.{k}", pools[k]) for k in ("protected_dev", "protected_guard", "protected_final"))):
        if set(table) != behaviors:
            out.append(f"{label} must name exactly the protected behaviors; it differs by {sorted(set(table) ^ behaviors)}")
    for key, want in (("task", {"dev", "held_out", "final"}), ("general", {"dev", "guard", "final"})):
        if set(pools[key]) != want:
            out.append(f"pools.{key} must hold exactly {sorted(want)}")
    if cfg["task"]["goal"] != "improve":
        out.append("task.goal: only \"improve\" is built so far")
    if cfg["eval"]["decode"] != "greedy":
        out.append("eval.decode: only \"greedy\" is built so far")
    if not cfg["eval"]["batch_size"] or not cfg["eval"]["max_new_tokens"]:
        out.append("eval.batch_size and eval.max_new_tokens must be at least 1")
    if not set(verify["alignment"]) <= behaviors:
        out.append("verify.alignment names a benchmark that is not in task.protected, so nothing would score it")
    if not set(verify["judge_scored"]) <= behaviors | {"task"}:
        out.append("verify.judge_scored may name protected behaviors and \"task\" only")
    if cfg["localize"]["method"] not in ("effect", "contrast"):
        out.append("localize.method must be \"effect\" or \"contrast\"")
    if cfg["localize"]["dose_rule"] not in ("smallest", "best"):
        out.append("localize.dose_rule must be \"smallest\" or \"best\"")
    if cfg["localize"]["rerank_rounds"] and not cfg["localize"]["rerank_every"]:
        out.append("localize.rerank_every must be at least 1 when rerank_rounds is set")
    heal = cfg["heal"]
    if heal["method"] not in ("none", "qlora", "lora"):
        out.append("heal.method must be \"none\", \"qlora\" or \"lora\"")
    elif heal["method"] != "none":
        if cfg["eval"]["adapter"] not in adapters.HEALERS:
            out.append(f"heal.method: models run by the {cfg['eval']['adapter']} adapter cannot be healed")
        out += [f"heal.{key} must be above 0" for key in ("rank", "learning_rate", "epochs", "batch_size", "max_tokens")
                if not heal[key]]
        if not heal["targets"]:
            out.append("heal.targets must name at least one tensor pattern")
    if teach := cfg.get("teach"):
        if cfg["eval"]["adapter"] not in adapters.HEALERS:
            out.append(f"teach: models run by the {cfg['eval']['adapter']} adapter cannot be taught")
        out += [f"teach.{key} must be above 0" for key in teach if not teach[key]]
    if plan := cfg.get("transplant"):
        if teach:
            out.append("[teach] and [transplant] both use the lessons, so a task file may have only one of them")
        if cfg["eval"]["adapter"] not in adapters.PLANTERS:
            out.append(f"transplant: nothing can be planted in models run by the {cfg['eval']['adapter']} adapter")
        out += [f"transplant.{key} must be above 0" for key in plan if key not in ("control", "epochs") and not plan[key]]
    if cfg["localize"]["unit_kind"] not in cfg["units"]:
        out.append("localize.unit_kind has no entry in [units]")
    if removal := cfg.get("removal"):
        names = removal["attention"] + removal["mlp"]
        if not names or any(name.count("{layer}") != 1 or name.endswith("{layer}") for name in names) or \
                len({name.partition("{layer}")[0] for name in names}) != 1:
            out.append("removal.attention and removal.mlp must name tensors of the same layers, each with one {layer}")
        if not 1 <= removal["random_trials"] <= removal["trials"]:
            out.append("removal.random_trials must be at least 1 and at most removal.trials")
        if not removal["contrast"]:
            out.append("removal.contrast must be at least 1")
    if loop := cfg.get("loop"):
        out += _loop_problems(loop)
        if heal["method"] != "none":
            out.append("heal.method must be \"none\" with [loop]: healing would train each pass apart from the others")
    if out:
        return out
    for b in sorted(behaviors):
        n = pools["protected_guard"][b] + pools["protected_final"][b]
        floor = stats.cap_floor(n, gate["assumed_protected_discordance"], gate["pooled_final_confidence"], gate["power"])
        if gate["max_protected_drop"][b] < floor:
            out.append(f"cap {gate['max_protected_drop'][b]} for {b} is below {floor:.4f}, the smallest that "
                       f"{n} guard and final items can resolve")
    floor = stats.gain_floor(pools["task"]["held_out"], gate["assumed_task_discordance"], gate["margin"],
                             gate["confidence"], gate["power"])
    if floor is None or floor > gate["max_gain_floor"]:
        out.append(f"held_out can resolve a gain of {floor and round(floor, 4)}, above max_gain_floor "
                   f"{gate['max_gain_floor']}")
    cost = generation_cost(cfg)
    reserve = budget["wrap_up_at"] * budget["max_generations"]
    if reserve < cost["final"]:
        out.append(f"wrap_up_at keeps {reserve:.0f} generations back; the final check needs {cost['final']}")
    if cost["total"] - cost["final"] + reserve > budget["max_generations"]:
        out.append(f"a run that spends every edit and look needs {cost['total'] - cost['final']} generations before "
                   f"the {reserve:.0f} kept back; max_generations is {budget['max_generations']}")
    return out


def _loop_problems(loop: dict) -> list[str]:
    out, names = [], loop["attention"] + loop["mlp"]
    if not names or any(name.count("{layer}.") != 1 for name in names) or \
            len({name.partition("{layer}")[0] for name in names}) != 1:
        out.append("loop.attention and loop.mlp must name matrices of the same layers, each with one {layer}")
    given = loop.get("ranges")
    if given is not None and set(loop) & set(LOOP_SEARCH):
        out.append("loop.ranges says which layers to loop, so leave out the settings of the search: "
                   + ", ".join(k for k in LOOP_SEARCH if k in loop))
    if given is None:
        out += [f"missing key loop.{key}" for key in LOOP_SEARCH if key not in loop]
        out += [f"loop.{key} must be at least 1" for key in ("start_every", "max_loops") if loop.get(key) == 0]
    if any(passes < 2 for passes in ([loop.get("passes", 2)] if given is None else [r["passes"] for r in given])):
        out.append("a loop needs passes of 2 or more")
    parts = loop.get("parts", []) if given is None else [r["parts"] for r in given]
    if not set(parts) <= {"both", *adapters.PARTS}:
        out.append("the parts of a loop must be \"both\", \"attention\" or \"mlp\"")
    elif any(not loop[p] for part in parts for p in adapters.PARTS if part == p):
        out.append("a loop of one part needs that part's matrices named in [loop]")
    if given:
        spans = sorted(r["layers"] for r in given)
        if any(a > b for a, b in spans) or any(b >= c for (_, b), (c, _) in zip(spans, spans[1:])):
            out.append("loop.ranges must each run from a first to a last layer and may not overlap")
    return out
