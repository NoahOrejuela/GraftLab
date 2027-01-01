"""Try GraftLab on a real model: can it run it, and can it find and repair damage that we put there ourselves?

The questions are made up here, so nothing is downloaded. The report holds results, versions and the GPU's name; paths
are taken out, so it can be shared.
"""

import json
import math
import platform
import random
import re
import shutil
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__, adapters, bench, checkpoint, dtypes, edits
from .autopilot import run_autopilot
from .checkpoint import Tensor, Weights
from .edits import Artifacts, UnitRule
from .errors import GraftLabError
from .export import companions
from .harness import Run

RULES = ("model.language_model.layers.{layer}.mlp.down_proj.weight", "model.layers.{layer}.mlp.down_proj.weight")
SAMPLES = (("What is 17 + 25? Reply with the number only.", "42"),
           ("What is the capital of France? Reply with one word.", "Paris"),
           ("Is 38 even or odd? Reply with one word, even or odd.", "even"),
           ("Which number comes right after 699? Reply with the number only.", "700"))
BEHAVIORS = ("parity", "next")
DAMAGED = 30                                 # neurons replaced by noise, all in one layer
LOUDNESS = (6, 9, 13, 18, 27, 40, 60, 90)    # times a neuron's own size; the first that costs enough answers is used
LARGE = {"dev": 100, "test": 200, "guard": 100, "kl": 20, "drop": 0.10}
QUICK = {"dev": 40, "test": 100, "guard": 50, "kl": 10, "drop": 0.15}


@dataclass
class Report:
    folder: Path
    say: Callable[[str], None]
    private: dict[str, str]                  # text to replace, such as a home folder
    lines: list[str] = field(default_factory=list)
    start: float = field(default_factory=time.monotonic)

    def add(self, text: str) -> None:
        for find, instead in self.private.items():
            text = text.replace(find, instead)
        self.lines.append(f"[{time.monotonic() - self.start:6.0f}s] {text}")
        (self.folder / "report.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        self.say(self.lines[-1])


def questions(kind: str, count: int, seed: int = 0) -> list[dict]:
    rng, out = random.Random(f"{kind}{seed}"), {}
    while len(out) < count:
        a, b, k = rng.randrange(11, 99), rng.randrange(11, 99), rng.randrange(100, 9999)
        prompt, answer = {
            "task": (f"What is {a} + {b}? Reply with the number only.", str(a + b)),
            "parity": (f"Is {k} even or odd? Reply with one word, even or odd.", ("even", "odd")[k % 2]),
            "next": (f"Which number comes right after {k}? Reply with the number only.", str(k + 1)),
            "kl": (f"Write one sentence about the number {k}.", "")}[kind]
        out[prompt] = answer
    return [{"id": i, "prompt": prompt, "answer": answer} for i, (prompt, answer) in enumerate(out.items())]


def run_trial(model: Path, folder: Path, device: str = "auto", quick: bool = False, check_only: bool = False,
              seed: int = 0, say: Callable[[str], None] = print) -> bool:
    """Returns whether every step ran. The report is written as it goes, so a crash still leaves one."""
    folder.mkdir(parents=True)
    report = Report(folder, say, _private({str(folder.resolve()): "<out>", str(folder): "<out>",
                                           str(model.resolve()): "<model>", str(model): "<model>",
                                           str(Path(__file__).resolve().parent.parent): "<graftlab>", str(Path.home()): "~"}))
    try:
        from .adapters import hf
        settings = {"adapter": "transformers", "decode": "greedy", "batch_size": 32, "max_new_tokens": 8,
                    "device": hf.best_device() if device == "auto" else device}
        report.add(f"GraftLab {__version__}, Python {platform.python_version()}, {platform.system()} "
                   f"{platform.machine()}, "
                   + ", ".join(f"{k} {v}" for k, v in hf.describe(settings["device"]).items()))
        weights, rule = _check(model, settings, report)
        if not check_only:
            _repair(model, folder, weights, rule, settings, QUICK if quick else LARGE, seed, report)
        report.add("DONE")
        return True
    except Exception as error:
        report.add(f"FAILED: {type(error).__name__}: {error}")
        report.add(traceback.format_exc())
        log = folder / "run" / "scorer" / "errors.log"
        if log.exists():
            report.add("scorer: " + log.read_text(encoding="utf-8")[-3000:])
        if "memory" in f"{type(error).__name__} {error}".lower():
            report.add("The model did not fit. It needs as much GPU memory as its files take on disk, plus a few GB.")
        return False


def _private(paths: dict[str, str]) -> dict[str, str]:
    """The paths to take out of a report, also as Python's errors quote them: a Windows path has its backslashes doubled."""
    found = {k: v for k, v in paths.items() if len(k) > 2}
    return {k.replace("\\", "\\\\"): v for k, v in found.items()} | found


def _check(folder: Path, settings: dict, report: Report) -> tuple[Weights, UnitRule]:
    """Load, answer, edit and undo."""
    weights = checkpoint.load(folder)
    size = sum(len(t.data) for t in weights.values())
    report.add(f"model {json.loads((folder / 'config.json').read_text(encoding='utf-8')).get('model_type')}, "
               f"{weights.parameters / 1e9:.2f}B parameters, {size / 1e9:.1f} GB")
    name = next((r for r in RULES if r.format(layer=0) in weights), None)
    if name is None:
        raise GraftLabError(f"no MLP output matrix named like {RULES[0]}")
    rule = UnitRule(name)
    report.add(f"weights hash {weights.state_hash[:16]}")
    prompts = [prompt for prompt, _ in SAMPLES]

    def ask(which: Weights, what: str):
        started = time.monotonic()
        model = adapters.get("transformers", which, folder, settings)
        loaded = time.monotonic()
        try:
            answers = model.answers(prompts)
            logs = [list(row) for row in model.logprobs(prompts)]
            steady = (answers, logs) == (model.answers(prompts), [list(row) for row in model.logprobs(prompts)])
        finally:
            model.close()
        report.add(f"{what}: loaded in {loaded - started:.0f}s, 16 questions in {time.monotonic() - loaded:.0f}s, "
                   f"answers {answers}")
        if not steady:
            report.add("WARNING: the same questions got different probabilities the second time")
        return answers, logs, steady

    answers, logs, steady = ask(weights, "original")
    right = sum(a.strip().rstrip(".").lower() == want.lower() for a, (_, want) in zip(answers, SAMPLES))
    report.add(f"{right} of {len(SAMPLES)} sample answers are right")
    workbench = edits.Workbench(weights, {"neurons": rule}, Artifacts())
    layer = _layers(weights, rule) // 2
    off = min(200, weights[rule.tensor.format(layer=layer)].shape[1] // 4)
    workbench.apply([{"op": "mask_units", "kind": "neurons", "layer": layer, "ids": list(range(off))}])
    _, moved, _ = ask(workbench.current, f"{off} neurons off in layer {layer}")
    if moved == logs:
        raise GraftLabError("switching neurons off did not reach the model")
    workbench.revert()
    after, back, _ = ask(workbench.current, "edit undone")
    if workbench.current.rehash() != weights.state_hash:
        raise GraftLabError("undo did not bring back the same weights")
    if (after, back) == (answers, logs):
        report.add("undo gave back the same weights, answers and probabilities")
    elif steady:
        raise GraftLabError("undo gave back the same weights, but not the same answers and probabilities")
    else:
        report.add("undo gave back the same weights; this device does not repeat itself, so outputs cannot be compared")
    return weights, rule


def _repair(source: Path, folder: Path, weights: Weights, rule: UnitRule, settings: dict, size: dict, seed: int,
            report: Report) -> None:
    """Damage a copy, then let the scripted loop repair it without being told where the damage is."""
    layer, base = _layers(weights, rule) // 2, folder / "damaged"
    need = sum(len(t.data) for t in weights.values()) * 1.05
    if shutil.disk_usage(folder).free < need:
        raise GraftLabError(f"the damaged copy needs {need / 1e9:.0f} GB of free disk space")
    sample = questions("task", 40, seed + 1)

    def score(which: Weights) -> int:
        model = adapters.get("transformers", which, source, settings)
        try:
            return sum(a.strip() == item["answer"]
                       for a, item in zip(model.answers([item["prompt"] for item in sample]), sample))
        finally:
            model.close()

    healthy = score(weights)
    report.add(f"two-digit addition before damage: {healthy} of {len(sample)}")
    if healthy < len(sample) / 2:
        raise GraftLabError("the model cannot do the test task, so damage would not show")
    rng = random.Random(seed)
    width = weights[rule.tensor.format(layer=layer)].shape[1]
    ids = sorted(rng.sample(range(width), DAMAGED))
    for loudness in LOUDNESS:
        damaged = damage(weights, rule, layer, ids, loudness, seed)
        now = score(damaged)
        report.add(f"{DAMAGED} neurons in layer {layer} replaced by noise {loudness} times louder: "
                   f"{now} of {len(sample)}")
        if now <= 0.7 * healthy:
            break
    else:
        raise GraftLabError("the damage never cost enough answers to repair")

    base.mkdir()
    for file in companions(source):
        shutil.copyfile(file, base / file.name)
    checkpoint.save(damaged, base / "model.safetensors", {"format": "pt"})
    run = Run.create(folder / "run", _task(rule, settings, size, seed), base, {
        "task": questions("task", size["dev"] + 2 * size["test"], seed + 2),
        "kl": questions("kl", 3 * size["kl"], seed + 2),
        **{b: questions(b, 4 * size["guard"], seed + 2) for b in BEHAVIORS}})
    try:
        result = run_autopilot(run, report.add)
        report.add(f"RESULT: {result['end']}")
        bad, ranked = {(layer, i) for i in ids}, [tuple(u) for u in result.get("ranking", {}).get("units", [])]
        report.add("damaged neurons among the first 8, 16, 32, 64 ranked: "
                   + ", ".join(str(len(bad & set(ranked[:n]))) for n in (8, 16, 32, 64)))
        for record in run.ledger.all():
            body = record["body"]
            if record["kind"] == "eval":
                report.add(f"{record['edit']} {body['pool']}: {_score(body)}")
            elif record["kind"] in ("guard", "final"):
                rows = body["protected"] | ({"task": body["task"]} if "task" in body else {})
                report.add(f"{record['edit']} {record['kind']}: KL {body['kl']:.3f} "
                           + ", ".join(f"{name} {_score(row)}" for name, row in rows.items()))
            elif record["kind"] == "verdict":
                report.add(f"{record['edit']} {body['stage']}: {body['decision']} {body['failed'] or ''}")
        peak = [r["env"]["gpu_peak_gib"] for r in run.ledger.all() if "gpu_peak_gib" in (r["env"] or {})]
        if peak:
            report.add(f"most GPU memory the scorer held: {max(peak)} GiB")
        report.add(f"{run.ledger.verify()} records intact")
    finally:
        run.close()


def damage(weights: Weights, rule: UnitRule, layer: int, ids: list[int], loudness: float, seed: int) -> Weights:
    """Replace what some neurons write with random noise, so many times their own size."""
    name = rule.tensor.format(layer=layer)
    t, rng = weights[name], random.Random(seed)
    data, (rows, width) = bytes(t.data), t.shape
    noise = {}
    for i in ids:
        draw = [rng.gauss(0, 1) for _ in range(rows)]
        scale = loudness * math.hypot(*dtypes.column(t.dtype, width, data, i)) / math.hypot(*draw)
        noise[i] = [scale * x for x in draw]
    return weights.replace({name: Tensor(t.dtype, t.shape, dtypes.set_columns(t.dtype, width, data, noise))})


def _task(rule: UnitRule, settings: dict, size: dict, seed: int) -> dict:
    """Looser limits than task.example.toml: a large repair moves a model far, and these pools are small."""
    cfg = bench.task()
    each = {stage: dict.fromkeys(BEHAVIORS, size["guard"]) for stage in ("protected_dev", "protected_guard")}
    cfg["task"] |= {"name": "addition", "model": "trial", "protected": list(BEHAVIORS), "target": 0.99}
    cfg["gate"] |= {"max_gain_floor": 0.12, "max_protected_drop": dict.fromkeys(BEHAVIORS, size["drop"]),
                    "kl_budget": 10.0}
    cfg["pools"] = {"seed": seed, "task": {"dev": size["dev"], "held_out": size["test"], "final": size["test"]}, **each,
                    "protected_final": dict.fromkeys(BEHAVIORS, 2 * size["guard"]),
                    "general": dict.fromkeys(("dev", "guard", "final"), size["kl"])}
    cfg["scope"] = {"protected_tensors": ["*embed*", "*lm_head*", "*norm*"], "changed_fraction_cap": 0.001}
    cfg["budget"] |= {"max_edits": 12, "max_heldout_evals": 1, "max_generations": 20000}
    cfg["localize"] |= {"method": "effect", "dose_rule": "best", "k_start": 2, "top_k": 64, "rerank_every": 4,
                        "rerank_rounds": 8}
    cfg["verify"] |= {"alignment": []}
    cfg["units"] = {"neurons": {"tensor": rule.tensor, "axis": 1}}
    cfg["eval"] = settings
    return cfg


def _layers(weights: Weights, rule: UnitRule) -> int:
    pattern = re.compile(re.escape(rule.tensor).replace(re.escape("{layer}"), r"\d+"))
    return sum(1 for name in weights if pattern.fullmatch(name))


def _score(body: dict) -> str:
    return f"{body['base_correct']} -> {body['edited_correct']} of {body['n']}"
