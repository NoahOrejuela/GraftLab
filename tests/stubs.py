"""A stub task: accuracy is a number in the weights, so every verdict is known before the run."""

import struct
from pathlib import Path

from graftlab import checkpoint, config
from graftlab.checkpoint import Tensor, Weights
from graftlab.harness import Run

BEHAVIORS = ["math", "code", "manners"]


def task(**changes) -> dict:
    cfg = config.load(Path(__file__).parent.parent / "task.example.toml")
    cfg["task"] |= {"name": "stub", "model": "maker/Stub-1", "protected": BEHAVIORS, "target": 0.95}
    cfg["gate"] |= {"max_protected_drop": dict.fromkeys(BEHAVIORS, 0.05), "max_gain_floor": 0.05}
    cfg["pools"] |= {"task": {"dev": 300, "held_out": 500, "final": 500},
                     "protected_dev": dict.fromkeys(BEHAVIORS, 20), "protected_guard": dict.fromkeys(BEHAVIORS, 200),
                     "protected_final": dict.fromkeys(BEHAVIORS, 300), "general": {"dev": 20, "guard": 20, "final": 20}}
    cfg["scope"] = {"protected_tensors": ["skill.frozen"], "changed_fraction_cap": 0.5}
    cfg["budget"] = {"max_edits": 4, "max_heldout_evals": 2, "max_generations": 16000, "wrap_up_at": 0.2}
    cfg["verify"] = {"require_alignment": True, "alignment": ["manners"], "judge_scored": []}
    cfg["units"] = {"neurons": {"tensor": "none.{layer}", "axis": 1}}
    cfg["eval"] |= {"adapter": "stub", "device": "cpu"}
    for section, values in changes.items():
        cfg[section] |= values
    return cfg


def model() -> Weights:
    skills = {"task": .5, "math": .7, "code": .6, "manners": .9, "loop": .001, "drift": 1.0, "frozen": 1.0}
    return Weights({f"skill.{k}": Tensor("F64", (1, 1), struct.pack("<d", v)) for k, v in skills.items()})


def sources(n=1400) -> dict:
    items = {b: [{"id": i, "prompt": f"{b} {(i + .5) / n:.6f}", "answer": "yes"} for i in range(n)]
             for b in ["task", *BEHAVIORS]}
    return items | {"kl": [{"id": i, "prompt": f"text {i}"} for i in range(60)]}


def start(folder: Path, user=None, **changes) -> Run:
    base = folder / "base"
    base.mkdir()
    checkpoint.save(model(), base / "model.safetensors")
    (base / "config.json").write_text('{"model_type": "stub"}')
    (base / "tokenizer.json").write_text("{}")
    return Run.create(folder / "run", task(**changes), base, sources(), user)


def scale(**factors) -> list[dict]:
    return [{"op": "scale", "tensor": f"skill.{k}", "factor": f} for k, f in factors.items()]


def judge(run: Run, ops: list[dict]) -> tuple[str, dict]:
    """Take one edit through the whole candidate path."""
    run.baseline()
    name = run.propose_edit(ops)["edit"]
    run.run_eval(name, "dev")
    run.predict(name, 0.1, "none")
    records = [run.run_eval(name, "held_out")["id"], run.guard_report(name, "full")["id"]]
    return name, run.accept(name, "keep", records)["body"]
