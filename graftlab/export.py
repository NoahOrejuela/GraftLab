"""Write a workshopped model to disk, with a tag that says whether it is GraftLab-verified.

The tag is worked out from the ledger here and nowhere else. No argument, setting or file can ask for a different one.
"""

import json
import shutil
from pathlib import Path

from . import cards, checkpoint, edits, stats
from .errors import GraftLabError, Refused
from .harness import Run
from .ledger import verify_copy

REPORT, LEDGER = "graftlab-report.json", "graftlab-ledger.json"
WEIGHTS = (".safetensors", ".index.json", ".bin", ".pt", ".pth", ".ckpt", ".h5", ".msgpack", ".gguf", ".onnx", ".partial")
OWN = {name.lower() for name in (cards.MODEL_CARD, cards.OPERATION_CARD, cards.OPERATION, REPORT, LEDGER)}


def companions(model: Path) -> list[Path]:
    """The files a copy of a model folder needs besides weights: config, tokenizer, license.

    Weights in other formats stay behind, since they would still be the unedited model. So do cards and reports, which
    describe the model they came with.
    """
    if not model.is_dir():
        return []
    return [file for file in sorted(model.iterdir())
            if file.is_file() and not file.name.lower().endswith(WEIGHTS) and file.name.lower() not in OWN]


def status(run: Run, edit_id: str) -> dict:
    """Verified or In-Dev, every reason for In-Dev, and one line per required benchmark."""
    run.ledger.verify()
    verify, protected, reasons = run.cfg["verify"], run.cfg["task"]["protected"], []
    final = run.ledger.find("final", edit=edit_id)
    verdict = run.ledger.find("verdict", edit=edit_id, stage="final")
    benchmarks = {}
    if final and verdict:
        failed, body = verdict[0]["body"]["failed"], final[0]["body"]
        for name in ("task", *protected):
            result = body["task"] if name == "task" else body["protected"][name]
            missed = {"gain_is_real", "gain_is_large_enough"} & set(failed) if name == "task" else \
                f"protected.{name}" in failed
            benchmarks[name] = {"result": "missed" if missed else "met", "scoring": result["scoring"]}
        reasons += [f"missed at the final check: {name}" for name in failed]
        target, right, items = run.cfg["task"]["target"], body["task"]["edited_correct"], body["task"]["n"]
        if right < stats.exact(target) * items:   # a proven gain is enough to keep an edit, not to verify the model
            benchmarks["task"]["result"] = "missed"
            reasons.append(f"below the task's target at the final check: {right} of {items} right, the target is {target:g}")
        kept = run.kept()
        if kept is None or kept["edit"] != edit_id:
            reasons.append("the edit was reverted")
    else:
        benchmarks = {name: {"result": "not run", "scoring": None} for name in ("task", *protected)}
        candidate = run.ledger.find("verdict", edit=edit_id, stage="candidate")
        if candidate and candidate[-1]["body"]["decision"] == "revert":
            why = ", ".join(candidate[-1]["body"]["failed"]) or "on request"
            reasons.append(f"the edit was reverted ({why})")
        reasons.append("the final benchmarks were not run on it")
    judged = [name for name, b in benchmarks.items() if b["scoring"] == "judge"]
    if judged:
        reasons.append(f"scored by a judge model: {', '.join(judged)}")
    if verify["require_alignment"] and not verify["alignment"]:
        reasons.append("no alignment benchmark was chosen for this task")
    return {"verified": not reasons, "reasons": reasons, "benchmarks": benchmarks}


def export(run: Run, folder: str | Path, edit_id: str | None = None) -> Path:
    """Export the kept edit, or any sound edit by id. Returns the new folder."""
    if edit_id is None:
        kept = run.kept()
        if kept is None:
            raise Refused("nothing_kept", "No edit is kept.", "Name an edit to export it as In-Dev.")
        edit_id = kept["edit"]
    edit = run.edit(edit_id)
    if not edit["body"]["check"]["ok"]:
        raise Refused("check_edit", f"{edit_id} failed its checks, so there is no model to export.")
    found = status(run, edit_id)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{safe_name(run.cfg['task']['model'])}-GraftLab-{safe_name(run.cfg['task']['name'])}-v"
    version = 1
    while any(folder.glob(f"{stem}{version}")) or any(folder.glob(f"{stem}{version}-{cards.TAG}")):
        version += 1
    name = f"{stem}{version}" + ("" if found["verified"] else f"-{cards.TAG}")

    # Rebuilt from the base file and the saved ops, then read back from disk: the files must be the scored model.
    weights = edits.build(checkpoint.load(run.base_path), edit["body"]["ops"], run.units, run.artifacts)
    partial = folder / f".{name}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir()
    label = cards.VERIFIED if found["verified"] else cards.TAG
    want = edit["body"]["check"]["state_hash"]
    settings = lay_out(partial, run.base_path, weights, want, name, label)
    report = found | {"name": name, "status": label, "edit": edit_id, "state_hash": want, "base_hash": edit["base"],
                      "ops": edit["body"]["ops"], "scores": _scores(run, edit_id), "ledger_head": run.ledger.head()}
    record = run.ledger.append("export", report, edit=edit_id, base=edit["base"], parents=[edit["id"]])
    settings |= {"_name_or_path": name, "graftlab": {"name": name, "status": label, "record": record["id"]}}
    for file, content in (("config.json", settings), (REPORT, report), (LEDGER, run.ledger.all())):
        (partial / file).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    operation = cards.from_ledger(run.ledger, name)
    cards.write(partial, cards.with_base_folder(operation, checkpoint.folder_of(run.base_path)), replace=True)
    partial.rename(folder / name)
    return folder / name


def lay_out(folder: Path, base: Path, weights: checkpoint.Weights, want: str, name: str, label: str) -> dict:
    """Write the weights, read them back to check them, and copy what the base came with. Returns the base's config."""
    settings = {}
    for file in companions(base):
        if file.name == "config.json":
            settings = json.loads(file.read_text(encoding="utf-8"))
        else:
            shutil.copy2(file, folder / file.name)
    checkpoint.save(weights, folder / "model.safetensors", {"format": "pt", "name": name, "graftlab_status": label})
    if checkpoint.load(folder / "model.safetensors").rehash() != want:
        raise GraftLabError("the file on disk does not hold the weights that were meant to be written")
    return settings


def verify(folder: str | Path) -> dict:
    """Check an exported model against the ledger that came with it, and return its export record.

    It proves that the weights, the name, the status and the scores are the ones the ledger states, and that no record was
    changed. It does not read the cards' text or the tokenizer, and cannot prove who wrote the ledger: someone could make
    up a whole one.
    """
    folder = Path(folder)
    try:
        records, operation = (json.loads((folder / file).read_text(encoding="utf-8")) for file in (LEDGER, cards.OPERATION))
    except ValueError as error:
        raise GraftLabError(f"{folder}: unreadable ledger or operation file ({error})") from None
    cards.check(operation)
    verify_copy(records, operation.get("evidence", {}).get("ledger_head", ""))
    last = records[-1]
    if last["kind"] != "export":
        raise GraftLabError("the ledger does not end with this model's export")
    said = last["body"]
    if (operation["name"], operation.get("status")) != (said["name"], said["status"]):
        raise GraftLabError(f"the operation file says {operation['name']}, {operation.get('status')}; the ledger says "
                            f"{said['name']}, {said['status']}")
    hashes = operation["base"].get("hash"), operation.get("result", {}).get("hash")
    if (operation.get("scores"), operation.get("reasons"), hashes) != \
            (said["scores"], said["reasons"], (said["base_hash"], said["state_hash"])):
        raise GraftLabError("the scores, reasons or hashes in the operation file are not the ones in the ledger")
    if (folder / REPORT).exists() and json.loads((folder / REPORT).read_text(encoding="utf-8")) != said:
        raise GraftLabError(f"{REPORT} does not say what the ledger says")
    if checkpoint.load(folder).rehash() != said["state_hash"]:
        raise GraftLabError("the weights are not the ones the ledger describes")
    return last


def _scores(run: Run, edit_id: str) -> list[dict]:
    rows = []
    for record in run.ledger.all():
        body = record["body"]
        if record["edit"] != edit_id or record["kind"] not in ("eval", "guard", "final"):
            continue
        results = {body["pool"]: body} if record["kind"] == "eval" else \
            {f"{body.get('mode', 'final')}.{b}": r for b, r in body["protected"].items()}
        if record["kind"] == "final":
            results = {"final.task": body["task"]} | results
        rows += [{"pool": pool, "record": record["id"], "items": r["n"], "base": r["base_correct"] / r["n"],
                  "edited": r["edited_correct"] / r["n"], "lower_bound": r["lower_bound"],
                  "confidence": r["confidence"], "scoring": r["scoring"],
                  "isolated": record["env"]["isolated"]} for pool, r in results.items()]
    return rows


def safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "-" for c in text.split("/")[-1]).strip(".-") or "model"
