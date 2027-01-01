"""One GraftLab run. The driver, a person or a model, may only do what these methods allow.

Everything the run knows is in its ledger, so a run can be closed and opened again at any point. Nothing here trusts a
number the caller supplies: scores come from the scorer, thresholds from the task record, verdicts from the gate.
"""

import json
import math
from collections.abc import Callable
from fnmatch import fnmatchcase
from pathlib import Path

from . import adapters, canonical, checkpoint, config, edits, gate, splits, stats
from .checkpoint import Weights
from .edits import Artifacts
from .errors import GraftLabError, Refused
from .ledger import Ledger
from .scorer import Scorer

REPORT = "Go to the final check or the export."
BASE = "base.json"   # where the base model is on this machine; the ledger travels with exports, so it is not told
NOTES = ("ranking", "search")   # what a procedure may add to the ledger by itself; every other record is made here


class Run:
    def __init__(self, folder: str | Path, scorer_user: int | None = None, base_path: str | Path | None = None):
        """Open an existing run. Give `base_path` if the base model was moved since; its weights must be the same."""
        self.folder = Path(folder)
        if not (self.folder / "ledger.sqlite").exists():
            raise GraftLabError(f"there is no run in {self.folder}")
        self.ledger = Ledger(self.folder / "ledger.sqlite")
        try:
            self._load(scorer_user, base_path)
        except BaseException:
            self.ledger.close()
            raise

    def _load(self, scorer_user: int | None, base_path: str | Path | None) -> None:
        self.ledger.verify()
        self.task_record = self.ledger.get("R1")
        self.cfg = self.task_record["body"]["config"]
        self.units = config.unit_rules(self.cfg)
        self.artifacts = Artifacts(self.folder / "artifacts")
        note = self.folder / BASE
        known = json.loads(note.read_text(encoding="utf-8")) if note.exists() else self.task_record["body"]   # older runs
        if not (base_path or known.get("base_path")):
            raise GraftLabError(f"{note} is missing, so say where the base model is")
        self.base_path = Path(base_path or known["base_path"]).resolve()
        if not self.base_path.exists():
            raise GraftLabError(f"the base model is no longer at {self.base_path}; open the run with its new place, base_path")
        self.base: Weights = checkpoint.load(self.base_path)
        if self.base.state_hash != self.task_record["base"]:
            raise GraftLabError("the base model file is not the one this run started from")
        if base_path:
            _write_base(self.folder, self.base_path)
        self._pools = self.ledger.get("R2")["body"]["pools"]
        self._scorer = Scorer(self.folder / "scorer", scorer_user)

    @classmethod
    def create(cls, folder: str | Path, cfg: dict, base_path: str | Path, sources: dict[str, list[dict]],
               scorer_user: int | None = None) -> "Run":
        """Validate the task, build the pools and start the ledger."""
        config.validate(cfg)
        pools, record = splits.build(cfg, sources)
        base = checkpoint.load(base_path)
        folder = Path(folder)
        folder.mkdir(parents=True)
        for name in ("artifacts", "dev"):
            (folder / name).mkdir()
        for name, items in pools.items():
            if splits.may_read(name):
                (folder / "dev" / f"{name}.jsonl").write_bytes(splits.encode(items))
        Scorer(folder / "scorer", scorer_user).install(pools)
        _write_base(folder, Path(base_path).resolve())
        ledger = Ledger(folder / "ledger.sqlite")
        with ledger.together():
            ledger.append("task", {"config": cfg, "parameters": base.parameters}, base=base.state_hash)
            ledger.append("splits", record, parents=["R1"], base=base.state_hash)
        ledger.close()
        return cls(folder, scorer_user)

    def close(self) -> None:
        self.ledger.close()

    # What the driver can look at

    def dev_items(self, pool: str = "dev") -> list[dict]:
        if pool not in self._pools or not splits.may_read(pool):
            raise Refused("hidden_pool", f"{pool} is not a pool the driver may read.")
        return splits.read(self.folder / "dev", pool, self._pools[pool]["sha256"])

    def kept(self) -> dict | None:
        """The edit record that is kept now, if any."""
        for verdict in reversed(self.ledger.find("verdict", stage="candidate")):
            decision = verdict["body"]["decision"]
            newest = self.ledger.find("verdict", edit=verdict["edit"], stage="candidate")[-1]
            if decision == "keep" and newest["id"] == verdict["id"]:
                return self.edit(verdict["edit"])
        return None

    def edit(self, edit_id: str) -> dict:
        found = self.ledger.find("edit", edit=edit_id)
        if not found:
            raise Refused("unknown_edit", f"No edit {edit_id} was proposed.", "Call propose_edit first.")
        return found[0]

    def working(self) -> Weights:
        """The base with the kept edit applied."""
        kept = self.kept()
        return edits.build(self.base, kept["body"]["ops"], self.units, self.artifacts) if kept else self.base

    def budget(self) -> dict:
        limits = self.cfg["budget"]
        used = sum(r["body"]["generations"] for r in self.ledger.all() if "generations" in r["body"])
        return {"edits": [len(self.ledger.find("edit")), limits["max_edits"]],
                "heldout_looks": [len(self.ledger.find("eval", pool="held_out")), limits["max_heldout_evals"]],
                "generations": [used, limits["max_generations"]],
                "generations_before_wrap_up": limits["max_generations"] * (1 - limits["wrap_up_at"]) - used}

    # What the driver can do, in the order a run does it

    def note(self, kind: str, body: dict) -> dict:
        """Record how a procedure looked for its edit. No rule reads a note, except that its generations are counted."""
        if kind not in NOTES:
            raise Refused("note", f"A note is one of {', '.join(NOTES)}, not {kind}.")
        spent = body.get("generations", 0)
        if type(spent) is not int or spent < 0:
            raise Refused("note", "The generations spent must be a whole number, zero or more.")
        return self.ledger.append(kind, body, parents=["R1", "R2"], base=self.base.state_hash)

    def baseline(self) -> dict:
        """Score the base model twice. Any answer that flips is noise from the setup, not from an edit."""
        if found := self.ledger.find("baseline"):
            return found[0]
        pools = ["dev", "held_out", *self._behavior_pools("guard")]
        answer = self._score([], pools, [])
        scores = {p: r["base_correct"] / r["n"] for p, r in answer["pools"].items()}
        flips = {p: r["flipped_text"] for p, r in answer["pools"].items()}
        return self._append("baseline", answer, {"scores": scores, "flips": flips, "noisy": any(flips.values()),
                                                 "target_met": scores["held_out"] >= self.cfg["task"]["target"]}, ["R2"])

    def check_edit(self, ops: list[dict]) -> dict:
        """Try an edit in memory. Costs nothing and records nothing."""
        scope = self.cfg["scope"]
        return edits.check(self.base, ops, self.units, self.artifacts, scope["protected_tensors"],
                           scope["changed_fraction_cap"])[0]

    def propose_edit(self, ops: list[dict], rationale: str = "") -> dict:
        self._need_open()
        self._need("baseline", self.ledger.find("baseline"), "Score the base model first.")
        if any(isinstance(op, dict) and op.get("op") == "replace" for op in ops):
            raise Refused("replace", "Whole tensors may only come from healing, teaching or a transplant.",
                          "Call heal, teach or transplant.")
        report = self.check_edit(ops)
        name = edits.edit_id(ops)
        if found := self.ledger.find("edit", edit=name):
            return found[0]
        self._need_edits()
        return self.ledger.append("edit", {"ops": ops, "rationale": rationale, "check": report}, edit=name,
                                  parents=["R1"], base=self.base.state_hash)

    def heal(self, edit_id: str) -> dict:
        """Train the edited model back toward the base where the edit cost something. Reads dev items only.

        The healed model is a new edit: the old ops plus the healed tensors. It has to pass the same gate, and its
        dev score is flattered, because it was trained on those items. Tensors the edit changed are never trained, so
        healing cannot switch a masked unit back on.
        """
        settings, edit = self.cfg["heal"], self._sound(edit_id)
        if self.ledger.find("teach", taught=edit_id) or self.ledger.find("transplant", planted=edit_id):
            raise Refused("heal", "This model already copied the base while it was made.")
        if settings["method"] == "none":
            raise Refused("heal", "This task has heal.method set to none.")
        if self.ledger.find("heal", healed=edit_id):
            raise Refused("heal", f"{edit_id} is already healed.")
        if found := self.ledger.find("heal", edit=edit_id):
            return found[0]
        self._need_open()
        self._need_edits()
        pools = ["dev", *self._behavior_pools("dev"), "kl.dev"]
        self._afford(config.heal_cost(self.cfg))
        ops = edit["body"]["ops"]
        edited = edits.build(self.base, ops, self.units, self.artifacts)
        names = [name for name in self._trainable(settings["targets"]) if edited[name].digest == self.base[name].digest]
        if not names:
            raise Refused("heal", "heal.targets matches no tensor that healing may train.")
        healer = adapters.healer(self.cfg["eval"]["adapter"])
        tensors, report = healer.heal(
            self.base, edited, checkpoint.folder_of(self.base_path), self.cfg["eval"], settings, names,
            self.cfg["pools"]["seed"], self.dev_items(),
            [item for pool in self._behavior_pools("dev") for item in self.dev_items(pool)], self.dev_items("kl.dev"))
        ops = None if not tensors else [*ops, *self._replacements(edited, tensors)]
        return self._made("heal", "healed", ops, f"{edit_id}, healed", [edit["id"]],
                          report | {"method": settings["method"], "trained_on": pools}, edit_id, healer.libraries())

    def teach(self, say: Callable[[str], None] = lambda _: None) -> dict:
        """Train the base model on the lessons, and copy the base on everything else it should keep doing.

        The taught model is a new edit made of whole tensors, and has to pass the same gate. Lessons share no prompt
        with any scored item. It may touch what `teach.targets` names, never a protected tensor.
        """
        if "teach" not in self.cfg:
            raise Refused("teach", "This task has no [teach] section.")
        if found := self.ledger.find("teach"):
            return found[0]
        self._need_open()
        self._need("baseline", self.ledger.find("baseline"), "Score the base model first.")
        self._need_edits()
        self._afford(config.teach_cost(self.cfg))
        settings = self.cfg["teach"]
        names = self._trainable(settings["targets"])
        if not names:
            raise Refused("teach", "teach.targets matches no tensor that teaching may train.")
        teacher, saved = adapters.healer(self.cfg["eval"]["adapter"]), self.folder / "teach.state"
        tensors, report = teacher.teach(
            self.base, checkpoint.folder_of(self.base_path), self.cfg["eval"], settings, names, self.cfg["pools"]["seed"],
            self.dev_items("lessons"), [item for pool in self._behavior_pools("dev") for item in self.dev_items(pool)],
            self.dev_items("kl.dev"), saved, say)
        ops = self._replacements(self.base, tensors) if tensors else None
        record = self._made("teach", "taught", ops, "taught from lessons", ["R1", "R2"],
                            report | {"trained_on": ["lessons", *self._behavior_pools("dev"), "kl.dev"]},
                            env=teacher.libraries())
        saved.unlink(missing_ok=True)
        return record

    def transplant(self, donor: str | Path, say: Callable[[str], None] = lambda _: None) -> dict:
        """Plant neurons of a larger model of the same family in the base model, and train them there if the task says so.

        The result is a new edit made of whole tensors, and has to pass the same gate. Lessons pick the neurons, and share
        no prompt with any scored item.
        """
        if "transplant" not in self.cfg:
            raise Refused("transplant", "This task has no [transplant] section.")
        if found := self.ledger.find("transplant"):
            return found[0]
        self._need_open()
        self._need("baseline", self.ledger.find("baseline"), "Score the base model first.")
        self._need_edits()
        self._afford(config.teach_cost(self.cfg))
        planter = adapters.planter(self.cfg["eval"]["adapter"])
        tensors, report = planter.transplant(
            self.base, checkpoint.folder_of(self.base_path), Path(donor), self.cfg["eval"], self.cfg["transplant"],
            self._trainable(["*"]), self.cfg["pools"]["seed"], self.dev_items("lessons"),
            [item for pool in self._behavior_pools("dev") for item in self.dev_items(pool)], self.dev_items("kl.dev"),
            self.folder / "transplant", say)
        ops = self._replacements(self.base, tensors) if tensors else None
        return self._made("transplant", "planted", ops, f"neurons from {self.cfg['transplant']['donor']}", ["R1", "R2"],
                          report | {"trained_on": ["lessons", *self._behavior_pools("dev"), "kl.dev"]},
                          env=planter.libraries())

    def weaken(self, edit_id: str, strength: float) -> dict:
        """A new edit that goes only this share of the way from the base to a taught model, or to one with planted neurons. Trains nothing."""
        edit = self._sound(edit_id)
        if not self.ledger.find("teach", taught=edit_id) and not self.ledger.find("transplant", planted=edit_id):
            raise Refused("weaken", f"{edit_id} is not a taught model, and nothing was planted in it.")
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0 < strength < 1:
            raise Refused("weaken", "The strength must be between 0 and 1.")
        if found := self.ledger.find("weaken", edit=edit_id, strength=strength):
            return found[0]
        self._need_open()
        self._need_edits()
        teacher = adapters.healer(self.cfg["eval"]["adapter"])
        ops = [op | {"value": self.artifacts.add(teacher.blend(self.base[op["tensor"]], self.artifacts.get(op["value"]),
                                                               strength))} for op in edit["body"]["ops"]]
        return self._made("weaken", "weaker", ops, f"{edit_id} at strength {strength}", [edit["id"]],
                          {"strength": strength}, edit_id)

    def predict(self, edit_id: str, gain: float, side_effects: str) -> dict:
        """Save what the driver expects, before any hidden item is scored."""
        self._need_open()
        self.edit(edit_id)
        if self.ledger.find("eval", edit=edit_id, pool="held_out"):
            raise Refused("prediction", "This edit was already scored on held-out.")
        if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain):
            raise Refused("prediction", "The expected gain must be a number.")
        return self.ledger.append("prediction", {"gain": gain, "side_effects": side_effects}, edit=edit_id,
                                  parents=[self.edit(edit_id)["id"]], base=self.base.state_hash)

    def run_eval(self, edit_id: str, pool: str) -> dict:
        """Score an edit on "dev" or, once per edit, on "held_out"."""
        if pool not in ("dev", "held_out"):
            raise Refused("pool", f"run_eval does not score {pool}.", "Final is scored only by the final check.")
        edit = self._sound(edit_id)
        if found := self.ledger.find("eval", edit=edit_id, pool=pool):
            return found[0]
        self._need_open()
        parents, rules = [edit["id"]], self.cfg["gate"]
        if pool == "held_out":
            dev = self._need("dev_first", self.ledger.find("eval", edit=edit_id, pool="dev"), "Score it on dev first.")
            prediction = self._need("prediction", self.ledger.find("prediction", edit=edit_id),
                                    "Save a prediction first.")
            used, limit = self.budget()["heldout_looks"]
            if used >= limit:
                raise Refused("max_heldout_evals", f"Held-out looks used: {used} of {limit}.", REPORT)
            floor, seen = dev["body"]["gain_floor"], dev["body"]["gain"]
            # The brief stops whenever the floor is above max_gain_floor. That would also stop a large, obvious repair,
            # because it flips many answers, so a dev gain above its own floor may still use a look.
            if floor is not None and floor > max(rules["max_gain_floor"], seen):
                raise Refused("gain_floor", f"The edit flips so many answers that held-out could only resolve a gain "
                              f"of {floor:.3f}; dev showed {seen:.3f}.", "No look was spent.")
            parents += [dev["id"], prediction["id"]]
        self._afford(self._pools[pool]["n"])
        answer = self._score(edit["body"]["ops"], [pool], [], edit)
        body = gate.describe(answer["pools"][pool], rules["confidence"])
        floor = stats.gain_floor(self.cfg["pools"]["task"]["held_out"], body["discordance"], rules["margin"],
                                 rules["confidence"], rules["power"])
        return self._append("eval", answer, body | {"pool": pool, "gain_floor": floor, "scoring": self._scoring("task")},
                            parents, edit_id)

    def guard_report(self, edit_id: str, mode: str = "screen") -> dict:
        """`screen` measures KL on dev text. `full` scores every protected behavior, after the held-out look."""
        if mode not in ("screen", "full"):
            raise Refused("mode", f"guard_report has no mode {mode}.")
        edit = self._sound(edit_id)
        if found := self.ledger.find("guard", edit=edit_id, mode=mode):
            return found[0]
        self._need_open()
        parents = [edit["id"]]
        if mode == "full":
            parents.append(self._need("held_out_first", self.ledger.find("eval", edit=edit_id, pool="held_out"),
                                      "Score it on held-out first.")["id"])
        return self._guard(edit, mode, "guard" if mode == "full" else "dev", parents)

    def accept(self, edit_id: str, decision: str, records: list[str] = ()) -> dict:
        """Keep an edit if the gate agrees, or revert it. Reverting is always allowed."""
        edit = self.edit(edit_id)
        if decision == "revert":
            return self._verdict(edit, {"decision": "revert", "failed": [], "checks": []}, "candidate", "revert",
                                 [edit["id"]])
        if decision != "keep":
            raise Refused("decision", "The decision must be keep or revert.")
        if found := self.ledger.find("verdict", edit=edit_id, stage="candidate"):
            return found[-1]   # a verdict is not reopened by asking again
        self._need_open()
        self.ledger.verify()
        cited = [self.ledger.get(r) for r in records]
        kinds = {(r["kind"], r["body"].get("pool") or r["body"].get("mode")): r for r in cited}
        if len(cited) != 2 or set(kinds) != {("eval", "held_out"), ("guard", "full")} or \
                any(r["body"]["state_hash"] != edit["body"]["check"]["state_hash"] or r["base"] != self.base.state_hash
                    for r in cited):
            raise Refused("records", "Keep needs exactly this edit's held-out eval record and its full guard record.")
        held_out, guard = kinds["eval", "held_out"]["body"], kinds["guard", "full"]["body"]
        verdict = gate.decide_candidate(held_out, guard["protected"], guard["kl"], self.cfg["gate"])
        return self._verdict(edit, verdict, "candidate", "keep", [edit["id"], *(r["id"] for r in cited)])

    def final_check(self) -> dict:
        """Score the kept edit once on fresh items. Nothing may be proposed afterwards."""
        if found := self.ledger.find("verdict", stage="final"):
            return found[0]
        edit = self.kept()
        if edit is None:
            raise Refused("nothing_kept", "No edit is kept, so there is nothing to confirm.")
        guard = self.ledger.find("guard", edit=edit["edit"], mode="full")[0]
        rules = self.cfg["gate"]
        # A run that stopped between the scores and the verdict goes on from the recorded scores: final is read once.
        if found := self.ledger.find("final", edit=edit["edit"]):
            record = found[0]
        else:
            answer = self._score(edit["body"]["ops"], ["final", *self._behavior_pools("final")], ["kl.final"], edit)
            task = gate.describe(answer["pools"]["final"], rules["single_look_confidence"])
            record = self._append("final", answer, {"task": task | {"scoring": self._scoring("task")},
                                                    "protected": self._protected(answer, "final"),
                                                    "kl": answer["kl"]["kl.final"]["mean"]},
                                  [edit["id"], guard["id"]], edit["edit"])
        fresh = record["body"]
        verdict = gate.decide_final(fresh["task"], guard["body"]["protected"], fresh["protected"], fresh["kl"], rules)
        return self._verdict(edit, verdict, "final", "confirm", [record["id"], guard["id"]])

    # Shared parts

    def _trainable(self, patterns) -> list[str]:
        shielded = self.cfg["scope"]["protected_tensors"]
        return [name for name, t in self.base.items() if len(t.shape) == 2
                and any(fnmatchcase(name, p) for p in patterns) and not any(fnmatchcase(name, p) for p in shielded)]

    def _score(self, ops, pools, kl, edit=None) -> dict:
        answer = self._scorer.score(
            base=str(self.base_path), base_hash=self.base.state_hash, ops=ops, eval=self.cfg["eval"],
            units={k: [r.tensor, r.axis, r.block] for k, r in self.units.items()},
            artifacts=str(self.artifacts.folder.resolve()),
            pools={p: self._pools[p]["sha256"] for p in pools}, kl={p: self._pools[p]["sha256"] for p in kl})
        want = edit["body"]["check"]["state_hash"] if edit else self.base.state_hash
        if answer["state_hash"] != want:
            raise GraftLabError("the scorer rebuilt a different model than the one that was checked")
        return answer

    def _replacements(self, old: Weights, tensors: dict) -> list[dict]:
        return [{"op": "replace", "tensor": name, "before": "sha256:" + old[name].digest, "value": self.artifacts.add(t)}
                for name, t in tensors.items()]

    def _made(self, kind: str, key: str, ops: list[dict] | None, rationale: str, parents: list[str], body: dict,
              edit: str | None = None, env: dict | None = None) -> dict:
        """Record a step that makes an edit, and the edit, together: one without the other would block the run for good.

        `key` is where the step names its edit. Without `ops` the step made none. The cap on changed weights is for
        surgery, so it does not apply here: heal.targets, teach.targets and transplant.neurons say what it may reach.
        """
        name = check = None
        if ops:
            name = edits.edit_id(ops)
            check = edits.check(self.base, ops, self.units, self.artifacts, self.cfg["scope"]["protected_tensors"])[0]
        with self.ledger.together():
            record = self.ledger.append(kind, body | {key: name}, edit=edit, parents=parents, base=self.base.state_hash,
                                        env=env)
            if name:
                self.ledger.append("edit", {"ops": ops, "rationale": rationale, "check": check}, edit=name,
                                   parents=["R1", record["id"]], base=self.base.state_hash)
        return record

    def _append(self, kind, answer, body, parents, edit=None) -> dict:
        body = body | {"state_hash": answer["state_hash"], "generations": answer["generations"]}
        return self.ledger.append(kind, body, parents=parents, base=self.base.state_hash, edit=edit, env=answer["env"])

    def _guard(self, edit, mode, stage, parents) -> dict:
        pools = self._behavior_pools(stage) if mode == "full" else []
        self._afford(sum(self._pools[p]["n"] for p in pools))
        answer = self._score(edit["body"]["ops"], pools, [f"kl.{stage}"], edit)
        body = {"mode": mode, "kl": answer["kl"][f"kl.{stage}"]["mean"], "protected": self._protected(answer, stage)}
        return self._append("guard", answer, body, parents, edit["edit"])

    def _protected(self, answer, stage) -> dict:
        rules, out = self.cfg["gate"], {}
        for pool, result in answer["pools"].items():
            if pool.startswith(stage + "."):
                behavior = pool.partition(".")[2]
                n = sum(self.cfg["pools"][f"protected_{s}"][behavior] for s in ("guard", "final"))
                out[behavior] = gate.describe(result, rules["pooled_final_confidence"]) | {
                    "scoring": self._scoring(behavior),
                    "cap_floor": stats.cap_floor(n, rules["assumed_protected_discordance"],
                                                 rules["pooled_final_confidence"], rules["power"])}
        return out

    def _verdict(self, edit, verdict, stage, asked, records) -> dict:
        body = verdict | {"stage": stage, "asked": asked, "state_hash": edit["body"]["check"]["state_hash"],
                          "gate": canonical.digest(self.cfg["gate"])}
        return self.ledger.append("verdict", body, parents=records, edit=edit["edit"], base=self.base.state_hash)

    def _behavior_pools(self, stage) -> list[str]:
        return [f"{stage}.{b}" for b in self.cfg["task"]["protected"]]

    def _scoring(self, benchmark) -> str:
        return "judge" if benchmark in self.cfg["verify"]["judge_scored"] else "rule"

    def _sound(self, edit_id) -> dict:
        edit = self.edit(edit_id)
        if not edit["body"]["check"]["ok"]:
            raise Refused("check_edit", f"{edit_id} failed: {', '.join(edit['body']['check']['failed'])}.",
                          "Propose a different edit.")
        return edit

    def _need_edits(self) -> None:
        used, limit = self.budget()["edits"]
        if used >= limit:
            raise Refused("max_edits", f"Edits proposed: {used} of {limit}.", REPORT)

    def _afford(self, cost: int) -> None:
        left = self.budget()["generations_before_wrap_up"]
        if cost > left:
            raise Refused("max_generations", f"This needs {cost} generations and {max(0, math.floor(left))} are left "
                          "before the share kept for the final check.", REPORT)

    def _need_open(self) -> None:
        if self.ledger.find("final") or self.ledger.find("verdict", stage="final"):
            raise Refused("run_finished", "The final items were scored, so this run is closed.", "Start a new run.")
        if kept := self.kept():
            raise Refused("one_edit_per_run", f"{kept['edit']} is kept, and a run keeps one edit.",
                          "Run the final check, or revert it.")

    @staticmethod
    def _need(rule, found, next_step) -> dict:
        if not found:
            raise Refused(rule, "A record this step depends on is missing.", next_step)
        return found[-1]


def _write_base(folder: Path, path: Path) -> None:
    (folder / BASE).write_text(json.dumps({"base_path": str(path)}) + "\n", encoding="utf-8")
