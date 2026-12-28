"""The steps every scripted procedure shares: begin, try an edit on dev, heal it, and take it through the gate.

A procedure (autopilot, removal, looping, teaching) is only a way to search for an edit. It uses what any driver may use, and
nothing here can keep an edit that the harness would turn down.
"""

from collections.abc import Callable

from . import stats
from .errors import Refused
from .harness import Run


def begin(run: Run, say: Callable[[str], None]) -> str | None:
    """Score the base model. Returns why the run should end here, or None when there is work to do."""
    base = run.baseline()["body"]
    say(f"base model scores {base['scores']['held_out']:.3f} on held-out")
    if base["noisy"]:
        return "stopped: the base model does not give the same answers twice"
    if base["target_met"]:
        return "nothing to do: the base model already meets the target"
    return None


def try_edit(run: Run, ops: list[dict], rationale: str) -> dict:
    """Propose an edit, score it on dev, and measure its KL if it helped. `stop` is set when a budget ran out."""
    row = {}
    try:
        edit = run.propose_edit(ops, rationale)
        row["edit"] = edit["edit"]
        if not edit["body"]["check"]["ok"]:
            return row | {"outcome": "failed check: " + ", ".join(edit["body"]["check"]["failed"])}
        seen = run.run_eval(row["edit"], "dev")["body"]
        row["gain"], row["paired"] = seen["gain"], stats.Paired(seen["n"], seen["improved"], seen["worsened"])
        row["outcome"] = "no gain"
        if row["gain"] >= run.cfg["gate"]["margin"]:
            row["kl"] = run.guard_report(row["edit"], "screen")["body"]["kl"]
            row["outcome"] = "pass" if row["kl"] < run.cfg["gate"]["kl_budget"] else "over KL"
    except Refused as refusal:
        row |= {"outcome": f"refused: {refusal.rule}", "stop": f"stopped: {refusal}"}
    return row


def heal(run: Run, row: dict, result: dict, say) -> dict | None:
    """Heal one edit. Returns the healed edit as a row to judge, or None when it is not worth a held-out look."""
    say(f"healing {row['edit']}")
    try:
        found = run.heal(row["edit"])["body"]
        result["healing"] = found
        say(f"distance to the teachers {found['distance_before']:.4f} -> {found['distance_after']:.4f}")
        if not found["healed"]:
            return None
        gain = run.run_eval(found["healed"], "dev")["body"]["gain"]
        kl = run.guard_report(found["healed"], "screen")["body"]["kl"]
    except Refused as refusal:
        say(f"healing stopped: {refusal}")
        return None
    say(f"healed: dev gain {gain:+.3f} on items it was trained on, KL {kl:.3f}")
    fits = gain >= run.cfg["gate"]["margin"] and kl < run.cfg["gate"]["kl_budget"]
    return row | {"edit": found["healed"], "gain": gain} if fits else None


def settle(run: Run, tries: list[dict], say) -> dict:
    """Judge edits in order until one is kept, or a budget stops the run."""
    ends, last = [], {}
    for row in tries:
        last = {k: v for k, v in row.items() if k in ("edit", "dose")}
        outcome, end = confirm(run, row["edit"], row["gain"])
        if outcome == "final":   # confirmed or not, the final items were scored, so the run is over
            return last | {"end": end}
        ends.append(end)
        if outcome == "stopped":
            break
        say(f"{row['edit']} {end}")
    return last | {"end": "; then ".join(ends) or "no effect: healing did not bring the edit within its limits"}


def confirm(run: Run, edit: str, gain: float) -> tuple[str, str]:
    """Take an edit that looked good on dev through the gate. Returns "stopped", "reverted" or "final", and the end in words."""
    try:
        if not run.ledger.find("eval", edit=edit, pool="held_out"):   # there when a stopped run goes on
            run.predict(edit, gain, "none expected on protected behaviors")
        records = [run.run_eval(edit, "held_out")["id"], run.guard_report(edit, "full")["id"]]
    except Refused as refusal:
        return "stopped", f"stopped: {refusal}"
    verdict = run.accept(edit, "keep", records)["body"]
    if verdict["decision"] != "keep":
        return "reverted", f"reverted: {', '.join(verdict['failed'])}"
    final = run.final_check()["body"]
    return "final", "confirmed" if final["decision"] == "confirmed" else f"not confirmed: {', '.join(final['failed'])}"
