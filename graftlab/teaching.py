"""Teach a model a skill it lacks from answers known to be right, and put the result through the same gate as any edit."""

from collections.abc import Callable

from .autopilot import settle
from .errors import Refused
from .harness import Run


def run_teaching(run: Run, say: Callable[[str], None] = lambda _: None) -> dict:
    """Every step is in the ledger, so calling this again on an unfinished run goes on where it stopped."""
    base = run.baseline()["body"]
    say(f"base model scores {base['scores']['held_out']:.3f} on held-out")
    if base["noisy"]:
        return {"end": "stopped: the base model does not give the same answers twice"}
    if base["target_met"]:
        return {"end": "nothing to do: the base model already meets the target"}
    try:
        taught = run.teach(say)["body"]
        if not taught["taught"]:
            return {"end": "no effect: teaching did not lower the loss on held-back lessons"}
        row = {"edit": taught["taught"]}
        seen = run.run_eval(row["edit"], "dev")["body"]
        row["gain"], row["kl"] = seen["gain"], run.guard_report(row["edit"], "screen")["body"]["kl"]
    except Refused as refusal:
        return {"end": f"stopped: {refusal}"}
    say(f"taught: dev gain {row['gain']:+.3f}, KL {row['kl']:.4f}")
    if row["gain"] < run.cfg["gate"]["margin"]:
        return row | {"end": "no effect: the taught model is no better on dev"}
    if row["kl"] >= run.cfg["gate"]["kl_budget"]:
        return row | {"end": "over KL: the taught model moved too far on general text"}
    return row | settle(run, [row], say)
