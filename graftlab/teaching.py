"""Teach a model a skill it lacks from answers known to be right, and put the result through the same gate as any edit."""

from collections.abc import Callable

from .autopilot import settle
from .errors import Refused
from .harness import Run


WEAKER = (0.8, 0.6, 0.4, 0.2)   # shares of the taught change to try, when all of it moves general text too far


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
        for strength in (1, *WEAKER):
            edit = taught["taught"] if strength == 1 else run.weaken(taught["taught"], strength)["body"]["weaker"]
            row = {"edit": edit, "strength": strength, "gain": run.run_eval(edit, "dev")["body"]["gain"]}
            if row["gain"] < run.cfg["gate"]["margin"]:
                return row | {"end": "no effect: no taught model within its limits is better on dev"}
            row["kl"] = run.guard_report(edit, "screen")["body"]["kl"]
            say(f"taught, strength {strength}: dev gain {row['gain']:+.3f}, KL {row['kl']:.4f}")
            if row["kl"] < run.cfg["gate"]["kl_budget"]:
                return row | settle(run, [row], say)
    except Refused as refusal:
        return {"end": f"stopped: {refusal}"}
    return row | {"end": "over KL: even the weakest version moved too far on general text"}
