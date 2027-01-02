"""Teach a model a skill it lacks from answers known to be right, and put the result through the same gate as any edit."""

from collections.abc import Callable

from .errors import Refused
from .harness import Run
from .procedure import begin, settle

WEAKER = (0.8, 0.6, 0.4, 0.2)   # shares of the taught change to try, when all of it moves general text too far


def run_teaching(run: Run, say: Callable[[str], None] = lambda _: None) -> dict:
    """Every step is in the ledger, so calling this again on an unfinished run goes on where it stopped."""
    return run_made(run, lambda: run.teach(say)["body"]["taught"],
                    "no effect: teaching did not lower the loss on held-back lessons", say)


def run_made(run: Run, make: Callable[[], str | None], nothing: str, say: Callable[[str], None]) -> dict:
    """Take an edit that changed the model as a whole through the gate, weakened if all of it moves general text too far.

    `make` returns the edit, or None when there is none, and `nothing` says what that means.
    """
    if end := begin(run, say):
        return {"end": end}
    try:
        made = make()
        if not made:
            return {"end": nothing}
        for strength in (1, *WEAKER):
            edit = made if strength == 1 else run.weaken(made, strength)["body"]["weaker"]
            row = {"edit": edit, "strength": strength, "gain": run.run_eval(edit, "dev")["body"]["gain"]}
            if row["gain"] < run.cfg["gate"]["margin"]:
                return row | {"end": "no effect: no version within its limits is better on dev"}
            row["kl"] = run.guard_report(edit, "screen")["body"]["kl"]
            say(f"strength {strength}: dev gain {row['gain']:+.3f}, KL {row['kl']:.4f}")
            if row["kl"] < run.cfg["gate"]["kl_budget"]:
                return row | settle(run, [row], say)
    except Refused as refusal:
        return {"end": f"stopped: {refusal}"}
    return row | {"end": "over KL: even the weakest version moved too far on general text"}
