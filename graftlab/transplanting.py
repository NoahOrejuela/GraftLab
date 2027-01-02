"""Plant neurons of a larger model in a smaller one, and put the result through the same gate as any edit."""

from collections.abc import Callable
from pathlib import Path

from .cards import credit
from .harness import Run
from .teaching import run_made


def run_transplant(run: Run, donor: str | Path, say: Callable[[str], None] = lambda _: None) -> dict:
    """Every step is in the ledger, so calling this again on an unfinished run goes on where it stopped."""
    result = run_made(run, lambda: run.transplant(donor, say)["body"]["planted"],
                      "no effect: the planted neurons did not lower the loss on held-back lessons", say)
    found = run.ledger.find("transplant")
    return result | {"credit": credit(found[0]["body"])} if found else result
