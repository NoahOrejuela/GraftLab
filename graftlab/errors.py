"""Errors that callers are expected to handle."""


class GraftLabError(Exception):
    """Base class for every error GraftLab raises on purpose."""


class Refused(GraftLabError):
    """A rule stopped the request. Says which rule fired and what to do next."""

    def __init__(self, rule: str, message: str, next_step: str = ""):
        self.rule, self.message, self.next_step = rule, message, next_step
        super().__init__(f"[{rule}] {message}" + (f" {next_step}" if next_step else ""))


class CheckpointError(GraftLabError):
    """A checkpoint is malformed, unsupported or not the one expected."""


class EditError(GraftLabError):
    """An edit cannot be applied. `check` names the check that failed."""

    def __init__(self, check: str, message: str):
        self.check = check
        super().__init__(f"{check}: {message}")


class LedgerError(GraftLabError):
    """The ledger is damaged or was asked for something it does not hold."""


class ConfigError(GraftLabError):
    """A task file is invalid. `problems` lists every fault found."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))
