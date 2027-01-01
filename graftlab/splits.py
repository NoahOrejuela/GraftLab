"""Build every item pool once: fixed sizes, a fixed seed, and no item or prompt in two pools."""

import hashlib
import json
import random
from pathlib import Path

from . import canonical, config, scoring
from .errors import ConfigError, GraftLabError

DRIVER_MAY_READ = ("dev", "kl.dev", "contrast", "lessons")   # and every dev.<behavior>
UNSCORED = ("kl", "contrast")


def build(cfg: dict, sources: dict[str, list[dict]]) -> tuple[dict[str, list[dict]], dict]:
    """Return the pools and the body of the splits record.

    `sources` maps "task", each protected behavior and "kl" to items with an id, a prompt and (except kl) a rule:
    an exact `answer`, phrases to `avoid`, or phrases of which the reply must `contain` one. A run that removes a
    direction also needs "contrast": prompts like the task's that do not bring out the behavior, with no rule.
    A run that teaches needs "lessons": task items to train on, each with an exact answer.
    "task.dev" may be given apart from "task" when dev items come from another file, such as a train set.
    """
    sizes, problems = config.pool_sizes(cfg), []
    wanted: dict[str, list[str]] = {}
    for pool in sizes:
        wanted.setdefault(_source(pool, sources), []).append(pool)
    if set(sources) != set(wanted):
        raise ConfigError([f"item sources must be exactly {sorted(wanted)}, got {sorted(sources)}"])
    pools, seen, dropped = {}, set(), {}
    # Pools the decision rests on come first, so a shared prompt is dropped from dev and not from final.
    for source in sorted(sources, key=lambda s: (s == "lessons", s == "task.dev", s in UNSCORED, s)):
        if not all(isinstance(item, dict) for item in sources[source]):
            problems.append(f"{source}: every item must be a JSON object")
            continue
        items = sorted(sources[source], key=lambda item: str(item.get("id")))
        ids = [item.get("id") for item in items]
        if None in ids or len(set(ids)) != len(ids):
            problems.append(f"{source}: every item needs its own id")
            continue
        if any(not isinstance(item.get("prompt"), str) for item in items):
            problems.append(f"{source}: every item needs text for prompt")
            continue
        if source not in UNSCORED and not all(map(_has_rule, items)):
            problems.append(f"{source}: every item needs one of {', '.join(scoring.RULES)}: text for answer, a list of "
                            "phrases for the others")
            continue
        if source == "lessons" and any("answer" not in item for item in items):
            problems.append("lessons: every item needs an exact answer to be taught")
            continue
        fresh = []
        for item in items:
            key = " ".join(item["prompt"].casefold().split())
            if key not in seen:
                seen.add(key)
                fresh.append(item)
        dropped[source] = len(items) - len(fresh)
        random.Random(f"{cfg['pools']['seed']}:{source}").shuffle(fresh)
        need = sum(sizes[p] for p in wanted[source])
        if len(fresh) < need:
            problems.append(f"{source}: the pools need {need} distinct items, the source has {len(fresh)}")
            continue
        for pool in sorted(wanted[source], key=lambda p: ("final" not in p, p)):
            pools[pool], fresh = fresh[:sizes[pool]], fresh[sizes[pool]:]
    if problems:
        raise ConfigError(problems)
    record = {"seed": cfg["pools"]["seed"], "duplicates_dropped": dropped,
              "pools": {p: {"n": len(items), "sha256": hashlib.sha256(encode(items)).hexdigest(),
                            "driver_may_read": may_read(p)} for p, items in sorted(pools.items())}}
    return pools, record


def _has_rule(item: dict) -> bool:
    rules = [rule for rule in scoring.RULES if rule in item]
    if len(rules) != 1:
        return False
    value = item[rules[0]]
    if rules == ["answer"]:
        return isinstance(value, str)
    return isinstance(value, list) and bool(value) and all(isinstance(p, str) and scoring.plain(p) for p in value)


def read_rows(file: Path) -> list:
    """A file with one JSON value per line, as people write them: empty lines and a byte order mark are fine."""
    rows = []
    for number, line in enumerate(file.read_text(encoding="utf-8-sig").split("\n"), 1):   # text may hold other line ends
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError as error:
                raise GraftLabError(f"{file.name}, line {number}: not JSON ({error})") from None
    return rows


def may_read(pool: str) -> bool:
    return pool in DRIVER_MAY_READ or pool.startswith("dev.")


def encode(items: list[dict]) -> bytes:
    return "".join(canonical.dumps(item) + "\n" for item in items).encode()


def read(folder: str | Path, pool: str, sha256: str) -> list[dict]:
    raw = (Path(folder) / f"{pool}.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ConfigError([f"pool {pool} is not the one in the splits record"])
    return [json.loads(line) for line in raw.splitlines()]


def _source(pool: str, sources: dict) -> str:
    if pool.startswith("kl."):
        return "kl"
    if pool == "dev" and "task.dev" in sources:
        return "task.dev"
    if pool in ("contrast", "lessons"):
        return pool
    return pool.partition(".")[2] or "task"
