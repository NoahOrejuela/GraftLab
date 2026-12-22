"""The accept rule. Pure functions of recorded counts and task thresholds: no model, no files, no judgment.

Two decisions, as adopted on 2026-12-22:
  candidate  after the held-out look and the guard report: keep the edit or revert it
  final      once per run: did the result hold up on fresh items
Every check is computed and reported even after one fails. Anything missing or malformed raises, so it cannot pass.
"""

import math

from . import stats
from .stats import Paired, exact


def paired(result: dict) -> Paired:
    return Paired(result["n"], result["improved"], result["worsened"])


def describe(result: dict, confidence: float) -> dict:
    """The numbers a record states about one pool."""
    p = paired(result)
    return result | {"gain": float(p.gain), "lower_bound": float(stats.lower_bound(p, confidence)),
                     "confidence": confidence, "discordance": p.discordance}


def decide_candidate(held_out: dict, guard: dict[str, dict], kl: float, gate: dict) -> dict:
    checks = _gain_checks(held_out, gate, gate["confidence"])
    _need_all(guard, gate)
    for behavior, cap in gate["max_protected_drop"].items():
        # A screen: it drops an edit whose observed fall reaches the cap. Proof is asked for once, at final.
        drop = -paired(guard[behavior]).gain
        checks.append(_check(f"protected.{behavior}", drop < exact(cap), drop, f"observed fall below {cap}"))
    checks += _health_checks(kl, [held_out, *guard.values()], gate)
    return _verdict(checks, "keep", "revert")


def decide_final(final: dict, guard: dict[str, dict], fresh: dict[str, dict], kl: float, gate: dict) -> dict:
    checks = _gain_checks(final, gate, gate["single_look_confidence"])
    _need_all(guard, gate)
    _need_all(fresh, gate)
    level = gate["pooled_final_confidence"]
    for behavior, cap in gate["max_protected_drop"].items():
        pooled = paired(guard[behavior]) + paired(fresh[behavior])
        low = stats.lower_bound(pooled, level)
        checks.append(_check(f"protected.{behavior}", low > -exact(cap), low,
                             f"lower bound at {level} on {pooled.n} guard and final items above -{cap}"))
    checks += _health_checks(kl, [final, *fresh.values()], gate)
    return _verdict(checks, "confirmed", "not_confirmed")


def _gain_checks(result: dict, gate: dict, confidence: float) -> list[dict]:
    p = paired(result)
    low = stats.lower_bound(p, confidence)
    return [_check("gain_is_real", low > 0, low, f"lower bound at {confidence} above 0"),
            _check("gain_is_large_enough", p.gain >= exact(gate["margin"]), p.gain, f"gain at least {gate['margin']}")]


def _health_checks(kl: float, results: list[dict], gate: dict) -> list[dict]:
    if isinstance(kl, bool) or not isinstance(kl, (int, float)) or not math.isfinite(kl):
        raise ValueError(f"KL is not a finite number: {kl!r}")
    bad, total = sum(r["edited_degenerate"] for r in results), sum(r["n"] for r in results)
    return [_check("kl", kl < gate["kl_budget"], kl, f"mean KL below {gate['kl_budget']}"),
            _check("degenerate", bad <= exact(gate["max_degenerate_rate"]) * total, bad / total,
                   f"empty or looping share at most {gate['max_degenerate_rate']}")]


def _need_all(results: dict, gate: dict) -> None:
    if set(results) != set(gate["max_protected_drop"]):
        raise ValueError("results do not cover exactly the protected behaviors")


def _check(name: str, ok: bool, value, rule: str) -> dict:
    return {"check": name, "ok": bool(ok), "value": float(value), "rule": rule}


def _verdict(checks: list[dict], good: str, bad: str) -> dict:
    failed = [c["check"] for c in checks if not c["ok"]]
    return {"decision": bad if failed else good, "failed": failed, "checks": checks}
