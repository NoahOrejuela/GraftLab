"""Run the first skills as a fixed script, with no driver model: rank units, mask them in doses, guard, confirm.

It uses only what a driver may use. The result is a dict whose `end` says where the run stopped and why.
"""

from collections.abc import Callable, Iterator

from . import adapters
from .errors import Refused
from .harness import Run
from .localize import rank_units


def doses(k_start: int, longest: int, max_bisections: int) -> Iterator[int]:
    """The dose-response schedule: double after each dose with no gain, then bisect. Send back True when it helped."""
    low, high, k = 0, None, min(k_start, longest)
    while high is None:
        if (yield k):
            high = k
        elif k == longest:
            return
        else:
            low, k = k, min(2 * k, longest)
    for _ in range(max_bisections):
        if high - low <= 1:
            return
        k = (low + high) // 2
        if (yield k):
            high = k
        else:
            low = k


def run_autopilot(run: Run, say: Callable[[str], None] = lambda _: None) -> dict:
    base = run.baseline()["body"]
    say(f"base model scores {base['scores']['held_out']:.3f} on held-out")
    if base["noisy"]:
        return {"end": "stopped: the base model does not give the same answers twice"}
    if base["target_met"]:
        return {"end": "nothing to do: the base model already meets the target"}
    settings = run.cfg["localize"]
    ranking = _rank(run, settings)
    say(f"{len(ranking['units'])} units stand out on the task, {len(ranking['excluded'])} left out for protected behaviors")
    if len(ranking["units"]) < settings["min_units"]:
        return {"end": "no effect: too few units separate the task from general text", "ranking": ranking}
    if ranking["split_half_overlap"] < settings["min_split_half_overlap"]:
        return {"end": "no effect: the ranking changes with the prompt sample", "ranking": ranking}
    table, end = _climb(run, ranking["units"], settings, say)
    passed = [row for row in table if row["outcome"] == "pass"]
    result = {"ranking": ranking, "doses": table}
    if not passed:
        return result | {"end": end or "no effect: no dose beat the base model on dev"}
    ordered = sorted((row for row in table if "gain" in row), key=lambda row: row["dose"])
    margin = run.cfg["gate"]["margin"]
    if any(b["gain"] < a["gain"] - margin for i, a in enumerate(ordered) for b in ordered[i + 1:]):
        return result | {"end": "stalled: the gain falls as the dose grows"}
    best = min(passed, key=lambda row: row["dose"])
    result |= {"edit": best["edit"], "dose": best["dose"]}
    try:
        run.predict(best["edit"], best["gain"], "none expected on protected behaviors")
        records = [run.run_eval(best["edit"], "held_out")["id"], run.guard_report(best["edit"], "full")["id"]]
    except Refused as refusal:
        return result | {"end": f"stopped: {refusal}"}
    verdict = run.accept(best["edit"], "keep", records)["body"]
    if verdict["decision"] != "keep":
        return result | {"end": f"reverted: {', '.join(verdict['failed'])}"}
    final = run.final_check()["body"]
    return result | {"end": "confirmed" if final["decision"] == "confirmed" else
                     f"not confirmed: {', '.join(final['failed'])}"}


def _rank(run: Run, settings: dict) -> dict:
    model = adapters.get(run.cfg["eval"]["adapter"], run.base)

    def fire(pool):
        return model.activations([item["prompt"] for item in run.dev_items(pool)])

    units, task = fire("dev")
    general = fire("kl.dev")[1]
    protected = [fire(f"dev.{b}")[1] for b in run.cfg["task"]["protected"]]
    ranking = rank_units(task, general, protected, settings["top_k"], settings["null_percentile"],
                         run.cfg["pools"]["seed"])
    body = ranking | {name: [list(units[u]) for u in ranking[name]] for name in ("units", "excluded")}
    run.ledger.append("ranking", body, parents=["R1", "R2"], base=run.base.state_hash)
    return body


def _climb(run: Run, units: list, settings: dict, say) -> tuple[list[dict], str | None]:
    table = []
    schedule = doses(settings["k_start"], len(units), settings["max_bisections"])
    k = next(schedule)
    while True:
        by_layer: dict[int, list[int]] = {}
        for layer, unit in units[:k]:
            by_layer.setdefault(layer, []).append(unit)
        ops = [{"op": "mask_units", "kind": settings["unit_kind"], "layer": layer, "ids": ids}
               for layer, ids in sorted(by_layer.items())]
        row = {"dose": k}
        table.append(row)
        try:
            edit = run.propose_edit(ops, f"mask the top {k} units")
            row["edit"] = edit["edit"]
            if not edit["body"]["check"]["ok"]:
                row["outcome"] = "failed check: " + ", ".join(edit["body"]["check"]["failed"])
            else:
                row["gain"] = run.run_eval(row["edit"], "dev")["body"]["gain"]
                row["outcome"] = "no gain"
                if row["gain"] >= run.cfg["gate"]["margin"]:
                    row["kl"] = run.guard_report(row["edit"], "screen")["body"]["kl"]
                    row["outcome"] = "pass" if row["kl"] < run.cfg["gate"]["kl_budget"] else "over KL"
        except Refused as refusal:
            row["outcome"] = f"refused: {refusal.rule}"
            return table, f"stopped: {refusal}"
        say(f"dose {k}: {row['outcome']}" + (f", dev gain {row['gain']:+.3f}" if "gain" in row else ""))
        try:
            k = schedule.send(row["outcome"] != "no gain")
        except StopIteration:
            return table, None
