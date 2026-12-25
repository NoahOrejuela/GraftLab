"""Run the first skills as a fixed script, with no driver model: rank units, mask them in doses, guard, confirm.

It uses only what a driver may use. The result is a dict whose `end` says where the run stopped and why.
"""

from collections.abc import Callable, Iterator

from . import adapters, checkpoint, edits, stats
from .errors import GraftLabError, Refused
from .harness import Run
from .localize import rank_by_effect, rank_units, rerank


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
    ranking = _rank(run, settings, say)
    say(f"{len(ranking['units'])} units ranked, {len(ranking['excluded'])} left out for protected behaviors")
    if unclear := _unclear(ranking, settings):
        return {"end": unclear, "ranking": ranking}
    search_best = settings["dose_rule"] == "best"
    table, end = (_sweep if search_best else _climb)(run, ranking["units"], settings, say)
    passed = [row for row in table if row["outcome"] == "pass"]
    result = {"ranking": ranking, "doses": table}
    healing = run.cfg["heal"]["method"] != "none"
    helped = [row for row in table if row["outcome"] in ("pass", "over KL")]   # healing may bring the KL back down
    if not (helped if healing else passed):
        return result | {"end": end or "no effect: no dose beat the base model on dev"}
    ordered = sorted((row for row in table if "gain" in row), key=lambda row: row["dose"])
    margin = run.cfg["gate"]["margin"]
    if not search_best and any(b["gain"] < a["gain"] - margin for i, a in enumerate(ordered) for b in ordered[i + 1:]):
        return result | {"end": "stalled: the gain falls as the dose grows"}

    def pick(rows: list[dict]) -> dict:
        return min(rows, key=lambda row: (-row["gain"] if search_best else 0, row["dose"]))

    tries = [pick(passed)] if passed else []
    if healing and (healed := heal(run, pick(helped), result, say)):
        tries.insert(0, healed)   # the unhealed edit is the fallback, if the budget has a second look
    return result | settle(run, tries, say)


def settle(run: Run, tries: list[dict], say) -> dict:
    """Judge edits in order until one is kept, or a budget stops the run."""
    ends, last = [], {}
    for row in tries:
        last = {k: v for k, v in row.items() if k in ("edit", "dose")}
        end = confirm(run, row["edit"], row["gain"])
        if "confirmed" in end:   # or "not confirmed": the final items were scored, so the run is over
            return last | {"end": end}
        ends.append(end)
        if end.startswith("stopped"):
            break
        say(f"{row['edit']} {end}")
    return last | {"end": "; then ".join(ends) or "no effect: healing did not bring the edit within its limits"}


def confirm(run: Run, edit: str, gain: float) -> str:
    """Take an edit that looked good on dev through the gate, and say how it ended."""
    try:
        if not run.ledger.find("eval", edit=edit, pool="held_out"):   # there when a stopped run goes on
            run.predict(edit, gain, "none expected on protected behaviors")
        records = [run.run_eval(edit, "held_out")["id"], run.guard_report(edit, "full")["id"]]
    except Refused as refusal:
        return f"stopped: {refusal}"
    verdict = run.accept(edit, "keep", records)["body"]
    if verdict["decision"] != "keep":
        return f"reverted: {', '.join(verdict['failed'])}"
    final = run.final_check()["body"]
    return "confirmed" if final["decision"] == "confirmed" else f"not confirmed: {', '.join(final['failed'])}"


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


def _unclear(ranking: dict, settings: dict) -> str | None:
    if len(ranking["units"]) < settings["min_units"]:
        return "no effect: too few units separate the task from general text"
    if ranking["split_half_overlap"] < settings["min_split_half_overlap"]:
        return "no effect: the ranking changes with the prompt sample"
    return None


def _rank(run: Run, settings: dict, say) -> dict:
    rule = run.units[settings["unit_kind"]]
    protected = [f"dev.{b}" for b in run.cfg["task"]["protected"]]
    options = settings["top_k"], settings["null_percentile"], run.cfg["pools"]["seed"]

    def rank(off: list) -> dict:
        say(f"ranking units, {len(off)} switched off")
        ops = _mask(off, settings["unit_kind"])
        weights = edits.build(run.base, ops, run.units, run.artifacts) if ops else run.base
        model = adapters.get(run.cfg["eval"]["adapter"], weights, checkpoint.folder_of(run.base_path), run.cfg["eval"])
        try:
            if settings["method"] == "effect":
                if not all("answer" in item for item in run.dev_items()):
                    raise GraftLabError("localize.method = \"effect\" needs an exact answer for every dev item")
                return rank_by_effect(lambda items, rows: model.unit_effects(rule, items, rows), run.dev_items(),
                                      [run.dev_items(pool) for pool in protected], *options)
            return rank_units(lambda rows, groups: model.unit_sums(rule, rows, groups), prompts("dev"),
                              prompts("kl.dev"), [prompts(pool) for pool in protected], *options)
        finally:
            model.close()

    def prompts(pool: str) -> list[str]:
        return [item["prompt"] for item in run.dev_items(pool)]

    body = rank([])
    if settings["rerank_rounds"] and not _unclear(body, settings):
        body = rerank(rank, body, settings["rerank_every"], settings["rerank_rounds"], settings["top_k"])
    body["method"] = settings["method"]
    run.ledger.append("ranking", body, parents=["R1", "R2"], base=run.base.state_hash)
    return body


def _mask(units: list, kind: str) -> list[dict]:
    by_layer: dict[int, list[int]] = {}
    for layer, unit in units:
        by_layer.setdefault(layer, []).append(unit)
    return [{"op": "mask_units", "kind": kind, "layer": layer, "ids": ids} for layer, ids in sorted(by_layer.items())]


def _climb(run: Run, units: list, settings: dict, say) -> tuple[list[dict], str | None]:
    """The brief's rule: look for the smallest dose that helps."""
    table = []
    schedule = doses(settings["k_start"], len(units), settings["max_bisections"])
    k = next(schedule)
    while True:
        table.append(row := _try_dose(run, units, k, settings, say))
        if "stop" in row:
            return table, row["stop"]
        try:
            k = schedule.send(row["outcome"] != "no gain")
        except StopIteration:
            return table, None


def _sweep(run: Run, units: list, settings: dict, say) -> tuple[list[dict], str | None]:
    """Keep doubling the dose until the gain falls by more than chance, or a larger dose could only break a limit."""
    table, best, k = [], None, min(settings["k_start"], len(units))
    while True:
        table.append(row := _try_dose(run, units, k, settings, say))
        if "stop" in row:
            return table, row["stop"]
        if row["outcome"] not in ("pass", "no gain") or k == len(units):
            return table, None
        seen = row["paired"]
        if best and stats.fell(best, seen, run.cfg["gate"]["single_look_confidence"]):
            return table, None
        if best is None or seen.gain > best.gain:
            best = seen
        k = min(2 * k, len(units))


def _try_dose(run: Run, units: list, k: int, settings: dict, say) -> dict:
    row = {"dose": k} | try_edit(run, _mask(units[:k], settings["unit_kind"]), f"mask the top {k} units")
    say(f"dose {k}: {row['outcome']}" + (f", dev gain {row['gain']:+.3f}" if "gain" in row else ""))
    return row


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
