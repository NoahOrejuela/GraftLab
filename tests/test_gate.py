"""The accept rule on made-up results whose right answer is known in advance."""

import copy
import math
import random
import tomllib
import unittest
from fractions import Fraction
from itertools import product
from pathlib import Path

from graftlab import config, gate, stats
from graftlab.errors import ConfigError
from graftlab.stats import Paired

EXAMPLE = Path(__file__).parent.parent / "task.example.toml"
CFG = config.load(EXAMPLE)
GATE = CFG["gate"]


def result(n, improved, worsened, degenerate=0):
    return {"n": n, "improved": improved, "worsened": worsened, "edited_degenerate": degenerate}


def quiet(stage):
    """Every protected behavior with 3% of items flipped each way: no net change."""
    return {b: result(n, round(n * .03), round(n * .03)) for b, n in CFG["pools"][f"protected_{stage}"].items()}


class LowerBound(unittest.TestCase):
    def test_a_drop_counts_only_beyond_chance(self):
        def gain(n, improved):
            return stats.Paired(n, improved, 0)

        self.assertFalse(stats.fell(gain(40, 15), gain(40, 13), 0.95))
        self.assertTrue(stats.fell(gain(400, 150), gain(400, 80), 0.95))
        self.assertFalse(stats.fell(gain(400, 80), gain(400, 150), 0.95))
        self.assertTrue(stats.fell(gain(40, 40), gain(40, 0), 0.95))
        self.assertFalse(stats.fell(gain(40, 0), gain(40, 0), 0.95))

    def test_matches_brute_force_over_every_resample(self):
        for n in range(1, 7):
            for up, down in product(range(n + 1), repeat=2):
                if up + down > n:
                    continue
                items = [1] * up + [-1] * down + [0] * (n - up - down)
                sums = sorted(sum(s) for s in product(items, repeat=n))
                for confidence in (0.8, 0.95, 0.975, 0.99):
                    want = sums[math.ceil((1 - confidence) * len(sums) - 1e-9) - 1]
                    self.assertEqual(stats.lower_bound(Paired(n, up, down), confidence), Fraction(want, n),
                                     (n, up, down, confidence))

    def test_agrees_with_a_sampled_bootstrap(self):
        rng = random.Random(7)
        for n, up, down in ((1000, 75, 40), (400, 12, 14), (1119, 30, 40)):
            weights = [up, down, n - up - down]
            draws = sorted(sum(rng.choices((1, -1, 0), weights, k=n)) / n for _ in range(3000))
            for confidence in (0.95, 0.975):
                sampled = draws[int((1 - confidence) * len(draws))]
                self.assertAlmostEqual(float(stats.lower_bound(Paired(n, up, down), confidence)), sampled, delta=0.004)

    def test_large_pools_and_extremes(self):
        self.assertEqual(stats.lower_bound(Paired(4000, 0, 0), .99), 0)
        self.assertEqual(stats.lower_bound(Paired(4000, 4000, 0), .99), 1)
        self.assertEqual(stats.lower_bound(Paired(4000, 0, 4000), .99), -1)
        p = Paired(4000, 1000, 900)
        normal = .025 - 2.326 * math.sqrt((p.discordance - .025 ** 2) / 4000)
        self.assertAlmostEqual(float(stats.lower_bound(p, .99)), normal, delta=.0005)

    def test_impossible_counts_are_refused(self):
        for bad in ((0, 0, 0), (10, 6, 5), (10, -1, 0), (10, 1.0, 0), (10, True, 0)):
            with self.assertRaises(ValueError):
                Paired(*bad)

    def test_floors_match_the_numbers_in_the_brief(self):
        self.assertAlmostEqual(stats.gain_floor(1000, .10, .02, .99, .8), .0315, places=4)
        self.assertAlmostEqual(stats.gain_floor(500, .20, .02, .99, .8), .0627, places=4)
        self.assertIsNone(stats.gain_floor(1000, .01, .02, .99, .8))


class Candidate(unittest.TestCase):
    def decide(self, held_out=(1000, 80, 30), kl=0.01, degenerate=0, **guard):
        report = quiet("guard") | guard
        return gate.decide_candidate(result(*held_out, degenerate), report, kl, GATE)

    def test_a_real_gain_is_kept(self):
        self.assertEqual(self.decide()["decision"], "keep")

    def test_each_fault_reverts_and_is_named(self):
        cases = {
            "gain_is_real": dict(held_out=(1000, 180, 158)),
            "gain_is_large_enough": dict(held_out=(1000, 19, 0)),
            "kl": dict(kl=0.05), "degenerate": dict(degenerate=28),
            "protected.math": dict(math=result(400, 0, 12)),
            "protected.code": dict(code=result(160, 0, 8)),
        }
        for want, change in cases.items():
            with self.subTest(want):
                verdict = self.decide(**change)
                self.assertEqual((verdict["decision"], verdict["failed"]), ("revert", [want]))

    def test_thresholds_are_exact(self):
        self.assertEqual(self.decide(held_out=(1000, 20, 0))["decision"], "keep")      # exactly margin
        self.assertEqual(self.decide(degenerate=27)["decision"], "keep")               # 27 of 2,720 is under 1%
        self.assertEqual(self.decide(math=result(400, 0, 11))["decision"], "keep")     # one item short of the cap
        self.assertEqual(self.decide(general_qa=result(1000, 0, 20))["failed"], ["protected.general_qa"])

    def test_nothing_missing_or_malformed_can_pass(self):
        good = quiet("guard")
        for guard in ({}, {k: v for k, v in good.items() if k != "code"}, good | {"extra": good["code"]}):
            with self.assertRaises(ValueError):
                gate.decide_candidate(result(1000, 80, 30), guard, 0.01, GATE)
        for kl in (math.nan, math.inf, None, "0.01", False):
            with self.assertRaises(ValueError):
                self.decide(kl=kl)


class Final(unittest.TestCase):
    def decide(self, final=(1500, 100, 40), kl=0.01, guard=None, **fresh):
        return gate.decide_final(result(*final), quiet("guard") | (guard or {}), quiet("final") | fresh, kl, GATE)

    def test_a_sound_edit_is_confirmed(self):
        self.assertEqual(self.decide()["decision"], "confirmed")

    def test_a_gain_that_disappears_is_not_confirmed(self):
        self.assertEqual(self.decide(final=(1500, 60, 55))["failed"], ["gain_is_real", "gain_is_large_enough"])

    def test_guard_and_final_items_count_together(self):
        # 1,119 math items. On final alone this fall is clear; an equal rise on guard cancels it.
        fall = result(719, 10, 32)
        self.assertEqual(self.decide(math=fall)["failed"], ["protected.math"])
        self.assertEqual(self.decide(math=fall, guard={"math": result(400, 24, 2)})["decision"], "confirmed")

    def test_pass_rates_match_the_simulation_the_gate_was_adopted_on(self):
        """Protected checks only, as in gate_sim_v04.py: 94% of harmless edits pass both stages at 6% flipped."""
        rng, passed, runs = random.Random(11), 0, 1500
        cache = {}

        def bound_ok(pooled, cap):
            if pooled not in cache:
                cache[pooled] = stats.lower_bound(pooled, GATE["pooled_final_confidence"])
            return cache[pooled] > -stats.exact(cap)

        for _ in range(runs):
            ok = True
            for b, cap in GATE["max_protected_drop"].items():
                pools = []
                for stage in ("protected_guard", "protected_final"):
                    n = CFG["pools"][stage][b]
                    flips = rng.binomialvariate(n, .06)
                    up = rng.binomialvariate(flips, .5)
                    pools.append(Paired(n, up, flips - up))
                ok = ok and -pools[0].gain < stats.exact(cap) and bound_ok(pools[0] + pools[1], cap)
            passed += ok
        self.assertAlmostEqual(passed / runs, .94, delta=.025)


class TaskFile(unittest.TestCase):
    def broken(self, change):
        cfg = copy.deepcopy(CFG)
        change(cfg)
        with self.assertRaises(ConfigError) as caught:
            config.validate(cfg)
        return " ".join(caught.exception.problems)

    def test_generation_cost(self):
        cost = config.generation_cost(CFG)
        self.assertEqual((cost["doses"], cost["looks"], cost["final"]), (12000, 16320, 11724))
        self.assertEqual(cost["baseline"], 7440)   # twice the brief's 3,720: the base is scored again for noise

    def test_faults_are_refused_and_named(self):
        cases = [
            (lambda c: c["gate"].pop("kl_budget"), "gate.kl_budget"),
            (lambda c: c["gate"].update(margn=1), "gate.margn"),
            (lambda c: c["gate"].update(kl_budget=math.nan), "gate.kl_budget"),
            (lambda c: c["gate"].update(confidence=1.0), "gate.confidence"),
            (lambda c: c.pop("scope"), "[scope]"),
            (lambda c: c["gate"]["max_protected_drop"].pop("math"), "math"),
            (lambda c: c["gate"]["max_protected_drop"].update(code=.03), "cap 0.03 for code"),
            (lambda c: c["pools"]["task"].update(held_out=300), "held_out can resolve"),
            (lambda c: c["budget"].update(wrap_up_at=.15), "wrap_up_at"),
            (lambda c: c["budget"].update(max_generations=47000), "max_generations"),
            (lambda c: c["verify"].update(alignment=["honesty"]), "verify.alignment"),
            (lambda c: c["units"]["neurons"].update(axis=2), "units.neurons"),
            (lambda c: c["task"].update(goal="remove"), "task.goal"),
        ]
        for change, want in cases:
            with self.subTest(want):
                self.assertIn(want, self.broken(change))


if __name__ == "__main__":
    unittest.main()
