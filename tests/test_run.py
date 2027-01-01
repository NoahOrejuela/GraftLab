"""Whole runs on a stub model with known answers, including every way a driver might try to get around the rules."""

import json
import os
import site
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from graftlab import cards, checkpoint, splits, trial
from graftlab.errors import ConfigError, GraftLabError, LedgerError, Refused
from graftlab.export import LEDGER, companions, export, status, verify
from graftlab.harness import Run
from graftlab.scorer import PACKAGE, START, Scorer
from tests import stubs
from tests.stubs import judge, scale


class RunCase(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)

    def start(self, **changes):
        run = stubs.start(self.folder, **changes)
        self.addCleanup(run.close)
        return run

    def refused(self, rule, call, *args):
        with self.assertRaises(Refused) as caught:
            call(*args)
        self.assertEqual(caught.exception.rule, rule)


class Verdicts(RunCase):
    def test_a_real_gain_is_kept_confirmed_and_verified(self):
        run = self.start()
        name, verdict = judge(run, scale(task=1.2))
        self.assertEqual(verdict["decision"], "keep")
        self.assertEqual(run.working().state_hash, run.edit(name)["body"]["check"]["state_hash"])
        self.assertEqual(run.final_check()["body"]["decision"], "confirmed")
        path = export(run, self.folder / "out")
        self.assertEqual(path.name, "Stub-1-GraftLab-stub-v1")
        self.assertEqual(checkpoint.load(path).rehash(), run.working().state_hash)
        self.assertTrue((path / "tokenizer.json").exists())
        run.ledger.verify()

    def test_bad_edits_are_reverted_for_the_right_reason(self):
        cases = [(scale(drift=1.01), ["gain_is_real", "gain_is_large_enough"]),
                 (scale(task=1.2, math=.8), ["protected.math"]),
                 (scale(task=1.2, manners=.8), ["protected.manners"]),
                 (scale(task=1.2, drift=3), ["kl"]),
                 (scale(task=1.2, loop=30), ["degenerate"]),
                 (scale(task=.8), ["gain_is_real", "gain_is_large_enough"])]
        for ops, failed in cases:
            with self.subTest(failed=failed):
                self.setUp()
                run = self.start()
                _, verdict = judge(run, ops)
                self.assertEqual((verdict["decision"], verdict["failed"]), ("revert", failed))
                self.assertEqual(run.working().rehash(), run.base.state_hash)

    def test_the_unedited_model_scored_twice_never_flips(self):
        body = self.start().baseline()["body"]
        self.assertEqual(set(body["flips"].values()), {0})
        self.assertFalse(body["noisy"])


class Tags(RunCase):
    def check_in_dev(self, path, reason):
        self.assertTrue(path.name.endswith("-In-Dev"))
        settings = json.loads((path / "config.json").read_text())
        self.assertEqual((settings["_name_or_path"], settings["graftlab"]["status"]), (path.name, "In-Dev"))
        self.assertIn(f"# {path.name}\n", (path / "README.md").read_text())
        report = json.loads((path / "graftlab-report.json").read_text())
        self.assertTrue(any(reason in r for r in report["reasons"]), report["reasons"])
        self.assertFalse(report["verified"])

    def test_a_model_that_misses_a_benchmark(self):
        run = self.start()
        name, _ = judge(run, scale(task=1.2, math=.8))
        self.refused("nothing_kept", export, run, self.folder / "out")
        path = export(run, self.folder / "out", name)
        self.check_in_dev(path, "protected.math")
        self.assertIn("held_out: 0.", (path / "README.md").read_text())   # its strength is stated

    def test_a_model_scored_by_a_judge(self):
        run = self.start(verify={"judge_scored": ["manners"]})
        judge(run, scale(task=1.2))
        self.assertEqual(run.final_check()["body"]["decision"], "confirmed")
        self.check_in_dev(export(run, self.folder / "out"), "judge")

    def test_a_proven_gain_short_of_the_target(self):
        run = self.start(task={"target": 0.95})
        judge(run, scale(task=1.2))
        self.assertEqual(run.final_check()["body"]["decision"], "confirmed")
        path = export(run, self.folder / "out")
        self.check_in_dev(path, "below the task's target")
        report = json.loads((path / "graftlab-report.json").read_text())
        self.assertEqual(report["benchmarks"]["task"]["result"], "missed")

    def test_no_alignment_benchmark_or_no_final_check(self):
        run = self.start(verify={"alignment": []})
        judge(run, scale(task=1.2))
        self.check_in_dev(export(run, self.folder / "out"), "final benchmarks were not run")
        run.final_check()
        path = export(run, self.folder / "out")
        self.check_in_dev(path, "alignment")
        self.assertIn("-v2-", path.name)

    def test_reverting_after_a_good_final_check_loses_the_tag(self):
        run = self.start()
        name, _ = judge(run, scale(task=1.2))
        run.final_check()
        self.assertTrue(status(run, name)["verified"])
        run.accept(name, "revert")
        self.check_in_dev(export(run, self.folder / "out", name), "reverted")


class Rules(RunCase):
    def test_steps_cannot_be_skipped_or_repeated(self):
        run = self.start()
        self.refused("baseline", run.propose_edit, scale(task=1.2))
        run.baseline()
        self.refused("unknown_edit", run.run_eval, "e-000000000000", "dev")
        name = run.propose_edit(scale(task=1.2))["edit"]
        self.refused("pool", run.run_eval, name, "final")
        self.refused("dev_first", run.run_eval, name, "held_out")
        dev = run.run_eval(name, "dev")
        self.refused("prediction", run.run_eval, name, "held_out")
        run.predict(name, .1, "none")
        self.refused("held_out_first", run.guard_report, name, "full")
        held_out = run.run_eval(name, "held_out")
        self.refused("prediction", run.predict, name, .2, "changed my mind")
        self.assertEqual(run.run_eval(name, "held_out"), held_out)
        guard = run.guard_report(name, "full")
        for records in ([], [held_out["id"]], [dev["id"], guard["id"]], [held_out["id"], guard["id"], dev["id"]]):
            self.refused("records", run.accept, name, "keep", records)
        self.refused("nothing_kept", run.final_check)
        self.assertEqual(run.accept(name, "keep", [held_out["id"], guard["id"]])["body"]["decision"], "keep")
        self.refused("one_edit_per_run", run.propose_edit, scale(task=1.3))
        run.final_check()
        run.accept(name, "revert")
        self.refused("run_finished", run.propose_edit, scale(task=1.3))

    def test_another_edits_records_do_not_count(self):
        run = self.start()
        good, _ = judge(run, scale(task=1.2))
        run.accept(good, "revert")
        records = [r["id"] for r in run.ledger.find("eval", pool="held_out") + run.ledger.find("guard", mode="full")]
        bad = run.propose_edit(scale(task=.8))["edit"]
        self.refused("records", run.accept, bad, "keep", records)
        self.assertEqual(run.accept(good, "keep", records)["body"]["decision"], "revert")   # not reopened

    def test_budgets_hold(self):
        run = self.start()
        judge(run, scale(task=.95))
        judge(run, scale(task=.9))
        third = run.propose_edit(scale(task=1.2))["edit"]
        run.run_eval(third, "dev")
        run.predict(third, .1, "none")
        self.refused("max_heldout_evals", run.run_eval, third, "held_out")
        run.propose_edit(scale(task=1.3))
        self.refused("max_edits", run.propose_edit, scale(task=1.4))
        self.assertEqual(run.propose_edit(scale(task=1.2))["edit"], third)   # asking again costs nothing

    def test_generations_kept_for_the_final_check_cannot_be_spent(self):
        run = self.start()
        run.baseline()
        name = run.propose_edit(scale(task=1.2))["edit"]
        run.ledger.append("eval", {"generations": 16000})
        self.refused("max_generations", run.run_eval, name, "dev")

    def test_unsafe_edits_are_never_scored(self):
        run = self.start()
        run.baseline()
        name = run.propose_edit(scale(task=1.2, frozen=2))["edit"]
        self.assertEqual(run.edit(name)["body"]["check"]["failed"], ["protected"])
        self.refused("check_edit", run.run_eval, name, "dev")
        self.refused("check_edit", export, run, self.folder / "out", name)

    def test_noisy_edits_do_not_spend_a_look_but_large_repairs_may(self):
        run = self.start()
        run.baseline()
        name = run.propose_edit(scale(task=1.5))["edit"]
        dev = run.run_eval(name, "dev")["body"]
        self.assertGreater(dev["gain_floor"], .05)   # above max_gain_floor, yet the gain is plain to see
        run.predict(name, .25, "none")
        run.run_eval(name, "held_out")
        worse = run.propose_edit(scale(task=.5))["edit"]
        run.run_eval(worse, "dev")
        run.predict(worse, 0, "none")
        self.refused("gain_floor", run.run_eval, worse, "held_out")

    def test_a_run_reopens_where_it_was(self):
        run = self.start()
        name, _ = judge(run, scale(task=1.2))
        again = Run(self.folder / "run")
        self.addCleanup(again.close)
        self.assertEqual(again.kept()["edit"], name)
        self.assertEqual(again.budget(), run.budget())
        self.assertEqual(again.final_check()["body"]["decision"], "confirmed")


    def test_a_stop_after_the_final_scores_does_not_score_final_again(self):
        run = self.start()
        judge(run, scale(task=1.2))
        with mock.patch.object(run, "_verdict", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            run.final_check()
        again = Run(self.folder / "run")
        self.addCleanup(again.close)
        with mock.patch.object(again, "_score", side_effect=AssertionError("final was scored twice")):
            self.assertEqual(again.final_check()["body"]["decision"], "confirmed")
        self.assertEqual(len(again.ledger.find("final")), 1)

    def test_a_moved_base_model_is_found_again(self):
        run = self.start()
        name, _ = judge(run, scale(task=1.2))
        run.close()
        (self.folder / "base").rename(self.folder / "elsewhere")
        with self.assertRaisesRegex(GraftLabError, "no longer at"):
            Run(self.folder / "run")
        Run(self.folder / "run", base_path=self.folder / "elsewhere").close()
        again = Run(self.folder / "run")   # it remembers
        self.addCleanup(again.close)
        self.assertEqual(again.final_check()["body"]["decision"], "confirmed")

    def test_a_procedure_can_only_add_notes(self):
        run = self.start()
        before = run.budget()["generations"][0]
        run.note("search", {"generations": 7})
        self.assertEqual(run.budget()["generations"][0], before + 7)
        self.refused("note", run.note, "eval", {})
        for spent in (-5, True, 0.5):
            self.refused("note", run.note, "search", {"generations": spent})


class Exports(RunCase):
    def exported(self):
        run = self.start()
        for name in ("pytorch_model.bin", "old.gguf", "graftlab-report.json", "LICENSE"):
            (self.folder / "base" / name).write_text("{}")
        judge(run, scale(task=1.2))
        run.final_check()
        return export(run, self.folder / "out")

    def test_the_folder_holds_no_path_and_no_unedited_weights(self):
        path = self.exported()
        for file in path.iterdir():
            self.assertNotIn(str(self.folder).encode(), file.read_bytes(), file.name)
        self.assertEqual({"pytorch_model.bin", "old.gguf"} & {file.name for file in path.iterdir()}, set())
        self.assertTrue((path / "LICENSE").exists())
        self.assertEqual([f.name for f in companions(path)], ["LICENSE", "config.json", "tokenizer.json"])
        self.assertEqual(companions(path / "model.safetensors"), [])

    def test_an_export_is_checked_against_its_own_ledger(self):
        path = self.exported()
        self.assertEqual(verify(path)["body"]["status"], cards.VERIFIED)
        weights, ledger, operation = checkpoint.load(path), path / LEDGER, path / cards.OPERATION
        for file, change, message in (
                (operation, lambda t: t.replace(path.name, "Better"), "operation file says"),
                (operation, lambda t: t.replace('"edited": 0.', '"edited": 0.9'), "scores, reasons or hashes"),
                (path / "graftlab-report.json", lambda t: t.replace('"edited": 0.', '"edited": 0.9'), "does not say"),
                (operation, lambda t: t.replace('"ledger_head": "', '"ledger_head": "0'), "expected record"),
                (ledger, lambda t: t.replace('"decision": "confirmed"', '"decision": "kept"'), "was changed"),
                (ledger, lambda t: t[:-9], "unreadable")):
            before = file.read_text()
            self.assertNotEqual(change(before), before)
            file.write_text(change(before))
            with self.subTest(message), self.assertRaisesRegex(GraftLabError, message):
                verify(path)
            file.write_text(before)
        checkpoint.save(weights.replace({"skill.math": weights["skill.task"]}), path / "model.safetensors")
        with self.assertRaisesRegex(GraftLabError, "weights are not the ones"):
            verify(path)

    def test_the_command_checks_runs_and_exports(self):
        path = self.exported()
        for folder, code, said in ((self.folder / "run", 0, "records intact"), (path, 0, cards.VERIFIED),
                                   (self.folder, 1, "no run and no exported model")):
            done = subprocess.run([sys.executable, "-m", "graftlab", "verify", str(folder)], capture_output=True, text=True,
                                  cwd=Path(__file__).parent.parent)
            self.assertEqual(done.returncode, code, done.stderr)
            self.assertIn(said, done.stdout + done.stderr)


class ScorerProcess(RunCase):
    def test_packages_installed_for_the_user_are_found_unless_the_scorer_has_its_own_user(self):
        with mock.patch.object(site, "ENABLE_USER_SITE", True), \
                mock.patch.object(site, "getusersitepackages", return_value=str(self.folder)):
            self.assertEqual(Scorer(self.folder)._packages(), [str(self.folder)])
            self.assertEqual(Scorer(self.folder, user=12345)._packages(), [])
            (self.folder / "torch.py").write_text("__version__ = 'from the user folder'")
            (self.folder / "graftlab.py").write_text("raise SystemExit('the wrong graftlab')")
            code = START.replace("from graftlab.scorer import main; main()", "import graftlab.scorer, torch; print(torch.__file__)")
            done = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(PACKAGE), *Scorer(self.folder)._packages()],
                                  cwd="/", capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


class Messages(unittest.TestCase):
    def test_a_missing_pytorch_is_named(self):
        for module in ("imprint", "lora"):
            code = f"import sys; sys.modules['torch'] = None; import graftlab.adapters.{module}"
            done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=PACKAGE)
            self.assertIn("pip install torch transformers", done.stderr)

    def test_a_trial_report_hides_windows_paths_as_errors_quote_them(self):
        home = "C:\\Users\\Someone"
        private = trial._private({home: "~", "ab": "never"})
        text = f"{home}\\x {PermissionError(13, 'no', home + chr(92) + 'x')}"
        for find, instead in private.items():
            text = text.replace(find, instead)
        self.assertNotIn("Someone", text)
        self.assertNotIn("ab", private)


class Sources(RunCase):
    def test_items_are_read_as_people_write_them(self):
        row = {"id": 1, "prompt": "one\u2028two", "answer": "x"}
        file = self.folder / "task.jsonl"
        file.write_bytes(b"\xef\xbb\xbf" + json.dumps(row, ensure_ascii=False).encode() + b"\r\n \n")
        self.assertEqual(splits.read_rows(file), [row])
        file.write_text('{"id": 1}\n{oops}\n')
        with self.assertRaisesRegex(GraftLabError, "task.jsonl, line 2"):
            splits.read_rows(file)
        with self.assertRaisesRegex(ConfigError, "task: every item must be a JSON object"):
            splits.build(stubs.task(), stubs.sources() | {"task": [5]})


class Tampering(RunCase):
    def test_changed_files_are_noticed(self):
        run = self.start()
        run.baseline()
        name = run.propose_edit(scale(task=1.2))["edit"]
        checkpoint.save(stubs.model().replace({"skill.math": stubs.model()["skill.task"]}),
                        self.folder / "base" / "model.safetensors")
        with self.assertRaisesRegex(GraftLabError, "not the one this run started from"):
            run.run_eval(name, "dev")
        with self.assertRaisesRegex(GraftLabError, "not the one this run started from"):
            Run(self.folder / "run")

    def test_a_changed_ledger_stops_the_run(self):
        run = self.start()
        judge(run, scale(task=1.2, math=.8))
        db = sqlite3.connect(self.folder / "run" / "ledger.sqlite")
        db.executescript("DROP TRIGGER no_update; UPDATE records SET body = replace(body, 'revert', 'keep')")
        db.close()
        with self.assertRaises(LedgerError):
            export(run, self.folder / "out", run.ledger.find("edit")[0]["edit"])
        with self.assertRaises(LedgerError):
            Run(self.folder / "run")

    def test_changed_items_are_noticed(self):
        run = self.start()
        path = self.folder / "run" / "scorer" / "held_out.jsonl"
        path.chmod(0o600)
        path.write_text(path.read_text().replace('"yes"', '"no"', 1))
        with self.assertRaisesRegex(GraftLabError, "splits record"):
            run.baseline()


class Splits(RunCase):
    def test_no_prompt_is_in_two_pools(self):
        self.start()
        seen = [json.loads(line)["prompt"] for f in (self.folder / "run" / "scorer").glob("*.jsonl")
                for line in f.read_text().splitlines()]
        self.assertEqual(len(seen), 300 + 1000 + 3 * 520 + 60)
        self.assertEqual(len(set(seen)), len(seen))

    def test_short_sources_and_repeats_are_refused(self):
        from graftlab import splits
        items = stubs.sources()
        with self.assertRaisesRegex(ConfigError, "task: the pools need 1300"):
            splits.build(stubs.task(), items | {"task": items["task"][:1299]})
        repeated = [i | {"id": n, "prompt": items["task"][n // 2]["prompt"].upper() + " "}
                    for n, i in enumerate(items["task"])]
        with self.assertRaisesRegex(ConfigError, "the source has 700"):
            splits.build(stubs.task(), items | {"task": repeated})


class Isolation(RunCase):
    SCORER, DRIVER = 64001, 64002

    def as_driver(self, code, *args):
        return subprocess.run([sys.executable, "-I", "-c", code, *args], user=self.DRIVER, group=self.DRIVER,
                              extra_groups=[], cwd="/", capture_output=True, text=True)

    def test_answers_hold_totals_only(self):
        run = self.start()
        judge(run, scale(task=1.2))
        text = json.dumps([r["body"] for r in run.ledger.all()[2:]])
        self.assertNotIn("prompt", text)
        self.refused("hidden_pool", run.dev_items, "held_out")
        self.refused("hidden_pool", run.dev_items, "../scorer/final")
        self.assertEqual(len(run.dev_items()), 300)

    @unittest.skipUnless(os.getuid() == 0, "switching system users needs root")
    def test_the_drivers_user_cannot_read_hidden_items(self):
        self.folder.chmod(0o755)
        run = self.start(user=self.SCORER)
        name, verdict = judge(run, scale(task=1.2))
        self.assertEqual(verdict["decision"], "keep")
        self.assertTrue(all(r["env"]["isolated"] for r in run.ledger.find("eval")))
        hidden = self.folder / "run" / "scorer"
        read = "import sys; print(len(open(sys.argv[1]).read()))"
        for target in (*hidden.glob("*.jsonl"), *(hidden / "cache").iterdir()):
            denied = self.as_driver(read, str(target))
            self.assertIn("PermissionError", denied.stderr)
        denied = self.as_driver("import os, sys; os.listdir(sys.argv[1])", str(hidden))
        self.assertIn("PermissionError", denied.stderr)
        allowed = self.as_driver(read, str(self.folder / "run" / "dev" / "dev.jsonl"))
        self.assertEqual(allowed.returncode, 0, allowed.stderr)   # the check itself works
        tamper = self.as_driver("import sqlite3, sys; sqlite3.connect(sys.argv[1]).execute('DROP TABLE records')",
                                str(self.folder / "run" / "ledger.sqlite"))
        self.assertIn("readonly database", tamper.stderr)


if __name__ == "__main__":
    unittest.main()
