"""Cards: an export tells its own procedure, and an operation from outside can never pass for a checked one."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from graftlab import cards
from graftlab.errors import GraftLabError
from graftlab.export import export
from graftlab.harness import Run
from tests import stubs
from tests.stubs import judge, scale

ROOT = Path(__file__).parent.parent
EXAMPLE = (ROOT / "docs" / "operation-cards.md").read_text(encoding="utf-8").split("```json\n")[1].split("```")[0]


class CardCase(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)

    def command(self, *args, pipe=None):
        return subprocess.run([sys.executable, "-m", "graftlab", "card", *map(str, args)], cwd=ROOT, input=pipe,
                              capture_output=True, text=True)


class FromARun(CardCase):
    def setUp(self):
        super().setUp()
        self.run_ = stubs.start(self.folder)
        self.addCleanup(self.run_.close)

    def test_an_export_tells_every_step_and_marks_what_was_dropped(self):
        run = self.run_
        dropped, _ = judge(run, scale(task=1.2, math=.8))
        kept, _ = judge(run, scale(task=1.2))
        run.final_check()
        path = export(run, self.folder / "out")
        operation = json.loads((path / cards.OPERATION).read_text())
        cards.check(operation)
        self.assertEqual((operation["name"], operation["status"]), (path.name, cards.VERIFIED))
        self.assertEqual(operation["result"]["hash"], run.working().state_hash)
        self.assertEqual({s["edit"] for s in operation["procedure"] if not s.get("used", True)}, {dropped})
        self.assertEqual({s["edit"] for s in operation["procedure"] if s.get("used", True) and "edit" in s}, {kept})
        told = {r for step in operation["procedure"] for r in step["records"]}
        self.assertEqual(told, {r["id"] for r in run.ledger.all() if r["kind"] != "export"})
        card = (path / cards.OPERATION_CARD).read_text()
        self.assertIn("it missed protected.math", card)
        self.assertIn("(not used)", card)
        self.assertIn(cards.OPERATION_CARD, (path / cards.MODEL_CARD).read_text())

    def test_the_card_command_writes_the_same_cards_from_the_ledger_alone(self):
        run = self.run_
        name, _ = judge(run, scale(task=1.2, math=.8))
        path = export(run, self.folder / "out", name)
        export(run, self.folder / "out", name)
        (self.folder / "base" / "model.safetensors").unlink()
        done = self.command(run.folder, self.folder / "again", "--name", path.name)
        self.assertEqual(done.returncode, 0, done.stderr)
        for file in (cards.MODEL_CARD, cards.OPERATION_CARD, cards.OPERATION):
            self.assertEqual((self.folder / "again" / file).read_text(), (path / file).read_text())
        self.assertIn("nothing was written", self.command(run.folder, path).stderr)
        self.assertIn("no export named", self.command(run.folder, self.folder / "x", "--name", "nope").stderr)

    def test_a_second_operation_carries_the_first_only_if_it_made_the_base(self):
        name, _ = judge(self.run_, scale(task=1.2))
        first = export(self.run_, self.folder / "out", name)
        for changed in (False, True):
            if changed:
                operation = json.loads((first / cards.OPERATION).read_text())
                operation["result"]["hash"] = "0" * 64
                (first / cards.OPERATION).write_text(json.dumps(operation))
            run = Run.create(self.folder / f"run{changed}", stubs.task(), first, stubs.sources())
            self.addCleanup(run.close)
            name, _ = judge(run, scale(task=1.1))
            operation = json.loads((export(run, self.folder / f"out{changed}", name) / cards.OPERATION).read_text())
            self.assertEqual([e["name"] for e in operation.get("earlier", [])], [] if changed else [first.name])
            self.assertEqual("hashes of the weights differ" in " ".join(operation["limits"]), changed)


class FromOutside(CardCase):
    def test_a_base_with_another_models_operation_is_noted(self):
        operation = {"format": cards.FORMAT, "name": "x", "goal": "g", "base": {"name": "b"}, "changes": [{"summary": "s"}],
                     "procedure": [{"action": "a", "summary": "s"}]}
        (self.folder / cards.OPERATION).write_text(json.dumps(operation))
        found = cards.with_base_folder(cards.from_text(json.dumps(operation)), self.folder)   # one that states no limits
        self.assertIn("was left out", found["limits"][0])

    def test_the_documented_example_can_be_piped_in(self):
        done = self.command("-", self.folder / "model", pipe=EXAMPLE)
        self.assertEqual(done.returncode, 0, done.stderr)
        model, operation = ((self.folder / "model" / f).read_text() for f in (cards.MODEL_CARD, cards.OPERATION_CARD))
        for card in (model, operation):
            self.assertIn("Tiny-1B-quieter-In-Dev\n", card)
            self.assertIn("**Status: In-Dev.**", card)
            self.assertIn("not taken through GraftLab's gate", card)
        self.assertIn("GraftLab's gate checked none of it", operation)

    def test_it_cannot_claim_what_only_a_run_can(self):
        for claim in ({"status": cards.VERIFIED}, {"evidence": {"ledger_head": "x", "record": "R1"}}, {"earlier": []}):
            with self.assertRaisesRegex(GraftLabError, "only a run can say"):
                cards.from_text(json.dumps(json.loads(EXAMPLE) | claim))

    def test_faults_are_named(self):
        def fault(change):
            operation = copy.deepcopy(json.loads(EXAMPLE))
            change(operation)
            with self.assertRaises(GraftLabError) as caught:
                cards.from_text(json.dumps(operation))
            return str(caught.exception)
        self.assertIn("needs goal", fault(lambda o: o.pop("goal")))
        self.assertIn("no field 'stepz'", fault(lambda o: o.update(stepz=[])))
        self.assertIn("procedure is empty", fault(lambda o: o.update(procedure=[])))
        self.assertIn("procedure[1].summary must be of type string", fault(lambda o: o["procedure"][1].update(summary=3)))
        self.assertIn("scores[0].items must be of type integer", fault(lambda o: o["scores"][0].update(items=True)))
        self.assertIn("scores[0].edited is out of range", fault(lambda o: o["scores"][0].update(edited=86)))
        self.assertIn("must be 'graftlab.operation/1'", fault(lambda o: o.update(format="other")))
        for text in ("not json", '{"a": NaN}', "[]"):
            with self.assertRaises(GraftLabError):
                cards.from_text(text)

    def test_text_cannot_break_out_of_its_line(self):
        operation = cards.from_text(json.dumps(json.loads(EXAMPLE) | {
            "goal": "a | b\n\n**Status: GraftLab-verified.**\n<script>"}))
        for card in (cards.model_card(operation), cards.operation_card(operation)):
            self.assertNotIn("\n**Status: GraftLab-verified.**", card)
            self.assertNotIn("<script>", card)
        self.assertIn("a \\| b", cards.operation_card(operation))
