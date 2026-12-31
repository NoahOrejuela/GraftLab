"""Building a model from documents: every step leaves a file, the result is always In-Dev, and nothing claims a test."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from graftlab import building, cards, checkpoint, config
from graftlab.building import LESSONS, REPLIES, run_build
from graftlab.errors import ConfigError, GraftLabError
from tests import stubs
from tests.test_heal import number
from tests.test_transformers import READY, SETTINGS, WORDS, Case, make

EXAMPLE = Path(__file__).parent.parent / "build.example.toml"
SOUL = "# Soul\n\nBrave.\n\n## Voice\n\nPlain words.\n"
if READY:
    import torch

    from graftlab.adapters import imprint
    from graftlab.adapters.hf import Adapter


class FakeBuilder:
    """Answers at once. A stop can be planned after a number of calls."""
    calls, stop_at, tensors = [], None, {}

    def __init__(self, weights, folder, settings):
        self.weights = weights

    def fits(self, documents, prompts, limit):
        return len(documents.split())

    def reply(self, prompts, limit, documents=None):
        if len(self.calls) == self.stop_at:
            raise KeyboardInterrupt
        self.calls.append((list(prompts), documents))
        if "<part>" in prompts[0]:
            return [(f"1. \"message {i} a\"\n2. message {i} b\n3. one too many", True) for i, _ in enumerate(prompts, 8 * sum("<part>" in p[0] for p, _ in self.calls) - 8)]
        who = "told" if documents else f"{self.weights['skill.task'].values()[0]:.1f}"
        return [("" if p == "Hi!" and documents else f"{who}: {p}", p != "I had a bad day.") for p in prompts]

    def imprint(self, lessons, held_back, documents, options, names, seed, saved, say):
        FakeBuilder.trained, FakeBuilder.held, FakeBuilder.names = lessons, held_back, names
        return self.tensors, {"distance_before": 0.9, "distance_after": 0.3, "steps": 5, "matrices": len(names)}

    def close(self):
        pass


class Steps(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        self.docs, self.base, self.out = (self.folder / n for n in ("docs", "base", "out"))
        self.docs.mkdir()
        self.base.mkdir()
        (self.docs / "soul.md").write_text(SOUL)
        (self.docs / "GUIDELINES.md").write_text("Be brief. {braces} stay.")
        checkpoint.save(stubs.model(), self.base / "model.safetensors")
        (self.base / "config.json").write_text('{"model_type": "stub"}')
        (self.base / "LICENSE").write_text("theirs")
        FakeBuilder.calls, FakeBuilder.stop_at, FakeBuilder.tensors = [], None, {"skill.task": number(0.7)}
        fake = SimpleNamespace(Builder=FakeBuilder, libraries=dict)
        patch = mock.patch.object(building, "import_module", lambda *_: fake)
        patch.start()
        self.addCleanup(patch.stop)
        self.cfg = config.load_build(EXAMPLE)
        self.cfg["lessons"]["per_part"], self.cfg["train"]["targets"] = 2, ["skill.*"]

    def build(self, **more):
        return run_build(self.cfg, self.base, self.docs, self.out, **more)

    def test_the_result_is_in_dev_and_says_nobody_tested_it(self):
        result = self.build()
        path = result["model"]
        self.assertEqual(path.name, "my-assistant-In-Dev")
        self.assertIn("Alignment and safety were not tested", result["end"])
        self.assertEqual(checkpoint.load(path)["skill.task"].values()[0], 0.7)
        self.assertEqual((path / "LICENSE").read_text(), "theirs")
        self.assertEqual(json.loads((path / "config.json").read_text())["graftlab"]["status"], "In-Dev")
        card = (path / cards.MODEL_CARD).read_text()
        self.assertIn("**Status: In-Dev.**", card)
        self.assertIn("Alignment and safety were not tested", card)
        operation = cards.check(json.loads((path / cards.OPERATION).read_text()))
        self.assertEqual(operation["result"]["hash"], checkpoint.load(path).rehash())
        self.assertEqual(operation["base"]["hash"], stubs.model().state_hash)
        self.assertNotIn(str(self.folder), json.dumps(operation))
        replies = [json.loads(line) for line in (self.out / REPLIES).read_text().splitlines()]
        self.assertEqual({(r["original"][:3], r["lesson"][:4], r["built"][:3]) for r in replies}, {("0.5", "told", "0.7")})
        self.assertEqual(stubs.model().state_hash, checkpoint.load(self.base).rehash())
        with self.assertRaisesRegex(GraftLabError, "already there"):
            self.build()

    def test_lessons_come_from_the_model_told_both_documents(self):
        self.build(lessons_only=True)
        rows = [json.loads(line) for line in (self.out / LESSONS).read_text().splitlines()]
        prompts = [r["prompt"] for r in rows]
        self.assertIn("message 0 a", prompts)
        self.assertNotIn("one too many", prompts)
        self.assertNotIn("Hi!", prompts)   # its answer was empty
        self.assertNotIn("I had a bad day.", prompts)   # cut off
        self.assertEqual(len(prompts), len(building.EVERYDAY) - 2 + 3 * 3 * 2)   # three parts, three kinds, two each
        told = [documents for _, documents in FakeBuilder.calls if documents]
        self.assertTrue(told and all("Plain words." in t and "{braces} stay." in t for t in told))
        self.assertFalse((self.out / "models").exists())

    def test_a_person_can_change_the_lessons_before_training(self):
        self.build(lessons_only=True)
        file = self.out / LESSONS
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        change = next(r for r in rows if r.get("held_back"))   # a rewritten one is for training
        change |= {"answer": "mine", "from": "you"}
        file.write_text("\n".join(map(json.dumps, rows)))
        self.build()
        self.assertIn("mine", [x["answer"] for x in FakeBuilder.trained])
        self.assertFalse({x["prompt"] for x in FakeBuilder.trained} & {x["prompt"] for x in FakeBuilder.held})

    def test_the_same_lessons_can_be_trained_on_again_under_another_name(self):
        self.build()
        calls = len(FakeBuilder.calls)
        self.cfg["train"]["rank"], self.cfg["model"]["name"] = 4, "second"
        self.assertEqual(self.build()["model"].name, "second-In-Dev")
        self.assertEqual(len(FakeBuilder.calls), calls + 2)   # only the held-back prompts, before and after training

    def test_a_larger_model_can_write_the_lessons(self):
        writer = self.folder / "Big-1"
        writer.mkdir()
        checkpoint.save(stubs.model().replace({"skill.task": number(0.9)}), writer / "model.safetensors")
        path = self.build(writer=writer)["model"]
        self.assertEqual({x["from"] for x in FakeBuilder.trained + FakeBuilder.held}, {"writer"})
        self.assertIn("(Big-1)", (path / cards.OPERATION_CARD).read_text())
        self.assertNotIn(str(self.folder), (path / cards.OPERATION).read_text())
        original = json.loads((self.out / REPLIES).read_text().splitlines()[0])["original"]
        self.assertTrue(original.startswith("0.5"))   # the base's own answer, not the writer's
        self.cfg["model"]["name"] = "second"
        with self.assertRaisesRegex(GraftLabError, "--writer"):
            self.build()

    def test_a_broken_lesson_is_named(self):
        self.build(lessons_only=True)
        with open(self.out / LESSONS, "a") as f:
            f.write('{"prompt": "x", "answer": "y"}\n')
        with self.assertRaisesRegex(GraftLabError, r"lessons.jsonl, item \d+"):
            self.build()

    def test_own_prompts_and_answers_are_used_and_never_asked_twice(self):
        (self.docs / "prompts.jsonl").write_text('{"prompt": "Mine?"}\n')
        (self.docs / "examples.jsonl").write_text('{"prompt": "who are YOU?", "answer": "Harbor."}\n')
        self.build()
        lessons = FakeBuilder.trained + FakeBuilder.held
        self.assertIn("Mine?", [x["prompt"] for x in lessons])
        self.assertEqual([x["answer"] for x in lessons if x["prompt"].lower() == "who are you?"], ["Harbor."])

    def test_a_stopped_build_goes_on_without_asking_again(self):
        FakeBuilder.stop_at = 4
        with self.assertRaises(KeyboardInterrupt):
            self.build()
        FakeBuilder.stop_at = None
        self.build()
        asked = [p for prompts, documents in FakeBuilder.calls if documents for p in prompts]
        self.assertEqual(len(asked), len(set(asked)))
        requests = [p for prompts, _ in FakeBuilder.calls for p in prompts if "<part>" in p]
        self.assertEqual(len(requests), len(set(requests)))

    def test_changed_documents_need_a_new_folder(self):
        self.build(lessons_only=True)
        (self.docs / "soul.md").write_text("Someone else.")
        with self.assertRaisesRegex(GraftLabError, "soul.md or guidelines.md"):
            self.build()

    def test_both_documents_are_needed(self):
        (self.docs / "GUIDELINES.md").write_text("  \n")
        with self.assertRaisesRegex(GraftLabError, "guidelines.md"):
            self.build()

    def test_training_that_does_not_help_writes_no_model(self):
        FakeBuilder.tensors = {}
        self.assertTrue(self.build()["end"].startswith("no effect"))
        self.assertFalse((self.out / "models").exists())

    def test_settings_that_make_no_sense_are_named(self):
        for old, new, message in (("rank = 16", "rank = 0", "train.rank"), ("seed = 0", "sed = 0", "lessons.sed"),
                                  ("wide = false", "wide = 1", "run.wide")):
            file = self.folder / "b.toml"
            file.write_text(EXAMPLE.read_text().replace(old, new))
            with self.subTest(new), self.assertRaisesRegex(ConfigError, message):
                config.load_build(file)

    def test_a_document_is_cut_at_its_headings(self):
        text = "Start.\n\n# A\n\none\n\n## B\n\ntwo\n\n```\n# not a heading\n```\n\n# C\n\n" + "\n\n".join(["x" * 1500] * 2)
        found = building.parts(text)
        self.assertEqual(found[:2], ["Start.", "# A\none"])
        self.assertTrue(found[2].startswith("# A\n## B\ntwo") and "# not a heading" in found[2])
        self.assertEqual([p[:3] for p in found[3:]], ["# C", "# C"])


@unittest.skipUnless(READY, "PyTorch and transformers are not installed")
class Training(Case):
    # A template with one letter around each turn, since the tiny tokenizer knows single letters only
    TEMPLATE = "{% for m in messages %}{{ '!' if m['role'] == 'system' else '?' }}{{ m['content'] }}{% endfor %}:"

    def setUp(self):
        super().setUp()
        self.path = make(self.folder / "m", multimodal=True)
        (self.path / "chat_template.jinja").write_text(self.TEMPLATE)
        self.base = checkpoint.load(self.path)
        self.names = [n for n in self.base if ".layers." in n and "_proj" in n and len(self.base[n].shape) == 2]
        self.options = {"rank": 8, "learning_rate": 1e-2, "epochs": 12, "batch_size": 8}

    def test_it_learns_to_answer_as_if_told(self):
        told, prompts = "abc", [a + b for a in "defg" for b in "hijklmnopq"]
        builder = imprint.Builder(self.base, self.path, SETTINGS)
        plain, with_documents = builder.reply(prompts, 4), builder.reply(prompts, 4, told)
        self.assertNotEqual(plain, with_documents)
        rows = [{"prompt": p, "answer": t, "from": "documents"} for p, (t, _) in zip(prompts, with_documents) if t]
        mine = {"prompt": "zz", "answer": "q", "from": "you"}
        # Random weights hold no rule to carry over to new prompts, so the ones measured are also trained on
        tensors, report = builder.imprint([*rows, mine], rows[:8], told, self.options, self.names, 0, self.folder / "state")
        self.assertLess(report["distance_after"], 0.7 * report["distance_before"])
        after = Adapter(self.base.replace(tensors), self.path, SETTINGS).answers(prompts)
        same = [sum(a == t for a, (t, _) in zip(answers, with_documents)) for answers in ([t for t, _ in plain], after)]
        self.assertGreater(same[1], same[0])

    def test_the_closest_point_is_kept_not_the_last(self):
        builder, looks = imprint.Builder(self.base, self.path, SETTINGS), []
        rows = [{"prompt": a + b, "answer": a, "from": "you"} for a in "abcd" for b in "hijkl"]
        held = [{"prompt": a + b, "answer": "~~", "from": "writer"} for a in "abcd" for b in "mn"]   # nothing alike
        tensors, report = builder.imprint(rows, held, "abc", self.options | {"epochs": 20}, self.names, 0,
                                          self.folder / "x.state", looks.append)
        seen = [float(line.split()[-1]) for line in looks if line.startswith("step")]
        self.assertEqual(round(report["distance_after"], 4), min(seen))
        self.assertGreater(seen[-1], min(seen))
        self.assertEqual(bool(tensors), report["distance_after"] < report["distance_before"])

    def test_the_teacher_sees_the_documents_and_the_student_does_not(self):
        builder = imprint.Builder(self.base, self.path, SETTINGS)
        lesson = {"prompt": "de", "answer": "fg", "from": "documents"}
        study = builder._study(lesson, "abc")
        self.assertEqual(builder.tokenizer.decode(study["tokens"][0]), "?de:fg<|endoftext|>")
        with torch.no_grad():
            plain = builder.teach(lesson, [5, 6, WORDS])["logs"]
            builder.system = "abc"
            self.assertTrue(torch.equal(builder.teach(lesson, [5, 6, WORDS])["logs"], study["logs"]))
        self.assertFalse(torch.equal(plain, study["logs"]))
        self.assertIn("!abc?de:", builder.tokenizer.decode(builder._encode("de")[0]))

    def test_documents_that_do_not_fit_are_refused(self):
        builder = imprint.Builder(self.base, self.path, SETTINGS)
        self.assertEqual(builder.fits("a" * 100, ["bc"], 4), 100)
        with self.assertRaisesRegex(GraftLabError, "holds 128"):
            builder.fits("a" * 125, ["bc"], 4)

    def test_a_base_without_a_chat_template_is_refused(self):
        (self.path / "chat_template.jinja").unlink()
        with self.assertRaisesRegex(GraftLabError, "chat template"):
            imprint.Builder(self.base, self.path, SETTINGS)


if __name__ == "__main__":
    unittest.main()
