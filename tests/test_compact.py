"""Leaving out experts: the right ones stay, byte for byte, and nothing else in the file changes."""

import struct
import tempfile
import unittest
from pathlib import Path

from graftlab.compact import Gguf, carried, choose, compact, read_scores
from graftlab.errors import GraftLabError

EXPERTS = 6


def text(value: str) -> bytes:
    return struct.pack("<Q", len(value)) + value.encode()


def write_model(path: Path, experts: int = EXPERTS) -> dict[str, bytes]:
    """A GGUF file with two scored layers, a drafting layer, and tensors whose sizes need padding."""
    settings = [text("general.architecture") + struct.pack("<I", 8) + text("toy"),
                text("toy.expert_count") + struct.pack("<II", 4, experts),
                text("toy.expert_used_count") + struct.pack("<II", 4, 2),
                text("toy.names") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("bc")]
    tensors = {"token_embd.weight": ([3], 0)}
    for layer in range(3):
        tensors |= {f"blk.{layer}.ffn_gate_inp.weight": ([3, experts], 0), f"blk.{layer}.ffn_norm.weight": ([5], 0),
                    f"blk.{layer}.ffn_down_exps.weight": ([32, 2, experts], 8), f"blk.{layer}.ffn_up_shexp.weight": ([7], 1)}
    data, infos, body = {}, b"", b""
    for i, (name, (shape, kind)) in enumerate(tensors.items()):
        numbers = 1
        for side in shape:
            numbers *= side
        size = {0: 4 * numbers, 1: 2 * numbers, 8: numbers // 32 * 34}[kind]
        body += bytes(-len(body) % 32)
        infos += text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, len(body))
        data[name] = bytes((7 * i + 13 * j) % 251 for j in range(size))
        body += data[name]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(settings)) + b"".join(settings) + infos
    path.write_bytes(head + bytes(-len(head) % 32) + body)
    return data


def read_tensors(path: Path) -> dict[str, bytes]:
    model, raw = Gguf(path), path.read_bytes()
    return {t["name"]: raw[model.start + t["offset"]:][:t["size"]] for t in model.tensors}


class Compact(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        self.model, self.small = self.folder / "model.gguf", self.folder / "small.gguf"
        self.data = write_model(self.model)

    def test_kept_experts_are_copied_exactly_and_the_rest_is_untouched(self):
        before = self.model.read_bytes()
        kept = {0: [1, 4, 5], 1: [0, 2, 3]}
        done = compact(self.model, self.small, kept)
        made = read_tensors(self.small)
        self.assertEqual(set(made), set(self.data))
        for name, old in self.data.items():
            layer = int(name.split(".")[1]) if name.startswith("blk.") else None
            if "_exps." in name or "gate_inp" in name:
                size = len(old) // EXPERTS
                old = b"".join(old[e * size:(e + 1) * size] for e in kept.get(layer, kept[1]))
            self.assertEqual(made[name], old, name)
        self.assertEqual(Gguf(self.small).settings, Gguf(self.model).settings | {"toy.expert_count": 3})
        self.assertEqual((done["experts_before"], done["experts_after"], done["layers_without_scores"]), (6, 3, [2]))
        self.assertEqual(self.model.read_bytes(), before)

    def test_keeping_every_expert_gives_the_same_file(self):
        compact(self.model, self.small, {layer: range(EXPERTS) for layer in range(3)})
        self.assertEqual(read_tensors(self.small), self.data)

    def test_it_refuses_what_it_cannot_do(self):
        for kept in ({0: [0, 1], 1: [0, 1, 2]}, {0: [0, 0, 1]}, {0: [0, 6]}, {0: [3]}):
            with self.assertRaises(GraftLabError):
                compact(self.model, self.small, kept)
            self.assertFalse(self.small.exists())
        self.small.write_bytes(b"mine")
        with self.assertRaises(GraftLabError):
            compact(self.model, self.small, {0: [0, 1]})
        self.assertEqual(self.small.read_bytes(), b"mine")
        self.model.write_bytes(self.model.read_bytes()[:-40])
        with self.assertRaises(GraftLabError):
            Gguf(self.model)


class Choose(unittest.TestCase):
    SCORES = {"work": {0: [50, 30, 10, 5, 5, 0]}, "chat": {0: [0, 0, 100, 900, 0, 0]}, "refusal": {0: [1, 0, 0, 0, 2, 7]}}

    def test_kinds_count_by_weight_and_not_by_length(self):
        self.assertEqual(choose(self.SCORES, {"work": 1}, 3)[0], [0, 1, 2])
        self.assertEqual(choose(self.SCORES, {"work": 1, "chat": .5}, 3)[0], [0, 1, 3])

    def test_a_protected_kind_is_served_first(self):
        kept = choose(self.SCORES, {"work": 1}, 3, {"refusal": .8})
        self.assertEqual(kept[0], [0, 4, 5])
        self.assertAlmostEqual(carried(self.SCORES, kept)["refusal"], 1)
        with self.assertRaises(GraftLabError):
            choose(self.SCORES, {"work": 1}, 1, {"refusal": .8})
        with self.assertRaises(GraftLabError):
            choose(self.SCORES, {"wrok": 1}, 3)

    def test_score_files_are_added_together(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "scores.tsv"
            file.write_text("work\t0\t1.5:3\t2:4\nwork\t1\t0:0\t1:1\n")
            self.assertEqual(read_scores(file, file), {"work": {0: [3, 4], 1: [0, 2]}})
