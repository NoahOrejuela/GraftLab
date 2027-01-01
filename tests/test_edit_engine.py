"""The edit engine: exact formats, exact edits, and undo proven bit for bit."""

import json
import math
import random
import struct
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from graftlab import checkpoint, dtypes, edits
from graftlab.checkpoint import Tensor, Weights
from graftlab.edits import Artifacts, UnitRule, Workbench
from graftlab.errors import CheckpointError, EditError, Refused

UNITS = {"neurons": UnitRule("layers.{layer}.down"), "heads": UnitRule("layers.{layer}.out", 1, 2),
         "rows": UnitRule("layers.{layer}.down", 0), "experts": UnitRule("experts.{layer}.{unit}", None)}


def random_tensor(rng, dtype, shape):
    """Random bit patterns, so negative zeros and subnormals appear too; only non-finite ones are left out."""
    raw = bytearray()
    while len(raw) < math.prod(shape) * dtypes.SIZES[dtype]:
        chunk = rng.randbytes(dtypes.SIZES[dtype])
        value = dtypes.decode(dtype, chunk)[0]
        if math.isfinite(value) and abs(value) < 1e4:
            raw += chunk
    return Tensor(dtype, shape, bytes(raw))


def random_weights(rng, dtype="BF16"):
    w = {"embed": random_tensor(rng, dtype, (5, 6)), "counts": Tensor("I64", (2,), rng.randbytes(16))}
    for layer in range(2):
        w[f"layers.{layer}.down"] = random_tensor(rng, dtype, (6, 8))
        w[f"layers.{layer}.out"] = random_tensor(rng, dtype, (6, 8))
        for unit in range(3):
            w[f"experts.{layer}.{unit}"] = random_tensor(rng, dtype, (6, 4))
    return Weights(w)


def random_op(rng, artifacts):
    layer = rng.randrange(2)
    kind = rng.choice([op for op in edits.OPS if op != "replace"])   # it needs the tensor it replaces
    name = f"layers.{layer}.{rng.choice(['down', 'out'])}"
    if kind == "scale":
        return {"op": kind, "tensor": name, "factor": rng.uniform(-2, 2)}
    if kind == "scale_rows":
        rows = rng.sample(range(6), 3)
        return {"op": kind, "tensor": name, "rows": rows, "factors": [rng.uniform(-2, 2) for _ in rows]}
    if kind == "orth":
        axis = rng.randrange(2)
        ref = artifacts.add(Tensor("F32", ((6, 8)[axis],), struct.pack(f"<{(6, 8)[axis]}f", *(
            rng.gauss(0, 1) for _ in range((6, 8)[axis])))))
        return {"op": kind, "tensor": name, "direction": ref, "strength": rng.uniform(0, 1), "axis": axis}
    if kind == "delta":
        ref = artifacts.add(Tensor("F32", (6, 8), struct.pack("<48f", *(rng.gauss(0, 1) for _ in range(48)))))
        return {"op": kind, "tensor": name, "delta": ref, "strength": rng.uniform(-1, 1)}
    unit_kind, count = rng.choice([("neurons", 8), ("heads", 4), ("rows", 6), ("experts", 3)])
    return {"op": kind, "kind": unit_kind, "layer": layer, "ids": rng.sample(range(count), 2)}


class Formats(unittest.TestCase):
    def test_difference_and_norm_match_the_plain_sums(self):
        rng = random.Random(4)
        for dtype in dtypes.FLOATS:
            with self.subTest(dtype=dtype):
                old = [rng.gauss(0, 3) for _ in range(400)] + [0.0, -0.0]
                new = [rng.gauss(0, 3) if rng.random() < 0.2 else v for v in old[:-1]] + [0.0]   # -0 to 0 counts
                a, b = dtypes.encode(dtype, old), dtypes.encode(dtype, new)
                size, x, y = dtypes.SIZES[dtype], dtypes.decode(dtype, a), dtypes.decode(dtype, b)
                count, distance = dtypes.difference(dtype, a, b)
                self.assertEqual(count, sum(a[i:i + size] != b[i:i + size] for i in range(0, len(a), size)))
                self.assertAlmostEqual(distance, math.dist(x, y), places=12)
                self.assertAlmostEqual(dtypes.norm(dtype, a), math.hypot(*x), places=9)
                self.assertEqual(dtypes.difference(dtype, a, a), (0, 0.0))

    def test_columns_can_be_read_and_replaced(self):
        data = dtypes.encode("BF16", range(12))   # three rows of four
        changed = dtypes.set_columns("BF16", 4, data, {1: [50, 60, 70]})
        self.assertEqual(list(dtypes.decode("BF16", changed)), [0, 50, 2, 3, 4, 60, 6, 7, 8, 70, 10, 11])
        self.assertEqual(list(dtypes.column("BF16", 4, changed, 1)), [50, 60, 70])

    def test_every_16_bit_pattern_survives_a_round_trip(self):
        for dtype in ("BF16", "F16"):
            patterns = [struct.pack("<H", i) for i in range(65536)]
            finite = b"".join(p for p in patterns if math.isfinite(dtypes.decode(dtype, p)[0]))
            self.assertEqual(dtypes.encode(dtype, dtypes.decode(dtype, finite)), finite)

    def test_bf16_rounds_to_the_nearest_value_and_ties_to_even(self):
        rng = random.Random(1)
        for _ in range(20000):
            bits = rng.randrange(0x7F7F)
            low, high = (dtypes.decode("BF16", struct.pack("<H", b))[0] for b in (bits, bits + 1))
            middle = (low + high) / 2   # exact in a double
            x = rng.choice([middle, math.nextafter(middle, 0), math.nextafter(middle, math.inf), rng.uniform(low, high)])
            got = struct.unpack("<H", dtypes.encode("BF16", [x]))[0]
            below, above = Fraction(x) - Fraction(low), Fraction(high) - Fraction(x)
            want = bits if below < above else bits + 1 if above < below else bits + (bits & 1)
            self.assertEqual(got, want, x.hex())
            self.assertEqual(struct.unpack("<H", dtypes.encode("BF16", [-x]))[0], want | 0x8000)

    def test_both_counts_of_changed_elements_agree(self):
        rng = random.Random(5)
        for dtype, size in dtypes.FLOATS.items():
            a = rng.randbytes(size * 300)
            b = b"".join(rng.choice([a[i:i + size], a[i:i + size - 1] + bytes([a[i + size - 1] ^ 128]),
                                     bytes([a[i] ^ 1]) + a[i + 1:i + size]]) for i in range(0, len(a), size))
            want = sum(a[i:i + size] != b[i:i + size] for i in range(0, len(a), size))
            self.assertEqual(dtypes.count_changed(dtype, a, b), want)

    def test_values_that_do_not_fit_are_refused(self):
        for dtype, value in (("BF16", 3.4e38), ("F32", 1e39), ("F16", 7e4), ("F64", math.inf), ("BF16", math.nan)):
            with self.assertRaises(OverflowError):
                dtypes.encode(dtype, [value])


class Files(unittest.TestCase):
    def test_a_git_lfs_placeholder_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "model.safetensors"
            file.write_text(f"version https://git-lfs.github.com/spec/v1\noid sha256:{'a' * 64}\nsize 485100000\n")
            with self.assertRaisesRegex(CheckpointError, "Git LFS placeholder"):
                checkpoint.load(folder)

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "model.safetensors"

    def write(self, header, body=b""):
        raw = header if isinstance(header, bytes) else json.dumps(header).encode()
        self.path.write_bytes(len(raw).to_bytes(8, "little") + raw + body)

    def test_round_trip_and_split_files(self):
        w = random_weights(random.Random(2))
        checkpoint.save(w, self.path)
        self.assertEqual(checkpoint.load(self.path).state_hash, w.state_hash)
        names = list(w)
        self.path.unlink()
        checkpoint.save({n: w[n] for n in names[:4]}, self.path.with_name("a.safetensors"))
        checkpoint.save({n: w[n] for n in names[4:]}, self.path.with_name("b.safetensors"))
        self.assertEqual(checkpoint.load(self.folder.name).state_hash, w.state_hash)

    def test_damaged_files_are_refused(self):
        entry = {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}
        cases = {
            "gap": ({"a": {**entry, "data_offsets": [4, 12]}}, bytes(12)),
            "overlap": ({"a": entry, "b": {**entry, "data_offsets": [4, 12]}}, bytes(12)),
            "past the end": ({"a": entry}, bytes(4)),
            "spare bytes": ({"a": entry}, bytes(12)),
            "wrong size": ({"a": {**entry, "shape": [3]}}, bytes(8)),
            "negative shape": ({"a": {**entry, "shape": [-1, -2]}}, bytes(8)),
            "quantized": ({"a": {"dtype": "I8", "shape": [8], "data_offsets": [0, 8]}}, bytes(8)),
            "same name twice": (b'{"a":%s,"a":%s}' % ((json.dumps(entry).encode(),) * 2), bytes(8)),
            "not json": (b"{oops", b""),
        }
        for label, (header, body) in cases.items():
            with self.subTest(label), self.assertRaises(CheckpointError):
                self.write(header, body)
                checkpoint.load(self.path)
        self.path.write_bytes((1 << 60).to_bytes(8, "little"))
        with self.assertRaises(CheckpointError):
            checkpoint.load(self.path)

    def test_quantized_config_is_refused(self):
        checkpoint.save(random_weights(random.Random(3)), self.path)
        self.path.with_name("config.json").write_text('{"quantization_config": {"bits": 4}}')
        with self.assertRaises(CheckpointError):
            checkpoint.load(self.folder.name)


class Undo(unittest.TestCase):
    def test_random_edit_stacks_revert_bit_for_bit(self):
        for dtype in dtypes.FLOATS:
            for seed in range(40):
                rng = random.Random(f"{dtype}{seed}")
                base = random_weights(rng, dtype)
                raw = {n: bytes(t.data) for n, t in base.items()}
                bench = Workbench(base, UNITS)
                history = []
                for _ in range(rng.randrange(1, 6)):
                    history.append({n: bytes(t.data) for n, t in bench.current.items()})
                    bench.apply([random_op(rng, bench.artifacts) for _ in range(rng.randrange(1, 4))])
                while history:
                    proof = bench.revert()
                    self.assertEqual({n: bytes(t.data) for n, t in bench.current.items()}, history.pop())
                    self.assertEqual(proof["state_hash"], bench.current.rehash())
                self.assertEqual({n: bytes(t.data) for n, t in bench.current.items()}, raw)

    def test_revert_notices_if_the_original_bytes_changed(self):
        w = random_weights(random.Random(4))
        backing = bytearray(w["embed"].data)
        bench = Workbench(w.replace({"embed": Tensor("BF16", (5, 6), memoryview(backing))}), UNITS)
        bench.apply([{"op": "scale", "tensor": "layers.0.down", "factor": 0.5}])
        backing[3] ^= 1   # one bit, in a tensor the edit never touched
        with self.assertRaises(EditError):
            bench.revert()

    def test_nothing_to_revert(self):
        with self.assertRaises(Refused):
            Workbench(random_weights(random.Random(5))).revert()

    def test_same_ops_rebuild_the_same_bytes_from_disk(self):
        rng = random.Random(6)
        with tempfile.TemporaryDirectory() as folder:
            store = Artifacts(folder)
            base = random_weights(rng)
            ops = [random_op(rng, store) for _ in range(12)]
            first = edits.build(base, ops, UNITS, store)
            again = edits.build(base, json.loads(json.dumps(ops)), UNITS, Artifacts(folder))
            self.assertEqual(first.rehash(), again.rehash())
            self.assertNotEqual(first.state_hash, base.state_hash)


class Ops(unittest.TestCase):
    def setUp(self):
        self.w = Weights({"layers.0.down": Tensor("F64", (2, 4), struct.pack("<8d", *range(1, 9))),
                          "norm": Tensor("F64", (2,), struct.pack("<2d", 1, 1)), "ids": Tensor("I64", (1,), bytes(8))})
        self.store = Artifacts()

    def run_op(self, **op):
        return list(edits.build(self.w, [op], UNITS, self.store)["layers.0.down"].values())

    def test_known_answers(self):
        name = "layers.0.down"
        self.assertEqual(self.run_op(op="scale", tensor=name, factor=2), [2, 4, 6, 8, 10, 12, 14, 16])
        self.assertEqual(self.run_op(op="scale_rows", tensor=name, rows=[1], factors=[0]), [1, 2, 3, 4, 0, 0, 0, 0])
        self.assertEqual(self.run_op(op="mask_units", kind="neurons", layer=0, ids=[2, 0]), [0, 2, 0, 4, 0, 6, 0, 8])
        self.assertEqual(self.run_op(op="mask_units", kind="rows", layer=0, ids=[0]), [0, 0, 0, 0, 5, 6, 7, 8])
        up = self.store.add(Tensor("F64", (2,), struct.pack("<2d", 0, 3)))
        self.assertEqual(self.run_op(op="orth", tensor=name, direction=up), [1, 2, 3, 4, 0, 0, 0, 0])
        self.assertEqual(self.run_op(op="orth", tensor=name, direction=up, strength=0.5), [1, 2, 3, 4, 2.5, 3, 3.5, 4])
        side = self.store.add(Tensor("F64", (4,), struct.pack("<4d", 1, 0, 0, 0)))
        self.assertEqual(self.run_op(op="orth", tensor=name, direction=side, axis=1), [0, 2, 3, 4, 0, 6, 7, 8])
        ones = self.store.add(Tensor("F64", (2, 4), struct.pack("<8d", *[1] * 8)))
        self.assertEqual(self.run_op(op="delta", tensor=name, delta=ones, strength=-1), [0, 1, 2, 3, 4, 5, 6, 7])
        was = "sha256:" + self.w[name].digest
        self.assertEqual(self.run_op(op="replace", tensor=name, before=was, value=ones), [1] * 8)

    def test_each_bad_edit_fails_the_check_that_names_it(self):
        name = "layers.0.down"
        short = self.store.add(Tensor("F64", (3,), struct.pack("<3d", 1, 1, 1)))
        zero = self.store.add(Tensor("F64", (2,), bytes(16)))
        new, was = self.store.add(Tensor("F64", (2, 4), bytes(64))), "sha256:" + self.w[name].digest
        cases = [
            ("schema", {"op": "explode"}), ("schema", {"op": "scale", "tensor": name}),
            ("schema", {"op": "scale", "tensor": name, "factor": math.nan}),
            ("schema", {"op": "scale", "tensor": name, "factor": True}),
            ("schema", {"op": "scale", "tensor": name, "factor": 10 ** 400}),
            ("schema", {"op": "scale", "tensor": name, "factor": 1, "force": True}),
            ("schema", {"op": "mask_units", "kind": "neurons", "layer": 0, "ids": [1, 1]}),
            ("schema", {"op": "mask_units", "kind": "neurons", "layer": 0, "ids": [-1]}),
            ("schema", {"op": "scale_rows", "tensor": name, "rows": [0, 1], "factors": [1]}),
            ("names", {"op": "scale", "tensor": "nope", "factor": 1}),
            ("names", {"op": "mask_units", "kind": "neurons", "layer": 9, "ids": [0]}),
            ("units", {"op": "mask_units", "kind": "wings", "layer": 0, "ids": [0]}),
            ("units", {"op": "mask_units", "kind": "neurons", "layer": 0, "ids": [4]}),
            ("dtype", {"op": "scale", "tensor": "ids", "factor": 2}),
            ("shapes", {"op": "scale_rows", "tensor": name, "rows": [2], "factors": [1]}),
            ("shapes", {"op": "scale_rows", "tensor": "norm", "rows": [0], "factors": [1]}),
            ("shapes", {"op": "orth", "tensor": name, "direction": short}),
            ("finite", {"op": "orth", "tensor": name, "direction": zero}),
            ("finite", {"op": "scale", "tensor": name, "factor": 1.7e308}),
            ("artifacts", {"op": "delta", "tensor": name, "delta": "sha256:../../etc/passwd"}),
            ("schema", {"op": "replace", "tensor": name, "value": zero}),
            ("shapes", {"op": "replace", "tensor": name, "before": was, "value": short}),
            ("before", {"op": "replace", "tensor": name, "before": zero, "value": new}),
            ("artifacts", {"op": "replace", "tensor": name, "before": was, "value": "sha256:" + "0" * 64}),
            ("no_op", {"op": "scale", "tensor": name, "factor": 1}),
            ("protected", {"op": "scale", "tensor": "norm", "factor": 2}),
            ("change_cap", {"op": "scale", "tensor": name, "factor": 2}),
        ]
        for want, op in cases:
            with self.subTest(op=op):
                report, _ = edits.check(self.w, [op], UNITS, self.store, ["norm*"], 0.5)
                self.assertFalse(report["ok"])
                self.assertEqual(report["failed"], [want])

    def test_a_good_edit_passes_and_reports_how_far_it_moved(self):
        op = {"op": "mask_units", "kind": "neurons", "layer": 0, "ids": [0]}
        report, edited = edits.check(self.w, [op], UNITS, self.store, ["norm*"], 0.2)
        self.assertTrue(report["ok"])
        self.assertEqual(report["changed_fraction"], 2 / 10)
        self.assertEqual(report["state_hash"], edited.state_hash)
        self.assertAlmostEqual(report["moved"]["layers.0.down"]["relative_distance"], math.sqrt(26 / 204))


if __name__ == "__main__":
    unittest.main()
