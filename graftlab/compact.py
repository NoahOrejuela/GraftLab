"""Make a mixture-of-experts model smaller by leaving out the experts a kind of work uses least.

This works on a GGUF file, so it needs no installs and no graphics card. Nothing is trained or rounded again: every
weight that stays is copied byte for byte. The pieces that are left out cannot be rebuilt from the new file, so undoing it
means going back to the original.

How much an expert contributes is measured elsewhere (`tools/expert-probe`) as REAP does it (arXiv:2510.13999): the router's
weight times the size of the expert's output, added up over the tokens of a kind of text.
"""

import math
import struct
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from .errors import GraftLabError

PLAIN = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
TEXT, LIST, UINT32, BLOCK = 8, 9, 4, 1 << 24
# GGML tensor types: numbers in a block, and the block's bytes
SIZES = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84),
         11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98),
         19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2),
         26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17)}
Scores = Mapping[str, Mapping[int, Sequence[float]]]   # kind of text -> layer -> one number per expert


class Gguf:
    """The header of a GGUF file: its settings and where each tensor is."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with self.path.open("rb") as file:
            self._file = file
            if file.read(4) != b"GGUF" or self._one("I") != 3:
                raise GraftLabError(f"{self.path.name} is not a GGUF version 3 file")
            tensors, settings = self._one("Q"), self._one("Q")
            self.settings, self.places = {}, {}   # places: where a setting's value starts in the file
            for _ in range(settings):
                name = self._text()
                kind = self._one("I")
                self.places[name] = kind, file.tell()
                self.settings[name] = self._value(kind)
            self.settings_end = file.tell()
            self.tensors = []
            for _ in range(tensors):
                name = self._text()
                shape = [self._one("Q") for _ in range(self._one("I"))]
                self.tensors.append({"name": name, "shape": shape, "type": self._one("I"), "offset": self._one("Q")})
            self.align = self.settings.get("general.alignment", 32)
            self.start = _up(file.tell(), self.align)
        del self._file
        for tensor in self.tensors:
            if tensor["type"] not in SIZES:
                raise GraftLabError(f"{tensor['name']} has a number format GraftLab does not know ({tensor['type']})")
            numbers, size = SIZES[tensor["type"]]
            tensor["size"] = math.prod(tensor["shape"]) // numbers * size
        if any(self.start + t["offset"] + t["size"] > self.path.stat().st_size for t in self.tensors):
            raise GraftLabError(f"{self.path.name} is cut short")

    def _one(self, code: str):
        size = struct.calcsize("<" + code)
        data = self._file.read(size)
        if len(data) < size:
            raise GraftLabError(f"{self.path.name} ends inside its header")
        return struct.unpack("<" + code, data)[0]

    def _text(self) -> str:
        return self._file.read(self._one("Q")).decode("utf-8", "replace")

    def _value(self, kind: int):
        if kind == TEXT:
            return self._text()
        if kind == LIST:
            inner = self._one("I")
            return [self._value(inner) for _ in range(self._one("Q"))]
        if kind not in PLAIN:
            raise GraftLabError(f"{self.path.name} has a setting of unknown type {kind}")
        return self._one(PLAIN[kind])


def read_scores(*files: str | Path) -> dict[str, dict[int, list[float]]]:
    """Scores written by expert-probe: kind, layer, then `score:tokens` per expert. Files are added together."""
    scores: dict[str, dict[int, list[float]]] = {}
    for file in files:
        for line in Path(file).read_text(encoding="utf-8").splitlines():
            kind, layer, *cells = line.split("\t")
            row = [float(cell.split(":")[0]) for cell in cells]
            old = scores.setdefault(kind, {}).get(int(layer), [0.0] * len(row))
            scores[kind][int(layer)] = [a + b for a, b in zip(old, row, strict=True)]
    return scores


def choose(scores: Scores, weights: Mapping[str, float], keep: int, protect: Mapping[str, float] | None = None,
           ) -> dict[int, list[int]]:
    """The experts to keep in each layer.

    Each kind of text counts by its weight, whatever its length, because scores become shares of a layer's work first. A
    kind in `protect` is served before the rest: its busiest experts stay until they carry that share of its work.
    """
    protect = protect or {}
    unknown = (set(weights) | set(protect)) - set(scores)
    if unknown:
        raise GraftLabError(f"no scores for {', '.join(sorted(unknown))}")
    layers = {layer for kind in scores.values() for layer in kind}
    kept = {}
    for layer in sorted(layers):
        shares = {kind: _shares(scores[kind][layer]) for kind in {*weights, *protect}}
        count = len(next(iter(shares.values())))
        if not 0 < keep <= count:
            raise GraftLabError(f"cannot keep {keep} of {count} experts")
        total = [sum(w * shares[kind][e] for kind, w in weights.items()) for e in range(count)]
        first: set[int] = set()
        for kind, share in protect.items():
            carried = 0.0
            for e in sorted(range(count), key=lambda e: -shares[kind][e]):
                if carried >= share:
                    break
                first.add(e)
                carried += shares[kind][e]
        if len(first) > keep:
            raise GraftLabError(f"layer {layer} needs {len(first)} experts for the protected kinds alone, more than {keep}")
        rest = sorted(set(range(count)) - first, key=lambda e: (-total[e], e))
        kept[layer] = sorted(first | set(rest[:keep - len(first)]))
    return kept


def carried(scores: Scores, kept: Mapping[int, Sequence[int]]) -> dict[str, float]:
    """The share of each kind's work that the kept experts did, averaged over layers."""
    return {kind: math.fsum(sum(_shares(rows[layer])[e] for e in kept[layer]) for layer in rows) / len(rows)
            for kind, rows in scores.items()}


def compact(source: str | Path, target: str | Path, kept: Mapping[int, Sequence[int]],
            tell: Callable[[str], None] = lambda line: None) -> dict:
    """Write a copy of the model that holds only the kept experts, and check every expert that was copied.

    A layer that is not in `kept`, such as a drafting layer the scores do not cover, keeps the experts of the last layer
    that is: the format has one expert count for the whole file.
    """
    gguf, target = Gguf(source), Path(target)
    if target.exists():
        raise GraftLabError(f"{target} is already there")
    setting = f"{gguf.settings.get('general.architecture')}.expert_count"
    count, sizes = gguf.settings.get(setting), {len(set(ids)) for ids in kept.values()}
    if not count or gguf.places[setting][0] != UINT32:
        raise GraftLabError(f"{gguf.path.name} has no experts to choose from")
    if len(sizes) != 1 or any(len(set(ids)) != len(ids) or not all(0 <= e < count for e in ids) for ids in kept.values()):
        raise GraftLabError("every layer must keep the same number of different experts")
    keep = sizes.pop()
    used = gguf.settings.get(f"{gguf.settings['general.architecture']}.expert_used_count", 1)
    if keep < used:
        raise GraftLabError(f"the model uses {used} experts at a time, so it cannot keep {keep}")
    last, plans, offset, uncovered = kept[max(kept)], [], 0, set()
    for tensor in gguf.tensors:
        parts, shape = [(tensor["offset"], tensor["size"])], list(tensor["shape"])
        if per_expert(tensor["name"]):
            if shape[-1] != count:
                raise GraftLabError(f"{tensor['name']} has {shape[-1]} experts, not {count}")
            layer = int(tensor["name"].split(".")[1])
            if layer not in kept:
                uncovered.add(layer)
            size = tensor["size"] // count
            parts = [(tensor["offset"] + e * size, size) for e in sorted(kept.get(layer, last))]
            shape[-1] = keep
        offset = _up(offset, gguf.align)
        plans.append((tensor | {"shape": shape}, parts, offset))
        offset += sum(size for _, size in parts)
    if not any(per_expert(t["name"]) for t in gguf.tensors):
        raise GraftLabError(f"{gguf.path.name} has no expert tensors; is it the first file of the model?")
    with gguf.path.open("rb") as old, target.open("xb") as new:
        head = bytearray(old.read(gguf.settings_end))
        struct.pack_into("<I", head, gguf.places[setting][1], keep)
        new.write(head)
        for tensor, _, place in plans:
            name = tensor["name"].encode()
            new.write(struct.pack("<Q", len(name)) + name + struct.pack("<I", len(tensor["shape"])))
            new.write(struct.pack(f"<{len(tensor['shape'])}QIQ", *tensor["shape"], tensor["type"], place))
        start = _up(new.tell(), gguf.align)
        for tensor, parts, place in plans:
            new.write(bytes(start + place - new.tell()))
            for where, size in parts:
                old.seek(gguf.start + where)
                _copy(old, new, size)
        new.write(bytes(_up(new.tell(), gguf.align) - new.tell()))
        tell(f"wrote {target.name}, {target.stat().st_size / 1e9:.2f} GB")
    _check(gguf, target, plans, keep)
    return {"experts_before": count, "experts_after": keep, "bytes_before": gguf.path.stat().st_size,
            "bytes_after": target.stat().st_size, "layers_without_scores": sorted(uncovered)}


def per_expert(name: str) -> bool:
    """Whether a tensor's last dimension counts experts: their weights, or the router's rows."""
    return "_exps." in name or name.endswith((".ffn_gate_inp.weight", ".ffn_gate_inp.bias", ".exp_probs_b.bias"))


def _check(gguf: Gguf, target: Path, plans: list, keep: int) -> None:
    made = Gguf(target)
    with gguf.path.open("rb") as old, target.open("rb") as new:
        for tensor, (before, parts, place) in zip(made.tensors, plans, strict=True):
            if (tensor["name"], tensor["shape"], tensor["offset"]) != (before["name"], before["shape"], place):
                raise GraftLabError(f"{tensor['name']} is not where it should be in {target.name}")
            new.seek(made.start + place)
            for where, size in parts:
                old.seek(gguf.start + where)
                while size:
                    piece = min(size, BLOCK)
                    if old.read(piece) != new.read(piece):
                        raise GraftLabError(f"{tensor['name']} was not copied exactly")
                    size -= piece
    if made.settings != gguf.settings | {f"{gguf.settings['general.architecture']}.expert_count": keep}:
        raise GraftLabError(f"the settings of {target.name} differ in more than the expert count")


def _shares(row: Sequence[float]) -> list[float]:
    total = math.fsum(row)
    return [x / total for x in row] if total else [0.0] * len(row)


def _copy(old, new, size: int) -> None:
    while size:
        piece = old.read(min(size, BLOCK))
        if not piece:
            raise GraftLabError("the model file ends early")
        new.write(piece)
        size -= len(piece)


def _up(number: int, align: int) -> int:
    return (number + align - 1) // align * align
