"""Edits as data: check them, apply them, and undo them bit for bit.

An edit is a list of ops. Ops refer to directions and deltas by content hash, so base weights plus the op list always
rebuild the same model. No op changes a tensor's shape or number format.
"""

import math
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from operator import mul
from pathlib import Path

from . import canonical, checkpoint, dtypes
from .checkpoint import Tensor, Weights
from .errors import EditError, Refused

OPS = {   # op: (required keys, optional keys)
    "scale": ({"tensor", "factor"}, set()),
    "scale_rows": ({"tensor", "rows", "factors"}, set()),
    "orth": ({"tensor", "direction"}, {"strength", "axis", "keep_norms"}),
    "delta": ({"tensor", "delta"}, {"strength"}),
    "mask_units": ({"kind", "layer", "ids"}, set()),
    "replace": ({"tensor", "before", "value"}, set()),   # made by healing: a whole tensor, by content hash
}


@dataclass(frozen=True)
class UnitRule:
    """Where a kind of unit writes its output.

    `tensor` is a name with {layer} and, when each unit has its own tensor, {unit}. `axis` says which axis indexes
    units (None when the unit owns the whole tensor) and `block` how many consecutive entries belong to one unit.
    """
    tensor: str
    axis: int | None = 1
    block: int = 1


class Artifacts:
    """Directions and deltas stored by content hash, in memory and optionally in a folder."""

    def __init__(self, folder: str | Path | None = None):
        self.folder = Path(folder) if folder else None
        self._held: dict[str, Tensor] = {}

    def add(self, tensor: Tensor) -> str:
        ref = "sha256:" + tensor.digest
        if self.folder:   # read back from the file when needed, so a healed model is not held in memory
            self.folder.mkdir(parents=True, exist_ok=True)
            checkpoint.save({"value": tensor}, self._path(ref))
        else:
            self._held[ref] = tensor
        return ref

    def get(self, ref: str) -> Tensor:
        if ref not in self._held:
            if not self.folder or not _is_ref(ref) or not self._path(ref).exists():
                raise EditError("artifacts", f"no direction or delta with id {ref}")
            tensor = checkpoint.load(self._path(ref))["value"]
            if "sha256:" + tensor.digest != ref:
                raise EditError("artifacts", f"the stored file for {ref} was changed")
            self._held[ref] = tensor
        return self._held[ref]

    def _path(self, ref: str) -> Path:
        return self.folder / f"{ref.removeprefix('sha256:')}.safetensors"


def edit_id(ops: Sequence[Mapping]) -> str:
    """The same ops always get the same id."""
    return "e-" + canonical.digest(list(ops))[:12]


def build(weights: Weights, ops: Sequence[Mapping], units: Mapping[str, UnitRule], artifacts: Artifacts) -> Weights:
    """The edited weights. The input is not changed."""
    if not isinstance(ops, (list, tuple)) or not ops:
        raise EditError("schema", "an edit needs a list of at least one op")
    for op in ops:
        weights = weights.replace(_apply(weights, op, units, artifacts))
    return weights


def targets(weights: Weights, op: Mapping, units: Mapping[str, UnitRule]) -> list[str]:
    """Names of the tensors an op would change."""
    _check_schema(op)
    if op["op"] != "mask_units":
        names = [op["tensor"]]
    else:
        rule = units.get(op["kind"])
        if rule is None:
            raise EditError("units", f"this model has no rule for units of kind {op['kind']!r}")
        names = list(dict.fromkeys(rule.tensor.format(layer=op["layer"], unit=u) for u in op["ids"]))
    for name in names:
        if name not in weights:
            raise EditError("names", f"no tensor named {name}")
        if weights[name].dtype not in dtypes.FLOATS:
            raise EditError("dtype", f"{name} holds {weights[name].dtype}, which cannot be edited")
    return names


def check(weights: Weights, ops: Sequence[Mapping], units: Mapping[str, UnitRule], artifacts: Artifacts,
          protected: Sequence[str] = (), changed_fraction_cap: float = 1.0) -> tuple[dict, Weights | None]:
    """Report every check by name. Returns the report, and the edited weights when they could be built."""
    checks: list[dict] = []
    report = {"checks": checks, "ok": False, "failed": [], "state_hash": None, "changed_fraction": None, "moved": {}}

    def note(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    edited = None
    try:
        edited = build(weights, ops, units, artifacts)
        touched = sorted({name for op in ops for name in targets(weights, op, units)})
        note("buildable", True)
    except EditError as error:
        note(error.check, False, str(error))
        report["failed"] = [error.check]
        return report, None
    shielded = [n for n in touched if any(fnmatchcase(n, pattern) for pattern in protected)]
    note("protected", not shielded, ", ".join(shielded))
    whole = {op["tensor"] for op in ops if op["op"] == "replace"}   # healing moves most of a model, so only count
    touched = [name for name in touched if name not in whole]
    changed = 0
    for name in sorted(whole):
        count = dtypes.count_changed(weights[name].dtype, bytes(weights[name].data), bytes(edited[name].data))
        report["moved"][name] = {"changed": count, "relative_distance": None}
        changed += count
    for name in touched:
        old, new = weights[name], edited[name]
        count, distance = dtypes.difference(old.dtype, bytes(old.data), bytes(new.data))
        changed += count
        report["moved"][name] = {"changed": count, "relative_distance": distance / old.norm if old.norm else None}
    fraction = changed / weights.parameters
    note("no_op", changed > 0, "" if changed else "the edit changes nothing")
    note("change_cap", fraction <= changed_fraction_cap, f"{fraction:.6g} of weights, cap {changed_fraction_cap:g}")
    report["changed_fraction"] = fraction
    report["state_hash"] = edited.state_hash
    report["failed"] = [c["check"] for c in checks if not c["ok"]]
    report["ok"] = not report["failed"]
    return report, edited


@dataclass
class _Applied:
    edit: str
    before: Weights
    before_hash: str


@dataclass
class Workbench:
    """A working copy that edits stack onto. Undo is proven by hashing every byte again, not assumed."""
    base: Weights
    units: Mapping[str, UnitRule] = field(default_factory=dict)
    artifacts: Artifacts = field(default_factory=Artifacts)

    def __post_init__(self):
        self.current = self.base
        self._stack: list[_Applied] = []

    @property
    def applied(self) -> list[str]:
        return [a.edit for a in self._stack]

    def apply(self, ops: Sequence[Mapping]) -> str:
        edited = build(self.current, ops, self.units, self.artifacts)
        name = edit_id(ops)
        self._stack.append(_Applied(name, self.current, self.current.state_hash))
        self.current = edited
        return name

    def revert(self) -> dict:
        """Undo the last edit and return the proof."""
        if not self._stack:
            raise Refused("revert", "No edit is applied.")
        last = self._stack[-1]
        found = last.before.rehash()
        if found != last.before_hash:
            raise EditError("revert", f"weights before {last.edit} hashed {last.before_hash}, now {found}")
        self._stack.pop()
        self.current = last.before
        return {"edit": last.edit, "state_hash": found, "tensors_verified": len(last.before)}


def _apply(weights: Weights, op: Mapping, units: Mapping[str, UnitRule], artifacts: Artifacts) -> dict[str, Tensor]:
    names = targets(weights, op, units)
    if op["op"] == "mask_units":
        rule, out = units[op["kind"]], {}
        for name in names:
            mine = [u for u in op["ids"] if rule.tensor.format(layer=op["layer"], unit=u) == name]
            out[name] = _mask(name, weights[name], rule, mine)
        return out
    name = names[0]
    old = weights[name]
    if op["op"] == "replace":
        new = artifacts.get(op["value"])
        if (new.dtype, new.shape) != (old.dtype, old.shape):
            raise EditError("shapes", f"{new.dtype} {list(new.shape)} does not fit {name}, {old.dtype} {list(old.shape)}")
        if old.digest != op["before"].removeprefix("sha256:"):
            raise EditError("before", f"{name} is not the tensor this replacement was made from")
        return {name: new}
    values = old.values()
    if op["op"] == "scale":
        factor = op["factor"]
        values = [v * factor for v in values]
    elif op["op"] == "scale_rows":
        _need_matrix(name, old)
        rows, width = old.shape
        if max(op["rows"]) >= rows:
            raise EditError("shapes", f"{name} has {rows} rows")
        for row, factor in zip(op["rows"], op["factors"]):
            for i in range(row * width, (row + 1) * width):
                values[i] *= factor
    elif op["op"] == "orth":
        _orthogonalize(name, old, values, artifacts.get(op["direction"]), op.get("strength", 1.0), op.get("axis", 0),
                       op.get("keep_norms", False))
    elif op["op"] == "delta":
        delta = artifacts.get(op["delta"])
        if delta.shape != old.shape:
            raise EditError("shapes", f"delta {list(delta.shape)} does not fit {name} {list(old.shape)}")
        strength = op.get("strength", 1.0)
        values = [v + strength * d for v, d in zip(values, delta.values())]
    try:
        return {name: Tensor(old.dtype, old.shape, dtypes.encode(old.dtype, values))}
    except OverflowError as error:
        raise EditError("finite", f"{name}: {error}") from error


def _orthogonalize(name: str, old: Tensor, values, direction: Tensor, strength: float, axis: int, keep_norms: bool) -> None:
    """Remove `strength` of the direction. Axis 0 is the output side of a [out, in] matrix.

    With `keep_norms` the direction is removed from the matrix with its rows scaled to length one, and every row then
    gets its old length back (Lai 2025, "Norm-Preserving Biprojected Abliteration").
    """
    _need_matrix(name, old)
    rows, width = old.shape
    if direction.shape != (old.shape[axis],):
        raise EditError("shapes", f"direction {list(direction.shape)} does not fit axis {axis} of {name}")
    d = direction.values()
    norm = math.hypot(*d)
    if not norm or not math.isfinite(norm):
        raise EditError("finite", "the direction has no usable length")
    d = [x / norm for x in d]
    if axis == 0:
        norms = [math.hypot(*values[r * width:(r + 1) * width]) for r in range(rows)] if keep_norms else [1.0] * rows
        reads = [x / n if n else 0.0 for x, n in zip(d, norms)]
        amounts = [strength * math.fsum(map(mul, reads, values[col::width])) for col in range(width)]
        for r, (x, norm) in enumerate(zip(d, norms)):
            part, writes = slice(r * width, (r + 1) * width), x * norm
            row = [v - a * writes for v, a in zip(values[part], amounts)]
            if keep_norms and (now := math.hypot(*row)):
                row = [v * (norm / now) for v in row]
            values[part] = array("d", row)
    else:
        for r in range(0, rows * width, width):
            amount = strength * math.fsum(d[c] * values[r + c] for c in range(width))
            for c in range(width):
                values[r + c] -= amount * d[c]


def _mask(name: str, old: Tensor, rule: UnitRule, ids: Sequence[int]) -> Tensor:
    """Zero what the units write. Works on bytes, so nothing else in the tensor is touched."""
    data, width = bytearray(old.data), dtypes.SIZES[old.dtype]
    if rule.axis is None:
        return Tensor(old.dtype, old.shape, bytes(len(data)))
    _need_matrix(name, old)
    rows, cols = old.shape
    if (max(ids) + 1) * rule.block > old.shape[rule.axis]:
        raise EditError("units", f"{name} holds {old.shape[rule.axis] // rule.block} units")
    for unit in ids:
        if rule.axis == 0:
            start, length = unit * rule.block * cols * width, rule.block * cols * width
            data[start:start + length] = bytes(length)
        else:
            length = rule.block * width
            for row in range(rows):
                start = (row * cols + unit * rule.block) * width
                data[start:start + length] = bytes(length)
    return Tensor(old.dtype, old.shape, bytes(data))


def _need_matrix(name: str, tensor: Tensor) -> None:
    if len(tensor.shape) != 2:
        raise EditError("shapes", f"{name} has shape {list(tensor.shape)}; this op needs a matrix")


def _check_schema(op: Mapping) -> None:
    def fail(message: str):
        raise EditError("schema", message)

    if not isinstance(op, Mapping) or op.get("op") not in OPS:
        fail(f"unknown op in {op!r}")
    required, optional = OPS[op["op"]]
    keys = set(op) - {"op"}
    if not required <= keys or not keys <= required | optional:
        fail(f"{op['op']} takes {sorted(required)} and optionally {sorted(optional)}, got {sorted(keys)}")
    for key in keys & {"tensor", "kind", "direction", "delta", "before", "value"}:
        if not isinstance(op[key], str):
            fail(f"{key} must be text")
    for key in keys & {"factor", "strength"}:
        if not _is_number(op[key]):
            fail(f"{key} must be a finite number")
    if op.get("axis", 0) not in (0, 1) or isinstance(op.get("axis", 0), bool):
        fail("axis must be 0 or 1")
    if not isinstance(op.get("keep_norms", False), bool) or op.get("keep_norms") and op.get("axis", 0) != 0:
        fail("keep_norms must be true or false, and needs axis 0")
    if "layer" in keys and not _is_index(op["layer"]):
        fail("layer must be a whole number, zero or more")
    for key in keys & {"ids", "rows"}:
        value = op[key]
        if not isinstance(value, (list, tuple)) or not value or not all(map(_is_index, value)):
            fail(f"{key} must be a list of whole numbers, zero or more")
        if len(set(value)) != len(value):
            fail(f"{key} repeats an entry")
    if op["op"] == "scale_rows":
        factors = op["factors"]
        if not isinstance(factors, (list, tuple)) or len(factors) != len(op["rows"]) or \
                not all(map(_is_number, factors)):
            fail("factors must hold one finite number per row")


def _is_number(x) -> bool:
    try:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    except OverflowError:   # a whole number too large for a float
        return False


def _is_index(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def _is_ref(ref: str) -> bool:
    text = ref.removeprefix("sha256:")
    return ref != text and len(text) == 64 and set(text) <= set("0123456789abcdef")
