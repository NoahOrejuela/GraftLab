"""Read and write safetensors files, and name a set of weights by its hash.

The format is an 8-byte header length, a JSON header and raw tensor bytes, so it needs no library. Weights are held as
immutable values: an edit makes new tensors and never writes to old ones.
"""

import hashlib
import json
import mmap
import os
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from math import prod
from pathlib import Path

from . import canonical, dtypes
from .errors import CheckpointError

MAX_HEADER = 100_000_000
POINTER = b"version https://git-lfs.github.com/spec/"   # how a file starts that Git LFS left out


@dataclass(frozen=True, eq=False)
class Tensor:
    dtype: str
    shape: tuple[int, ...]
    data: bytes | memoryview

    def __post_init__(self):
        if self.dtype not in dtypes.SIZES:
            raise CheckpointError(f"unsupported or quantized number format {self.dtype}")
        if len(self.data) != prod(self.shape) * dtypes.SIZES[self.dtype]:
            raise CheckpointError(f"{len(self.data)} bytes do not fill shape {list(self.shape)} of {self.dtype}")

    @property
    def size(self) -> int:
        return prod(self.shape)

    @cached_property
    def digest(self) -> str:
        return self.rehash()

    def rehash(self) -> str:
        """Hash the bytes as they are now, ignoring any remembered digest."""
        h = hashlib.sha256(canonical.dumps([self.dtype, list(self.shape)]).encode())
        h.update(self.data)
        return h.hexdigest()

    @cached_property
    def norm(self) -> float:
        return dtypes.norm(self.dtype, bytes(self.data))

    def values(self):
        return dtypes.decode(self.dtype, bytes(self.data))


class Weights(Mapping[str, Tensor]):
    """An immutable set of named tensors."""

    def __init__(self, tensors: Mapping[str, Tensor]):
        self._tensors = dict(tensors)

    def __getitem__(self, name: str) -> Tensor:
        return self._tensors[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._tensors)

    def __len__(self) -> int:
        return len(self._tensors)

    @property
    def parameters(self) -> int:
        return sum(t.size for t in self.values() if t.dtype in dtypes.FLOATS)

    @cached_property
    def state_hash(self) -> str:
        return self._combine(lambda t: t.digest)

    def rehash(self) -> str:
        """The state hash computed again from every byte."""
        return self._combine(Tensor.rehash)

    def _combine(self, hashed) -> str:
        """Hash on every core: hashing releases Python's lock, and a 9B model is 19 GB."""
        with ThreadPoolExecutor() as pool:
            return canonical.digest(dict(zip(self, pool.map(hashed, self.values()))))

    def replace(self, changed: Mapping[str, Tensor]) -> "Weights":
        unknown = set(changed) - set(self)
        if unknown:
            raise KeyError(f"no such tensors: {sorted(unknown)}")
        return Weights({**self._tensors, **changed})


def load(path: str | os.PathLike) -> Weights:
    """Load one .safetensors file, or every one in a folder. Files are opened read-only."""
    path = Path(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    if not files:
        raise CheckpointError(f"no .safetensors file in {path}")
    config = folder_of(path) / "config.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")).get("quantization_config"):
        raise CheckpointError("the checkpoint is quantized; edits need the original float weights")
    tensors: dict[str, Tensor] = {}
    for file in files:
        for name, tensor in _read(file).items():
            if name in tensors:
                raise CheckpointError(f"tensor {name} appears in two files")
            tensors[name] = tensor
    return Weights(tensors)


def folder_of(path: str | os.PathLike) -> Path:
    """The folder that holds a checkpoint's config and tokenizer."""
    path = Path(path)
    return path if path.is_dir() else path.parent


def save(weights: Mapping[str, Tensor], path: str | os.PathLike, metadata: dict[str, str] | None = None) -> None:
    """Write one file: to a temporary name first, so a crash never leaves half a checkpoint under the real name."""
    header: dict = {"__metadata__": metadata} if metadata else {}
    offset = 0
    for name, t in weights.items():
        header[name] = {"dtype": t.dtype, "shape": list(t.shape), "data_offsets": [offset, offset + len(t.data)]}
        offset += len(t.data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    with open(temporary, "wb") as f:
        f.write(len(raw).to_bytes(8, "little") + raw)
        for t in weights.values():
            f.write(t.data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def _read(path: Path) -> dict[str, Tensor]:
    def unique(pairs):
        out = dict(pairs)
        if len(out) != len(pairs):
            raise CheckpointError(f"{path.name}: a name appears twice in the header")
        return out

    size = path.stat().st_size
    if size < 8:
        raise CheckpointError(f"{path.name}: too short to be a safetensors file")
    with open(path, "rb") as f:
        view = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
    if bytes(view[:len(POINTER)]) == POINTER:
        raise CheckpointError(f"{path.name} is a Git LFS placeholder, not the weights. GitHub's ZIP files and clones without "
                              "Git LFS hold only these. Run `git lfs pull` in a clone, or download the model from where "
                              "it is hosted")
    length = int.from_bytes(view[:8], "little")
    if length > min(MAX_HEADER, size - 8):
        raise CheckpointError(f"{path.name}: the header length is larger than the file")
    try:
        header = json.loads(bytes(view[8:8 + length]), object_pairs_hook=unique)
        header.pop("__metadata__", None)
        entries = sorted(((*e["data_offsets"], name, e["dtype"], tuple(e["shape"])) for name, e in header.items()),
                         key=lambda e: e[:2])
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise CheckpointError(f"{path.name}: unreadable header ({error})") from error
    body, position, tensors = view[8 + length:], 0, {}
    for start, end, name, dtype, shape in entries:
        if start != position or not start <= end <= len(body):
            raise CheckpointError(f"{path.name}: tensor {name} overlaps, leaves a gap or runs past the end")
        if any(type(n) is not int or n < 0 for n in shape):
            raise CheckpointError(f"{path.name}: tensor {name} has a bad shape")
        tensors[name] = Tensor(dtype, shape, body[start:end])
        position = end
    if position != len(body):
        raise CheckpointError(f"{path.name}: {len(body) - position} bytes belong to no tensor")
    return {name: tensors[name] for name in header}
