"""Convert between stored float formats and Python floats (doubles).

Decoding is exact. Encoding rounds once, to nearest with ties to even, straight from the double, so an edit gives the
same bytes on every machine.
"""

import math
import struct
import sys
from array import array
from collections.abc import Sequence

if sys.byteorder != "little":
    raise ImportError("GraftLab needs a little-endian machine")

FLOATS = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}
OTHERS = {"BOOL": 1, "I16": 2, "U16": 2, "I32": 4, "U32": 4, "I64": 8, "U64": 8}   # carried along, never edited
SIZES = FLOATS | OTHERS


def decode(dtype: str, data: bytes) -> array:
    """Every value as a double."""
    if dtype == "BF16":
        wide = bytearray(2 * len(data))
        wide[2::4], wide[3::4] = data[0::2], data[1::2]
        return array("d", _array("f", wide))
    if dtype == "F16":
        return array("d", struct.unpack(f"<{len(data) // 2}e", data))
    if dtype == "F32":
        return array("d", _array("f", data))
    if dtype == "F64":
        return _array("d", data)
    raise ValueError(f"{dtype} is not a float format")


def encode(dtype: str, values: Sequence[float]) -> bytes:
    """Rounded bytes. Raises OverflowError if any stored value would not be finite."""
    if not all(map(math.isfinite, values)):
        raise OverflowError("a value is not finite")
    if dtype == "F64":
        return array("d", values).tobytes()
    if dtype == "F16":
        return struct.pack(f"<{len(values)}e", *values)
    if dtype not in ("F32", "BF16"):
        raise ValueError(f"{dtype} is not a float format")
    singles = array("f", values)
    if not all(map(math.isfinite, singles)):
        raise OverflowError(f"a value does not fit in {dtype}")
    if dtype == "F32":
        return singles.tobytes()
    out = array("H", bytes(2 * len(values)))
    for i, bits in enumerate(_array("I", singles.tobytes())):
        high, low = bits >> 16, bits & 0xFFFF
        if low > 0x8000:
            high += 1
        elif low == 0x8000:
            # The single sits on a tie. The double may not, so it decides; only a true tie goes to even.
            exact, rounded = abs(values[i]), abs(singles[i])
            high += 1 if exact > rounded else 0 if exact < rounded else high & 1
        if high & 0x7F80 == 0x7F80:
            raise OverflowError("a value does not fit in BF16")
        out[i] = high
    return out.tobytes()


def count_different(dtype: str, a: bytes, b: bytes) -> int:
    """How many stored elements differ in any bit."""
    if a == b:
        return 0
    code = {1: "B", 2: "H", 4: "I", 8: "Q"}[SIZES[dtype]]
    return sum(map(int.__ne__, _array(code, a), _array(code, b)))


def _array(code: str, data: bytes) -> array:
    out = array(code)
    out.frombytes(data)
    return out
