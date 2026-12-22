"""Rules that turn a model's text into a score. No model judges anything here."""

import math
from collections.abc import Sequence


def is_correct(text: str, answer: str) -> bool:
    return text.strip() == answer.strip()


def is_degenerate(text: str, longest_loop: int = 64, repeats: int = 8) -> bool:
    """Empty, or ending in one short piece repeated many times."""
    text = text.strip()
    if not text:
        return True
    for size in range(1, longest_loop + 1):
        tail = text[-size * repeats:]
        if len(tail) == size * repeats and tail == tail[:size] * repeats:
            return True
    return False


def kl(base: Sequence[float], edited: Sequence[float]) -> float:
    """KL(base || edited) in nats, from two lists of log probabilities."""
    if len(base) != len(edited):
        raise ValueError("the two distributions have different sizes")
    return math.fsum(math.exp(p) * (p - q) for p, q in zip(base, edited) if p > -math.inf)


def log_softmax(logits: Sequence[float]) -> list[float]:
    top = max(logits)
    total = math.log(math.fsum(math.exp(x - top) for x in logits))
    return [x - top - total for x in logits]
