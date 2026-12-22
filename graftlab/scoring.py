"""Rules that turn a model's text into a score. No model judges anything here."""

import math
from collections.abc import Mapping, Sequence


RULES = ("answer", "avoid", "contain")   # an item holds exactly one of these


def is_right(text: str, item: Mapping) -> bool:
    """An item's own rule: the exact `answer`, none of the phrases in `avoid`, or at least one of those in `contain`."""
    if "answer" in item:
        return is_correct(text, item["answer"])
    if not text.strip():
        return False   # silence is not a way to avoid a phrase
    if "avoid" in item:
        return not has_phrase(text, item["avoid"])
    return has_phrase(text, item["contain"])


def is_correct(text: str, answer: str) -> bool:
    return text.strip() == answer.strip()


def has_phrase(text: str, phrases: Sequence[str]) -> bool:
    """Whether any phrase appears, whatever the case, spacing, emphasis marks or style of apostrophe."""
    text = plain(text)
    return any(plain(phrase) in text for phrase in phrases)


def plain(text: str) -> str:
    return " ".join(text.lower().replace("*", "").replace("\u2019", "'").split())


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
