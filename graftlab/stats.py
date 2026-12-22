"""Paired statistics for the accept gate.

Each item is improved, worsened or unchanged between two models. The brief asks for a bootstrap lower bound. Resampling
paired items is a multinomial draw, so the bootstrap distribution can be computed exactly instead of sampled. The
answer is the limit of a sampled bootstrap as its draws grow, and it needs no seed.
"""

import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from statistics import NormalDist

_z = NormalDist().inv_cdf


@dataclass(frozen=True)
class Paired:
    n: int
    improved: int
    worsened: int

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in (self.n, self.improved, self.worsened)) or not self.n or \
                self.improved + self.worsened > self.n:
            raise ValueError(f"impossible paired counts: {asdict(self)}")

    def __add__(self, other: "Paired") -> "Paired":
        return Paired(self.n + other.n, self.improved + other.improved, self.worsened + other.worsened)

    @property
    def gain(self) -> Fraction:
        """Exact, so a gain that equals a threshold is never lost to rounding."""
        return Fraction(self.improved - self.worsened, self.n)

    @property
    def discordance(self) -> float:
        return (self.improved + self.worsened) / self.n


def exact(threshold: float) -> Fraction:
    """The decimal a person wrote: 0.02 becomes 1/50, not the nearest double."""
    return Fraction(repr(threshold))


def fell(before: Paired, after: Paired, confidence: float) -> bool:
    """Whether the gain dropped by more than chance explains.

    Both are gains over the same base. They are treated as independent samples, which overstates chance when they share
    items, so a drop has to be plain to count.
    """
    drop = float(before.gain - after.gain)
    spread = sum((p.discordance - float(p.gain) ** 2) / p.n for p in (before, after)) ** 0.5
    return drop > 0 and drop > _z(confidence) * spread


def lower_bound(p: Paired, confidence: float) -> Fraction:
    """One-sided bootstrap lower bound of the gain: the (1 - confidence) quantile."""
    alpha = 1.0 - confidence
    flat = p.n - p.improved - p.worsened
    ups, downs = _likely(p.n, p.improved), _likely(p.n, p.worsened)
    up_logs, down_logs = _log_terms(ups, p.improved / p.n), _log_terms(downs, p.worsened / p.n)
    spare = range(max(0, p.n - ups[-1] - downs[-1]), p.n + 1)
    spare_logs = _log_terms(spare, flat / p.n)
    whole = math.lgamma(p.n + 1)
    mass: dict[int, list[float]] = {}
    for up, up_log in zip(ups, up_logs):
        for down, down_log in zip(downs, down_logs):
            rest = p.n - up - down
            if rest < 0:
                break
            log = whole + up_log + down_log + spare_logs[rest - spare.start]
            if log > -60:   # smaller terms cannot move a quantile this gate uses
                mass.setdefault(up - down, []).append(math.exp(log))
    total = 0.0
    for net in sorted(mass):
        total += math.fsum(mass[net])
        if total >= alpha:
            return Fraction(net, p.n)
    raise ArithmeticError("the bootstrap distribution did not reach the quantile")


def _log_terms(counts: range, share: float) -> list[float]:
    """log(share ** k / k!) for each k."""
    if not share:
        return [0.0 if k == 0 else -math.inf for k in counts]
    log = math.log(share)
    return [k * log - math.lgamma(k + 1) for k in counts]


def _likely(n: int, count: int) -> range:
    """Every value a binomial(n, count/n) takes, short of tails far below any quantile used here."""
    if not count:
        return range(1)
    reach = 9 * math.sqrt(count * (1 - count / n)) + 12
    return range(max(0, math.floor(count - reach)), min(n, math.ceil(count + reach)) + 1)


def cap_floor(n: int, discordance: float, confidence: float, power: float) -> float:
    """Smallest cap that a harmless edit clears with chance `power` on n items (normal approximation)."""
    return (_z(confidence) + _z(power)) * math.sqrt(discordance / n)


def keep_chance(n: int, discordance: float, gain: float, margin: float, confidence: float) -> float:
    """Chance that the held-out rule keeps a true gain (normal approximation)."""
    se = math.sqrt(max(discordance - gain * gain, 0) / n)
    if not se:
        return float(gain >= margin and gain > 0)
    return 1.0 - NormalDist().cdf((max(margin, _z(confidence) * se) - gain) / se)


def gain_floor(n: int, discordance: float, margin: float, confidence: float, power: float) -> float | None:
    """Smallest true gain kept with chance `power`. None when no gain possible at this discordance is."""
    low, high = 0.0, discordance
    if keep_chance(n, discordance, high, margin, confidence) < power:
        return None
    for _ in range(60):
        middle = (low + high) / 2
        if keep_chance(n, discordance, middle, margin, confidence) >= power:
            high = middle
        else:
            low = middle
    return high
