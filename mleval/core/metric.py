"""Metric = list of per-sample scores -> one number; the registry gives n/a (with the missing need) instead of a number
when a log lacks what a metric needs. block_bootstrap: the 95% range of a mean by resampling whole blocks (weeks)."""
import math, random
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class NA:
    why: str

    def __str__(self):
        return f"n/a ({self.why})"


@dataclass(frozen=True)
class Metric:
    id: str
    compute: Callable                   # records -> value
    needs: set = field(default_factory=set)
    title: str = ""


class Registry:
    def __init__(self):
        self.metrics = {}

    def add(self, m):
        if m.id in self.metrics:
            raise ValueError(f"metric {m.id} registered twice")
        self.metrics[m.id] = m
        return m

    def ids(self):
        return list(self.metrics)

    def compute(self, records, has):
        out = {}
        for k, m in self.metrics.items():
            miss = sorted(set(m.needs) - set(has))
            out[k] = NA("needs " + " + ".join(miss)) if miss else m.compute(records)
        return out


def mean_metric(key):
    def f(records):
        xs = [r["score"][key] for r in records if r.get("score") is not None and r["score"].get(key) is not None]
        return sum(xs) / len(xs) if xs else None
    return f


def block_bootstrap(pairs, n=1000, seed=0, level=0.95):
    """pairs [(block, value)] -> (lo, hi) of the mean; whole blocks are drawn with replacement. None when empty."""
    by = {}
    for b, v in pairs:
        _finite(v)
        by.setdefault(b, []).append(v)
    if not by:
        return None
    keys, rng, means = sorted(by, key=str), random.Random(seed), []
    for _ in range(n):
        xs = [v for b in (rng.choice(keys) for _ in keys) for v in by[b]]
        means.append(sum(xs) / len(xs))
    means.sort()
    i = _tail(len(means), level)
    return means[i], means[-1 - i]


def percentile_range(xs, level=0.95):
    """xs (None dropped, NaN refused) -> [lo, hi]: int((1 - level) / 2 * n) values dropped on each side, or None when empty."""
    xs = sorted(_finite(x) for x in xs if x is not None)
    if not xs:
        return None
    i = _tail(len(xs), level)
    return [xs[i], xs[-1 - i]]


def _tail(n, level):
    """How many sorted values each side drops: the same count below lo as above hi, never past the middle (lo <= hi)."""
    return min(int((1 - level) / 2 * n), (n - 1) // 2)


def _finite(x):
    if isinstance(x, float) and math.isnan(x):
        raise ValueError("NaN in a range input")
    return x


def block_draws(n_blocks, boot, seed=0):
    """boot draws of n_blocks blocks with replacement -> per draw, how many times each block index was drawn.
    Draw k uses random.Random(seed + k), so one draw does not depend on how many came before."""
    out = []
    for k in range(boot):
        rng, c = random.Random(seed + k), [0] * n_blocks
        for _ in range(n_blocks):
            c[rng.randrange(n_blocks)] += 1
        out.append(c)
    return out
