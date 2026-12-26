"""Core metrics: the mean with its week-block bootstrap range; the registry returns n/a when a log lacks what a metric
needs, never a made-up number."""
import pytest

from mleval.core import Metric, NA, Registry, block_bootstrap, mean_metric


def test_block_bootstrap_is_seeded_and_brackets_the_mean():
    xs = [(w, float(w % 3 - 1) * 10 + i) for w in range(20) for i in range(5)]
    lo, hi = block_bootstrap(xs, n=500, seed=0)
    m = sum(v for _, v in xs) / len(xs)
    assert lo < m < hi and (lo, hi) == block_bootstrap(xs, n=500, seed=0)


def test_block_bootstrap_resamples_whole_blocks():
    xs = [("a", 1.0)] * 10 + [("b", -1.0)] * 10
    lo, hi = block_bootstrap(xs, n=200, seed=1)
    assert lo == -1.0 and hi == 1.0          # only all-a, all-b or one of each: blocks are not split


def test_registry_returns_na_with_the_missing_need():
    reg = Registry()
    reg.add(Metric("acc", needs={"answer"}, compute=mean_metric("value")))
    reg.add(Metric("graded", needs={"probs"}, compute=lambda recs: 1.0))
    out = reg.compute(records=[{"answer": 1, "score": {"value": 1.0}}], has={"answer"})
    assert out["acc"] == 1.0
    assert isinstance(out["graded"], NA) and out["graded"].why == "needs probs" and str(out["graded"]) == "n/a (needs probs)"


def test_registry_refuses_a_repeated_id():
    reg = Registry(); reg.add(Metric("x", needs=set(), compute=lambda r: 0))
    with pytest.raises(ValueError, match="x"):
        reg.add(Metric("x", needs=set(), compute=lambda r: 0))


def test_percentile_range_picks_the_level_positions():
    from mleval.core import percentile_range
    xs = list(range(1000))
    assert percentile_range(xs) == [25, 974]   # 25 dropped each side (was 975: 24 above)
    assert percentile_range([None, 3.0, None]) == [3.0, 3.0] and percentile_range([None]) is None
    assert percentile_range(range(10), level=0.5) == [2, 7]


def test_block_draws_one_rng_per_draw():
    import random
    from mleval.core import block_draws
    d = block_draws(5, 3, seed=7)
    assert len(d) == 3 and all(sum(c) == 5 for c in d)
    rng, c = random.Random(9), [0] * 5
    for _ in range(5):
        c[rng.randrange(5)] += 1
    assert d[2] == c and block_draws(5, 3, seed=7) == d
