"""Edge cases of the core metrics: the 95% pick is symmetric (as many draws above hi as below lo),
a NaN never becomes a range end, a None score is skipped like a missing one."""
import math, random

import pytest

from mleval.core import block_bootstrap, mean_metric, percentile_range


@pytest.mark.parametrize("n", [1, 2, 39, 40, 200, 1000, 1001])
def test_percentile_range_tails_are_equal(n):
    xs = list(range(n)); lo, hi = percentile_range(xs)
    assert lo == n - 1 - hi                       # was hi one place too high: [5, 195] of range(200), numpy-like is [5, 194]


def test_percentile_range_known_values():
    assert percentile_range(range(200)) == [5, 194] and percentile_range(range(1000)) == [25, 974]
    assert percentile_range([7.0]) == [7.0, 7.0] and percentile_range([]) is None


def test_percentile_range_refuses_nan():
    with pytest.raises(ValueError, match="NaN"):
        percentile_range([1.0, math.nan])


def test_block_bootstrap_refuses_nan():
    with pytest.raises(ValueError, match="NaN"):
        block_bootstrap([(1, math.nan), (2, 1.0)], n=10)    # was (1.0, nan)


def test_block_bootstrap_one_block_and_ties():
    assert block_bootstrap([("a", 2.0), ("a", 4.0)], n=50) == (3.0, 3.0)
    assert block_bootstrap([(w, 1.5) for w in range(9)], n=50) == (1.5, 1.5)
    assert block_bootstrap([], n=10) is None


def test_block_bootstrap_property_range_inside_block_means():
    for seed in range(30):
        r = random.Random(seed)
        pairs = [(r.randrange(8), r.gauss(0, 5)) for _ in range(r.randrange(1, 60))]
        lo, hi = block_bootstrap(pairs, n=200, seed=seed)
        vs = [v for _, v in pairs]
        assert min(vs) - 1e-9 <= lo <= hi <= max(vs) + 1e-9
        assert (lo, hi) == block_bootstrap(pairs, n=200, seed=seed)


def test_mean_metric_skips_none_values():
    f = mean_metric("value")
    assert f([{"score": {"value": None}}, {"score": {"value": 2.0}}, {"score": None}]) == 2.0   # was TypeError
    assert f([{"score": {"value": None}}]) is None and f([]) is None
