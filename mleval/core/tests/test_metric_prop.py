"""Core metrics as properties. Fixed bugs: the 95% pick was one place high (hi), NaN became a range end, a None score
crashed mean_metric. Invariants: the range drops as many values on each side, lo <= hi, both are input values; a NaN
input is refused; None scores are skipped like missing ones; block_draws are per-draw stable."""
# passes-on-base: regression property for fixed bugs (docs/code_quality.md "Bugs as properties")
import math

import pytest
from hypothesis import given, settings, strategies as st

from mleval.core import block_bootstrap, block_draws, mean_metric, percentile_range

S = settings(database=None, derandomize=True, deadline=None, max_examples=80)
nums = st.lists(st.integers(-1000, 1000), min_size=1, max_size=300)
levels = st.sampled_from([0.5, 0.8, 0.9, 0.95, 0.99])


@S
@given(nums, levels)
def test_percentile_range_is_symmetric(xs, level):
    """Negating the values mirrors the range: as many values cut below lo as above hi (hi was one place high)."""
    lo, hi = percentile_range(xs, level)
    assert lo <= hi and lo in xs and hi in xs
    assert percentile_range([-x for x in xs], level) == [-hi, -lo]
    assert percentile_range(xs[::-1], level) == [lo, hi]          # input order does not matter


@S
@given(st.lists(st.floats(-1e6, 1e6), min_size=1, max_size=50), st.floats(0, 1))
def test_range_ends_in_order_at_any_level(xs, level):
    """Counterexample found here: level 0 on [0.0, 1.0] gave [1.0, 0.0] (the tail went past the middle)."""
    lo, hi = percentile_range(xs, level)
    assert lo <= hi
    lo, hi = block_bootstrap([(i, x) for i, x in enumerate(xs)], n=7, level=level)
    assert lo <= hi


@S
@given(st.lists(st.floats(-1e6, 1e6), max_size=30), st.integers(0, 30))
def test_nan_is_refused_by_ranges(xs, at):
    xs = xs[:at] + [math.nan] + xs[at:]
    with pytest.raises(ValueError):
        percentile_range(xs)
    with pytest.raises(ValueError):
        block_bootstrap([(i % 3, x) for i, x in enumerate(xs)], n=5)


@S
@given(st.lists(st.one_of(st.none(), st.just("missing"), st.floats(-10, 10)), max_size=30))
def test_mean_metric_skips_none_and_missing(vals):
    recs = [{"score": None} if v == "missing" else {"score": {"acc": v}} for v in vals]
    xs = [v for v in vals if isinstance(v, float)]
    got = mean_metric("acc")(recs)
    assert (got is None) if not xs else got == pytest.approx(sum(xs) / len(xs))


@S
@given(st.integers(1, 20), st.integers(1, 30), st.integers(0, 10**6))
def test_block_draws_each_draw_has_n_blocks_and_is_prefix_stable(n, boot, seed):
    d = block_draws(n, boot, seed)
    assert len(d) == boot and all(sum(c) == n and len(c) == n for c in d)
    assert block_draws(n, boot // 2, seed) == d[: boot // 2]


@S
@given(st.lists(st.tuples(st.integers(0, 5), st.floats(-100, 100)), min_size=1, max_size=40))
def test_block_bootstrap_range_inside_the_values(pairs):
    lo, hi = block_bootstrap(pairs, n=50, seed=1)
    vs = [v for _, v in pairs]
    assert min(vs) - 1e-9 <= lo <= hi <= max(vs) + 1e-9
