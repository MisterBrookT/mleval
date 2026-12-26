"""Gates as properties. Fixed bug: a gate crashed or passed silently on short or missing input (sharpe on < 2 values,
cluster_tries on one row, decide on an empty fold, floor passing a NaN cell). Invariants: sharpe / DSR / PBO are
finite and in range on any input; DSR does not rise with more tries; floor never fails a cell that did not drop;
decide is reject when any hard gate fails."""
# passes-on-base: regression property for fixed bugs (docs/code_quality.md "Bugs as properties")
import math

from hypothesis import given, settings, strategies as st

from mleval.gates import floor, trust as T

S = settings(database=None, derandomize=True, deadline=None, max_examples=60)
ret = st.floats(-50, 50, allow_nan=False)
CFG = {"dsr_min": 0.95, "pbo_max": 0.2, "fold_n_min": 0, "neg_fold_share_max": 0.5, "live_trades_min": 0}
OK = {"value": 1.0, "n": 10, "range": (0.5, 1.5)}


@S
@given(st.lists(ret, max_size=40))
def test_sharpe_is_finite_on_any_series(xs):
    assert math.isfinite(T.sharpe(xs))


@S
@given(st.lists(st.lists(ret, min_size=3, max_size=3), min_size=1, max_size=6))
def test_cluster_tries_at_least_one_and_at_most_the_trials(m):
    c = T.cluster_tries(m)
    assert 1 <= c["n"] <= max(c["m"], 1) and c["m"] <= 3


@S
@given(st.lists(ret, min_size=3, max_size=60), st.integers(1, 50), st.integers(1, 50))
def test_dsr_in_unit_interval_and_falls_with_tries(xs, a, b):
    lo, hi = sorted((a, b))
    d1, d2 = T.deflated_sharpe(xs, tries=lo), T.deflated_sharpe(xs, tries=hi)
    assert 0 <= d2 <= d1 <= 1


@S
@given(st.lists(st.lists(ret, min_size=3, max_size=3), min_size=8, max_size=24))
def test_pbo_is_a_share(m):
    p = T.pbo(m, blocks=4)
    assert p is not None and 0 <= p <= 1


@S
@given(st.lists(st.one_of(st.none(), ret), min_size=1, max_size=6))
def test_decide_never_crashes_on_empty_folds_and_rejects_bad_dsr(bps):
    folds = [{"fold": i, "n": 0 if b is None else 5, "bp_trade": b} for i, b in enumerate(bps)]
    out = T.decide(OK, 0.99, None, folds, CFG)
    big = [b for b in bps if b is not None]
    neg = [b for b in big if b <= 0]
    assert out["decision"] == ("reject" if big and len(neg) / len(big) > 0.5 else "keep")
    assert T.decide(OK, 0.5, None, folds, CFG)["decision"] == "reject"


@S
@given(st.dictionaries(st.sampled_from("abcd"), st.one_of(st.none(), st.just(math.nan), ret), min_size=1),
       st.dictionaries(st.sampled_from("abcd"), st.one_of(st.none(), st.just(math.nan), ret), min_size=1))
def test_floor_skips_missing_and_fails_only_on_a_drop(cand, kept):
    out = floor.check(cand, kept, {"max_drop": 1.0, "tendency_max_growth": 0.1})
    shared = set(cand) & set(kept)
    bad = {k for k in shared if not isinstance(cand[k], float) or not isinstance(kept[k], float) or math.isnan(cand[k]) or math.isnan(kept[k])}
    assert set(out["skipped"]) == bad
    assert out["ok"] == all(kept[k] - cand[k] <= 1.0 for k in shared - bad)
