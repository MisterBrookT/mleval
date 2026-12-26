"""Edge cases of the trust gate: short series, empty folds, NaN."""
# passes-on-base: pins the PBO tie rule across the speed rewrite; behaviour unchanged
import math

from mleval.gates import floor, trust as T

CFG = {"dsr_min": 0.95, "pbo_max": 0.2, "fold_n_min": 0, "neg_fold_share_max": 0.5, "live_trades_min": 0}
OK = {"value": 1.0, "n": 10, "range": (0.5, 1.5)}


def test_sharpe_short_series():
    assert T.sharpe([]) == 0.0 and T.sharpe([3.0]) == 0.0          # was StatisticsError / ZeroDivisionError
    assert T.sharpe([1.0, 3.0]) == 2.0 / math.sqrt(2)


def test_cluster_tries_one_row():
    assert T.cluster_tries([[1.0, 2.0]])["n"] == 1                  # was ZeroDivisionError


def test_decide_skips_empty_folds():
    folds = [{"fold": "q1", "n": 0, "bp_trade": None}, {"fold": "q2", "n": 5, "bp_trade": 2.0}]
    assert T.decide(OK, 0.99, None, folds, CFG)["decision"] == "keep"   # was TypeError on None <= 0


def test_floor_nan_is_skipped_not_passed():
    out = floor.check({"acc": math.nan}, {"acc": 0.9}, {"max_drop": 0.01})
    assert out["skipped"] == ["acc"]                                 # was silently ok with nothing skipped


def test_short_inputs_give_none():
    assert T.deflated_sharpe([1.0, 2.0]) is None
    assert T.pbo([[1.0, 2.0]] * 10, blocks=16) is None and T.pbo([[1.0]] * 40) is None
    assert T.paired_diff({"a": 1.0}, {"b": 0.0}, {"a": 0, "b": 0}) == {"value": None, "n": 0, "range": None}


def test_pbo_ties_take_the_average_rank():
    # 4 configs with equal OOS Sharpe in every split: IS-best ranks (1 + 4) / 2 = 2.5 of 4, w = 0.5, logit 0 (not < 0)
    m = [[1.0, 1.0, 1.0, 1.0] if t % 2 else [-1.0, -1.0, -1.0, -1.0] for t in range(32)]
    assert T.pbo(m, blocks=4) == 0.0
