"""Trust gate: Deflated Sharpe, probability of backtest overfitting (Bailey & Lopez de Prado), purged walk-forward, the
baseline on the same items, live trades still needed. Hand-checkable cases for each part and the decision."""
import math, random

import pytest

from mleval.gates import trust as T


def test_deflated_sharpe_one_try_is_the_probabilistic_sharpe():
    xs = [1.0, -0.5, 2.0, 0.5, -1.0, 1.5, 0.0, 1.0] * 10
    sr = T.sharpe(xs)
    d = T.deflated_sharpe(xs, tries=1)
    want = T.N.cdf(sr * math.sqrt(len(xs) - 1) / math.sqrt(1 - T.skew(xs) * sr + (T.kurt(xs) - 1) / 4 * sr * sr))
    assert d == pytest.approx(want)


def test_deflated_sharpe_falls_with_more_tries():
    rng = random.Random(0); xs = [rng.gauss(0.1, 1) for _ in range(500)]
    a, b, c = (T.deflated_sharpe(xs, tries=n) for n in (1, 10, 1000))
    assert a > b > c


def test_pbo_is_low_for_one_true_winner_and_high_for_noise():
    rng = random.Random(1)
    good = [[rng.gauss(0, 1) + (1.0 if j == 0 else 0) for j in range(6)] for _ in range(160)]
    assert T.pbo(good, blocks=8) < 0.1
    noise = [T.pbo([[r.gauss(0, 1) for _ in range(20)] for _ in range(320)], blocks=8) for r in map(random.Random, range(8))]
    assert 0.3 < sum(noise) / len(noise) < 0.7          # pure noise: the IS winner is a coin flip out of sample


def test_walk_forward_names_negative_folds_and_purges_near_trades():
    tr = [(t, 10.0) for t in range(0, 100)] + [(t, -5.0) for t in range(100, 140)]
    f = T.walk_forward(tr, edges=[50, 100], purge=5)
    assert [x["bp_trade"] for x in f] == [10.0, -5.0]
    assert f[0]["train_n"] == 45 and f[1]["train_n"] == 95      # trades within 5 of the fold start are left out


def test_paired_vs_baseline_uses_the_same_items():
    cand = {"a": 10.0, "b": 20.0, "c": 5.0}; base = {"a": 0.0, "b": 0.0, "d": 100.0}
    r = T.paired_diff(cand, base, blocks={"a": 1, "b": 2, "c": 3, "d": 4}, boot=200)
    assert r["n"] == 2 and r["value"] == 15.0 and r["range"][0] > 0


CFG = {"dsr_min": 0.95, "pbo_max": 0.2, "live_trades_min": 200, "boot": 200, "fold_n_min": 100, "neg_fold_share_max": 0.5}


def _ok():
    return dict(paired={"value": 5.0, "range": (1.0, 9.0), "n": 300}, dsr=0.99, pbo=None,
                folds=[{"fold": "2026-01", "bp_trade": 3.0, "n": 50}],
                live={"n": 250, "value": 1.0, "range": (-2.0, 4.0)})


def test_decision_keep_candidate_reject():
    assert T.decide(**_ok(), cfg=CFG)["decision"] == "keep"
    c = T.decide(**{**_ok(), "live": {"n": 40, "value": None, "range": None}}, cfg=CFG)
    assert c["decision"] == "candidate" and "live trades still needed: 160" in c["reasons"]
    r = T.decide(**{**_ok(), "paired": {"value": 1.0, "range": (-2.0, 4.0), "n": 300}}, cfg=CFG)
    assert r["decision"] == "reject" and any("always-long" in x for x in r["reasons"])
    r = T.decide(**{**_ok(), "dsr": 0.5}, cfg=CFG)
    assert r["decision"] == "reject" and "deflated Sharpe 0.500 < 0.95" in r["reasons"]
    small = T.decide(**{**_ok(), "folds": [{"fold": "2026-Q1", "bp_trade": -1.0, "n": 9}]}, cfg=CFG)
    assert small["decision"] == "keep"                                  # a fold with few trades does not count
    fs = [{"fold": f"2026-Q{i}", "bp_trade": v, "n": 150} for i, v in ((1, 3.0), (2, -1.0), (3, 2.0))]
    assert T.decide(**{**_ok(), "folds": fs}, cfg=CFG)["decision"] == "keep"           # 1 of 3 negative
    fs[2]["bp_trade"] = -4.0
    r = T.decide(**{**_ok(), "folds": fs}, cfg=CFG)
    assert r["decision"] == "reject" and any("2 of 3 folds" in x and "2026-Q2" in x for x in r["reasons"])


# Live is judged against the baseline on the same live items, by its range, not by its raw mean.
def test_live_rule_is_paired_vs_baseline_with_a_range():
    lv = lambda v, lo, hi, n=10_000: {"n": n, "value": v, "range": (lo, hi)}
    assert T.decide(**{**_ok(), "live": lv(-5.0, -15.0, 5.0)}, cfg=CFG)["decision"] == "keep"     # mean below 0, range spans 0
    r = T.decide(**{**_ok(), "live": lv(-12.0, -20.0, -3.0)}, cfg=CFG)
    assert r["decision"] == "reject" and any("live vs always-buy" in x and "-12.0" in x for x in r["reasons"])
    c = T.decide(**{**_ok(), "live": lv(-12.0, -20.0, -3.0, n=40)}, cfg=CFG)
    assert c["decision"] == "candidate" and "live trades still needed: 160" in c["reasons"]


def test_neg_fold_share_half_is_allowed():
    fs = [{"fold": f"2026-Q{i}", "bp_trade": v, "n": 150} for i, v in ((1, 3.0), (2, -1.0), (3, 2.0), (4, -2.0))]
    assert T.decide(**{**_ok(), "folds": fs}, cfg=CFG)["decision"] == "keep"           # 2 of 4 = 0.5, not > 0.5
