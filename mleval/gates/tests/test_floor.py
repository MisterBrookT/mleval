"""Floor gate: quality may not drop vs the last kept, paired on the same items."""
from mleval.gates import floor as F

CFG = {"max_drop": 2.0, "tendency_max_growth": 0.05}


def test_floor_passes_small_or_unsure_drops_and_fails_a_sure_big_drop():
    assert F.check({"gradedness": 30.0}, {"gradedness": 31.0}, CFG)["ok"]
    sure = F.check({"gradedness": 25.0}, {"gradedness": 30.0}, CFG, ranges={"gradedness": (-7.0, -3.0)})
    assert not sure["ok"] and "gradedness dropped 5.0" in sure["reasons"][0]
    unsure = F.check({"gradedness": 25.0}, {"gradedness": 30.0}, CFG, ranges={"gradedness": (-9.0, 1.0)})
    assert unsure["ok"]


def test_floor_tendency_is_absolute_long_bias_growth():
    r = F.check({"tendency": -0.2}, {"tendency": 0.1}, CFG)
    assert not r["ok"] and "tendency" in r["reasons"][0]


def test_floor_skips_na_cells():
    assert F.check({"gradedness": None}, {"gradedness": 30.0}, CFG)["ok"]
