"""Golden: the whole trust gate on fixed inputs. A change to any number here is a change to every gate verdict; update
only on purpose and say so in the PR."""
import random

from mleval.gates import trust as T

CFG = {"dsr_min": 0.95, "pbo_max": 0.2, "fold_n_min": 20, "neg_fold_share_max": 0.5, "live_trades_min": 300}


def inputs():
    r = random.Random(42)
    ids = [f"i{k}" for k in range(240)]
    blocks = {i: k // 12 for k, i in enumerate(ids)}
    cand = {i: round(r.gauss(3.0, 20.0), 4) for i in ids}
    base = {i: round(r.gauss(0.5, 20.0), 4) for i in ids}
    trials = [[round(r.gauss(0.0, 1.0), 4) for _ in range(6)] for _ in range(64)]
    return ids, blocks, cand, base, trials


def test_gate_golden():
    ids, blocks, cand, base, trials = inputs()
    paired = T.paired_diff(cand, base, blocks, boot=200, seed=0)
    trades = [(k, cand[i]) for k, i in enumerate(ids)]
    dsr = T.deflated_sharpe([v for _, v in trades], tries=T.cluster_tries(trials, 0.5)["n"])
    pbo = T.pbo(trials, blocks=8)
    folds = T.walk_forward(trades, [60, 120, 180], purge=5, names=["q2", "q3", "q4"])
    d = T.decide(paired, dsr, pbo, folds, CFG, live={"n": 120, "value": 1.0, "range": (-2.0, 4.0)})
    got = {"paired": [round(paired["value"], 6), [round(x, 6) for x in paired["range"]], paired["n"]], "dsr": round(dsr, 6),
           "pbo": round(pbo, 6), "folds": [(f["fold"], f["n"], round(f["bp_trade"], 6), f["train_n"]) for f in folds], **d}
    assert got == GOLDEN, got


GOLDEN = {"paired": [4.982645, [1.391735, 8.17743], 240], "dsr": 0.997438, "pbo": 0.957143,
          "folds": [("q2", 60, 5.112962, 55), ("q3", 60, 7.656137, 115), ("q4", 60, 4.653852, 175)],
          "decision": "reject", "reasons": ["PBO 0.96 > 0.2", "live trades still needed: 180"]}
