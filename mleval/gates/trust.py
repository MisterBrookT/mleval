"""Trust: is a money number real, not luck or overfitting? (refer/backtest/backtest-overfitting.md)

    sharpe / skew / kurt(xs)              per-trade Sharpe and its moments (kurt is not excess: normal = 3)
    deflated_sharpe(xs, tries, sr_var)    Bailey & Lopez de Prado 2014: P(true SR > 0) after `tries` tries; sr_var =
                                          variance of the tried SRs (default: the null 1 / (T - 1)); tries=1 is PSR
    cluster_tries(matrix, min_corr)       tries = clusters of trials correlated >= min_corr (what the gate uses)
    Checked against the papers' worked examples and skfolio / purgedcv / deflated-sharpe / pypbo (tests/test_trust_oracle.py,
    refer/backtest/).
    pbo(matrix, blocks)                   Bailey et al. 2015 CSCV: matrix[t][j] = return of config j in period t ->
                                          share of IS/OOS splits where the IS-best config ranks below the OOS median
    walk_forward(trades, edges, purge)    [(t, bp)] -> per fold (edges = fold starts): test bp/trade + train n before the
                                          fold start minus a purge gap (trades whose window overlaps the test start);
                                          decide() rejects when > neg_fold_share_max of the folds with n >= fold_n_min lose
    paired_diff(cand, base, blocks, boot) per-item bp of the candidate minus the baseline on shared items + block range
    decide(paired, dsr, pbo, folds, cfg, live) -> {decision, reasons}: reject (a hard gate fails, or enough live
                                          trades whose paired range vs always-buy on the same live trades is all
                                          below 0) | candidate (eval gates pass, live trades below the minimum: 'live
                                          trades still needed: N') | keep. live = {n, value, range} (paired_diff)"""
import itertools, math
from statistics import NormalDist, fmean

from mleval.core import block_bootstrap

N = NormalDist()
EULER = 0.5772156649015329


def sharpe(xs):
    """Per-trade Sharpe (sample sd); 0.0 with fewer than 2 values or no spread."""
    if len(xs) < 2:
        return 0.0
    m = fmean(xs); sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return m / sd if sd else 0.0


def _z(xs):
    m = fmean(xs); sd = math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))
    return [(x - m) / sd for x in xs] if sd else [0.0] * len(xs)


def skew(xs):
    return fmean(z ** 3 for z in _z(xs))


def kurt(xs):
    return fmean(z ** 4 for z in _z(xs))


def expected_max_sr(tries, sr_var):
    """Eq. (1) of the DSR paper: E[max SR] of `tries` independent trials with SR variance sr_var (mean 0). tries may be
    fractional."""
    if tries <= 1:
        return 0.0
    return math.sqrt(sr_var) * ((1 - EULER) * N.inv_cdf(1 - 1 / tries) + EULER * N.inv_cdf(1 - 1 / (tries * math.e)))


def dsr_from_moments(sr, T, sk, ku, tries=1, sr_var=None, bench=None):
    """PSR(bench) from the moments (kurtosis not excess); bench defaults to expected_max_sr(tries, sr_var), sr_var
    to the null 1 / (T - 1)."""
    sr_var = 1 / (T - 1) if sr_var is None else sr_var
    sr0 = expected_max_sr(tries, sr_var) if bench is None else bench
    den = 1 - sk * sr + (ku - 1) / 4 * sr * sr
    return N.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(max(den, 1e-12)))


def deflated_sharpe(xs, tries=1, sr_var=None):
    T = len(xs)
    if T < 3:
        return None
    return dsr_from_moments(sharpe(xs), T, skew(xs), kurt(xs), tries=tries, sr_var=sr_var)


def _zcols(matrix):
    out = []
    for c in zip(*matrix):
        m = fmean(c); sd = math.sqrt(sum((x - m) ** 2 for x in c) / len(c))
        if sd > 0:
            out.append([(x - m) / sd for x in c])
    return out


def cluster_tries(matrix, min_corr=0.5):
    """Tries as clusters of correlated trials: trials sorted by Sharpe (best first); a trial joins the first cluster head
    it correlates with at >= min_corr, else it heads a new cluster. -> {n clusters, m trials (non-constant)}."""
    zs = _zcols(matrix); T = len(matrix)
    if not zs:
        return {"n": 1, "m": 0, "min_corr": min_corr}
    srs = [sharpe([r[j] for r in matrix]) for j in range(len(matrix[0]))] if matrix else []
    live = [j for j in range(len(matrix[0])) if len({r[j] for r in matrix}) > 1] if matrix else []
    order = sorted(range(len(zs)), key=lambda k: -srs[live[k]])
    heads = []
    for j in order:
        z = zs[j]
        if not any(sum(a * b for a, b in zip(z, zs[h])) / T >= min_corr for h in heads):
            heads.append(j)
    return {"n": max(len(heads), 1), "m": len(zs), "min_corr": min_corr}


def pbo(matrix, blocks=16):
    """CSCV (Bailey et al. 2015): matrix[t][j] = return of config j in period t, cut into `blocks` equal row blocks
    (the T % blocks last rows dropped); for every half/half split the IS-best config by Sharpe gets its OOS rank w =
    rank / (n + 1); PBO = share of splits with logit(w) < 0. Equal to purgedcv, deflated-sharpe and pypbo (tests)."""
    T, n = len(matrix), len(matrix[0]) if matrix else 0
    if n < 2 or T < 2 * blocks:
        return None
    size = T // blocks
    S1 = [[sum(matrix[b * size + i][j] for i in range(size)) for j in range(n)] for b in range(blocks)]
    S2 = [[sum(matrix[b * size + i][j] ** 2 for i in range(size)) for j in range(n)] for b in range(blocks)]

    T1 = [sum(S1[b][j] for b in range(blocks)) for j in range(n)]
    T2 = [sum(S2[b][j] for b in range(blocks)) for j in range(n)]
    k = blocks // 2 * size
    oos_k = (blocks - blocks // 2) * size

    def sr(s1, s2, k):
        var = max(s2 / k - (s1 / k) ** 2, 0.0)
        return s1 / k / math.sqrt(var) if var > 0 else 0.0
    lam = []
    for ins in itertools.combinations(range(blocks), blocks // 2):
        i1 = list(map(sum, zip(*(S1[b] for b in ins)))); i2 = list(map(sum, zip(*(S2[b] for b in ins))))
        pi = [sr(i1[j], i2[j], k) for j in range(n)]
        po = [sr(T1[j] - i1[j], T2[j] - i2[j], oos_k) for j in range(n)]
        best = max(range(n), key=pi.__getitem__); x = po[best]
        w = (sum(v < x for v in po) + (sum(v == x for v in po) + 1) / 2) / (n + 1)   # average rank of best, as _ranks
        lam.append(math.log(w / (1 - w)))
    return sum(l < 0 for l in lam) / len(lam)


def walk_forward(trades, edges, purge=0, names=None):
    out, bounds = [], list(edges) + [math.inf]
    for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
        test = [v for t, v in trades if a <= t < b]
        out.append({"fold": names[i] if names else a, "n": len(test), "bp_trade": fmean(test) if test else None,
                    "train_n": sum(1 for t, _ in trades if t < a - purge)})
    return out


def paired_diff(cand, base, blocks, boot=200, seed=0):
    ids = sorted(set(cand) & set(base))
    d = [(blocks[i], cand[i] - base[i]) for i in ids]
    if not d:
        return {"value": None, "n": 0, "range": None}
    return {"value": fmean(v for _, v in d), "n": len(d), "range": block_bootstrap(d, n=boot, seed=seed) if boot else None}


def decide(paired, dsr, pbo, folds, cfg, live=None):
    hard, soft = [], []
    if paired["value"] is None or paired["range"] is None or paired["range"][0] <= 0:
        hard.append(f"does not beat always-long on the same items (diff {paired['value']}, range {paired['range']})")
    if dsr is None or dsr < cfg["dsr_min"]:
        hard.append(f"deflated Sharpe {'n/a' if dsr is None else f'{dsr:.3f}'} < {cfg['dsr_min']}")
    if pbo is not None and pbo > cfg["pbo_max"]:
        hard.append(f"PBO {pbo:.2f} > {cfg['pbo_max']}")
    big = [f for f in folds if f["n"] >= cfg["fold_n_min"] and f["bp_trade"] is not None]
    neg = [f for f in big if f["bp_trade"] <= 0]
    if big and len(neg) / len(big) > cfg["neg_fold_share_max"]:
        hard.append(f"walk-forward: {len(neg)} of {len(big)} folds (n >= {cfg['fold_n_min']}) negative: "
                    + ", ".join(f"{f['fold']} {f['bp_trade']:.1f}" for f in neg))
    # live: live is booked unlike eval (publish + 60 s, extended hours), so it is judged paired vs
    # always-buy on the same live trades and rejected only when the whole week-block range is below 0
    live = live or {"n": 0, "value": None, "range": None}
    if live["n"] < cfg["live_trades_min"]:
        soft.append(f"live trades still needed: {cfg['live_trades_min'] - live['n']}")
    elif live["range"] is not None and live["range"][1] < 0:
        hard.append(f"live vs always-buy {live['value']:.1f} bp/trade, range [{live['range'][0]:.1f}, "
                    f"{live['range'][1]:.1f}] all below 0 over {live['n']} trades")
    return {"decision": "reject" if hard else "candidate" if soft else "keep", "reasons": hard + soft}
