# purged-cross-validation (eslazarev, `purgedcv`)

## What it is
<https://github.com/eslazarev/purged-cross-validation>, MIT, PyPI `purgedcv`. Scikit-learn splitters with purging and
embargo, combinatorial purged CV, PBO (CSCV, optional purge at IS/OOS edges), PSR, DSR, MinTRL, MinBTL, effective tries.

## What it shows
- PBO with `returns[config, t]`, S blocks, rank / (N + 1), share of logits < 0 (strict; ours counts <= 0, equal
  only when N is odd and the IS-best sits on the median).
- Leakage diagnostics: `assert_no_temporal_leakage`, `assert_embargo_respected`.

## What we take
- A test oracle for PBO, PSR, DSR (`test_trust_oracle.py`). Not a dependency (stdlib gates).

## Open ideas
- Purge at the CSCV block edges (trades whose hold window crosses the edge) when PBO runs on 24h-48h holds.
- Embargo per hold length (refer/backtest/backtest-overfitting.md).
