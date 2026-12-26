# refer/backtest

Outside references behind the mleval trust gate (`mleval/gates/trust.py`; the user repo sets the numbers).
One short file each: what it is (link, license) / what it shows / what we take / open ideas. The papers' math is ours
(stdlib, `trust.py`); these libraries are test oracles (`mleval/gates/tests/test_trust_oracle.py`), never copied.

| File | Reference | License | We take |
|---|---|---|---|
| [backtest-overfitting.md](backtest-overfitting.md) | Bailey & Lopez de Prado: Deflated Sharpe, PBO, purged CV (papers) | - | the gate math |
| [deflated-sharpe-kodezilla.md](deflated-sharpe-kodezilla.md) | Kodezilla0725/deflated-sharpe | MIT | the papers' worked examples to 4 decimals; effective tries from correlation |
| [pypbo.md](pypbo.md) | esvhd/pypbo | AGPL-3.0 | oracle only (scratch venv): PBO, PSR, DSR values |
| [skfolio.md](skfolio.md) | skfolio | BSD-3 | oracle: expected max Sharpe, PSR, DSR |
| [purged-cv-eslazarev.md](purged-cv-eslazarev.md) | eslazarev/purged-cross-validation (`purgedcv`) | MIT | oracle: PBO (CSCV), PSR, DSR; purge + embargo ideas |
| [mlfinpy.md](mlfinpy.md) | mlfinpy | MIT | purged / combinatorial purged k-fold (AFML ch. 7) as the reference for our walk-forward purge |
