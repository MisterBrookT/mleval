# refer

Libraries behind the eval statistics of mleval and its first user, kairos.
One file each: what it is (link, license) / what it shows / what we take / open ideas.

| File | Library | License | We take |
|---|---|---|---|
| [statsmodels.md](statsmodels.md) | statsmodels | BSD-3 | t with SE clustered by trade day (`t_cluster`) |
| [scipy.md](scipy.md) | SciPy | BSD-3 | plain one-sample t (`t_plain`) |
| [arch.md](arch.md) | arch | NCSA | week-block bootstrap CI (`block_ci`) |
| [empyrical.md](empyrical.md) | empyrical-reloaded | Apache-2.0 | Sharpe / Sortino / max drawdown oracle |
| [sklearn.md](sklearn.md) | scikit-learn | BSD-3 | AUC oracle (`roc_auc_score`) |
