# scikit-learn

## What it is
<https://scikit-learn.org>, BSD-3-Clause, maintained. `sklearn.metrics.roc_auc_score`.

## What it shows
- AUC with ties counted half (Mann-Whitney).

## What we take
- Oracle for the AUC in kairos (its bootstrap needs weighted resamples over rows sorted once, which
  roc_auc_score with sample_weight also gives but slower). Golden test: equal on fixed inputs with ties.
