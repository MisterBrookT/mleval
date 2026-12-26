# mlfinpy

## What it is
<https://github.com/baobach/mlfinpy>, MIT. A port of *Advances in Financial Machine Learning* tools: bars, labeling,
sample weights, `PurgedKFold`, `CombinatorialPurgedKFold`.

## What it shows
- Purged k-fold: drop train samples whose label window [t0, t1] overlaps the test window; embargo after the test fold.
- No DSR / PBO code (checked 12-02): only the CV part is relevant here.

## What we take
- The purge rule as the reference for our walk-forward (`trust.walk_forward`: train trades before fold start minus
  `purge_days`). Nothing imported.

## Open ideas
- Per-trade label windows (published_at .. published_at + hold) instead of one fixed purge gap.
