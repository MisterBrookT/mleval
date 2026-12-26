# arch

## What it is
<https://github.com/bashtage/arch>, NCSA (BSD-like), maintained (Kevin Sheppard). `arch.bootstrap`: IID, stationary,
circular and moving block bootstraps, `conf_int` (percentile, BCa, studentized).

## What it shows
- Block resampling keeps within-block dependence (same-week trades).

## What we take
- `block_ci` (in kairos): IIDBootstrap over whole weeks (per-week pnl and trade sums), percentile 95%.
  Same estimand as the hand-written week-block draws (`block_draws`): same CI within draw noise.

## Open ideas
- StationaryBootstrap on the daily pnl series (no fixed week edges).
