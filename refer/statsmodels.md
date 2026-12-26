# statsmodels

## What it is
<https://www.statsmodels.org>, BSD-3-Clause, maintained. `OLS(y, ones).fit(cov_type="cluster", cov_kwds={"groups": g})`.

## What it shows
- The mean of y is the OLS constant; cluster-robust (CR1, small-sample corrected) SE lets errors correlate inside a group.

## What we take
- `t_cluster` (in kairos): t of bp/trade with SE clustered by trade day (UTC), beside the old plain t.
  Trades on one day share the market move, so the plain t (independent trades) is too large.

## Open ideas
- Two-way clustering (day x asset), or Newey-West HAC on a daily pnl series.
