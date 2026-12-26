# empyrical-reloaded

## What it is
<https://github.com/stefan-jansen/empyrical-reloaded>, Apache-2.0, maintained fork of Quantopian's empyrical.
`sharpe_ratio`, `sortino_ratio`, `max_drawdown` on period returns.

## What it shows
- Sharpe = mean / sd(ddof=1) x sqrt(periods); Sortino downside deviation = sqrt(mean(min(r, 0)^2)) over n (not n - 1).

## What we take
- Oracle for Sharpe and Sortino in kairos: Sharpe equal; its Sortino divides by n - 1.

## Open ideas
- Use empyrical's n convention for Sortino.
