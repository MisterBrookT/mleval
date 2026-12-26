# Backtest overfitting: Deflated Sharpe, PBO, purged CV

## What it is
- Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio": the probability that the true Sharpe is above 0,
  given the observed Sharpe, number of tries N, their variance, sample length, skew and kurtosis.
- Bailey, Borwein, Lopez de Prado & Zhu (2015), "The Probability of Backtest Overfitting": CSCV splits time into S
  blocks, picks the best config in-sample on every half/half split, and counts how often it ranks below the median
  out-of-sample. PBO = that share.
- Lopez de Prado (2018), *Advances in Financial Machine Learning*, ch. 7: purged (and embargoed) K-fold / walk-forward,
  dropping train items whose label window overlaps the test period.

## What it shows
- After many rule tries the best backtest is mostly luck; the bar must grow with tries.
- Overlapping label windows leak future into training folds unless purged.

## What we take (`mleval/gates/trust.py`; numbers as kairos sets them)
- DSR >= 0.95 on per-trade bp; tries = effective number from the trials' return correlation (DSR paper App. 3).
- PBO <= 0.2 (CSCV, 16 time blocks) when tries > 1.
- Purged walk-forward: calendar-quarter folds, 1-week purge gap; every fold bp/trade > 0 or the fold is named.
- Plus: beats always-long on the same items (paired week-block range), and live trades still needed (n >= 200).

## Open ideas
- Embargo per hold length (48h labels need a longer gap than 15m).
- Minimum backtest length (MinBTL) to size how many tries a set can bear.
