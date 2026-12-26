# deflated-sharpe (Kodezilla0725)

## What it is
<https://github.com/Kodezilla0725/deflated-sharpe>, MIT. A small numpy/scipy implementation of the Deflated Sharpe
Ratio (Bailey & Lopez de Prado 2014) and PBO / CSCV (Bailey et al. 2015) that reproduces both papers' published numbers
to four decimals, with 144 tests and a list of errata in the PBO paper.

## What it shows
- The DSR paper's worked example (p. 9-10): SR 2.5 annual, 250 obs/year, T = 1250, skew -3, kurtosis 10, trial
  variance 1/2 (annual) -> SR0 = 0.1132 at N = 100, DSR = 0.9004; DSR = 0.9505 at N = 46; with normal returns 0.9505 at N = 88.
- Effective number of tries (DSR paper Appendix 3, Eq. 9): N = rho + (1 - rho) M, rho = mean off-diagonal correlation
  of the M trials' returns. Passing the raw count M overstates the bar.
- Eq. (1) is not safe below N ~ 3 (it understates the bar); they integrate the exact order statistic there.
- The PBO paper's own standard error is ~31x too small: PBO on one data set is noisy (no-signal PBO ranges widely around 0.5).

## What we take
- The worked example as exact test values (`test_trust_oracle.py`).
- Effective tries from return correlation (`trust.effective_tries`), used by the gate instead of counting rule names.

## Open ideas
- Exact E[max] for N < 3 (we use Eq. 1 everywhere; tries < 3 is rare for us).
- MinTRL: how many live trades a candidate needs before PSR reaches 0.95, as the "trades still needed" number.
