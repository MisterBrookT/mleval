# pypbo (esvhd)

## What it is
<https://github.com/esvhd/pypbo>, **AGPL-3.0**. PBO via CSCV, PSR, DSR, MinTRL, MinBTL, stochastic dominance (pandas).

## What it shows
- The same CSCV as the paper: S blocks, every S/2 split, rank of the IS-best config OOS, w = rank / (N + 1), PBO =
  share of logits <= 0.
- Its DSR takes the std of the trial Sharpes and `expected_max(N)`, same Eq. (1) as ours.

## What we take
- Nothing in the code base (AGPL). Used only as a test oracle: run in a scratch venv on fixed inputs, its outputs pasted
  into `mleval/gates/tests/test_trust_oracle.py` as numbers. Never imported, never a dependency.

## Open ideas
- Probability of OOS loss and performance degradation (OOS vs IS slope) as extra gate lines.
