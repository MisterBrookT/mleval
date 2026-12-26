# skfolio

## What it is
<https://github.com/skfolio/skfolio>, BSD-3-Clause, maintained (scikit-learn style portfolio library).
`skfolio.measures`: `expected_max_sharpe_ratio`, `probabilistic_sharpe_ratio`, `deflated_sharpe_ratio`;
`skfolio.model_selection.CombinatorialPurgedCV`.

## What it shows
- The same Eq. (1) and PSR as the papers; DSR from the selected returns and the list of trial Sharpes.

## What we take
- A test oracle for expected max Sharpe, PSR, DSR (values pasted into `test_trust_oracle.py`). Not a dependency: the
  gates are stdlib-only (`tests/test_flow_boundary.py`), and skfolio pulls in scikit-learn, pandas, cvxpy.

## Open ideas
- CombinatorialPurgedCV for a model-side check (several test paths instead of one walk-forward).
