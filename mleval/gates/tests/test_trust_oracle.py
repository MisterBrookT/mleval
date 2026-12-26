"""Trust math vs the papers and open-source libraries: DSR, PSR, expected max Sharpe and PBO equal the papers' worked
examples and these libraries on the same inputs (within 1e-4). See refer/backtest/. The library values were computed
once in a scratch venv (skfolio 0.x BSD-3, purgedcv 1.0.3 MIT, Kodezilla0725/deflated-sharpe MIT, esvhd/pypbo AGPL:
oracle only, never imported) on the inputs below, and pasted here as numbers; nothing of theirs is a dependency."""
import math, random

import pytest

from mleval.gates import trust as T

TOL = 1e-4


def series(seed=7, T_=600, mu=0.15):
    r = random.Random(seed); out = []
    for _ in range(T_):
        x = r.gauss(mu, 1.0)
        if r.random() < 0.05:
            x -= 4.0
        out.append(round(x, 6))
    return out


def matrix(seed=11, T_=320, N=12, rho=0.5):
    r = random.Random(seed); M = []
    for _ in range(T_):
        c = r.gauss(0, 1)
        M.append([round(math.sqrt(rho) * c + math.sqrt(1 - rho) * r.gauss(0, 1) + (0.05 if j == 3 else 0), 6) for j in range(N)])
    return M


# ---- Bailey & Lopez de Prado 2014, worked example p. 9-10 (as reproduced to 4 decimals by Kodezilla0725/deflated-sharpe)
# SR 2.5 / year, 250 obs / year, T = 1250, skew -3, kurtosis 10, variance of the trials' annual SRs 1/2.
SR, PPY, TT = 2.5 / math.sqrt(250), 250, 1250
VAR = 0.5 / PPY


def test_expected_max_sharpe_paper_and_libraries():
    assert T.expected_max_sr(100, VAR) == pytest.approx(0.1132, abs=TOL)                 # paper p. 10
    assert T.expected_max_sr(100, VAR) == pytest.approx(0.11317200186513214, abs=1e-10)   # kodezilla, skfolio, pypbo
    for n, want in ((10, 1.57459830134575), (100, 2.5306028932016846), (1000, 3.255121513652723)):   # skfolio, sd = 1
        assert T.expected_max_sr(n, 1.0) == pytest.approx(want, abs=1e-9)


def test_deflated_sharpe_paper_worked_example():
    assert T.dsr_from_moments(SR, TT, -3.0, 10.0, tries=100, sr_var=VAR) == pytest.approx(0.9004, abs=TOL)
    assert T.dsr_from_moments(SR, TT, -3.0, 10.0, tries=46, sr_var=VAR) == pytest.approx(0.9505, abs=TOL)
    assert T.dsr_from_moments(SR, TT, 0.0, 3.0, tries=88, sr_var=VAR) == pytest.approx(0.9505, abs=TOL)   # normal returns


def test_psr_equals_skfolio_and_pypbo():
    xs = series()
    psr = T.deflated_sharpe(xs, tries=1)                                    # one try: DSR is PSR(0)
    assert psr == pytest.approx(0.19556967422019012, abs=TOL)             # skfolio
    assert psr == pytest.approx(0.19555754323943653, abs=TOL)             # pypbo (pandas skew, a hair different)
    m = (T.sharpe(xs), len(xs), T.skew(xs), T.kurt(xs))
    assert T.dsr_from_moments(*m, bench=0.05) == pytest.approx(0.017544767326425334, abs=TOL)   # skfolio, benchmark SR 0.05


def test_dsr_from_trial_sharpes_equals_skfolio():
    xs, M = series(), matrix()
    srs = [T.sharpe([r[j] for r in M]) for j in range(len(M[0]))]
    var = sum((s - sum(srs) / len(srs)) ** 2 for s in srs) / (len(srs) - 1)   # skfolio: sample std of the trial SRs
    assert T.deflated_sharpe(xs, tries=len(srs), sr_var=var) == pytest.approx(0.01107606708978541, abs=TOL)


@pytest.mark.parametrize("args,want", [
    ({}, 0.32175602175602175),                                           # 12 configs, rho 0.5, one with a small edge
    ({"seed": 5, "T_": 400, "N": 40, "rho": 0.0}, 0.4553224553224553),  # pure noise
    ({"seed": 3, "T_": 320, "N": 8, "rho": 0.2}, 0.619036519036519),
])
def test_pbo_equals_purgedcv_kodezilla_pypbo(args, want):
    assert T.pbo(matrix(**args), blocks=16) == pytest.approx(want, abs=1e-12)    # all three libraries agree to the bit


def test_cluster_tries_counts_groups_of_correlated_trials():
    """Lopez de Prado 2019 / the DSR paper's point: near-copies of one rule are one try. Three groups of 4 near-copies
    + 2 lone trials -> 5 at min_corr 0.5; every trial its own cluster at min_corr 1.0."""
    r = random.Random(0); M = []
    for _ in range(300):
        base = [r.gauss(0, 1) for _ in range(3)]
        M.append([base[g] + 0.2 * r.gauss(0, 1) for g in range(3) for _ in range(4)] + [r.gauss(0, 1), r.gauss(0, 1)])
    assert T.cluster_tries(M, min_corr=0.5)["n"] == 5
    assert T.cluster_tries(M, min_corr=1.0)["n"] == 14
    assert T.cluster_tries([[1.0, 0.0]] * 10 + [[2.0, 0.0]] * 10, 0.5)["n"] == 1      # a constant trial is no try
