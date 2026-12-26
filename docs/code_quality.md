# Code quality

This page keeps only mleval's own commands, files and incidents. Checks live in
`tools/check.py` (`python tools/check.py <name>`); `tools/tests/test_check.py` checks that every check named here exists.

## Rules

| Rule | Why | Check |
|---|---|---|
| Stdlib only; core imports only core; no user repo | a domain import would tie the library to one user | `tests/test_flow_boundary.py` |
| The public API names stay stable | user repos import them | `tests/test_flow_public_api.py` |
| Stdlib only at runtime: hypothesis and the dev tools are extras (`test`, `dev`) | a user installs mleval and gets nothing else | `tests/test_flow_boundary.py` (`dependencies = []`) |
| Math equals the papers and reference libraries | PBO and DSR were wrong | `mleval/gates/tests/test_trust_oracle.py`, `mleval/gates/tests/test_trust_golden.py` |
| Edges: empty, one value, ties, None, NaN | v0.1.3: 95% pick one place high, NaN range, crashes on short inputs | `mleval/core/tests/test_metric_edges.py`, `mleval/gates/tests/test_trust_edges.py` |
| A fix ships with a test that fails before it | a test that passes on the old code proves nothing | `check.py base` in the pr run (opt out per file: `# passes-on-base: <reason>`) |
| Coverage and test count only go up | untested paths are where bugs land | `check.py floors` in the pr run vs `tools/floors.json` (raised by hand in the PR that adds tests) |
| At most 500 lines per .py file, tests included | big files hide patches | `check.py lines` |
| Source lines only go down; no function over complexity 10 and no C901 ignore | size and branches pile up | `check.py size` (floor `src_lines` in `tools/floors.json`, lowered in the PR that deletes code); ruff C901 at 10 (baseline 0 files) |
| Tests mirror the code: `<pkg>/tests/test_<module>[_x].py`; cross-module tests are `tests/test_flow_*.py` | tests nobody can find | `check.py layout` |
| No dead code, no copy-paste | unused API (`effective_tries`, `psr`) lingered | `check.py dead` (vulture at 61%, baseline 0 findings, so it only shrinks), `check.py dupes` (pylint symilar) |
| No dated owner notes or personal names in code and docs | git log has who and when | `check.py dates` |
| One env: `uv.lock` + Python pinned in `.python-version` | different versions locally and in the pr run | ci.yml runs `uv sync --frozen`; `.python-version` |
| Every test file is commit tier (alone < 2 s); each run within budget (commit 10 s, pr 5 min, nightly 60 min: over = warning, over 2x = fail) | slow tests stop being run | `check.py run pr` (pr run: total + 10 slowest files; a file's min(wall, CPU) > 1.5x apart from `tools/tiers.json` fails), `check.py run nightly --write` refreshes `tools/tiers.json` |
| Tiers and runs share one set of names: commit / pr / nightly | two vocabularies drifted | `check.py names` |
| A file patched over and over wants a design look | patches piling up on one problem | `check.py hotspots` (nightly) |
| Red means red: no reruns; merge only on green | a merge on red hides a bug | `.github/workflows/ci.yml` (one job `fast`); repo allows squash only; `.githooks/pre-push` refuses a push to main as a second guard |

## Runs

| Run | Where | What |
|---|---|---|
| commit | `.githooks/pre-commit` = `check.py commit` (`git config core.hooksPath .githooks`) | ruff on the staged files + the nearest tests (`<pkg>/tests/test_<mod>*.py`; else the flow tests), background priority; one line with the total and slowest part, over 10 s warns |
| pr | `.github/workflows/ci.yml` job `fast` | ruff, `check.py` default checks, `run pr`, `floors`, `base` |
| nightly | `.github/workflows/nightly.yml` | default checks, `run nightly`, `hotspots`, `floors`; red opens a GitHub issue |

No release or live checks: mleval is a library.

## Size

The floor is `src_lines` in `tools/floors.json`. No file over
500 lines, no function over C901 10, vulture 0 findings at 61%. There is no shrink target: the code is small.

## Bugs as properties

Each fixed bug class has a property (Hypothesis) or a regression test that failed before the fix. Settings: `derandomize=True`,
no example database, so runs are the same everywhere.

| Bug | Invariant | Test |
| --- | --- | --- |
| 95% pick one place high | negating the values mirrors the range; input order does not matter | `mleval/core/tests/test_metric_prop.py` |
| NaN became a range end | a NaN anywhere is refused by `percentile_range` and `block_bootstrap` | `mleval/core/tests/test_metric_prop.py` |
| None score crashed `mean_metric` | None and missing scores are skipped; the mean of the rest | `mleval/core/tests/test_metric_prop.py` |
| gates crashed or passed silently on short input | `sharpe` finite on any series; `cluster_tries` in [1, trials]; `decide` on empty folds; floor skips exactly the None / NaN cells | `mleval/gates/tests/test_trust_prop.py` |
| `percentile_range(xs, level=0)` gave lo > hi (`[0, 1]` -> `[1, 0]`) | lo <= hi at any level, for both ranges | `mleval/core/tests/test_metric_prop.py` |
| Hook inherited the active commit's Git environment | Git run by a hook test uses its own repository and index; selection still uses the active commit index | `tools/tests/test_check_hook.py` |

## Invariants

| Invariant | Test |
| --- | --- |
| Read-out: probabilities in [0, 1] sum to 1, keep the score order, ignore a constant shift, follow a reorder; option orders are distinct permutations, the given one first, stable per key; K orders map back to the same answer | `mleval/predict/tests/test_readout_prop.py` |
| Cache key: same for equal inputs in any key order, changes with any of items / render / weights / decode; labels never move `items_hash`, any other field does; `check_same` gives the one key or refuses a mix | `mleval/predict/tests/test_cachekey_prop.py` |
| Pins: `fetch` returns only a file with the pinned sha256 (local, cache or download), named by it; other bytes are a `PinError`; `materialize` twice is the same | `mleval/predict/tests/test_pins_prop.py` |
| Scores bounded and monotone: DSR in [0, 1] and never rises with more tries; PBO a share in [0, 1]; a DSR below the minimum rejects | `mleval/gates/tests/test_trust_prop.py` |
| `block_draws`: n blocks per draw, a draw does not depend on how many came before; bootstrap range inside the values | `mleval/core/tests/test_metric_prop.py` |
| EvalLog: dataset sha256 stable and moves with any id / input / target; recheck ids ignore dataset order; same run = same bytes; rescore with the same scorer = same bytes | `mleval/core/tests/test_log_prop.py` |
