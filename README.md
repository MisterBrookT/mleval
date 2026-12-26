# mleval

A small, general eval framework. Stdlib only. It judges things: samples, scores, logs, metrics,
gates, one report. It does not run models or schedule jobs.

## Words (Inspect AI's)

Task = Dataset + Solver + Scorer. A `Score` per `Sample`, a `Metric` aggregates, one `EvalLog` per run.
On top: gates (floor + trust) and one cross-run report table.

## Public API

`import mleval` exports the stable names (list: `mleval/__init__.py` `__all__`, guarded by `tests/test_flow_public_api.py`);
`mleval.predict` (readout, cachekey, pins) is imported by path. Packages: `core` (log, metric), `gates` (floor, trust),
`predict`, `report` (one table); each module's docstring says what it does. Domains live in user repos, never here
(`tests/test_flow_boundary.py`: stdlib only, core imports only core). `refer/`: notes on prior art.

## Use it

```toml
# pyproject.toml of a user repo: pin a tag
dependencies = ["mleval @ git+https://github.com/MisterBrookT/mleval@vX.Y.Z"]
```
Local dev: `pip install -e path/to/mleval` (or `[tool.uv.sources] mleval = { path = "path/to/mleval", editable = true }`).

Versioning: semver tags `vX.Y.Z`; removing or renaming a public name above is a major bump.

## Develop

`uv sync --frozen --extra dev --extra test` (test = hypothesis, never a runtime dependency; Python pinned in `.python-version`), `git config core.hooksPath .githooks`. Rules and
test runs: `docs/code_quality.md`; checks: `python tools/check.py`.

## License

MIT, see [LICENSE](LICENSE).
