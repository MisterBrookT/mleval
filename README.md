# mleval

A small, general eval framework. Stdlib only. It judges things: samples, scores, logs, metrics,
gates, one report. It does not run models or schedule jobs.

## Example

Three questions, one wrong answer, one table:

```python
from mleval import Dataset, Metric, Registry, Sample, Score, mean_metric, render, run

data = Dataset("sums", [Sample("a", "1+1", "2"), Sample("b", "2+3", "5"), Sample("c", "4+4", "8")])

def solver(sample):          # call your model here
    return {"1+1": "2", "2+3": "5", "4+4": "9"}[sample.input]

def scorer(sample, answer):
    return Score(float(answer == sample.target))

log = run(data, solver, scorer, out=None, solver_id="demo")   # out="some/folder" keeps the log

metrics = Registry()
metrics.add(Metric("accuracy", mean_metric("value")))
accuracy = metrics.compute(log.records, log.has())["accuracy"]

print(render({"demo": {"accuracy": {"value": accuracy, "n": len(log.records)}}}, [("accuracy", "Accuracy", 2)]))
```

```text
| solver | Accuracy |
|---|---|
| demo | 0.67 (3) |
```

`run` asks up to 16 samples a second time and fails if a score changes. For a model whose answers vary, or to save calls,
pass `recheck=0`.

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
dependencies = ["mleval @ git+https://github.com/MisterBrookT/mleval@v0.1.7"]
```
Local dev: `pip install -e path/to/mleval` (or `[tool.uv.sources] mleval = { path = "path/to/mleval", editable = true }`).

Versioning: semver tags `vX.Y.Z`; removing or renaming a public name above is a major bump.

## Develop

`uv sync --frozen --extra dev --extra test` (test = hypothesis, never a runtime dependency; Python pinned in `.python-version`), `git config core.hooksPath .githooks`. Rules and
test runs: `docs/code_quality.md`; checks: `python tools/check.py`.

## License

MIT, see [LICENSE](LICENSE).
