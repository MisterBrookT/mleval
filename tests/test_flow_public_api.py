"""The public API names other repos import stay stable."""
import tomllib
from pathlib import Path

import mleval
from mleval import gates, report


def test_top_level_names_stable():
    for n in ["Sample", "Dataset", "Score", "Answer", "EvalLog", "run", "rescore", "Metric", "Registry", "block_bootstrap",
              "NA", "floor", "trust", "render", "cell", "to_json", "Pending", "__version__"]:
        assert hasattr(mleval, n), n
    assert mleval.floor is gates.floor and mleval.render is report.render
    assert callable(mleval.floor.check)


def test_no_kairos_import():
    import sys
    assert not [m for m in sys.modules if m.split(".")[0] == "kairos"]


def test_version_equals_pyproject():
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]
    assert mleval.__version__ == project["version"]
