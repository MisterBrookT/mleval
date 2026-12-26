"""mleval: a small, general eval framework. Inspect AI's words: Task = Dataset + Solver + Scorer, a Score per Sample,
Metrics aggregate, one EvalLog per run; on top: gates (floor + trust) and one cross-run report table.
Stdlib only. Domains (trading, benches, ...) live in the user repos (e.g. kairos) and import mleval; mleval never
imports them. The names below are the stable public API."""
from mleval.core import (NA, RECHECK, Answer, Dataset, EvalLog, EvalLogError, Metric, NondeterministicError, Registry, RunInfo,
                         Sample, Score, block_bootstrap, block_draws, mean_metric, percentile_range, recheck_ids, recheck_logs, rescore, run)
from mleval.gates import floor, trust
from mleval.report import Pending, cell, render, to_json

__version__ = "0.1.7"
__all__ = ["NA", "RECHECK", "Answer", "Dataset", "EvalLog", "EvalLogError", "Metric", "NondeterministicError", "Registry",
           "RunInfo", "Sample", "Score", "block_bootstrap", "block_draws", "mean_metric", "percentile_range", "recheck_ids", "recheck_logs", "rescore", "run",
           "floor", "trust", "Pending", "cell", "render", "to_json", "__version__"]
