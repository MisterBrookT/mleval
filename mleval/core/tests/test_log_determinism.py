"""Every mleval run writes a run record (model_sha256, engine, engine_version, seed, quant) into its manifest, and by
default reruns a fixed sample of its samples (picked by id hash, not by order) and refuses the log when any score
differs. recheck=0 turns the check off explicitly; nothing turns the run record off."""
import pytest

from mleval.core import (Dataset, EvalLog, NondeterministicError, RunInfo, Sample, Score, recheck_ids, recheck_logs,
                                run)


def ds(n=40):
    return Dataset("toy", [Sample(id=f"s{i}", input=i, target=i % 2) for i in range(n)])


def exact(sample, answer):
    return Score(value=float(answer == sample.target), answer=answer)


INFO = RunInfo(model_sha256="ab" * 32, engine="vllm", engine_version="0.34.1", seed=0, quant="fp8")


def test_every_run_records_model_hash_engine_version_seed_and_quant(tmp_path):
    run(ds(), lambda s: s.input % 2, exact, tmp_path / "o", solver_id="m", info=INFO)
    m = EvalLog.read(tmp_path / "o").manifest
    assert m["run"] == {"model_sha256": "ab" * 32, "engine": "vllm", "engine_version": "0.34.1", "seed": 0, "quant": "fp8"}


def test_a_rule_solver_still_gets_a_run_record():
    """No model: the record says so (never missing)."""
    log = run(ds(4), lambda s: 0, exact, None, solver_id="bot")
    assert log.manifest["run"] == {"model_sha256": "none", "engine": "python", "engine_version": "", "seed": 0, "quant": "none"}


def test_the_determinism_check_is_on_by_default_and_passes_a_deterministic_solver(tmp_path):
    calls = []
    def solve(s):
        calls.append(s.id); return s.input % 2
    log = run(ds(), solve, exact, tmp_path / "o", solver_id="m", info=INFO)
    d = log.manifest["determinism"]
    assert d["ok"] and d["n"] == len(d["ids"]) > 0 and d["diffs"] == []
    assert len(calls) == 40 + d["n"]                       # the sample really was asked again


def test_any_score_difference_fails_the_run(tmp_path):
    seen = set()
    def flaky(s):     # second call on a sample answers otherwise
        a = s.input % 2 if s.id not in seen else 1 - s.input % 2
        seen.add(s.id); return a
    with pytest.raises(NondeterministicError, match="score"):
        run(ds(), flaky, exact, tmp_path / "o", solver_id="m", info=INFO)
    m = EvalLog.read(tmp_path / "o").manifest   # the log is kept, marked failed
    assert m["determinism"]["ok"] is False and m["determinism"]["diffs"]


def test_recheck_zero_turns_it_off_and_says_so(tmp_path):
    log = run(ds(), lambda s: s.input % 2, exact, tmp_path / "o", solver_id="m", info=INFO, recheck=0)
    assert log.manifest["determinism"] == {"ok": None, "n": 0, "ids": [], "diffs": [], "off": True}


def test_the_sample_is_fixed_by_id_hash_not_by_order():
    ids = [f"s{i}" for i in range(100)]
    a, b = recheck_ids(ids, 8), recheck_ids(list(reversed(ids)), 8)
    assert a == b and len(a) == 8 and a != ids[:8]
    assert sorted(recheck_ids(ids[:5], 8)) == sorted(ids[:5])          # fewer samples than asked: all of them


def test_recheck_logs_compares_two_sets_of_rows_by_id():
    """The GPU eval job's form: main rows vs the repeat part's rows (same ids), scored the same way."""
    main = {"a": 1.0, "b": 0.5, "c": -2.0}
    assert recheck_logs(main, {"a": 1.0, "c": -2.0}) == {"ok": True, "n": 2, "ids": ["a", "c"], "diffs": []}
    r = recheck_logs(main, {"a": 1.0, "c": -2.0000001})
    assert r["ok"] is False and r["diffs"] == [{"id": "c", "first": -2.0, "again": -2.0000001}]
    r = recheck_logs(main, {"z": 1.0})
    assert r["ok"] is False and r["diffs"] == [{"id": "z", "first": None, "again": 1.0}]
