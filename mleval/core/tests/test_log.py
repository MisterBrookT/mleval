"""The EvalLog is the one file per (task, solver) run; re-scoring reads it and never reruns the solver."""
import gzip, json

import pytest

from mleval.core import Dataset, EvalLog, EvalLogError, Sample, Score, run, rescore


def ds():
    return Dataset("toy", [Sample(id=f"s{i}", input=f"q{i}", target=i % 2, metadata={"w": i}) for i in range(4)])


def parity(sample):
    return sample.id[-1] in "13"


def exact(sample, answer):
    return Score(value=float(answer == bool(sample.target)), answer=answer)


def test_run_writes_one_log_with_manifest_and_samples(tmp_path):
    log = run(ds(), parity, exact, tmp_path / "out", solver_id="parity")
    assert (tmp_path / "out" / "outputs.jsonl.gz").exists() and (tmp_path / "out" / "outputs.manifest.json").exists()
    back = EvalLog.read(tmp_path / "out")
    assert back.manifest["dataset"] == {"name": "toy", "sha256": ds().sha256(), "n": 4}
    assert back.manifest["solver"] == "parity" and back.manifest["n_answered"] == 4
    assert [r["id"] for r in back.records] == ["s0", "s1", "s2", "s3"]
    assert all(r["score"]["value"] == 1.0 for r in back.records)
    assert log.manifest == back.manifest


def test_rescore_reads_the_log_and_never_calls_the_solver(tmp_path):
    run(ds(), parity, exact, tmp_path / "out", solver_id="parity")
    flip = lambda s, a: Score(value=float(a != bool(s.target)), answer=a)
    log = rescore(tmp_path / "out", ds(), flip)
    assert [r["score"]["value"] for r in log.records] == [0.0] * 4


def test_rescore_refuses_a_log_of_another_dataset(tmp_path):
    run(ds(), parity, exact, tmp_path / "out", solver_id="parity")
    other = Dataset("toy", [Sample(id="s0", input="changed", target=0)])
    with pytest.raises(EvalLogError, match="dataset"):
        rescore(tmp_path / "out", other, exact)


def test_a_solver_error_is_a_named_null_answer(tmp_path):
    def bad(s):
        if s.id == "s2":
            raise ValueError("parse fail")
        return parity(s)
    log = run(ds(), bad, exact, tmp_path / "out", solver_id="bad")
    r = {x["id"]: x for x in log.records}["s2"]
    assert r["answer"] is None and "parse fail" in r["error"] and r["score"] is None
    assert log.manifest["n_answered"] == 3


def test_log_bytes_are_deterministic(tmp_path):
    run(ds(), parity, exact, tmp_path / "a", solver_id="p", created="t")
    run(ds(), parity, exact, tmp_path / "b", solver_id="p", created="t")
    for f in ("outputs.jsonl.gz", "outputs.manifest.json"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()
