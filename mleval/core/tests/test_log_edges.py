"""EvalLog edges: repeated ids, a missing manifest, has() on probs/variants, empty dataset."""
import pytest

from mleval.core import Answer, Dataset, EvalLog, EvalLogError, Registry, Sample, run


def test_dataset_refuses_repeated_ids():
    with pytest.raises(EvalLogError, match="repeated"):
        Dataset("d", [Sample("a", 1), Sample("a", 2)])


def test_read_without_manifest_is_named(tmp_path):
    with pytest.raises(EvalLogError, match="no outputs.manifest.json"):
        EvalLog.read(tmp_path)


def test_has_names_probs_and_variants(tmp_path):
    ds = Dataset("d", [Sample("a", 1), Sample("b", 2)])
    log = run(ds, lambda s: Answer(s.input, scores=[0.5], extra={"v": 1}), lambda s, a: 1.0, tmp_path, "x")
    assert EvalLog.read(tmp_path).has() == {"answer", "probs", "variants"} == log.has()


def test_empty_dataset_runs():
    log = run(Dataset("d", []), lambda s: 1, lambda s, a: 1.0, None, "x")
    assert log.records == [] and log.manifest["n_answered"] == 0 and log.has() == set() and log.manifest["determinism"]["ok"]


def test_registry_ids_in_order():
    from mleval.core import Metric
    r = Registry(); r.add(Metric("b", compute=len)); r.add(Metric("a", compute=len))
    assert r.ids() == ["b", "a"]
