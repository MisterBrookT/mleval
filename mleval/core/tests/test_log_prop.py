"""Invariants of the EvalLog: the dataset sha256 is the same for equal samples and changes with any id / input /
target; the recheck sample is the same ids for any dataset order; a deterministic run writes the same bytes twice and
rescore with the same scorer gives the same records."""
# passes-on-base: invariant property, no bug fixed (docs/code_quality.md "Invariants")
import tempfile
from pathlib import Path

from hypothesis import given, settings, strategies as st

from mleval.core import Dataset, Sample, recheck_ids, rescore, run

S = settings(database=None, derandomize=True, deadline=None, max_examples=40)
rows = st.lists(st.tuples(st.text("abc", min_size=1, max_size=4), st.integers(-9, 9), st.integers(0, 3)),
                min_size=1, max_size=12, unique_by=lambda r: r[0])


def ds(rs):
    return Dataset("d", [Sample(i, x, y) for i, x, y in rs])


@S
@given(rows, st.integers(0, 2), st.data())
def test_dataset_sha_stable_and_moves_with_any_field(rs, f, data):
    assert ds(rs).sha256() == ds(list(rs)).sha256()
    k = data.draw(st.integers(0, len(rs) - 1)); r = list(rs[k]); r[f] = r[f] + ("z" if f == 0 else 100); rs2 = rs[:k] + [tuple(r)] + rs[k + 1:]
    if len({x[0] for x in rs2}) == len(rs2):
        assert ds(rs).sha256() != ds(rs2).sha256()


@S
@given(rows, st.integers(1, 20), st.randoms())
def test_recheck_ids_ignore_dataset_order(rs, n, rnd):
    ids = [r[0] for r in rs]; sh = list(ids); rnd.shuffle(sh)
    assert recheck_ids(ids, n) == recheck_ids(sh, n) and len(recheck_ids(ids, n)) == min(n, len(ids))


@S
@given(rows)
def test_run_bytes_deterministic_and_rescore_same(rs):
    solver, scorer = (lambda s: s.input * 2), (lambda s, a: float(a == s.target))
    with tempfile.TemporaryDirectory() as t:
        a, b = Path(t, "a"), Path(t, "b")
        run(ds(rs), solver, scorer, a, "s"); run(ds(rs), solver, scorer, b, "s")
        assert all((a / f).read_bytes() == (b / f).read_bytes() for f in ("outputs.jsonl.gz", "outputs.manifest.json"))
        before = (a / "outputs.jsonl.gz").read_bytes()
        rescore(a, ds(rs), scorer)
        assert (a / "outputs.jsonl.gz").read_bytes() == before
