"""Invariants: the key is the same for equal inputs in any dict key order, changes when any of items / render /
weights / decode changes; items_hash ignores label keys (also inside parts) and moves with any other field; check_same
returns the one shared key and refuses a mix."""
# passes-on-base: invariant property, no bug fixed (docs/code_quality.md "Invariants")
import pytest
from hypothesis import given, settings, strategies as st

from mleval.predict import cachekey as CK

S = settings(database=None, derandomize=True, deadline=None, max_examples=40)
leaf = st.one_of(st.integers(-5, 5), st.text("xyz", max_size=4), st.booleans(), st.none())
obj = st.dictionaries(st.text("abcdef", min_size=1, max_size=3), leaf, max_size=5)
LABELS = ("y", "move")


def shuffled(d):
    return dict(reversed(list(d.items())))


@S
@given(obj, st.text("xyz", max_size=5), st.text("xyz", max_size=5), obj)
def test_key_stable_for_equal_inputs_in_any_key_order(items, render, weights, dec):
    assert CK.key(items, render, weights, dec) == CK.key(shuffled(items), render, weights, shuffled(dec))
    assert CK.digest(dec) == CK.digest(shuffled(dec))


@S
@given(st.lists(st.text("xyz", max_size=5), min_size=4, max_size=4, unique=True), st.integers(0, 3))
def test_key_changes_with_any_field(vals, field):
    a = dict(zip(("items", "render", "weights", "dec"), ["x"] * 4))
    b = dict(a); b[list(a)[field]] = vals[field] + "!"
    assert CK.key(*a.values()) != CK.key(*b.values())
    assert CK.key(*a.values()) != CK.launch_key("x", "x", "x", "y")


@S
@given(st.lists(obj, min_size=1, max_size=5), st.integers(-9, 9), st.text("pq", min_size=1, max_size=3))
def test_items_hash_ignores_labels_moves_with_the_rest(rows, label, field):
    rows = [{**r, "parts": [dict(r)]} for r in rows]
    relabel = [{**r, "y": label, "parts": [{**p, "move": label} for p in r["parts"]]} for r in rows]
    assert CK.items_hash(rows, LABELS) == CK.items_hash(relabel, LABELS)
    moved = [{**rows[0], field: "new"}] + rows[1:]
    assert CK.items_hash(rows, LABELS) != CK.items_hash(moved, LABELS)


@S
@given(st.lists(st.sampled_from(["k1", "k2", None]), min_size=1, max_size=8))
def test_check_same_one_key_or_refused(ks):
    batches = {f"b{i}.jsonl": [{"ck": k}] for i, k in enumerate(ks)}
    if len(set(ks)) == 1:
        assert CK.check_same(batches) == ks[0]
    else:
        with pytest.raises(ValueError):
            CK.check_same(batches)
