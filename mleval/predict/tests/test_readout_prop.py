"""Invariants: probabilities sum to 1, are in [0, 1], keep the score order and ignore a constant shift (logits vs
log-probabilities); option orders are distinct permutations, the given order first, the same for the same key; the
averaged answer of one prompt shown in K orders equals the answer when every order saw the same per-option scores."""
# passes-on-base: invariant property, no bug fixed (docs/code_quality.md "Invariants")
import math

import pytest
from hypothesis import given, settings, strategies as st

from mleval.predict import readout as RO

S = settings(database=None, derandomize=True, deadline=None, max_examples=80)
scores = st.lists(st.floats(-200, 200), min_size=1, max_size=8)


@S
@given(scores, st.floats(-1e3, 1e3))
def test_probabilities_sum_to_one_keep_order_and_ignore_a_shift(s, c):
    p = RO.probabilities(s)
    assert sum(p) == pytest.approx(1, abs=1e-9) and all(0 <= x <= 1 for x in p)
    assert all(p[i] <= p[j] for i in range(len(s)) for j in range(len(s)) if s[i] < s[j])
    assert RO.probabilities([x + c for x in s]) == pytest.approx(p, abs=1e-9)


@S
@given(scores, st.data())
def test_probabilities_follow_a_reorder_of_the_scores(s, data):
    perm = data.draw(st.permutations(range(len(s))))
    p = RO.probabilities(s)
    assert RO.probabilities([s[i] for i in perm]) == pytest.approx([p[i] for i in perm], abs=1e-12)


@S
@given(st.integers(1, 6), st.integers(1, 30), st.text("abcxyz", max_size=10))
def test_perm_orders_distinct_permutations_first_is_given(n, k, key):
    o = RO.perm_orders(n, k, key)
    assert o[0] == list(range(n)) and len(o) == min(k, math.factorial(n))
    assert all(sorted(x) == list(range(n)) for x in o) and len({tuple(x) for x in o}) == len(o)
    assert RO.perm_orders(n, k, key) == o


@S
@given(scores, st.integers(1, 6))
def test_answer_maps_every_order_back_to_the_options(s, k):
    orders = RO.perm_orders(len(s), k, "q")
    shown = [[s[j] for j in o] for o in orders]          # the engine sees option order[i] at letter i
    assert RO.answer(orders, shown) == pytest.approx(RO.probabilities(s), abs=1e-9)
