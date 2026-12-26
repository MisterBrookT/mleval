"""Read-out: candidate scores -> renormalised probabilities, option orders, averaging."""
import math

import pytest

from mleval.predict import readout as RO


# ------------------------------------------------------------------ probabilities
def test_probabilities_are_a_softmax_that_sums_to_one():
    p = RO.probabilities([1.0, 2.0, 3.0])
    e = [math.exp(1), math.exp(2), math.exp(3)]
    assert p == pytest.approx([x / sum(e) for x in e]) and sum(p) == pytest.approx(1, abs=1e-12)


def test_logits_and_full_vocabulary_logprobs_give_the_same_probabilities():
    """The torch engine returns logits, vLLM returns log-probabilities over the whole vocabulary: one constant apart."""
    logits = [0.3, -1.2, 2.5, 0.0]
    logprobs = [x - 7.25 for x in logits]
    assert RO.probabilities(logprobs) == pytest.approx(RO.probabilities(logits), abs=1e-12)


def test_large_scores_do_not_overflow():
    assert RO.probabilities([1000.0, 1000.0]) == [0.5, 0.5]
    assert RO.probabilities([-1000.0, -1001.0]) == pytest.approx(RO.probabilities([0.0, -1.0]))


def test_a_candidate_with_no_mass_gets_zero():
    assert RO.probabilities([0.0, -math.inf]) == [1.0, 0.0]


@pytest.mark.parametrize("scores", [[], [math.nan, 0.0], [math.inf, 0.0], [-math.inf, -math.inf]])
def test_scores_that_are_not_an_answer_are_refused(scores):
    with pytest.raises(RO.ReadoutError):
        RO.probabilities(scores)


# ------------------------------------------------------------------ option orders
def test_perm_off_gives_the_fixed_order():
    assert RO.perm_orders(3, 1, "q") == [[0, 1, 2]]


def test_perm_orders_identity_first_distinct_deterministic():
    o = RO.perm_orders(7, 4, "row")
    assert o[0] == list(range(7)) and len(o) == 4 and all(sorted(x) == list(range(7)) for x in o)
    assert len({tuple(x) for x in o}) == 4 and o == RO.perm_orders(7, 4, "row")
    assert len(RO.perm_orders(3, 10, "r")) == 6          # capped at n! distinct orders
    assert RO.perm_orders(7, 4, "row") != RO.perm_orders(7, 4, "another row")


def test_perm_orders_are_pinned():
    """The orders are part of what a served answer is: a change here changes every PERM_K > 1 answer."""
    assert RO.perm_orders(4, 3, "x") == [[0, 1, 2, 3], [2, 0, 1, 3], [1, 3, 0, 2]]


def test_unpermute_maps_back():
    # order[i] = original option shown at letter i; probs per letter -> probs per original option
    assert RO.unpermute([0.7, 0.2, 0.1], [2, 0, 1]) == [0.2, 0.1, 0.7]


def test_perm_average_recovers_order_invariant_model():
    truth = [0.5, 0.3, 0.15, 0.05]
    orders = RO.perm_orders(4, 5, "x")
    shown = [[truth[j] for j in o] for o in orders]          # a perfectly order-invariant model
    assert RO.perm_average(orders, shown) == pytest.approx(truth)


def test_perm_average_cancels_position_bias():
    truth, bias = [0.4, 0.35, 0.25], [2.0, 1.0, 1.0]         # the model likes letter A
    orders = RO.perm_orders(3, 6, "x")                        # all 6 orders: the bias averages out

    def model(o):
        v = [truth[j] * bias[i] for i, j in enumerate(o)]; s = sum(v); return [x / s for x in v]
    fixed = model(orders[0])
    avg = RO.perm_average(orders, [model(o) for o in orders])
    assert abs(avg[0] - truth[0]) < abs(fixed[0] - truth[0]) and sum(avg) == pytest.approx(1)


def test_wrong_shapes_are_refused():
    with pytest.raises(RO.ReadoutError):
        RO.unpermute([0.5, 0.5], [0, 1, 2])
    with pytest.raises(RO.ReadoutError):
        RO.perm_average([[0, 1]], [])
    with pytest.raises(RO.ReadoutError):
        RO.perm_average([], [])


def test_answer_reads_out_each_order_then_averages():
    orders = [[0, 1, 2], [2, 0, 1]]
    scores = [[0.0, 1.0, 2.0], [2.0, 0.0, 1.0]]               # the same model answer, shown in two orders
    assert RO.answer(orders, scores) == pytest.approx(RO.probabilities([0.0, 1.0, 2.0]))


def test_order_key_depends_on_id_question_and_option_keys():
    row = {"id": "api", "question": "Q?", "options": [{"key": "a", "description": "x"}, {"key": "b", "description": "y"}]}
    k = RO.order_key(row)
    assert k == RO.order_key({**row, "options": [{"key": "a", "description": "other text"}, {"key": "b", "description": "y"}]})
    assert k != RO.order_key({**row, "question": "Q2?"}) and k != RO.order_key({**row, "id": "z"})
    assert k != RO.order_key({**row, "options": [{"key": "b", "description": "y"}, {"key": "a", "description": "x"}]})
