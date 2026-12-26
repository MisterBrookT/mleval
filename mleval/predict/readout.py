"""The probability read-out, as plain functions on lists (no torch, no vLLM, no server).

A question with n options is one prompt; the answer is the next token, read only at the n candidate tokens. An engine
returns one log-scale score per candidate: raw logits or full-vocabulary log-probabilities. Both differ from the
candidate log-probabilities by one constant per prompt, so one softmax over the n scores gives the same renormalised
probabilities for either.

Option-order averaging: with K > 1 the question is asked in K orders, each answer is mapped back to the original
options, and the K answers are averaged. K = 1 is the fixed order."""
import hashlib, json, math, random


class ReadoutError(ValueError):
    pass


def probabilities(scores):
    """Log-scale scores of the candidates -> probabilities that sum to 1 (softmax). -inf = a candidate the engine
    gave no mass (probability 0). Refused: no candidates, NaN, +inf, or no candidate with any mass."""
    scores = [float(s) for s in scores]
    if not scores:
        raise ReadoutError("no candidate scores")
    if any(math.isnan(s) or s == math.inf for s in scores):
        raise ReadoutError(f"candidate scores are not finite: {scores}")
    top = max(scores)
    if top == -math.inf:
        raise ReadoutError("no candidate has any probability mass")
    e = [math.exp(s - top) for s in scores]
    total = sum(e)
    return [x / total for x in e]


def perm_orders(n, k, key):
    """k distinct orders of n options (the given order first), the same for the same key; at most n! orders."""
    k = min(k, math.factorial(n))
    out, seen = [list(range(n))], {tuple(range(n))}
    rng = random.Random(int.from_bytes(hashlib.sha256(f"perm:{key}".encode()).digest()[:8], "big"))
    while len(out) < k:
        o = list(range(n)); rng.shuffle(o)
        if tuple(o) not in seen:
            seen.add(tuple(o)); out.append(o)
    return out


def unpermute(probs, order):
    """Probabilities per shown letter -> per original option (order[i] = the original option shown at letter i)."""
    if len(probs) != len(order):
        raise ReadoutError(f"{len(probs)} probabilities for {len(order)} options")
    back = [0.0] * len(order)
    for i, j in enumerate(order):
        back[j] = probs[i]
    return back


def perm_average(orders, probs):
    """One probability list per order -> the mean per original option."""
    if not orders or len(orders) != len(probs):
        raise ReadoutError(f"{len(probs)} answers for {len(orders)} orders")
    v = [unpermute(p, o) for o, p in zip(orders, probs)]
    return [sum(c) / len(v) for c in zip(*v)]


def order_key(row):
    """What the K orders of a question are drawn from: its id, its text and its option keys."""
    return row["id"] + json.dumps([row["question"], [o["key"] for o in row["options"]]], ensure_ascii=False)


def answer(orders, scores):
    """Scores of one question (one list per order) -> probabilities per original option."""
    return perm_average(orders, [probabilities(s) for s in scores])
