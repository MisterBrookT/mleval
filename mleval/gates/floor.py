"""Floor: each quality metric of the candidate vs the last kept on the same items. A drop fails only when it is larger
than cfg["max_drop"] AND (when a paired range is given) the range is all below 0. Tendency: abs(long bias) may not
grow by more than cfg["tendency_max_growth"]. A missing (None / n/a / NaN) cell is skipped, named in `skipped`."""


def check(cand, kept, cfg, ranges=None):
    ranges = ranges or {}
    reasons, skipped = [], []
    for k in sorted(set(cand) & set(kept)):
        a, b = cand[k], kept[k]
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or a != a or b != b:   # a != a: NaN
            skipped.append(k); continue
        if k == "tendency":
            if abs(a) - abs(b) > cfg["tendency_max_growth"]:
                reasons.append(f"tendency |long bias| grew {abs(a) - abs(b):.3f} > {cfg['tendency_max_growth']}")
            continue
        drop = b - a
        sure = k not in ranges or ranges[k][1] < 0
        if drop > cfg["max_drop"] and sure:
            reasons.append(f"{k} dropped {drop:.1f} > {cfg['max_drop']}")
    return {"ok": not reasons, "reasons": reasons, "skipped": skipped}
