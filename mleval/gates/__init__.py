"""mleval gates: floor (quality may not drop vs the last kept) and trust (money: beats a baseline on the same items,
deflated Sharpe, PBO, purged walk-forward, live trades). Generic like core: stdlib + mleval.core only."""
from mleval.gates import floor, trust

__all__ = ["floor", "trust"]
