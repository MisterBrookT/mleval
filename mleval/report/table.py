"""render(rows, cols, decisions, pending) -> markdown; to_json(...) -> the same as sorted JSON.

rows: {solver: {metric id: {value, n, range} | NA | missing}}; cols: [(metric id, title, decimals)];
decisions: {solver: {decision, reasons}} (gates), or None for a table without a decision column; pending: {solver:
Pending(what run makes it)}. label: the first column's title (default "solver").
A cell: "value [lo, hi] (n)", "n/a (needs X)" from the registry, or "pending (needs RUN)"; never blank, never 0.
A str or Pending cell is printed as is (a domain's own format, e.g. "5/9" or a per-cell pending reason)."""
import json
from dataclasses import dataclass

from mleval.core import NA


@dataclass(frozen=True)
class Pending:
    needs: str = "run"

    def __str__(self):
        return f"pending (needs {self.needs})"


def _cell(x, k, pend):
    if isinstance(x, (NA, Pending, str)):
        return str(x)
    if not isinstance(x, dict) or x.get("value") is None:
        return str(pend)
    s = f"{x['value']:.{k}f}"
    if x.get("range"):
        s += f" [{x['range'][0]:.{k}f}, {x['range'][1]:.{k}f}]"
    return s + (f" ({x['n']:,})" if x.get("n") is not None else "")


def cell(x, k, pend=None):
    """One cell as the table prints it: {value, n, range} with k decimals, NA, Pending or a str (as is)."""
    return _cell(x, k, pend or Pending())


def _dec(d):
    if not d:
        return "-"
    return d["decision"] + (": " + "; ".join(d["reasons"]) if d["reasons"] else "")


def render(rows, cols, decisions=None, pending=None, label="solver"):
    pending, dc = pending or {}, decisions is not None
    L = [f"| {label} | " + " | ".join(t for _, t, _ in cols) + (" | decision |" if dc else " |"),
         "|---" * (len(cols) + 1 + dc) + "|"]
    for s in rows:
        p = (pending[s] if s in pending else Pending())
        L.append(f"| {s} | " + " | ".join(_cell(rows[s].get(m), k, p) for m, _, k in cols)
                 + (f" | {_dec(decisions.get(s))} |" if dc else " |"))
    return "\n".join(L) + "\n"


def to_json(rows, cols, decisions, pending=None):
    pending = pending or {}
    out = {s: {"cells": {m: _cell(rows[s].get(m), k, (pending[s] if s in pending else Pending())) for m, _, k in cols},
               "decision": (decisions or {}).get(s)} for s in rows}
    return json.dumps({"columns": [m for m, _, _ in cols], "rows": out}, indent=1, sort_keys=True) + "\n"
