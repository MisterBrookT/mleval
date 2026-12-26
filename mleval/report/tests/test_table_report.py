"""One cross-run report. Rows = solvers, columns = metrics; a cell is a number, n/a (needs X) or pending (needs RUN);
one decision row per solver from the gates. Same input -> same bytes."""
from mleval.core import NA
from mleval.report import Pending, render, to_json

COLS = [("trading", "bp/trade", 1), ("gradedness", "gradedness", 1), ("general", "general", 3)]
ROWS = {
    "model-a": {"trading": {"value": 2.04, "n": 1000, "range": (-1.0, 5.0)}, "gradedness": {"value": 50.0, "n": 1200},
             "general": {"value": 0.5, "n": 10}},
    "rules-a": {"trading": {"value": 3.06, "n": 2000, "range": None}, "gradedness": NA("needs probs"),
                "general": NA("needs general benches")},
    "model-b": {},
}
DEC = {"model-a": {"decision": "reject", "reasons": ["deflated Sharpe 0.90 < 0.95"]},
       "rules-a": {"decision": "candidate", "reasons": ["live trades still needed: 200"]}}


def test_cells_numbers_na_and_pending():
    t = render(ROWS, COLS, DEC, pending={"model-b": Pending("eval job: run eval --model model-b")})
    lines = t.splitlines()
    assert lines[0] == "| solver | bp/trade | gradedness | general | decision |"
    nb = next(l for l in lines if l.startswith("| rules-a |"))
    assert "| 3.1 (2,000) |" in nb and "n/a (needs probs)" in nb and "n/a (needs general benches)" in nb
    assert nb.endswith("| candidate: live trades still needed: 200 |")
    v = next(l for l in lines if l.startswith("| model-a |"))
    assert "2.0 [-1.0, 5.0] (1,000)" in v and "0.500 (10)" in v and "reject: deflated Sharpe 0.90 < 0.95" in v
    v6 = next(l for l in lines if l.startswith("| model-b |"))
    assert v6.count("pending (needs eval job: run eval --model model-b)") == 3 and v6.endswith("| - |")


def test_a_missing_cell_is_never_blank():
    t = render({"x": {"trading": {"value": 1.0, "n": 3}}}, COLS, {})
    row = next(l for l in t.splitlines() if l.startswith("| x |"))
    assert "pending (needs run)" in row and "||" not in row.replace(" ", "")


def test_json_is_deterministic():
    a = to_json(ROWS, COLS, DEC); b = to_json(dict(reversed(ROWS.items())), COLS, DEC)
    assert a == b and '"n/a (needs probs)"' in a


def test_str_and_pending_cells_print_as_is_and_no_decision_column():
    t = render({"model-c": {"general": "1/2", "trading": Pending("GPU run")}}, COLS, label="model")
    assert t.splitlines()[0] == "| model | bp/trade | gradedness | general |"
    assert t.splitlines()[1] == "|---|---|---|---|"
    assert t.splitlines()[2] == "| model-c | pending (needs GPU run) | pending (needs run) | 1/2 |"


def test_cell_is_the_table_format():
    from mleval.report import cell
    assert cell({"value": 0.5004, "n": 100, "range": (0.4, 0.6)}, 3) == "0.500 [0.400, 0.600] (100)"
    assert cell(None, 1) == "pending (needs run)" and cell(NA("needs probs"), 1) == "n/a (needs probs)"
