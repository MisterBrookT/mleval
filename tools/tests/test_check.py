"""tools/check.py: each rule check fails on a planted bad case and passes on the repo; docs/code_quality.md names only
checks that exist."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check as C  # noqa: E402


def test_repo_passes_the_default_checks():
    assert C.main([]) == 0


def test_dated_owner_note_and_name_are_caught():
    who, d = "bro" + "ok", "12-0" + "2"
    assert C.DATED.search(f"# {who} 2026-{d}: keep it") and C.DATED.search(f"(the owner {d})")
    assert C.DATED.search(f"edges (mleval audit {d})") and C.NAMES.search(f"ask {who.title()}")
    assert not C.DATED.search("week 2026-12-03 of data") and not C.NAMES.search("broken")


def test_lines_cap(tmp_path, monkeypatch):
    f = tmp_path / "big.py"; f.write_text("x = 1\n" * (C.MAX_LINES + 1))
    monkeypatch.setattr(C, "ROOT", tmp_path); monkeypatch.setattr(C, "_files", lambda *p: ["big.py"])
    assert C.check_lines() == [f"big.py: {C.MAX_LINES + 1} lines > {C.MAX_LINES}"]


def test_layout_names_a_test_without_its_module(tmp_path, monkeypatch):
    (tmp_path / "mleval/core/tests").mkdir(parents=True); (tmp_path / "mleval/core/log.py").write_text("")
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.setattr(C, "_files", lambda *p: ["mleval/core/tests/test_log_x.py", "mleval/core/tests/test_nope.py"])
    assert [b.split(":")[0] for b in C.check_layout()] == ["mleval/core/tests/test_nope.py"]


def test_code_quality_doc_names_real_checks():
    doc = (C.ROOT / "docs/code_quality.md").read_text()
    named = set(re.findall(r"`check\.py (\w+)`", doc))
    assert named and named <= set(C.CHECKS), named - set(C.CHECKS)
    for p in re.findall(r"`((?:tools|tests|mleval|\.github)/[\w./-]+)`", doc):
        assert (C.ROOT / p).exists(), p


def test_old_run_names_are_caught():
    import re as _re
    src = (C.ROOT / "tools/check.py").read_text()
    old = _re.search(r'old = re.compile\(r"(.+)"\)', src).group(1).replace("\\\\", "\\")
    pat = _re.compile(old)
    for line in ["## " + "Lay" + "ers", "the ni" + "ght tier", "tier c" + "i"]:
        assert pat.search(line), line
    assert not pat.search("the pr run and the nightly run")


def _fake_run(monkeypatch, tmp_path, walls, recorded):
    """Each file takes the next wall time; CPU is huge, so cost = wall."""
    monkeypatch.setattr(C, "_files", lambda *p: list(walls)); monkeypatch.setattr(C, "TIERS", tmp_path / "t.json")
    (tmp_path / "t.json").write_text(json.dumps({f: ["commit", v] for f, v in recorded.items()}))
    class R: returncode = 0
    monkeypatch.setattr(C.subprocess, "run", lambda *a, **k: R())
    clock = iter(x for w in walls.values() for x in (0.0, w)); monkeypatch.setattr(C.time, "perf_counter", lambda: next(clock))
    cpu = iter(x for _ in walls for x in (0.0, 1e9)); monkeypatch.setattr(C, "_child_cpu", lambda: next(cpu))


def test_run_budget_warns_then_fails(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(C, "BUDGET_S", {"pr": 1}); monkeypatch.setattr(C, "COMMIT_CAP_S", 9)
    _fake_run(monkeypatch, tmp_path, {"a": 1.5}, {"a": 1.5})
    assert C.check_run("pr") == [] and "over budget" in capsys.readouterr().out
    _fake_run(monkeypatch, tmp_path, {"a": 2.5}, {"a": 2.5})
    assert C.check_run("pr") == ["pr run 2.5 s > 2x budget 1 s"]


def test_tiers_drift_both_ways(monkeypatch, tmp_path):
    _fake_run(monkeypatch, tmp_path, {"a": 1.5, "b": 0.6, "ok": 1.2, "noise": 0.9, "new": 0.1}, {"a": 0.2, "b": 1.9, "ok": 1.0, "noise": 0.4})
    bad = C.check_run("pr")
    assert [b.split(":")[0] for b in bad] == ["a", "b", "new"], bad   # 7x slower, 3x faster, unrecorded; ok within 1.5x; noise: both under 1 s


def test_write_refreshes_tiers(monkeypatch, tmp_path):
    _fake_run(monkeypatch, tmp_path, {"a": 0.3}, {})
    assert C.check_run("pr", write=True) == [] and json.loads((tmp_path / "t.json").read_text()) == {"a": ["commit", 0.3]}


def test_commit_budget_is_10_s():
    assert C.BUDGET_S["commit"] == 10


def test_commit_runs_the_nearest_tests():
    assert C.nearest(["mleval/core/metric.py"]) == ["mleval/core/tests/test_metric.py", "mleval/core/tests/test_metric_edges.py",
                                                         "mleval/core/tests/test_metric_prop.py"]
    assert C.nearest(["mleval/gates/tests/test_floor.py"]) == ["mleval/gates/tests/test_floor.py"]
    assert C.nearest(["README.md"]) == []
    assert C.nearest(["mleval/__init__.py"]) == ["tests/test_flow_boundary.py", "tests/test_flow_public_api.py",
                                                    "tests/test_flow_readme.py"]


def test_commit_line_total_slowest_and_warning():
    assert C.commit_line(1.2, [("ruff", 0.2), ("tests", 0.9)]) == "check: 1.2 s (slowest: tests 0.9 s)"
    assert C.commit_line(12.0, [("ruff", 11.0)]).endswith("; WARNING over the 10 s budget")
    assert "tools/check.py commit" in (C.ROOT / ".githooks/pre-commit").read_text()


def test_size_only_goes_down(monkeypatch, tmp_path):
    (tmp_path / "f.json").write_text(json.dumps({"coverage": 0, "tests": 0, "src_lines": C.src_lines() - 1}))
    monkeypatch.setattr(C, "FLOORS", tmp_path / "f.json")
    assert C.check_size() and "source lines" in C.check_size()[0]


def test_a_c901_ignore_is_refused(monkeypatch, tmp_path):
    (tmp_path / "pyproject.toml").write_text('[x]\n"a.py" = ["C901"]\n')
    (tmp_path / "f.json").write_text(json.dumps({"src_lines": 10**6}))
    monkeypatch.setattr(C, "ROOT", tmp_path); monkeypatch.setattr(C, "FLOORS", tmp_path / "f.json")
    monkeypatch.setattr(C, "_files", lambda *p: [])
    assert C.check_size() == ['pyproject.toml ignores C901 (baseline 0 files): "a.py" = ["C901"]']
