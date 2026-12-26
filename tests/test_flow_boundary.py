"""core/gates/report import only mleval.core, themselves and the stdlib (no third-party, no user repo)."""
import ast, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "mleval"


def test_stdlib_only():
    bad = []
    for f in ROOT.rglob("*.py"):
        if "tests" in f.parts:
            continue
        part = f.relative_to(ROOT).parts[0]
        for n in ast.walk(ast.parse(f.read_text())):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) and not n.level else []
            for m in mods:
                top = m.split(".")[0]
                if top == "mleval":
                    if part in ("core",) and not m.startswith("mleval.core"):
                        bad.append(f"{f}: {m}")
                elif top not in sys.stdlib_module_names and top != "__future__":
                    bad.append(f"{f}: {m}")
    assert not bad, bad


def test_no_runtime_dependencies():
    """hypothesis and the dev tools are extras; installing mleval pulls nothing."""
    import tomllib
    p = tomllib.loads((ROOT.parent / "pyproject.toml").read_text())["project"]
    assert p["dependencies"] == [] and "hypothesis" in p["optional-dependencies"]["test"]
