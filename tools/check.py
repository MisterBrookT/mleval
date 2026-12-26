"""mleval's rule checks (docs/code_quality.md names each one). Stdlib + git; vulture and
pylint symilar come from the dev extra.

    python tools/check.py [lines|dates|layout|dead|dupes|names|size ...]   # default: every check but base and tiers
    python tools/check.py base [origin/main]                             # fails-on-base (pr run)
    python tools/check.py floors                                          # coverage + test count floors (pr run, nightly)
    python tools/check.py commit                                          # the pre-commit hook: ruff on staged + nearest tests
    python tools/check.py run commit|pr|nightly [--write]                 # time the run: total + 10 slowest, budget check
    python tools/check.py hotspots                                        # nightly: fix-churned files"""
import json, os, re, resource, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_LINES = 500                # per .py file, tests included
BUDGET_S = {"commit": 10, "pr": 300, "nightly": 3600}   # whole-run wall budget
COMMIT_CAP_S = 2.0             # a commit-tier test file runs alone within this
TIERS = ROOT / "tools/tiers.json"   # {file: [tier, seconds]} measured in CI; refreshed by `run nightly --write`
DRIFT = 1.5                    # a file's time vs tiers.json more than this far apart, both ways, fails
DRIFT_SLACK_S = 1.0            # ...unless both are under this (CI start noise: one file 0.43-0.86 s across runs)
OPT_OUT = "# passes-on-base:"
FLOORS = ROOT / "tools/floors.json"   # coverage % and test count: only go up
HOT_FIXES = 5                  # a file with this many fix commits in 7 days wants a design look
_D = r"(?:20\d\d-)?(?:0[1-9]|1[0-2])-(?:[0-2]\d|3[01])"
DATED = re.compile(rf"\b(?:owner|{'bro' + 'ok'})\b,? {_D}|\b{_D},? (?:the )?(?:owner|{'bro' + 'ok'})\b|\baudit {_D}", re.I)
NAMES = re.compile(r"\b(?:" + "|".join(["bro" + "ok", "tang" + "yinghao"]) + r")\b", re.I)


def _git(*a, root=ROOT):
    return subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, check=True).stdout


def _files(*pats):
    return [f for f in _git("ls-files", *pats).split() if not f.startswith("refer/")]


def check_lines():
    return [f"{f}: {n} lines > {MAX_LINES}" for f in _files("*.py") if (n := len((ROOT / f).read_text().splitlines())) > MAX_LINES]


def check_dates():
    """No dated owner notes and no personal names in code or docs (git log has who and when)."""
    bad = []
    for f in _files("*.py", "*.md", "*.toml", "*.yml", "*.txt"):
        for i, line in enumerate((ROOT / f).read_text().splitlines(), 1):
            if DATED.search(line) or NAMES.search(line):
                bad.append(f"{f}:{i}: {line.strip()[:80]}")
    return bad


def check_layout():
    """Tests mirror the code: mleval/<pkg>/tests/test_<module>[_x].py names a module of <pkg>; tests/ holds flow tests."""
    bad = []
    for f in _files("mleval/*/tests/test_*.py"):
        p = Path(f); mods = {m.stem for m in (ROOT / p.parent.parent).glob("*.py")}
        if not any(p.stem == f"test_{m}" or p.stem.startswith(f"test_{m}_") for m in mods):
            bad.append(f"{f}: no module {p.parent.parent}/<name>.py for it")
    return bad


def check_dead():
    r = subprocess.run([sys.executable, "-m", "vulture", "mleval", "tools", "--min-confidence", "61"], cwd=ROOT,
                       capture_output=True, text=True)
    return r.stdout.splitlines()


def check_dupes():
    src = [f for f in _files("mleval/*.py", "tools/*.py") if "/tests/" not in f]
    r = subprocess.run([sys.executable, "-m", "pylint.checkers.symilar", "-d", "6", *src], cwd=ROOT, capture_output=True, text=True)
    m = re.search(r"duplicates=(\d+)", r.stdout)
    return [] if m and m.group(1) == "0" else [r.stdout.strip()[-400:]]


def check_base(base="origin/main"):
    """Every new or changed test file fails on the merge base, unless it says `# passes-on-base: <reason>`."""
    mb = _git("merge-base", "HEAD", base).strip()
    changed = [f for f in _git("diff", "--name-only", "--diff-filter=AM", mb, "HEAD").split()
               if Path(f).name.startswith("test_") and f.endswith(".py") and not f.startswith("tools/")]
    todo = [f for f in changed if OPT_OUT not in (ROOT / f).read_text()]
    if not todo:
        return []
    bad, wt = [], Path(tempfile.mkdtemp()) / "base"
    _git("worktree", "add", "-q", "--detach", str(wt), mb)
    try:
        for f in todo:
            (wt / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy(ROOT / f, wt / f)
        env = {**os.environ, "PYTHONPATH": str(wt)}
        for f in todo:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f], cwd=wt, env=env, capture_output=True)
            if r.returncode == 0:
                bad.append(f"{f} passes on the merge base: it would not catch the bug (or add `{OPT_OUT} <reason>`)")
    finally:
        _git("worktree", "remove", "--force", str(wt))
    return bad


def _child_cpu():
    u = resource.getrusage(resource.RUSAGE_CHILDREN); return u.ru_utime + u.ru_stime


def check_run(run="pr", write=False):
    """Time every test file alone; cost = min(wall, CPU) (load stretches wall, not CPU). Prints the run total and the 10
    slowest. Fails: a file over the commit cap, a file whose cost is > DRIFT x apart from tools/tiers.json (either way),
    a file missing from it, or the total over 2x the run budget (over 1x warns). write: refresh tools/tiers.json."""
    rec = json.loads(TIERS.read_text()) if TIERS.exists() else {}
    times, bad = {}, []
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--collect-only"], cwd=ROOT, capture_output=True)  # warm: .pyc, imports
    for f in _files("*test_*.py"):
        t, c = time.perf_counter(), _child_cpu()
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f], cwd=ROOT, capture_output=True)
        s = min(time.perf_counter() - t, _child_cpu() - c); times[f] = s
        if r.returncode or s > COMMIT_CAP_S:
            bad.append(f"{f}: {'failed' if r.returncode else f'{s:.2f} s > {COMMIT_CAP_S} s commit cap'}")
        if not write:
            old = rec.get(f, [None, None])[1]
            if old is None:
                bad.append(f"{f}: not in tools/tiers.json (python tools/check.py run nightly --write)")
            elif max(s, old) > DRIFT_SLACK_S and max(s, old) > DRIFT * min(s, old):
                bad.append(f"{f}: {s:.2f} s vs {old:.2f} s in tools/tiers.json (> {DRIFT}x apart)")
    if any("tiers.json" in b for b in bad):
        print("measured (tools/tiers.json from this host):", json.dumps({f: ["commit", round(s, 2)] for f, s in sorted(times.items())}))
    if write:
        TIERS.write_text(json.dumps({f: ["commit", round(s, 2)] for f, s in sorted(times.items())}, indent=1) + "\n")
    total, cap = sum(times.values()), BUDGET_S[run]
    print(f"{run} run: {total:.1f} s of {cap} s budget, {len(times)} test files; 10 slowest:")
    print("".join(f"  {s:6.2f} s  {f}\n" for f, s in sorted(times.items(), key=lambda x: -x[1])[:10]), end="")
    if total > 2 * cap:
        bad.append(f"{run} run {total:.1f} s > 2x budget {cap} s")
    elif total > cap:
        print(f"WARNING: {run} run {total:.1f} s over budget {cap} s")
    return bad


def nearest(changed):
    """The tests nearest a change: a changed test runs itself; <pkg>/<mod>.py runs <pkg>/tests/test_<mod>[_x].py; a .py
    with no such test (an __init__, tools/) runs the flow tests in tests/."""
    out = set()
    for c in changed:
        p = Path(c)
        if p.suffix != ".py":
            continue
        if p.name.startswith("test_"):
            out.add(c)
            continue
        near = [f for f in _files(f"{p.parent}/tests/test_*.py") if Path(f).stem == f"test_{p.stem}" or Path(f).stem.startswith(f"test_{p.stem}_")]
        out |= set(near or _files("tests/test_*.py"))
    return sorted(f for f in out if (ROOT / f).exists())


def commit_line(total, parts):
    name, s = max(parts, key=lambda p: p[1]) if parts else ("nothing", 0)
    cap = BUDGET_S["commit"]
    return f"check: {total:.1f} s (slowest: {name} {s:.1f} s)" + (f"; WARNING over the {cap} s budget" if total > cap else "")


def check_commit():
    t0, parts, bad = time.perf_counter(), [], []
    staged = [f for f in _git("diff", "--cached", "--name-only", "--diff-filter=ACMR").split() if f.endswith(".py")]
    if staged:
        t = time.perf_counter(); r = subprocess.run([sys.executable, "-m", "ruff", "check", "-q", *staged], cwd=ROOT)
        parts.append(("ruff", time.perf_counter() - t)); bad += ["ruff"] * bool(r.returncode)
    tests = nearest(staged)
    if tests:
        t = time.perf_counter(); env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x", *tests], cwd=ROOT, env=env, capture_output=True, text=True)
        parts.append((f"tests ({len(tests)} files)", time.perf_counter() - t)); bad += [r.stdout[-1500:]] * bool(r.returncode)
    print(commit_line(time.perf_counter() - t0, parts))
    return bad


def check_names():
    """Runs and tiers share one set of names (commit / pr / nightly); the old words are gone."""
    old = re.compile(r"\b(?:[Ll]ayers?|night|ci tier|tier ci)\b|\bci\b(?= (?:tier|run))")
    bad = []
    for f in _files("*.py", "*.md", "*.yml", "*.json"):
        if f == "tools/check.py" or f.startswith("tools/tests/"):
            continue
        bad += [f"{f}:{i}: {l.strip()[:80]}" for i, l in enumerate((ROOT / f).read_text().splitlines(), 1) if old.search(l)]
    return bad


def check_floors():
    """pytest --cov over everything (cov.json + the collected count) vs tools/floors.json."""
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--cov=mleval", "--cov-report=json:cov.json"],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        return ["tests failed:\n" + r.stdout[-2000:]]
    cov = json.loads((ROOT / "cov.json").read_text())["totals"]["percent_covered"]
    n = int(re.search(r"(\d+) passed", r.stdout).group(1))
    f = json.loads(FLOORS.read_text()); print(f"coverage {cov:.2f}% (floor {f['coverage']}), tests {n} (floor {f['tests']})")
    bad = [f"coverage {cov:.2f}% < floor {f['coverage']}"] * (cov < f["coverage"]) + [f"{n} tests < floor {f['tests']}"] * (n < f["tests"])
    return bad


def src_lines():
    """Source lines: every tracked .py outside tests (the size that may only go down)."""
    return sum(len((ROOT / f).read_text().splitlines()) for f in _files("mleval/*.py", "tools/*.py")
               if "/tests/" not in f and not Path(f).name.startswith("test_"))


def check_size():
    """Source lines only go down: at most `src_lines` in tools/floors.json."""
    n, cap = src_lines(), json.loads(FLOORS.read_text())["src_lines"]
    c901 = [l for l in (ROOT / "pyproject.toml").read_text().splitlines() if "C901" in l and "=" in l and "select" not in l]
    return ([f"{n} source lines > {cap} (tools/floors.json src_lines): delete before adding"] * (n > cap)
            + [f"pyproject.toml ignores C901 (baseline 0 files): {l.strip()}" for l in c901])


def check_hotspots():
    log = _git("log", "--since=7 days ago", "--name-only", "--format=@%s")
    hits, fix = {}, False
    for line in log.splitlines():
        if line.startswith("@"):
            fix = bool(re.match(r"@(fix|bug)", line, re.I))
        elif line.endswith(".py") and fix:
            hits[line] = hits.get(line, 0) + 1
    return [f"{f}: {k} fix commits in 7 days: look at the design" for f, k in sorted(hits.items()) if k >= HOT_FIXES]


CHECKS = {"lines": check_lines, "dates": check_dates, "layout": check_layout, "dead": check_dead, "dupes": check_dupes,
          "base": check_base, "run": check_run, "names": check_names, "floors": check_floors, "hotspots": check_hotspots,
          "commit": check_commit, "size": check_size}
DEFAULT = ["lines", "dates", "layout", "dead", "dupes", "names", "size"]


def main(argv):
    names = [a for a in argv if a in CHECKS] or DEFAULT
    rest = [a for a in argv if a not in CHECKS]
    rc = 0
    for n in names:
        bad = (CHECKS[n](*rest) if n == "base" else check_run(next((a for a in rest if a in BUDGET_S), "pr"), "--write" in rest) if n == "run" else CHECKS[n]())
        if n != "commit" or bad:   # the commit hook prints its one line itself
            print(f"{n:7} {'FAIL' if bad else 'pass'}")
        print("".join(f"    - {b}\n" for b in bad), end="")
        rc |= bool(bad)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
