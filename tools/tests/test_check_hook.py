"""Run the real hook with two disposable repositories."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


# If the hook leaks GIT_INDEX_FILE, this test writes to the outer commit's index.
PLANTED = '''import subprocess
from pathlib import Path


def test_nested_git_uses_its_own_repo():
    inner = Path(r"{inner}")
    (inner / "n.txt").write_text("n\\n")
    ident = ["-c", "user.name=n", "-c", "user.email=n@n", "-c", "commit.gpgsign=false"]   # env identities are stripped
    run = lambda *a: subprocess.run(["git", "-C", str(inner), *ident, *a], capture_output=True, text=True, check=True).stdout
    run("add", "n.txt"); run("commit", "-qm", "nested")
    assert run("ls-tree", "--name-only", "HEAD").split() == ["n.txt", "seed"]
'''


def _git_free(cwd, *a, env, check=True):
    return subprocess.run(["git", "-C", str(cwd), *a], capture_output=True, text=True, env=env, check=check)


def test_hook_nested_git_leaves_outer_untouched_under_an_alternate_index(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}   # never inherit the live commit's index
    env |= {"HOME": str(tmp_path), "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    outer, inner = tmp_path / "outer", tmp_path / "inner"
    for d in (outer, inner):
        d.mkdir(); _git_free(d, "init", "-q", env=env)
    (inner / "seed").write_text("s\n"); _git_free(inner, "add", "seed", env=env); _git_free(inner, "commit", "-qm", "seed", env=env)
    (outer / "tools/tests").mkdir(parents=True); (outer / ".githooks").mkdir(); (outer / ".venv/bin").mkdir(parents=True)
    shutil.copy(ROOT / "tools/check.py", outer / "tools/check.py"); shutil.copy(ROOT / ".githooks/pre-commit", outer / ".githooks/pre-commit")
    py = outer / ".venv/bin/python"; py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'); py.chmod(0o755)
    (outer / ".githooks/pre-commit").chmod(0o755); _git_free(outer, "config", "core.hooksPath", ".githooks", env=env)
    (outer / "tools/tests/test_planted.py").write_text(PLANTED.format(inner=inner))
    env["GIT_INDEX_FILE"] = str(tmp_path / "alt-index")
    _git_free(outer, "add", "tools/tests/test_planted.py", env=env)
    r = _git_free(outer, "commit", "-qm", "planted", env=env, check=False)
    assert r.returncode == 0 and "check:" in r.stdout + r.stderr, r.stdout + r.stderr   # the hook ran the staged planted test
    assert _git_free(outer, "ls-tree", "-r", "--name-only", "HEAD", env=env).stdout.split() == ["tools/tests/test_planted.py"]
    assert _git_free(inner, "ls-tree", "--name-only", "HEAD", env=env).stdout.split() == ["n.txt", "seed"]   # nested commit is the inner's own
    assert "n.txt" not in _git_free(outer, "ls-files", env=env).stdout and not (outer / "n.txt").exists()
