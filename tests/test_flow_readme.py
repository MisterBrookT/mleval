"""The README example runs as printed and gives the table shown below it."""
import contextlib, io, re
from pathlib import Path

import mleval

README = (Path(__file__).resolve().parents[1] / "README.md").read_text()


def test_example_prints_the_table_shown():
    code, shown = re.search(r"```python\n(.*?)```.*?```text\n(.*?)```", README, re.S).groups()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "README.md", "exec"), {})
    assert out.getvalue().strip() == shown.strip()


def test_install_line_pins_this_version():
    assert re.findall(r"MisterBrookT/mleval@v([\w.]+)", README) == [mleval.__version__]
