"""The README's code samples must keep running: documentation that rots is worse than none."""

import re
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

README = Path(__file__).resolve().parents[1] / "README.md"
BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S)
# the architecture sketch is pseudo-code with a literal ``...``
RUNNABLE = [b for b in BLOCKS if "(self, ...)" not in b]


def test_readme_has_examples():
    assert len(RUNNABLE) >= 9


@pytest.mark.parametrize("block", RUNNABLE, ids=[b.strip().splitlines()[0][:50] for b in RUNNABLE])
def test_readme_example_runs(block, capsys):
    exec(compile(block, "<README>", "exec"), {"__name__": "__readme__"})
    capsys.readouterr()
