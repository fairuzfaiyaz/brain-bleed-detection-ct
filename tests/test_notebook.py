import sys
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_notebook  # noqa: E402


@pytest.mark.parametrize("name", build_notebook.NOTEBOOKS)
def test_notebook_matches_the_code_and_has_no_outputs(name):
    saved = nbformat.read(build_notebook.FOLDER / name, 4)
    nbformat.validate(saved)
    fresh = build_notebook.NOTEBOOKS[name]()
    assert [c.source for c in saved.cells] == [c.source for c in fresh.cells]
    assert all(not c.get("outputs") for c in saved.cells)
