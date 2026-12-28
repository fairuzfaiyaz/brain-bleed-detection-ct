import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_notebook  # noqa: E402


def test_notebook_matches_the_code_and_has_no_outputs():
    saved = nbformat.read(build_notebook.OUT, 4)
    nbformat.validate(saved)
    assert [c.source for c in saved.cells] == [c.source for c in build_notebook.build().cells]
    assert all(not c.get("outputs") for c in saved.cells)
