"""The M3 notebook, m3_models.ipynb, as it is in git (the brief: it runs from the start to the end, Restart and Run All).

The notebook is not run here (its training takes minutes, and it needs requirements-notebook.txt). These tests read
what it saved when it last ran: every code cell ran once, in order, from a fresh kernel, with no error, and its
numbers are the saved ones, the numbers of the page and of the app.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "m3_models.ipynb"


def code_cells() -> list[dict]:
    return [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]


def printed() -> str:
    """Everything the notebook's code cells printed."""
    return "".join("".join(o["text"]) for c in code_cells() for o in c["outputs"] if o["output_type"] == "stream")


def test_ran_from_start_to_end_without_errors():
    cells = code_cells()
    assert [c["execution_count"] for c in cells] == list(range(1, len(cells) + 1)), "not run in one go from a fresh kernel"
    errors = [o.get("ename") for c in cells for o in c["outputs"] if o["output_type"] == "error"]
    assert not errors, f"the notebook stopped on an error: {errors}"


def test_its_predictions_are_the_saved_ones():
    text = printed()
    assert "the same rows in the same order: True" in text
    assert re.search(r"the largest difference from the saved predictions: 0\.000000 deg", text), text


def test_its_final_model_is_the_apps_model():
    assert re.search(r"from the app's model: 0\.000000 deg on every row, 0\.000000 deg on the app's 40 check cycles", printed())


def test_the_30_rows_say_whether_the_model_was_right():
    assert re.search(r"right \(error at most 0\.5 deg\): \d+ of the 30; on the whole test", printed())
