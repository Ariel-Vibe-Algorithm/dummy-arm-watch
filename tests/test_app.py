"""The app, end to end, with Streamlit's AppTest (no browser): every tab runs, and the planned move reacts."""

import os
import re
from pathlib import Path

from streamlit.testing.v1 import AppTest

from conftest import ROOT

SPEED, START, END = "באיזו מהירות (מעלות בשנייה)", "מאיזו זווית (מעלות)", "לאיזו זווית (מעלות)"


def run_app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()


def slider(app: AppTest, label: str):
    return next(s for s in app.slider if s.label == label)


def test_every_tab_runs_with_no_error():
    app = run_app()
    assert not app.exception
    assert len(app.tabs) >= 8  # the 3 tabs of the app and the 5 of M3
    assert len(app.metric) >= 25


def test_a_fast_move_gets_the_drift_warning():
    app = run_app()
    slider(app, SPEED).set_value(55).run()
    assert not app.exception
    assert any("drift" in box.value for box in [*app.warning, *app.error])


def test_no_move_no_prediction():
    app = run_app()
    slider(app, END).set_value(slider(app, START).value).run()
    assert not app.exception
    assert any("אין תנועה" in box.value for box in app.info)



def test_a_minus_stays_on_the_left_of_its_number():
    """In a Hebrew line (right to left) the browser draws "-14°" as "14°-". So a negative number in a sentence is
    wrapped in an isolate (U+2066 ... U+2069); one that is alone in a table cell needs none (the cells take their
    direction from what is in them). A "-" right after a letter is a hyphen ("מ-10°"), not a minus."""
    app = run_app()
    texts = [box.value for kind in (app.markdown, app.caption, app.info, app.success, app.warning, app.error)
             for box in kind]
    texts += [text for metric in app.metric for text in (metric.label, metric.value)]
    on_screen = re.sub(r"\|\s*-[\d.]+°?\s*(?=\|)", "|", "\n".join(texts))  # without the numbers alone in a cell
    assert "\u2066-14°\u2069" in on_screen  # the arm upright: the one negative angle in a sentence
    unwrapped = [on_screen[max(0, m.start() - 20):m.end()]
                 for m in re.finditer(r"(?:^|(?<=[\s(\[־:]))[-−]\d", on_screen, re.MULTILINE)]
    assert not unwrapped


def test_a_file_written_again_is_read_again(monkeypatch):
    """A new training while the app runs writes the model files again: the app reads them again, and does not keep
    the old copies in memory (an old copy of m3_model_info.json once broke the deploy check of a running app)."""
    info = ROOT / "models" / "m3_model_info.json"
    run_app()  # the copies in memory are filled
    read = []
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *args, **kwargs: read.append(self.name) or real(self, *args, **kwargs))
    run_app()
    assert info.name not in read  # nothing was written: from memory
    when = info.stat()
    os.utime(info, ns=(when.st_atime_ns, when.st_mtime_ns + 10**9))  # as if a training wrote it again, a second later
    try:
        app = run_app()
    finally:
        os.utime(info, ns=(when.st_atime_ns, when.st_mtime_ns))
    assert info.name in read and not app.exception
