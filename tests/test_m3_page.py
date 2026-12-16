"""docs/index.html, the M3 hand-in page: it is what scripts/m3_page.py writes from the predictions now, and it holds
the four things the brief asks for."""

import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import m3_page  # noqa: E402


def test_the_page_is_up_to_date():
    assert m3_page.PAGE.read_text(encoding="utf-8") == m3_page.build(), "run: python scripts/m3_page.py"


def test_the_page_has_what_the_brief_asks():
    page = m3_page.PAGE.read_text(encoding="utf-8")
    for part in ('id="table"', 'id="choice"', 'id="rows"', 'id="explain"'):
        assert part in page, part
    rows = page.split('<table class="rows">')[1].split("</table>")[0]
    assert rows.count("<tr") == 1 + m3_page.ROWS  # the header and the 30 rows
