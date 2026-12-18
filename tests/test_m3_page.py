"""docs/v1/index.html, the short M3 page: it is what scripts/m3_page.py writes from the predictions now, it holds
the four things the brief asks for, and its choice and explanation are the operator's own words, as on the main page."""

import re
import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import m3_page  # noqa: E402
import m3_page_v2  # noqa: E402


def test_the_page_is_up_to_date():
    assert m3_page.PAGE.read_text(encoding="utf-8") == m3_page.build(), "run: python scripts/m3_page_v2.py"


def test_the_page_has_what_the_brief_asks():
    page = m3_page.PAGE.read_text(encoding="utf-8")
    for part in ('id="table"', 'id="choice"', 'id="rows"', 'id="explain"'):
        assert part in page, part
    rows = page.split('<table class="rows">')[1].split("</table>")[0]
    assert rows.count("<tr") == 1 + m3_page.ROWS  # the header and the 30 rows


def test_the_choice_and_the_explanation_are_the_operators_words():
    """The brief (v3, 16.12): Claude builds the page, the students write the choice and the explanation. Parts 2 and 4
    show docs/m3/my_words.md exactly as the main page does (a marked place while a part is empty), and none of the
    reasons and the explanation Claude once wrote here in the first person."""
    page = m3_page.PAGE.read_text(encoding="utf-8")
    words = m3_page_v2.read_words()
    where = {"choice": "choice", "explain": "explain", "wrong": "explain"}  # each part of the words file: its section
    for key, text in words.items():
        section = re.search(rf'<section id="{where[key]}">(.*?)</section>', page, re.S).group(1)
        card = re.search(rf'(<div class="own[^"]*" id="own-{key}">.*?</div>)', section, re.S).group(1)
        assert card == m3_page_v2.own_words(key, text)
        assert ("own-wait" in card) == (not text)
    for claude in ("המודל שבחרתי:", "הכלל לבחירה נקבע לפני שראיתי", "הוא לא שינן", "קצת מזל", "המסקנה:", "תלוי בעיקר"):
        assert claude not in page, claude
