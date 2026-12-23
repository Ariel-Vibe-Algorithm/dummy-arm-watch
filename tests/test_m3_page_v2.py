"""docs/ (the M3 page, the main one) is what scripts/m3_page_v2.py writes now, and the model inside it predicts like
the saved model: its file (model.bin) read back in Python, and the page's own code run in node."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import m3_page_v2 as v2  # noqa: E402
from features import CYCLE, FEATURES, JOINT, JOINTS, MOVING, add_features, from_commands, plan_move, predict_lag  # noqa: E402

# Planned moves the page's code and Python must agree on: (start, end, speed), with half speeds as the page asks for.
PLANS = [(-65, -45, 20), (-45, -65, 20), (-65, -45, 10), (-70, 30, 60), (30, -70, 37), (-30, 20, 11.5), (-50, -49, 5), (0, -14, 2.5)]

NODE_SCRIPT = r"""
const fs = require("fs"), vm = require("vm");
const [jsPath, pagePath, modelPath, plans] = process.argv.slice(2);
const sandbox = { module: { exports: {} }, TextDecoder };
vm.runInNewContext(fs.readFileSync(jsPath, "utf8"), sandbox);
const html = fs.readFileSync(pagePath, "utf8");
const data = JSON.parse(html.match(/<script id="page-data" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const core = sandbox.module.exports.m3Core(data.live);
const buf = fs.readFileSync(modelPath);
const model = core.parseModel(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const check = data.live.check.inputs.map(row => core.predict(model, row));
const planned = JSON.parse(plans).map(([a, b, v]) => {
  const rows = core.planInputs(a, b, v);
  return { rows, lag: rows.map(row => core.predict(model, row)) };
});
process.stdout.write(JSON.stringify({ check, planned, rest: data.live.rest }));
"""


@pytest.fixture(scope="module")
def built() -> dict:
    return v2.build()


@pytest.fixture(scope="module")
def page(built) -> str:
    return built[v2.PAGE].decode("utf-8")


def test_the_files_are_up_to_date(built):
    for path, blob in built.items():
        assert path.exists(), f"{path.relative_to(ROOT)} is missing: run .venv/bin/python scripts/m3_page_v2.py"
        assert path.read_bytes() == blob, f"{path.relative_to(ROOT)} is not what scripts/m3_page_v2.py writes now: run it"


def test_the_four_parts_of_the_brief_are_there(page):
    for part in ("table", "choice", "rows", "explain"):
        assert f'<section id="{part}"' in page
    compare = re.search(r'<table class="compare" id="compare">.*?<tbody>(.*?)</tbody>', page, re.S).group(1)
    assert compare.count("<tr") == len(v2.KEYS)  # the baseline, the rule and the five models
    rows = re.search(r'<tbody id="rows-body">(.*?)</tbody>', page, re.S).group(1)
    assert rows.count("<tr") == v2.ROWS


def test_the_page_data_is_json_and_closes_no_script(page):
    raw = re.search(r'<script id="page-data" type="application/json">(.*?)</script>', page, re.S).group(1)
    data = json.loads(raw)
    assert len(data["official"]) == v2.ROWS and data["chosen"] == "hgb"
    assert "</" not in raw


def test_model_bin_walks_like_the_saved_model(built):
    """The trees as the page reads them give exactly scikit-learn's predictions: on the fixed check of
    models/m3_model_info.json, and on 3,000 cycles of the data."""
    mine = v2.read_model(built[v2.MODEL_BIN])
    info = json.loads(v2.INFO.read_text(encoding="utf-8"))
    assert np.array_equal(v2.walk(mine, np.array(info["check"]["inputs"])), np.array(info["check"]["lag"]))
    model = joblib.load(v2.MODEL)
    clean = add_features(pd.read_parquet(v2.CLEAN))
    sample = clean.sample(3_000, random_state=0)
    assert np.array_equal(v2.walk(mine, sample[FEATURES].to_numpy(float)), predict_lag(model, sample))


def test_rows_bin_holds_every_row_of_the_test(built):
    blob = built[v2.ROWS_BIN]
    assert blob[:4] == b"ROW1"
    n = int(np.frombuffer(blob, "<u4", 1, 4)[0])
    pred = pd.read_parquet(v2.PREDICTIONS)
    assert n == len(pred)
    at = 8
    truth = {"t": pred["t"], "command": pred["command"], "speed": pred["speed"], "lag": pred["lag"],
             "model": pred["pred_hgb"], "line": pred["pred_line"]}
    for name, kind, scale in v2.ROW_COLUMNS:
        values = np.frombuffer(blob, kind, n, at) / scale
        assert np.abs(values - truth[name].to_numpy(float)).max() <= 0.5 / scale + 1e-9, name
        at += 2 * n
    assert np.array_equal(np.frombuffer(blob, "u1", n, at).astype(bool), pred["moving"].to_numpy(bool))
    assert at + n == len(blob)


def web_plan(start: float, end: float, speed: float, rest: np.ndarray) -> pd.DataFrame:
    """features.plan_move as the web version of the app computes it: numpy in WebAssembly multiplies each command by
    1/6 and then adds, in order (numpy on a Mac fuses the two, which can change the last digit). The rest is
    features.from_commands itself."""
    move = plan_move(start, end, speed, rest)  # for its length and the other joints
    steps = max(1, round(abs(end - start) / speed / CYCLE))
    still = round(1.0 / CYCLE)
    line = np.concatenate([np.full(still, float(start)), np.linspace(start, end, steps + 1), np.full(still, float(end))])
    width, n = round(0.2 / CYCLE), len(line)
    smooth = []
    for i in range(n):
        total = 0.0
        for j in range(width):
            total += float(line[min(n - 1, max(0, i - width // 2 + j))]) * (1 / width)
        smooth.append(total)
    move[:, JOINTS.index(JOINT)] = smooth
    return from_commands(move)


def test_the_page_code_predicts_like_python(built, tmp_path):
    """The page's own JavaScript (m3Core in scripts/m3_page_v2.js), run in node: the 40 check cycles give exactly the
    predictions Python saved, and a planned move gives exactly the inputs and the predictions of the web version of
    the app (and the inputs of features.py on this computer to 1e-9)."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "run.js"
    script.write_text(NODE_SCRIPT, encoding="utf-8")
    page = tmp_path / "index.html"
    page.write_bytes(built[v2.PAGE])
    model_file = tmp_path / "model.bin"
    model_file.write_bytes(built[v2.MODEL_BIN])
    done = subprocess.run([node, str(script), str(v2.JS_FILE), str(page), str(model_file), json.dumps(PLANS)],
                          capture_output=True, text=True, timeout=120, check=True)
    out = json.loads(done.stdout)
    info = json.loads(v2.INFO.read_text(encoding="utf-8"))
    assert out["check"] == info["check"]["lag"]  # every digit
    model = joblib.load(v2.MODEL)
    for (start, end, speed), got in zip(PLANS, out["planned"]):
        frame = from_commands(plan_move(start, end, speed, np.array(out["rest"])))
        rows = np.array(got["rows"])
        assert rows.shape == (len(frame), len(FEATURES))
        assert np.allclose(rows, frame[FEATURES].to_numpy(float), rtol=0, atol=1e-9), (start, end, speed)
        web = web_plan(start, end, speed, np.array(out["rest"]))
        assert np.array_equal(rows, web[FEATURES].to_numpy(float)), (start, end, speed)
        assert got["lag"] == predict_lag(model, web).tolist(), (start, end, speed)


# ------------------------------------------------------------------------- the operator's words and "was it right"
WORDS_FILE = """# x

intro, not on the page

## הבחירה

<!-- a hint, not on the page -->
בחרתי ב-**HGB**, כי <זה>
באותה פסקה.

פסקה שנייה.

## 30 השורות מול כל ה-test

<!-- only a hint -->

## השורה שהמודל טעה בה
"""


def test_the_words_file_is_read_as_written(tmp_path):
    path = tmp_path / "my_words.md"
    path.write_text(WORDS_FILE, encoding="utf-8")
    words = v2.read_words(path)
    assert words == {"choice": "בחרתי ב-**HGB**, כי <זה>\nבאותה פסקה.\n\nפסקה שנייה.", "explain": "", "wrong": ""}
    card = v2.own_words("choice", words["choice"])
    assert "<p>בחרתי ב-<strong>HGB</strong>, כי &lt;זה&gt; באותה פסקה.</p><p>פסקה שנייה.</p>" in card
    assert "waiting" not in card and "own-wait" in v2.own_words("explain", "")


def test_a_renamed_heading_stops_the_build(tmp_path):
    path = tmp_path / "my_words.md"
    path.write_text(WORDS_FILE.replace("## הבחירה\n", "## הבחירה שלי\n"), encoding="utf-8")
    with pytest.raises(ValueError, match="headings"):
        v2.read_words(path)


def test_the_page_shows_the_words_of_the_file(page):
    words = v2.read_words()
    for key, text in words.items():
        card = re.search(rf'(<div class="own[^"]*" id="own-{key}">.*?</div>)', page, re.S).group(1).replace("⁠", "")
        assert card == v2.own_words(key, text)
        assert ("own-wait" in card) == (not text)
    brief = re.search(r'<nav class="brief".*?</nav>', page, re.S).group(0)
    assert brief.count("מחכה למילים של איתן") == (not words["choice"]) + (not (words["explain"] and words["wrong"]))


def test_each_of_the_30_rows_says_if_the_model_was_right(page):
    rows = re.findall(r"<tr.*?</tr>", re.search(r'<tbody id="rows-body">(.*?)</tbody>', page, re.S).group(1), re.S)
    assert len(rows) == v2.ROWS
    for tr in rows:
        wrong = tr.startswith('<tr class="big"')  # an error of more than WRONG_BY
        assert ('data-state="bad">לא<' in tr) == wrong and ('data-state="good">כן<' in tr) == (not wrong)
    right = sum('data-state="good">כן<' in tr for tr in rows)
    foot = re.search(r'<tfoot id="rows-foot">(.*?)</tfoot>', page, re.S).group(1)
    assert f"<strong>{right}</strong> <span class=\"way\">מתוך {v2.ROWS}</span>" in foot
    assert f"המודל צדק ב-{right} מתוך {v2.ROWS}" in page


def test_the_moves_like_the_wrong_row_are_counted_right(page):
    """Under the wrong row the page says how many moves like it its model had learned from: counted again here, from the
    predictions file, cycle by cycle."""
    pred = pd.read_parquet(v2.PREDICTIONS)
    train, test = next((a, b) for a, b in GroupKFold(n_splits=5).split(pred, groups=pred["run"])
                       if "edge-14" in set(pred["run"].iloc[b]))  # row 18: edge-14, 35.7 s
    row = pred.index[(pred["run"] == "edge-14") & (pred["t"] == 35.733)][0]
    slow = pd.Series(0, index=pred.index)
    for _, run in pred.groupby("run", sort=False):
        t, speed = run["t"].to_numpy(), run["speed"].to_numpy()
        for i in np.flatnonzero(np.abs(speed) >= MOVING):
            back = slice(max(0, i - 40), i + 1)  # more than a second of cycles
            signs = np.sign(speed[back][(t[back] >= t[i] - v2.TURN_WINDOW) & (np.abs(speed[back]) >= MOVING)])
            slow[run.index[i]] = int((signs[1:] != signs[:-1]).sum())
    fast = int((pred["speed"].iloc[train].abs() >= round(abs(pred["speed"][row]))).sum())
    text = re.search(r'<p id="like-worst">(.*?)</p>', page, re.S).group(1)
    assert f"למד מ-{len(train):,} שורות" in text and f"ב-{fast} מהן" in text
    assert f"הפכה כיוון {slow[row]} פעמים" in text and f"לכל היותר {slow.iloc[train].max()} פעמים" in text


def test_rows_drawn_in_the_browser_have_the_same_columns(page):
    js = v2.JS_FILE.read_text(encoding="utf-8")
    row_js = js[js.index("function rowHtml"):js.index("function drawLiveTicks")]
    foot_js = js[js.index('$("#rows-foot").innerHTML ='):js.index('$("#mini-top").textContent = String(top)')]
    head = re.search(r'<table class="rows" id="rows-table".*?<thead>(.*?)</thead>', page, re.S).group(1)
    first = re.search(r'<tbody id="rows-body">(<tr.*?</tr>)', page, re.S).group(1)
    foot = re.search(r'<tfoot id="rows-foot">(.*?)</tfoot>', page, re.S).group(1)
    assert head.count("<th") == first.count("<td") == row_js.count("<td")
    assert foot.count("<td") == foot_js.count("<td")


# ------------------------------------------------------------------------- what a reader of the page sees
def test_the_page_does_not_talk_about_its_versions(page):
    """A grader does not know there were versions: none in the title, in part 3 or in the footer, whose link to the
    short page at v1/ is worded by what that page holds."""
    for word in ("גרסה 1", "גרסה 2", "בגרסה"):
        assert word not in page, word
    assert re.search(r'<a href="v1/">[^<]+</a>', page)


def test_counts_before_a_noun_read_right_in_hebrew(page, tmp_path):
    """One comes after the noun, in the singular ("הערכת יתר אחת"), both on the page and in a draw in the browser."""
    assert v2.how_many(1, "הערכת יתר אחת", "הערכות יתר") == "הערכת יתר אחת"
    assert v2.how_many(0, "הערכת יתר אחת", "הערכות יתר") == "0 הערכות יתר"
    assert v2.how_many(3, "הערכת יתר אחת", "הערכות יתר") == "3 הערכות יתר"
    assert v2.and_("הערכת יתר אחת") == "והערכת יתר אחת" and v2.and_("2 הערכות יתר") == "ו-2 הערכות יתר"
    summary = re.search(r'<p id="rows-summary">(.*?)</p>', page, re.S).group(1)
    assert not re.search(r"(?<![\d.])1 (הערכות|שורות)", summary), summary
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    js = v2.JS_FILE.read_text(encoding="utf-8")
    helpers = "\n".join(line for line in js.splitlines() if line.lstrip().startswith(("const howMany", "const and_")))
    script = tmp_path / "count.js"
    script.write_text(helpers + "\nprocess.stdout.write(JSON.stringify([howMany(1, 'אחת', 'רבות'), howMany(0, 'אחת', 'רבות'),"
                      " and_(howMany(1, 'הערכת יתר אחת', 'הערכות יתר')), and_(howMany(2, 'הערכת יתר אחת', 'הערכות יתר'))]));",
                      encoding="utf-8")
    out = json.loads(subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60, check=True).stdout)
    assert out == ["אחת", "0 רבות", "והערכת יתר אחת", "ו-2 הערכות יתר"]


def test_the_verdicts_on_the_runs_after_training_are_honest(page):
    """Part ד: "holds" only when the chosen model clearly beats the rule AND stays near its error on the test. Teleop
    (about 7 times the test) and all 24 runs together beat the rule but are far from the test: weak, not holding."""
    st = v2.future_status
    assert st(0.112, 0.199, 0.432, 0.071) == ("good", "מחזיק", "")
    assert st(0.493, 0.643, 0.664, 0.071) == ("warn", "חלש", "מנצח את הכלל, אבל רחוק מה-test")
    assert st(1.161, 1.125, 1.063, 0.071) == ("bad", "נכשל", "גרוע מה-baseline")
    assert st(0.190, 0.200, 0.430, 0.071) == ("warn", "חלש", "קרוב לכלל הפשוט")
    assert st(0.210, 0.200, 0.430, 0.071) == ("warn", "חלש", "הכלל הפשוט טוב ממנו")
    table = re.search(r'<table class="compare future">.*?<tbody>(.*?)</tbody>', page, re.S).group(1)
    verdicts = {}
    for tr in re.findall(r"<tr.*?</tr>", table, re.S):
        title = re.search(r'<th scope="row">(.*?)<span', tr).group(1).replace("\u2060", "")
        verdicts[title] = re.findall(r'data-state="\w+">(.*?)<', tr)[-1]
    names = json.loads(v2.AFTER.read_text(encoding="utf-8"))["group_names"]
    assert verdicts == {names["later"]: "מחזיק", names["right"]: "מחזיק", names["teleop"]: "חלש", names["cart"]: "נכשל",
                        "כל 24 ההרצות": "חלש"}
