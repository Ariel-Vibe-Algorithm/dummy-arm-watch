"""Write docs/v1/index.html: the M3 hand-in page, version 1 (the brief shown on 16.12.2026: one page, at a public
address). Version 2 (scripts/m3_page_v2.py) is the main page at docs/index.html; this short first version is kept
reachable at /v1/, and the version-2 footer links to it.

The page holds four things, each computed here from files the training wrote, none typed by hand:
  1. the five models against the baseline and the simple rule, in one table on the test, with both errors
  2. the choice and why, in the operator's own words, and under them only facts
  3. 30 random rows of the test: what the lag was, and what the model said
  4. those 30 against the number on the whole test, and the row the model got wrong, in the operator's own words,
     and under them only the numbers
The words in parts 2 and 4 are the operator's (the brief v3, 16.12: Claude builds the page, the students write the
choice and the explanation). They come from docs/m3/my_words.md, read and shown exactly as on the main page
(read_words and own_words of scripts/m3_page_v2.py); a part not written yet shows as a marked place.
"The test" = every row of the clean data, each predicted by models that never saw its run (5 folds by run, the
setting chosen inside the train runs only): data/m3_predictions.parquet, written by scripts/train_m3.py.
The MAE columns are those of models/m3_comparison.csv (the mean of the 5 folds, as in baseline.md and the README);
the two errors, the 30 rows and the 10,000 draws are computed here from the predictions.

Run from the repo root:  .venv/bin/python scripts/m3_page.py        (a few seconds)
scripts/m3_page_v2.py writes this page too, so the one command in docs/m3/my_words.md keeps both pages up to date.
GitHub Pages serves docs/ of main; this version is at https://ariel-vibe-algorithm.github.io/dummy-arm-watch/v1/
tests/test_m3_page.py checks that the page on disk is the page this script writes now.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from m3_page_v2 import own_words, read_words  # the operator's words: the same file, read and shown as on the main page

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "v1" / "index.html"
PREDICTIONS = ROOT / "data" / "m3_predictions.parquet"
COMPARISON = ROOT / "models" / "m3_comparison.csv"
AFTER = ROOT / "models" / "m3_new_runs.json"

ROWS = 30  # the brief: 30 random rows of the test
SEED_ROWS = 23  # fixed once, before the rows were looked at (23.12 is the hand-in)
DRAWS = 10_000  # how many other draws of 30 rows, for the spread
SEED_DRAWS = 0
WRONG_BY = 0.5  # an under- or over-prediction counts past this many degrees, as in baseline.md

REPO = "https://github.com/Ariel-Vibe-Algorithm/dummy-arm-watch"
APP = "https://dummy-arm-watch.vercel.app/app/"
CARD = f"{REPO}/blob/main/docs/m3/model_card.md"
BASELINE_MD = f"{REPO}/blob/main/baseline.md"

SHORT = {  # the names in the table, short enough for a phone
    "mean": "קו הבסיס (baseline): תמיד הממוצע",
    "line": "הכלל הפשוט: קו ישר על מהירות הפקודה",
    "ridge": "רגרסיה ליניארית (Ridge)",
    "knn": "השכנים הקרובים (KNN)",
    "tree": "עץ החלטה (Decision Tree)",
    "forest": "יער אקראי (Random Forest)",
    "hgb": "עצים בבוסטינג (HistGradientBoosting)",
}


def deg(x: float, places: int = 3) -> str:
    return f"{x:.{places}f}°"


def num(x: float, places: int = 3) -> str:
    """Degrees inside a Hebrew line, kept whole and in their place: right after a Latin word a bare number joins the
    word and is read before it ("(HistGradientBoosting) 0.071°" came out as "0.071° (HistGradientBoosting)")."""
    return f'<bdi dir="ltr">{deg(x, places)}</bdi>'


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def share_of_draws(share: float) -> str:
    """'in all the draws' only when it is all of them; otherwise the share, never rounded up to 100%."""
    if share == 1.0:
        return f"בכל {DRAWS:,} ההגרלות"
    return f"ב-{np.floor(share * 1000) / 10:.1f}% מההגרלות"


def ltr(text: str) -> str:
    """Latin inside a Hebrew line (a run name, a file): kept left to right."""
    return f'<bdi dir="ltr">{escape(text)}</bdi>'


def numbers() -> dict:
    pred = pd.read_parquet(PREDICTIONS)
    table = pd.read_csv(COMPARISON).set_index("key")
    after = json.loads(AFTER.read_text(encoding="utf-8"))
    lag = pred["lag"].to_numpy(float)
    moving = pred["moving"].to_numpy(bool)

    errors = {key: pred[f"pred_{key}"].to_numpy(float) - lag for key in table.index}  # + said more, - said less
    table["under"] = [float((errors[k] < -WRONG_BY).mean()) for k in table.index]
    table["over"] = [float((errors[k] > WRONG_BY).mean()) for k in table.index]
    chosen = str(table.index[table["chosen"].astype(bool)][0])
    models = table[table["kind"] != "baseline"]

    pick = np.sort(np.random.default_rng(SEED_ROWS).choice(len(pred), ROWS, replace=False))
    sample = pred.iloc[pick].copy()
    sample["said"] = sample[f"pred_{chosen}"]
    sample["err"] = (sample["said"] - sample["lag"]).abs()

    absolute = {key: np.abs(errors[key]) for key in ("mean", "line", chosen)}
    draws = np.random.default_rng(SEED_DRAWS).integers(0, len(pred), size=(DRAWS, ROWS))
    spread = absolute[chosen][draws].mean(axis=1)

    worst = sample.loc[sample["err"].idxmax()]
    worst_pos = list(sample.index).index(sample["err"].idxmax()) + 1  # its number in the table of part 3
    cart = next(g for g in after["groups"] if g["group"] == "cart")
    return {
        "rows": len(pred),
        "runs": int(pred["run"].nunique()),
        "moving_share": float(moving.mean()),
        "table": table,
        "models": models,
        "chosen": chosen,
        "sample": sample,
        "sample_mae": {key: float(absolute[key][pick].mean()) for key in absolute},
        "sample_moving": int(sample["moving"].sum()),
        "sample_mae_moving": float(sample.loc[sample["moving"], "err"].mean()),
        "sample_mae_standing": float(sample.loc[~sample["moving"], "err"].mean()),
        "worst": worst,
        "worst_pos": worst_pos,
        "sample_wrong": int((sample["err"] > WRONG_BY).sum()),
        "worst_share": float(worst["err"] / sample["err"].sum()),
        "spread": spread,
        "spread_low": float(np.percentile(spread, 2.5)),
        "spread_high": float(np.percentile(spread, 97.5)),
        "spread_median": float(np.median(spread)),
        "below_all": float((spread < table.loc[chosen, "mae_all"]).mean()),
        "beats_mean": float((spread < absolute["mean"][draws].mean(axis=1)).mean()),
        "beats_line": float((spread < absolute["line"][draws].mean(axis=1)).mean()),
        "cart": cart,
        "cart_mean": float(cart["mean_all"]),
    }


# ---------------------------------------------------------------------------------------------- the sections


def section_table(n: dict) -> str:
    t, models, chosen = n["table"], n["models"], n["chosen"]
    best = {col: models[col].idxmin() for col in ("mae_all", "mae_moving", "under", "over")}
    rows = []
    for key, r in t.iterrows():
        is_base = r["kind"] == "baseline"
        cls = ' class="chosen"' if key == chosen else (' class="base"' if is_base else "")
        star = '<span class="star" aria-label="המודל שנבחר">⭐ נבחר</span> ' if key == chosen else ""
        setting = "" if is_base else ltr(str(r["setting"]))

        def cell(col: str, text: str) -> str:
            strong = key == best[col] and not is_base
            return f'<td class="num">{"<strong>" if strong else ""}{text}{"</strong>" if strong else ""}</td>'

        rows.append(
            f"<tr{cls}><th scope=\"row\">{star}{escape(SHORT.get(key, str(r['name'])))}</th>"
            f'<td class="setting">{setting}</td>'
            + cell("mae_all", deg(r["mae_all"]))
            + cell("mae_moving", deg(r["mae_moving"]))
            + cell("under", pct(r["under"]))
            + cell("over", pct(r["over"]))
            + "</tr>"
        )
    return f"""
<section id="table">
  <h2><span class="n">1</span> ההשוואה: חמישה מודלים מול ה-baseline והכלל הפשוט</h2>
  <p>כל המספרים על ה-test. מודגש: הטוב ביותר מבין חמשת המודלים בכל עמודה.</p>
  <div class="scroll"><table class="compare">
    <thead><tr>
      <th scope="col">המודל</th><th scope="col">ההגדרה</th>
      <th scope="col">הטעות הממוצעת (MAE)</th><th scope="col">כשהכתף זזה</th>
      <th scope="col">הערכת חסר</th><th scope="col">הערכת יתר</th>
    </tr></thead>
    <tbody>
      {"".join(rows)}
    </tbody>
  </table></div>
  <dl class="defs">
    <div><dt>הטעות הממוצעת (MAE)</dt><dd>בכמה מעלות החיזוי רחוק מהפיגור שנמדד, בממוצע. הממוצע של 5 הקבוצות, בדיוק כמו ב-<a href="{BASELINE_MD}">{ltr("baseline.md")}</a>. "כשהכתף זזה": רק השורות שבהן הפקודה זזה לפחות 1° בשנייה ({pct(n["moving_share"])} מהשורות).</dd></div>
    <div><dt>הערכת חסר</dt><dd>המודל אמר פחות פיגור ממה שהיה, ביותר מ-{WRONG_BY}°. הזרוע מפגרת יותר מהצפוי, ועלולה לפגוע במשהו בלי שמישהו מצפה לזה. גם ההתראה עלולה לקפוץ סתם, כי היא קופצת כשהפיגור גדול בהרבה מהחזוי.</dd></div>
    <div><dt>הערכת יתר</dt><dd>המודל אמר יותר פיגור ממה שהיה, ביותר מ-{WRONG_BY}°. מאטים בלי צורך, וההתראה עלולה לפספס תקיעה קטנה.</dd></div>
  </dl>
  <p class="note">שתי הטעויות הן באחוזים מכל {n["rows"]:,} השורות של ה-test. ה-baseline אף פעם לא אומר יותר מדי: הוא תמיד אומר אותו מספר קטן, ולכן כל הטעויות הגדולות שלו הן הערכת חסר.</p>
</section>"""


def section_choice(n: dict, words: dict) -> str:
    """Part 2: the choice and why, in the operator's own words, and under them only facts, with no reasons given."""
    t, models, chosen = n["table"], n["models"], n["chosen"]
    c, mean, line = t.loc[chosen], t.loc["mean"], t.loc["line"]
    runner = models.drop(index=chosen)["mae_all"].idxmin()
    r = t.loc[runner]
    rule_beaten = bool((models["mae_all"] < line["mae_all"]).all())
    lowest_both = models["under"].idxmin() == chosen and models["over"].idxmin() == chosen
    return f"""
<section id="choice">
  <h2><span class="n">2</span> הבחירה, ולמה</h2>
  {own_words("choice", words["choice"])}
  <h3>עובדות לבחירה</h3>
  <ul class="reasons">
    <li><strong>הטעות הממוצעת:</strong> {escape(SHORT[chosen])} {num(c['mae_all'])}, בערך פי {mean['mae_all'] / c['mae_all']:.0f} פחות מה-baseline ({num(mean['mae_all'])}), ובערך פי {line['mae_all'] / c['mae_all']:.1f} פחות מהכלל הפשוט ({num(line['mae_all'])}). {"הכלל הפשוט טועה יותר מכל חמשת המודלים." if rule_beaten else "יש מודל שטועה יותר מהכלל הפשוט."}</li>
    <li><strong>כשהכתף זזה:</strong> {num(c['mae_moving'])}, מול {num(line['mae_moving'])} של הכלל הפשוט.</li>
    <li><strong>שתי הטעויות:</strong> {pct(c['under'])} הערכת חסר ו-{pct(c['over'])} הערכת יתר.{" הכי מעט משתיהן מבין חמשת המודלים." if lowest_both else ""}</li>
    <li><strong>{escape(SHORT[runner])}:</strong> {num(r['mae_all'])}. הקובץ שלו {r['file_kb'] / 1024:.1f} MB, מול {c['file_kb']:.0f} KB, והחיזוי שלו איטי פי {r['predict_ms_1000'] / c['predict_ms_1000']:.1f}.</li>
    <li><strong>על ההרצות שלמד מהן, ועל הרצות שלא ראה:</strong> {num(c['train_mae_all'])} מול {num(c['mae_all'])}. בטבלה מופיע המספר של ההרצות שלא ראה.</li>
    <li><strong>הכלל שבקוד:</strong> {ltr("scripts/train_m3.py")} בוחר את המודל עם הטעות הממוצעת הקטנה ביותר, אם הוא טועה פחות מהכלל הפשוט גם כשהכתף זזה. לפי הכלל הזה הוא בחר ב{escape(SHORT[chosen])}, ובו משתמשת הלשונית "M3: המודל" ב<a href="{APP}">אפליקציה</a>.</li>
  </ul>
</section>"""


def section_rows(n: dict) -> str:
    s = n["sample"]
    rows = []
    for i, (_, r) in enumerate(s.iterrows(), 1):
        diff = r["said"] - r["lag"]
        way = "אמר יותר" if diff > 0.005 else ("אמר פחות" if diff < -0.005 else "בדיוק")
        big = abs(diff) > WRONG_BY
        tag = f' <span class="tag">{"הערכת יתר" if diff > 0 else "הערכת חסר"}</span>' if big else ""
        shoulder = f'זזה, {abs(r["speed"]):.0f}° בשנייה' if r["moving"] else "עומדת"
        cls = ' class="big"' if big else (' class="moving"' if r["moving"] else "")
        rows.append(
            f"<tr{cls}>"
            f'<td class="num">{i}</td><td>{ltr(str(r["run"]))}</td><td class="num">{r["t"]:.1f}</td>'
            f"<td>{shoulder}</td>"
            f'<td class="num">{deg(r["lag"], 2)}</td><td class="num">{deg(r["said"], 2)}</td>'
            f'<td class="num">{deg(abs(diff), 2)} <span class="way">{way}</span>{tag}</td></tr>'
        )
    return f"""
<section id="rows">
  <h2><span class="n">3</span> 30 שורות אקראיות מה-test: מה היה, ומה המודל אמר</h2>
  <p>כל שורה היא רגע אחד (1/30 שנייה) בהרצה. "מה היה": בכמה מעלות הכתף באמת פיגרה אחרי הפקודה. "מה המודל אמר": החיזוי של מודל שלא ראה את ההרצה הזו. השורות הוגרלו מכל {n["rows"]:,} השורות (seed={SEED_ROWS}, נקבע לפני שראיתי אותן), וממוינות לפי ההרצה.</p>
  <div class="scroll"><table class="rows">
    <thead><tr>
      <th scope="col">#</th><th scope="col">ההרצה</th><th scope="col">שנייה</th><th scope="col">הכתף</th>
      <th scope="col">מה היה</th><th scope="col">מה המודל אמר</th><th scope="col">הטעות</th>
    </tr></thead>
    <tbody>
      {"".join(rows)}
    </tbody>
  </table></div>
  <p class="note">{ltr("show")}: הרצה של ההצגה. {ltr("edge")}: בדיקת קצה, תנועה שנבנתה כדי לדחוק את הזרוע. "זזה": הפקודה של הכתף זזה לפחות 1° בשנייה.</p>
</section>"""


def histogram(n: dict) -> str:
    """The 10,000 draws of 30 rows: how far the mean error of 30 rows lands from the number on the whole test."""
    spread, mae = n["spread"], float(n["table"].loc[n["chosen"], "mae_all"])
    step, top_x = 0.005, 0.25
    edges = np.arange(0, top_x + step / 2, step)
    counts = np.histogram(np.minimum(spread, top_x - 1e-9), bins=edges)[0]
    width, height, left, right, top, bottom = 720, 270, 52, 16, 44, 222
    plot_w = width - left - right
    x = lambda v: left + plot_w * v / top_x  # noqa: E731
    y_max = int(np.ceil(counts.max() / 200) * 200)
    y = lambda v: bottom - (bottom - top) * v / y_max  # noqa: E731
    slot = plot_w / len(counts)
    parts = []
    for v in range(0, y_max + 1, 200):
        parts.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>')
        parts.append(f'<text class="tick" x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v:,}</text>')
    for i, count in enumerate(counts):
        if not count:
            continue
        lo, hi = edges[i], edges[i + 1]
        inside = hi > n["spread_low"] and lo < n["spread_high"]
        bx, bw, by = x(lo) + 1, slot - 2, y(count)
        r = min(4.0, bw / 2, bottom - by)
        d = f"M{bx:.1f},{bottom} V{by + r:.1f} Q{bx:.1f},{by:.1f} {bx + r:.1f},{by:.1f} H{bx + bw - r:.1f} Q{bx + bw:.1f},{by:.1f} {bx + bw:.1f},{by + r:.1f} V{bottom} Z"
        last = i == len(counts) - 1
        label = f"{lo:.3f}° ומעלה" if last else f"בין {lo:.3f}° ל-{hi:.3f}°"
        tip = f"{label}: {count:,} הגרלות ({count / DRAWS:.1%})"
        parts.append(f'<path class="bar{"" if inside else " out"}" d="{d}" tabindex="0" data-tip="{escape(tip)}" aria-label="{escape(tip)}"/>')
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{bottom}" y2="{bottom}"/>')
    for v in np.arange(0, top_x + 1e-9, 0.05):
        parts.append(f'<text class="tick" x="{x(v):.1f}" y="{bottom + 18}" text-anchor="middle">{v:.2f}°</text>')
    parts.append(f'<text class="title" x="{left + plot_w / 2:.1f}" y="{bottom + 40}" text-anchor="middle" direction="rtl">הטעות הממוצעת על 30 שורות</text>')
    parts.append(f'<text class="title" x="{left - 8}" y="{top - 14}" text-anchor="end" direction="rtl">הגרלות</text>')
    xr = x(mae)
    parts.append(f'<line class="ref" x1="{xr:.1f}" x2="{xr:.1f}" y1="{top - 8}" y2="{bottom}"/>')
    parts.append(f'<text class="ref-label" x="{xr + 6:.1f}" y="{top - 14}" text-anchor="end" direction="rtl">כל ה-test: {deg(mae)}</text>')
    xs = x(n["sample_mae"][n["chosen"]])
    parts.append(f'<circle class="dot" cx="{xs:.1f}" cy="{bottom}" r="5"/>')
    return f"""
  <figure class="chart">
    <svg viewBox="0 0 {width} {height + 8}" role="img" aria-labelledby="hist-cap" dir="ltr">
      {"".join(parts)}
    </svg>
    <div class="tip" id="tip" role="status" hidden></div>
    <figcaption id="hist-cap">{DRAWS:,} הגרלות של 30 שורות מה-test, והטעות הממוצעת של המודל בכל אחת. <span class="key"><i class="k-in"></i>כהה: 95% מההגרלות, בין {deg(n["spread_low"])} ל-{deg(n["spread_high"])}.</span> <span class="key"><i class="k-ref"></i>קו מקווקו: המספר על כל ה-test.</span> <span class="key"><i class="k-dot"></i>נקודה: 30 השורות שבעמוד הזה ({deg(n["sample_mae"][n["chosen"]])}).</span></figcaption>
  </figure>"""


def section_explain(n: dict, words: dict) -> str:
    """Part 4: the 30 rows against the whole test, and one row the model got wrong. The explanation is the operator's
    own words; here only the numbers behind it, and the row itself."""
    t, chosen = n["table"], n["chosen"]
    s, w = n["sample_mae"], n["worst"]
    mae = float(t.loc[chosen, "mae_all"])
    compare = [
        ("המודל שבחרתי", deg(s[chosen]), deg(mae)),
        ("ה-baseline", deg(s["mean"]), deg(t.loc["mean", "mae_all"])),
        ("הכלל הפשוט", deg(s["line"]), deg(t.loc["line", "mae_all"])),
        ("שורות שבהן הכתף זזה", f"{n['sample_moving']} מתוך {ROWS} ({n['sample_moving'] / ROWS:.0%})", pct(n["moving_share"])),
    ]
    rows = "".join(f'<tr><th scope="row">{a}</th><td class="num">{b}</td><td class="num">{c}</td></tr>' for a, b, c in compare)
    pcts = [(2.5, "2.5%"), (25, "25%"), (50, "50% (החציון)"), (75, "75%"), (97.5, "97.5%")]
    pct_rows = "".join(f'<tr><th scope="row">{name}</th><td class="num">{deg(float(np.percentile(n["spread"], p)))}</td></tr>' for p, name in pcts)
    wrong = n["sample_wrong"]
    if wrong == 0:
        head, lead = "השורה עם הטעות הגדולה ביותר", f"ב-30 השורות אין שורה שהמודל טעה בה ביותר מ-{WRONG_BY}°. זו השורה עם הטעות הגדולה ביותר:"
    elif wrong == 1:
        head, lead = "השורה שהמודל טעה בה", f"ב-30 השורות יש שורה אחת שהמודל טעה בה ביותר מ-{WRONG_BY}°:"
    else:
        head, lead = "שורה שהמודל טעה בה", f"ב-30 השורות יש {wrong} שורות שהמודל טעה בהן ביותר מ-{WRONG_BY}°. זו עם הטעות הגדולה ביותר:"
    diff = w["said"] - w["lag"]
    card = [
        ("בטבלה של פרק 3", f"שורה {n['worst_pos']}"), ("ההרצה", ltr(str(w["run"]))), ("השנייה", f"{w['t']:.1f}"),
        ("הכתף", f'זזה, {abs(w["speed"]):.0f}° בשנייה' if w["moving"] else "עומדת"),
        ("מה היה", deg(w["lag"], 2)), ("מה המודל אמר", deg(w["said"], 2)),
        ("הטעות", f"{deg(w['err'], 2)}, {'הערכת יתר: אמר יותר ממה שהיה' if diff > 0 else 'הערכת חסר: אמר פחות ממה שהיה'}"),
        ("מהטעות של 30 השורות", f"{n['worst_share']:.0%}"),
    ]
    card_html = "".join(f"<div><dt>{a}</dt><dd>{b}</dd></div>" for a, b in card)
    return f"""
<section id="explain">
  <h2><span class="n">4</span> ההסבר: ה-30 מול המספר על כל ה-test, ושורה שהמודל טעה בה</h2>
  <div class="scroll"><table class="small">
    <thead><tr><th scope="col"></th><th scope="col">על 30 השורות</th><th scope="col">על כל ה-test ({n["rows"]:,} שורות)</th></tr></thead>
    <tbody>{rows}</tbody>
  </table></div>
  {own_words("explain", words["explain"])}
  <h3>{head}</h3>
  <p>{lead}</p>
  <dl class="defs">{card_html}</dl>
  {own_words("wrong", words["wrong"])}
  <h3>המספרים מאחורי ההסבר</h3>
  <ul class="reasons">
    <li><strong>עמידה ותנועה:</strong> ב-{ROWS - n["sample_moving"]} השורות שבהן הכתף עמדה המודל טעה בממוצע {deg(n["sample_mae_standing"])}, וב-{n["sample_moving"]} השורות שבהן היא זזה {deg(n["sample_mae_moving"])}.</li>
    <li><strong>{DRAWS:,} הגרלות של 30 שורות:</strong> הטעות הממוצעת של המודל יצאה בין {deg(n["spread_low"])} ל-{deg(n["spread_high"])} ב-95% מהן (הגרף), וב-{n["below_all"]:.0%} מהן היא יצאה קטנה מ-{deg(mae)}.</li>
    <li><strong>מי טוב יותר:</strong> {share_of_draws(n["beats_mean"])} המודל טעה פחות מה-baseline, ו{share_of_draws(n["beats_line"])} פחות מהכלל הפשוט.</li>
  </ul>
  {histogram(n)}
  <details>
    <summary>המספרים של הגרף</summary>
    <div class="scroll"><table class="small">
      <thead><tr><th scope="col">מההגרלות, אחוז</th><th scope="col">טעו פחות מ-</th></tr></thead>
      <tbody>{pct_rows}</tbody>
    </table></div>
  </details>
</section>"""


def section_limits(n: dict) -> str:
    cart = n["cart"]
    return f"""
<section id="limits">
  <h2>איפה הוא נכשל</h2>
  <p>המודל אומן על {n["runs"]} הרצות על השולחן, בנובמבר. בדצמבר Dummy עבר לעגלה, ושם המודל טעה ב-{deg(cart["mae_all"])}, יותר מה-baseline ({num(n["cart_mean"])}): זה drift. הכתף עולה לעמידה מלמטה, נגד הכובד, ונעצרת כ-1.6° לפני הפקודה, ובאימון זה כמעט לא קרה. התיקון, ומה עוד הוא לא יודע, ב<a href="{CARD}">כרטיס המודל</a>.</p>
</section>"""


# ---------------------------------------------------------------------------------------------- the page

CSS = """
:root{color-scheme:light;--page:#f9f9f9;--surface:#ffffff;--ink:#191919;--ink-2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;
--border:rgba(11,11,11,.10);--accent:#f2a600;--chosen:#fff4d1;--big:#fde4d6;--link:#1b64be;--bar:#257de0;--bar-out:#84b9f3}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink-2:#9c9c9c;
--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--accent:#d28e05;--chosen:#3a2f0b;--big:#4a2414;--link:#6aabf1;
--bar:#338ced;--bar-out:#1757ac}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.65 system-ui,-apple-system,"Segoe UI","Noto Sans Hebrew","Arial Hebrew",Arial,sans-serif}
main{max-width:960px;margin:0 auto;padding:28px 18px 48px}
a{color:var(--link)}
header .eyebrow{color:var(--ink-2);font-size:14px;margin:0}
h1{font-size:30px;line-height:1.25;margin:6px 0 10px}
h2{font-size:21px;line-height:1.35;margin:0 0 10px;display:flex;gap:10px;align-items:baseline}
h2 .n{flex:none;display:inline-grid;place-items:center;width:30px;height:30px;border-radius:50%;background:var(--ink);color:var(--surface);font-size:16px}
.lead{font-size:17px}
.links{display:flex;flex-wrap:wrap;gap:8px 18px;margin:12px 0 0;padding:0;list-style:none}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0 6px}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.tile .v{font-size:32px;font-weight:700;line-height:1.1;font-variant-numeric:tabular-nums}
.tile .l{color:var(--ink-2);font-size:14px}
.tile.main{border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent)}
section{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:22px 22px 18px;margin:18px 0}
.box{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:16px 22px;margin:18px 0}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;margin:8px 0}
table{border-collapse:collapse;width:100%;font-size:15px}
th,td{padding:7px 10px;border-bottom:1px solid var(--grid);text-align:right;vertical-align:top;unicode-bidi:plaintext}
thead th{color:var(--ink-2);font-weight:600;font-size:13.5px;border-bottom:1px solid var(--axis);white-space:nowrap}
tbody th{font-weight:500}
td.num,td bdi{font-variant-numeric:tabular-nums;white-space:nowrap}
td.setting{color:var(--ink-2);font-size:13.5px}
tr.chosen{background:var(--chosen)}
tr.chosen th{font-weight:700}
tr.base th,tr.base td{color:var(--ink-2)}
tr.big{background:var(--big)}
.star{font-size:13px;font-weight:700;white-space:nowrap}
.way{color:var(--ink-2);font-size:13px}
.tag{display:inline-block;font-size:12px;font-weight:700;border:1px solid currentColor;border-radius:6px;padding:0 5px;margin-inline-start:4px}
table.small{width:auto;min-width:min(100%,520px)}
.defs{margin:14px 0 4px;display:grid;gap:8px}
.defs div{display:grid;grid-template-columns:170px 1fr;gap:12px}
.defs dt{font-weight:700}.defs dd{margin:0}
.note{color:var(--ink-2);font-size:14px;margin:8px 0 0}
h3{font-size:17px;line-height:1.4;margin:20px 0 6px}
.own{margin:14px 0 18px;padding:12px 18px 14px;background:var(--chosen);border-inline-start:5px solid var(--accent);border-radius:10px;border-start-start-radius:0;border-end-start-radius:0}
.own>p{margin:.5em 0 0;font-size:16.5px}
.own>.own-who{margin:0;font-size:12.5px;font-weight:700;color:var(--ink-2)}
.own.waiting{background:none;outline:1.5px dashed var(--axis);outline-offset:-1.5px;border-inline-start-style:dashed}
.own.waiting>.own-wait{color:var(--ink-2)}
.own code{font-size:13px}
.reasons{padding-inline-start:20px;margin:8px 0}
.reasons li{margin:6px 0}
figure.chart{margin:18px 0 6px;position:relative}
figure.chart svg{width:100%;height:auto;display:block}
.grid{stroke:var(--grid);stroke-width:1}
.axis{stroke:var(--axis);stroke-width:1}
.tick{fill:var(--ink-2);font-size:12px;font-variant-numeric:tabular-nums}
.title{fill:var(--ink-2);font-size:12.5px}
.bar{fill:var(--bar);outline:none}.bar.out{fill:var(--bar-out)}
.bar:hover,.bar:focus{opacity:.7}
.ref{stroke:var(--ink-2);stroke-width:1.5;stroke-dasharray:6 4}
.ref-label{fill:var(--ink);font-size:12.5px;font-weight:600}
.dot{fill:var(--ink);stroke:var(--surface);stroke-width:2}
figcaption{color:var(--ink-2);font-size:14px;margin-top:6px}
.key{white-space:nowrap}
.key i{display:inline-block;vertical-align:middle;margin-inline-end:5px}
.k-in{width:12px;height:12px;border-radius:3px;background:var(--bar)}
.k-ref{width:18px;border-top:2px dashed var(--ink-2)}
.k-dot{width:10px;height:10px;border-radius:50%;background:var(--ink)}
.tip{position:absolute;pointer-events:none;background:var(--ink);color:var(--surface);font-size:13px;padding:5px 9px;border-radius:7px;white-space:nowrap;transform:translate(-50%,-110%)}
details{margin-top:8px}summary{cursor:pointer;color:var(--link)}
footer{color:var(--ink-2);font-size:13.5px;margin-top:26px}
footer code,.box code{font-size:13px}
@media (max-width:640px){h1{font-size:24px}.tiles{grid-template-columns:1fr}.tile .v{font-size:28px}
section,.box{padding:16px 14px}.defs div{grid-template-columns:1fr;gap:0}th,td{padding:6px 7px}}
"""

SCRIPT = """
const tip=document.getElementById('tip'),fig=tip.parentElement;
function show(e){const b=e.target.getBoundingClientRect(),f=fig.getBoundingClientRect();
tip.textContent=e.target.dataset.tip;tip.hidden=false;tip.style.left=(b.left+b.width/2-f.left)+'px';tip.style.top=(b.top-f.top)+'px'}
function hide(){tip.hidden=true}
document.querySelectorAll('.bar').forEach(b=>{b.addEventListener('pointerenter',show);b.addEventListener('focus',show);
b.addEventListener('pointerleave',hide);b.addEventListener('blur',hide)});
"""


def page(n: dict) -> str:
    t, chosen = n["table"], n["chosen"]
    words = read_words()
    return f"""<!doctype html>
<html lang="he" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dummy Arm Watch · M3: מודל שחוזה את הפיגור של הכתף</title>
<meta name="description" content="M3 של איתן ג'וסף בקורס וייב קודינג עם קלוד: השוואת מודלים, הבחירה, 30 שורות מה-test וההסבר.">
<style>{CSS}</style>
</head>
<body>
<main>
<header>
  <p class="eyebrow">וייב קודינג עם קלוד · אוניברסיטת אריאל · אבן דרך M3 · איתן ג'וסף (לבד, כל התפקידים)</p>
  <h1>{ltr("Dummy Arm Watch")}: מודל שחוזה בכמה מעלות הכתף של הזרוע תפגר</h1>
  <p class="lead">הכתף של הזרוע של Dummy מגיעה למקום קצת אחרי הפקודה. המודל מקבל רק את הפקודות (19 קלטים, ידועים עוד לפני שהזרוע זזה), וחוזה בכמה מעלות היא תפגר, 30 פעמים בשנייה.</p>
  <ul class="links">
    <li><a href="{APP}">האפליקציה</a></li>
    <li><a href="{REPO}">הקוד ב-GitHub</a></li>
    <li><a href="{CARD}">כרטיס המודל</a></li>
  </ul>
  <div class="tiles">
    <div class="tile main"><div class="v">{deg(t.loc[chosen, "mae_all"])}</div><div class="l">הטעות הממוצעת של המודל שבחרתי</div></div>
    <div class="tile"><div class="v">{deg(t.loc["mean", "mae_all"])}</div><div class="l">ה-baseline: לחזות תמיד את הממוצע</div></div>
    <div class="tile"><div class="v">{deg(t.loc["line", "mae_all"])}</div><div class="l">הכלל הפשוט: קו ישר על מהירות הפקודה</div></div>
  </div>
</header>

<div class="box">
  <strong>מה זה ה-test כאן.</strong> יש {n["rows"]:,} שורות מ-{n["runs"]} הרצות של הזרוע. חילקתי את ההרצות ל-5 קבוצות. בכל פעם המודל למד מ-4 קבוצות, ונבדק על החמישית, שאת ההרצות שלה לא ראה. כך כל שורה קיבלה חיזוי ממודל שלא ראה את ההרצה שלה, וכל השורות יחד הן ה-test. החלוקה היא לפי הרצה ולא לפי שורה, כי שורות סמוכות באותה הרצה כמעט זהות: מודל שראה אחת מהן "מכיר" את השנייה.
</div>
{section_table(n)}
{section_choice(n, words)}
{section_rows(n)}
{section_explain(n, words)}
{section_limits(n)}
<footer>
  כל מספר בעמוד מחושב, לא מוקלד: <code dir="ltr">scripts/m3_page.py</code> קורא את החיזויים של כל שורה (<code dir="ltr">data/m3_predictions.parquet</code>, שכתב <code dir="ltr">scripts/train_m3.py</code>) ואת טבלת ההשוואה (<code dir="ltr">models/m3_comparison.csv</code>), וכותב את העמוד הזה. המילים של איתן בפרקים 2 ו-4 באות כמו שהן מ-<code dir="ltr">docs/m3/my_words.md</code>. בדיקה אוטומטית (<code dir="ltr">tests/test_m3_page.py</code>) מוודאת שהעמוד מעודכן. ההגרלות: numpy, seed={SEED_ROWS} ל-30 השורות ו-seed={SEED_DRAWS} ל-{DRAWS:,} ההגרלות. <a href="../">העמוד המלא</a>, עם כל הבדיקות שמעבר למבוקש.
</footer>
</main>
<script>{SCRIPT}</script>
</body>
</html>
"""


def build() -> str:
    return page(numbers())


if __name__ == "__main__":
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(build(), encoding="utf-8")
    print(f"wrote {PAGE.relative_to(ROOT)}")
