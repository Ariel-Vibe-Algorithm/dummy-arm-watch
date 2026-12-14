"""Dummy Arm Watch: where and when the real arm of Dummy lags behind its command.

Three tabs:
  the dashboard (M2)               the clean data of the real arm as numbers and charts, with the filters in the sidebar
  the data and what was fixed (M2) the Data Card and every cleaning step of scripts/clean_data.py
  M3: the model                    six parts: a planned move with the lag the model predicts, its range, a drift
                                   check and the speed advisor; how the model was chosen (5 algorithms tuned fairly,
                                   against the baseline); the model on a run it never saw, with the monitor's alarms;
                                   what it learned (gravity, importance, errors, learning curve, overfitting); its
                                   life: deploy (is it the same file), monitor, drift; and the runs that came after
                                   its training: where it holds, the cart where it fails and why, a slow drift watch,
                                   and what retraining fixes
Run: streamlit run app.py
"""

import hashlib
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

# the inputs of the M3 model and its rules, the same as in training
from features import (
    ALARM_CYCLES, CYCLE, DRIFT_WINDOW, alarm_mask, from_commands, lifting, plan_move, predict_band, predict_lag,
)

ROOT = Path(__file__).parent
DATA = ROOT / "data"
CLEAN = DATA / "dummy_arm_clean.parquet"  # written by scripts/clean_data.py
CLEAN_LOG = DATA / "dummy_arm_clean_log.csv"  # the same script: every cleaning step, what was done and why
PREDICTIONS = DATA / "m3_predictions.parquet"  # written by scripts/train_m3.py: every run, by models that never saw it
COMPARISON = ROOT / "models" / "m3_comparison.csv"  # the same script: the baselines and the 5 algorithms
MODEL = ROOT / "models" / "shoulder_lift_m3.joblib"  # the same script: the chosen Pipeline, trained on all 45 runs
BAND = ROOT / "models" / "shoulder_lift_m3_band.json"  # the same script: the range, a table of the model's own errors
INFO = ROOT / "models" / "m3_model_info.json"  # the same script: the model card in numbers
ANALYSIS = ROOT / "models" / "m3_analysis.json"  # scripts/analyze_m3.py: what the model learned, drift, the monitor
AFTER = DATA / "m3_new_runs_predictions.parquet"  # scripts/check_new_runs.py: the runs after training, as predicted
AFTER_REPORT = ROOT / "models" / "m3_new_runs.json"  # the same script: their numbers, the slow watch, the retraining

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM = JOINTS[:5]  # in degrees; the gripper is on a 0-100 scale, so it stays out of the comparisons
Y = "shoulder_lift"  # the model's first target: y = the lag of this joint
SHOULDER = JOINTS.index(Y)
MOVING = 5.0  # deg/s: a joint whose command moves faster than this counts as moving
FEW_ABOVE = 30  # deg/s: only about 1% of the shoulder's moves in the data were faster than this
SOURCES = {"show": "ההצגה", "edge": "בדיקות הקצה"}  # 10 runs and 35 runs
# Chart colours: what was measured, what was commanded, what a model predicted. Checked with the dataviz
# validator to stay apart on a light and on a dark page, also for colour-blind readers.
MEASURED, COMMAND, PREDICTED = "#C98500", "#3987E5", "#D55181"
QUIET = "#9AA4B2"  # the joints that are not selected, and the threshold line
INK = "#8A94A6"  # numbers written next to the bars: readable on a light and on a dark page
ALARM = "#E03C31"  # the monitor's alarms: a red stripe behind the lines
SHORT_NAMES = {"mean": "קו הבסיס: הממוצע", "line": "הקו הישר", "ridge": "Ridge", "knn": "KNN", "tree": "עץ החלטה",
               "forest": "יער אקראי", "hgb": "עצים בבוסטינג"}
GROUP_SHORT = {"later": "הצגות, אותו שולחן", "right": "הזרוע הימנית", "teleop": "teleop", "cart": "העגלה"}
JOINT_NAMES = {"shoulder_pan": "הבסיס", "shoulder_lift": "הכתף", "elbow_flex": "המרפק", "wrist_flex": "כיפוף פרק היד",
               "wrist_roll": "סיבוב פרק היד", "gripper": "הצבת"}

@st.cache_data
def load_clean() -> pd.DataFrame:
    """One row per control cycle of Dummy's real arm (30 a second), 45 runs, cleaned by scripts/clean_data.py.
    `label` names a run for people: an edge test by its test, a run of the show by its run (show-0 ... show-9)."""
    df = pd.read_parquet(CLEAN)
    df["label"] = np.where(df["source"].astype(str) == "edge", df["test"].astype(str), df["run"].astype(str))
    return df


@st.cache_data
def speed_rule() -> tuple[float, float, float]:
    """lag = k x |command speed| + c over every row of the five arm joints: k (seconds), c (degrees), and the correlation."""
    df = load_clean()
    speed = np.concatenate([df[f"{j}_speed"].abs().to_numpy() for j in ARM])
    lag = np.concatenate([df[f"{j}_lag"].to_numpy() for j in ARM])
    k, c = np.polyfit(speed, lag, 1)
    return float(k), float(c), float(np.corrcoef(speed, lag)[0, 1])


@st.cache_data
def load_log() -> pd.DataFrame:
    return pd.read_csv(CLEAN_LOG, encoding="utf-8-sig")


@st.cache_data
def load_predictions() -> pd.DataFrame:
    """One row per cycle of the clean data (45 runs, 30 per second), for the shoulder (shoulder_lift): the command,
    the measured position, the lag between them (y), and the lag that each baseline and each of the 5 algorithms
    predicted from the commands alone. Every run was predicted by models that never saw it in training."""
    return pd.read_parquet(PREDICTIONS)


@st.cache_data
def load_comparison() -> pd.DataFrame:
    """The comparison of M3, one row per baseline or algorithm (mean, line, ridge, knn, hgb): MAE on all rows and while
    the shoulder moves, MAE on the runs the model was trained on, file size, prediction time, and which one was chosen."""
    return pd.read_csv(COMPARISON, index_col="key")


@st.cache_resource
def load_model():
    """The M3 model: an sklearn Pipeline (a scaler, then the model), saved with joblib by scripts/train_m3.py."""
    return joblib.load(MODEL)


@st.cache_data
def load_band() -> dict:
    """The range around a prediction (features.predict_band): the errors the model made on runs it never saw, in 9
    groups by the size of the prediction, as scripts/train_m3.py saved them."""
    return json.loads(BAND.read_text(encoding="utf-8"))


@st.cache_data
def load_info() -> dict:
    """The model card in numbers (scripts/train_m3.py): the setting, the metrics, the data, the versions, the ranges
    of the inputs the model saw, and the hash of each model file."""
    return json.loads(INFO.read_text(encoding="utf-8"))


@st.cache_data
def load_analysis() -> dict:
    """What scripts/analyze_m3.py found: the win run by run, the floor, the errors and gravity, a new kind of move,
    drift, the learning curve, overfitting round by round, the importance of the inputs, and the monitor."""
    return json.loads(ANALYSIS.read_text(encoding="utf-8"))


@st.cache_data
def load_after() -> tuple[pd.DataFrame, dict]:
    """The runs of the arm that came after the 45 of training (scripts/check_new_runs.py): one row per cycle as the M3
    model predicted it, with its range, its alarms and the slow watch; and the numbers of every run and group."""
    return pd.read_parquet(AFTER), json.loads(AFTER_REPORT.read_text(encoding="utf-8"))


@st.cache_resource
def files_read() -> dict:
    """When each data and model file was last written, as the app last read them (kept between runs of the page)."""
    return {}


# The loaders above keep each file in memory. A script that writes a file again while the app runs (a new training,
# scripts/train_m3.py) changes when it was written: then every copy in memory is dropped and the files are read
# again, as after a restart, so the app never mixes an old model in memory with new files on disk.
file_times = {path.name: path.stat().st_mtime_ns if path.exists() else None
              for path in (CLEAN, CLEAN_LOG, PREDICTIONS, COMPARISON, MODEL, BAND, INFO, ANALYSIS, AFTER, AFTER_REPORT)}
if files_read() != file_times:
    st.cache_data.clear()
    load_model.clear()
    files_read().clear()
    files_read().update(file_times)


def file_hash(path: Path) -> str:
    """The SHA-256 of a file: the same hash as in models/m3_model_info.json means the very file that was checked."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@st.cache_data
def what_the_model_saw() -> dict:
    """What the M3 model saw in training, for the planned move: the usual pose (the median command of each joint),
    the range of the shoulder's command, its top speed, and the share of its moves faster than FEW_ABOVE."""
    df = load_clean()
    speed = df[f"{Y}_speed"].abs()
    return {
        "rest": df[[f"{j}_cmd" for j in JOINTS]].median().to_numpy(),
        "low": float(df[f"{Y}_cmd"].min()),
        "high": float(df[f"{Y}_cmd"].max()),
        "top": float(speed.max()),
        "few": float((speed[speed >= 1] > FEW_ABOVE).mean()),
    }


def show(chart: alt.Chart, height: int) -> None:
    """A chart as wide as its column."""
    chart = chart.properties(height=height)
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:  # an older Streamlit, as in the web version of the app, knows only use_container_width
        st.altair_chart(chart, use_container_width=True)


def moving_rows(df: pd.DataFrame, joint: str) -> pd.Series:
    return df[f"{joint}_speed"].abs() > MOVING


def per_joint(view: pd.DataFrame, threshold: float, only_moving: bool) -> pd.DataFrame:
    """For each of the five arm joints: how much of the time it lags past the threshold, its mean and its largest lag."""
    rows = []
    for j in ARM:
        lag = view.loc[moving_rows(view, j), f"{j}_lag"] if only_moving else view[f"{j}_lag"]
        rows.append({"joint": j, "pct": 100 * (lag > threshold).mean(), "mean": lag.mean(), "max": lag.max()})
    return pd.DataFrame(rows)


def chart_where(stats: pd.DataFrame, joint: str) -> None:
    """Bars: the share of time above the threshold, per joint. The selected joint is the coloured one."""
    data = stats.assign(selected=stats["joint"] == joint)
    base = alt.Chart(data).encode(
        y=alt.Y("joint:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
        x=alt.X("pct:Q", title="אחוז מהזמן מעל הסף", scale=alt.Scale(domain=[0, max(5.0, data["pct"].max() * 1.2)])),
        tooltip=[alt.Tooltip("joint:N", title="מפרק"), alt.Tooltip("pct:Q", title="% מהזמן מעל הסף", format=".1f"),
                 alt.Tooltip("mean:Q", title="פיגור ממוצע", format=".2f"), alt.Tooltip("max:Q", title="הגדול ביותר", format=".2f")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=20).encode(
        color=alt.condition(alt.datum.selected, alt.value(COMMAND), alt.value(QUIET)))
    labels = base.mark_text(align="left", baseline="middle", dx=4, color=INK).encode(text=alt.Text("pct:Q", format=".1f"))
    show(bars + labels, 260)


def chart_when(rows: pd.DataFrame, joint: str, threshold: float) -> tuple[float, float]:
    """Dots: lag against the speed of the command, one dot per cycle (a sample). Line: the straight line that fits
    all the rows. Dashed: the threshold. Returns the line (k seconds, c degrees)."""
    part = pd.DataFrame({"speed": rows[f"{joint}_speed"].abs(), "lag": rows[f"{joint}_lag"]})
    k, c = np.polyfit(part["speed"], part["lag"], 1)
    sample = part.sample(min(len(part), 2500), random_state=0)
    top = float(part["speed"].max())
    dots = alt.Chart(sample).mark_circle(size=16, opacity=0.25, color=COMMAND).encode(
        x=alt.X("speed:Q", title="מהירות, מעלות בשנייה"),
        y=alt.Y("lag:Q", title="פיגור, מעלות"),
        tooltip=[alt.Tooltip("speed:Q", title="מהירות", format=".1f"), alt.Tooltip("lag:Q", title="פיגור", format=".2f")],
    )
    fit = alt.Chart(pd.DataFrame({"speed": [0.0, top], "lag": [c, c + k * top]})).mark_line(
        color=PREDICTED, strokeWidth=2).encode(x="speed:Q", y="lag:Q")
    rule = alt.Chart(pd.DataFrame({"lag": [threshold]})).mark_rule(color=QUIET, strokeDash=[5, 4], strokeWidth=2).encode(y="lag:Q")
    show(dots + fit + rule, 260)
    return float(k), float(c)


def chart_run(one: pd.DataFrame, joint: str, threshold: float) -> None:
    """One run over time: the command and the real position (top), and the lag between them (bottom)."""
    every = max(1, len(one) // 3000)  # a long run: one cycle in every few, so the page stays quick
    drawn = one.iloc[::every]
    if every > 1:
        st.caption(f"זו הרצה ארוכה ({len(one):,} מחזורים), ולכן מצויר מחזור אחד מכל {every}.")
    names = ["פקודה", "מיקום אמיתי"]
    long = pd.concat([pd.DataFrame({"t": drawn["t"], "deg": drawn[f"{joint}_cmd"], "what": names[0]}),
                      pd.DataFrame({"t": drawn["t"], "deg": drawn[f"{joint}_pos"], "what": names[1]})])
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("t:Q", title=None),
        y=alt.Y("deg:Q", title="מעלות", scale=alt.Scale(zero=False)),
        color=alt.Color("what:N", title=None, sort=names, scale=alt.Scale(domain=names, range=[COMMAND, MEASURED]),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("t:Q", title="שנייה", format=".2f"), alt.Tooltip("what:N", title="מה"),
                 alt.Tooltip("deg:Q", title="מעלות", format=".2f")],
    )
    show(lines, 300)
    area = alt.Chart(drawn).mark_area(color=MEASURED, opacity=0.55).encode(
        x=alt.X("t:Q", title="שניות מתחילת ההרצה"),
        y=alt.Y(f"{joint}_lag:Q", title="פיגור", axis=alt.Axis(tickCount=4)),
        tooltip=[alt.Tooltip("t:Q", title="שנייה", format=".2f"), alt.Tooltip(f"{joint}_lag:Q", title="פיגור", format=".2f"),
                 alt.Tooltip("step:N", title="צעד")],
    )
    rule = alt.Chart(pd.DataFrame({"lag": [threshold]})).mark_rule(color=QUIET, strokeDash=[5, 4], strokeWidth=2).encode(y="lag:Q")
    show(area + rule, 190)


def chart_runs(per_run: pd.DataFrame) -> None:
    """Bars: the runs with the most time above the threshold."""
    base = alt.Chart(per_run).encode(
        y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=180)),
        x=alt.X("pct:Q", title="אחוז מהזמן מעל הסף", scale=alt.Scale(domain=[0, max(5.0, per_run["pct"].max() * 1.15)])),
        tooltip=[alt.Tooltip("label:N", title="הרצה"), alt.Tooltip("pct:Q", title="% מהזמן מעל הסף", format=".1f"),
                 alt.Tooltip("worst:Q", title="הפיגור הגדול ביותר", format=".2f"), alt.Tooltip("cycles:Q", title="מחזורים", format=",")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=16, color=COMMAND)
    labels = base.mark_text(align="left", baseline="middle", dx=4, color=INK).encode(text=alt.Text("pct:Q", format=".1f"))
    show(bars + labels, 26 * len(per_run) + 50)


def dashboard(df: pd.DataFrame, sources: list[str], joint: str, threshold: float, only_moving: bool) -> None:
    view = df[df["source"].astype(str).isin(sources)]
    rows = view[moving_rows(view, joint)] if only_moving else view
    if rows.empty:
        st.info("אין מחזורים שמתאימים לסינון. נסו לבחור עוד מקור, או לבטל את \"רק כשהמפרק זז\".")
        return
    lag = rows[f"{joint}_lag"]
    stats = per_joint(view, threshold, only_moving)
    worst = stats.sort_values("pct", ascending=False).iloc[0]
    top = rows.loc[lag.idxmax()]

    # The numbers. The first one is the KPI: the one a robot builder looks at first.
    st.markdown(f"#### המספרים של `{joint}`")
    one, two, three, four = st.columns(4)
    one.metric(f"⭐ KPI: זמן מעל {threshold:g}°", f"{100 * (lag > threshold).mean():.1f}%",
               help="ה-KPI: אחוז מחזורי הבקרה שבהם המפרק מפגר יותר מהסף. זה מה שבונה הרובוט בודק ראשון: "
                    "האם ההקלטה תקינה, או שיש לזרוק ממנה הדגמות.")
    two.metric("פיגור ממוצע", f"{lag.mean():.2f}°")
    three.metric("הפיגור הגדול ביותר", f"{lag.max():.2f}°", help=f"ב-{top['label']}, בשנייה {top['t']:.1f}, בצעד \"{top['step']}\".")
    four.metric("המפרק הגרוע ביותר", worst["joint"],
                help=f"המפרק שהכי הרבה זמן מעל {threshold:g}°: {worst['pct']:.1f}% מהזמן. ההשוואה היא בין חמשת המפרקים, באותו סינון.")
    st.caption(f"{len(rows):,} מחזורים מ־{rows['run'].nunique()} הרצות. "
               f"הפיגור הגדול ביותר נמדד ב-`{top['label']}`, בשנייה {top['t']:.1f}.")

    # The baseline: the simplest prediction, and the number the first model of M3 has to beat
    st.markdown(f"#### ניחוש קבוע: תמיד החציון של y")
    guess = float(lag.median())
    error = (lag - guess).abs()
    moving = moving_rows(rows, joint)
    one, two, three = st.columns(3)
    one.metric("הניחוש: החציון", f"{guess:.2f}°", help="החציון של הפיגור במחזורים שנבחרו. אותו מספר לכל מחזור.")
    two.metric("הטעות שלו (MAE)", f"{error.mean():.2f}°", help="בכמה מעלות הוא טועה בממוצע. את זה המודל צריך לנצח.")
    three.metric("הטעות כשהמפרק זז", f"{error[moving].mean():.2f}°" if moving.any() else "—",
                 help=f"רק המחזורים שבהם הפקודה זזה מהר מ־{MOVING:g}° בשנייה. שם הפיגור באמת קורה.")
    st.caption(f"החציון ולא הממוצע, כי במדד MAE החציון הוא הניחוש הקבוע הטוב ביותר. "
               f"ניחוש של הממוצע ({lag.mean():.2f}°) היה טועה ב־{(lag - lag.mean()).abs().mean():.2f}°. "
               "קו הבסיס של M3 הוא הממוצע של y, שנבדק על הרצות שלא נראו באימון. המודל וההשוואה: בלשונית M3.")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.markdown("**איפה:** כמה מהזמן כל מפרק מעל הסף")
        chart_where(stats, joint)
        st.caption(f"המפרק הצבוע הוא `{joint}`. ההשוואה בין חמשת המפרקים שבמעלות. הצבת לא נכנסת: היא בסולם 0–100.")
    with right:
        st.markdown(f"**מתי:** הפיגור של `{joint}` לפי מהירות הפקודה")
        k, c = chart_when(rows, joint, threshold)
        crossing = (threshold - c) / k if k > 0 else float("nan")
        st.caption(f"כל נקודה כחולה היא מחזור אחד (מדגם של עד 2,500). הקו הוורוד: פיגור ≈ {k:.3f} שניות × מהירות + {c:.2f}°, "
                   + (f"והוא חוצה את הסף (הקו המקווקו) בכ־{crossing:.0f}° בשנייה." if np.isfinite(crossing) and crossing > 0 else "והסף מתחתיו."))

    st.markdown(f"**הרצה אחת לאורך הזמן:** הפקודה של `{joint}` מול המיקום האמיתי, והפיגור ביניהם")
    runs = view.groupby("run", sort=False).agg(label=("label", "first"), worst=(f"{joint}_lag", "max"))
    runs = runs.sort_values("label")
    wanted = runs.index[runs["label"] == "speed-shoulder"]
    start = list(runs.index).index(wanted[0]) if len(wanted) else int(np.argmax(runs["worst"].to_numpy()))
    pick = st.selectbox("הרצה", list(runs.index), index=start,
                        format_func=lambda r: f"{runs.at[r, 'label']}  (הפיגור הגדול ביותר: {runs.at[r, 'worst']:.1f}°)")
    chart_run(view[view["run"] == pick], joint, threshold)

    st.markdown(f"**השוואה בין ההרצות:** איפה `{joint}` היה הכי הרבה זמן מעל הסף")
    per_run = rows.groupby("run", sort=False).agg(
        label=("label", "first"), pct=(f"{joint}_lag", lambda s: 100 * (s > threshold).mean()),
        worst=(f"{joint}_lag", "max"), cycles=("t", "size")).sort_values("pct", ascending=False).head(12)
    chart_runs(per_run)
    st.caption("כך בונה הרובוט מוצא את ההקלטות החריגות, לפני שהוא מאמן עליהן.")

    st.markdown("**דוגמה מהנתונים הנקיים** (200 מחזורים אקראיים מהסינון)")
    columns = {"label": "הרצה", "step": "צעד", "t": "שנייה", f"{joint}_cmd": "פקודה", f"{joint}_pos": "מיקום אמיתי",
               f"{joint}_lag": "פיגור (y)" if joint == Y else "פיגור", f"{joint}_speed": "מהירות הפקודה", "held": "HANDS החזיק"}
    sample = rows.sample(min(200, len(rows)), random_state=1).sort_values(["run", "t"])[list(columns)]
    st.dataframe(sample.rename(columns=columns).round(3), hide_index=True, height=280)
    st.caption("כל הנתונים הנקיים: `data/dummy_arm_clean.parquet`, ‏89,587 שורות ו־43 עמודות. מה כל עמודה: בלשונית \"הנתונים ומה תיקנו\".")


def data_card() -> None:
    log = load_log()
    first, last = log.iloc[0], log.iloc[-1]
    st.markdown("#### Data Card")
    st.markdown(
        "| | |\n|---|---|\n"
        "| **מקור וקישור** | הזרוע השמאלית האמיתית של Dummy (SO-101), שאני בונה ומקליט בעצמי. שני קבצים מה-logs שלה: "
        "**ההצגה** (10 הרצות, 10–11.11.2026) ו**בדיקות הקצה** (35 הרצות, 11.11.2026). "
        "בריפו: `data/dummy_real_show_2026-11-11.parquet` ו-`data/dummy_real_edge_2026-11-11.parquet`, "
        "והנתונים הנקיים: `data/dummy_arm_clean.parquet` (נבנה עם `scripts/clean_data.py`). |\n"
        f"| **גודל ופורמט** | {last['rows_after']:,} שורות × 43 עמודות, קובץ Parquet של 1.4 מגה-בייט. שורה = מחזור בקרה אחד, 30 בשנייה. "
        "45 הרצות, כ־50 דקות של תנועה. לפני הניקוי: "
        f"{first['rows_before']:,} שורות. |\n"
        "| **משתנה היעד** | `shoulder_lift_lag`: הפיגור של הכתף, כלומר כמה מעלות יש בין הפקודה למיקום האמיתי (ערך מוחלט). **מספר, ולכן רגרסיה.** "
        "לכל מפרק יש עמודת פיגור משלו (`<joint>_lag`), והדשבורד מראה את כולן. |\n"
        "| **חוסרים ובעיות** | אין חוסרים בפקודה, במיקום, בפיגור ובמהירות. העומס והזרם ריקים איפה שלא נמדדו (כל ההצגה, ו־37 "
        "שורות בתחילת בדיקות הקצה), ולא מולאו ב-0. הוסרו 2,070 שורות שבהן הפיגור 0 מעצם ההגדרה. אין כפילויות ואין קריאות "
        "שבורות. הפירוט, שלב אחרי שלב, למטה. |\n"
        "| **רישיון והטיות** | הנתונים שלי, ומותר להשתמש בהם. **מה הם לא מייצגים:** זרוע אחת (השמאלית), צבת ריקה תמיד "
        "(בלי משא), תנועות מתוכנתות שחוזרות על עצמן (עשר ההרצות של ההצגה הן אותו רצף), יומיים וחדר אחד. "
        "לא teleop חופשי, ולא זרועות SO-101 אחרות. |"
    )

    st.markdown("#### מה תיקנו ולמה")
    for _, step in log.iterrows():
        change = (f"מ־{step['rows_before']:,} ל־{step['rows_after']:,} שורות" if step["rows_removed"]
                  else f"{step['rows_after']:,} שורות, לא הוסר כלום")
        st.markdown(f"**{step['step']}** ({change})\n\n{step['what']}\n\n*למה:* {step['why']}")

    st.markdown("#### קבצים שלא נכנסו לנתונים הנקיים, ולמה")
    st.markdown(
        "- `dummy_real_teleop_2026-11-09.parquet` (הזרוע האמיתית, 9.11): אין בו את המיקום האמיתי, ולכן אי אפשר לחשב בו את y.\n"
        "- `dummy_sim_point.parquet` (סימולציה): הפיגור בה נחתך ב־1.2°. זו לא הזרוע האמיתית.\n"
        "- `so101_pickplace.parquet` (זרוע ציבורית מ-Hugging Face): זרוע אחרת, והיחידות שלה כנראה אינן מעלות "
        "(הסבר ב-`data/README.md`, סעיף 2), כך שאי אפשר לערבב אותה עם המעלות של Dummy.\n"
        "- `m3_predictions.parquet` ו-`shoulder_lift_predictions.parquet`: אלה לא מדידות, אלא מה שמודלים חזו "
        "(של M3, ושל הניסוי הראשון מ-11.11)."
    )

    st.markdown("#### העמודות")
    st.markdown(
        "- `source` (show / edge), `run` (למשל `edge-8`), `run_start` (מתי ההרצה התחילה), `test` (שם הבדיקה, או `show`), "
        "`step` (שם הצעד ברצף, למשל `dancing`), `t` (שניות מתחילת ההרצה), `held` (האם HANDS, שכבת הבטיחות, שלח משהו "
        "אחר ממה שהרצף ביקש).\n"
        "- לכל אחד מששת המפרקים: `<joint>_cmd` (הפקודה), `<joint>_pos` (המיקום שנמדד), `<joint>_lag` (הפיגור), "
        "`<joint>_speed` (מהירות הפקודה, מעלות בשנייה), `<joint>_load` (העומס, באחוזים) ו-`<joint>_current` (הזרם, mA).\n"
        "- המפרקים: `shoulder_pan` (הבסיס), `shoulder_lift` (הכתף), `elbow_flex` (המרפק), `wrist_flex` (כיפוף פרק היד), "
        "`wrist_roll` (סיבוב פרק היד) ו-`gripper` (הצבת, בסולם 0–100)."
    )


def input_name(feature: str) -> str:
    """An input of the model, for people: shoulder_lift_move6_abs -> 'כמה הכתף זזה ב־6 מחזורים (בלי כיוון)'."""
    joint = next(j for j in JOINTS if feature.startswith(f"{j}_"))
    what = feature.removeprefix(f"{joint}_")
    plain = what.removesuffix("_abs")
    if plain.startswith("move"):
        text = f"כמה הכתף זזה ב־{plain.removeprefix('move')} מחזורים"
    elif plain == "cmd":
        text = "הפתיחה של הצבת" if joint == "gripper" else f"הזווית של {JOINT_NAMES[joint]}"
    else:
        text = f"המהירות של {JOINT_NAMES[joint]}"
    return text + (" (בלי כיוון)" if what.endswith("_abs") else "")


def familiarity(frame: pd.DataFrame, ranges: dict) -> tuple[str, list[str]]:
    """The drift check of an input, by the ranges the model saw in training (models/m3_model_info.json):
    'outside' if some input of some cycle is outside everything the model saw, 'rare' if it is past the 0.5th or the
    99.5th percentile of the training data, else 'familiar'. Also the inputs at fault."""
    outside, rare = [], []
    for feature, (low, rare_low, rare_high, high) in ranges.items():
        values = frame[feature]
        if ((values < low) | (values > high)).any():
            outside.append(feature)
        elif ((values < rare_low) | (values > rare_high)).any():
            rare.append(feature)
    if outside:
        return "outside", outside
    return ("rare", rare) if rare else ("familiar", [])


@st.cache_data
def speed_curve(start: float, end: float) -> pd.DataFrame:
    """For the speed advisor: the largest lag the model expects in the planned move, and the top of its range, at
    every speed from 2° to 60° a second."""
    model, band, rest = load_model(), load_band(), what_the_model_saw()["rest"]
    rows = []
    for speed in range(2, 61, 2):
        lag = predict_lag(model, from_commands(plan_move(start, end, speed, rest)))
        rows.append({"speed": speed, "lag": float(lag.max()), "high": float(predict_band(band, lag)[1].max())})
    return pd.DataFrame(rows)


def ms(value: float) -> str:
    """A time in milliseconds: one decimal below 10 ms (Ridge takes half a millisecond, not 0)."""
    return f"{value:.1f} ms" if value < 10 else f"{value:.0f} ms"


def versus(diff: float) -> dict:
    """st.metric's delta for a change in degrees against the baseline, where lower is better. The number is isolated
    left to right (U+2066 ... U+2069), so its sign stays on its left on a right-to-left page; the arrow and the color
    are set from the number itself, because Streamlit would read the sign from the first character of the text."""
    return {"delta": f"\u2066{diff:+.3f}°\u2069", "delta_color": "green" if diff < 0 else "red",
            "delta_arrow": "down" if diff < 0 else "up", "delta_description": "מול קו הבסיס"}


def band_table(band: dict) -> str:
    """The range for people: for each size of prediction, how far below and above it the measured lag fell."""
    edges = [0.0, *band["edges"]]
    rows = [f"| החיזוי | הפיגור שנמדד, ב־{band['level']:.0%} מהמקרים | מחזורים |", "|---|---|---|"]
    for i, (below, above, count) in enumerate(zip(band["below"], band["above"], band["rows"])):
        size = (f"\u2066{edges[i]:g}°\u2069 עד \u2066{edges[i + 1]:g}°\u2069" if i + 1 < len(edges)
                else f"מעל \u2066{edges[i]:g}°\u2069")
        rows.append(f"| {size} | מ־\u2066{-below:.2f}°\u2069 מתחתיו עד \u2066{above:.2f}°\u2069 מעליו | {count:,} |")
    return "\n".join(rows)


def stripes(on: np.ndarray, x: np.ndarray) -> pd.DataFrame:
    """The stretches where `on` is true, as (start, end) on the x axis: the alarms of the monitor."""
    edges = np.diff(np.r_[0, on.astype(np.int8), 0])
    return pd.DataFrame({"start": x[np.flatnonzero(edges == 1)], "end": x[np.flatnonzero(edges == -1) - 1]})


def lines_chart(data: pd.DataFrame, x_title: str, y_title: str, lines: dict, band: bool = False,
                alarms: pd.DataFrame | None = None) -> alt.LayerChart:
    """Lines over the column x, each {column: (name, colour)}; the range (the columns low and high) shaded under
    them; and the alarms of the monitor as red stripes behind them."""
    layers = []
    if alarms is not None and len(alarms):
        layers.append(alt.Chart(alarms).mark_rect(color=ALARM, opacity=0.2).encode(
            x=alt.X("start:Q", title=x_title), x2="end:Q"))
    if band:
        layers.append(alt.Chart(data).mark_area(color=PREDICTED, opacity=0.2).encode(
            x=alt.X("x:Q", title=x_title), y=alt.Y("low:Q", title=y_title), y2="high:Q"))
    names = [name for name, _ in lines.values()]
    long = data.melt(id_vars="x", value_vars=list(lines), var_name="column", value_name="value")
    long["series"] = long["column"].map({column: name for column, (name, _) in lines.items()})
    layers.append(alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("x:Q", title=x_title),
        y=alt.Y("value:Q", title=y_title),
        color=alt.Color("series:N", title=None, sort=names, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=names, range=[colour for _, colour in lines.values()])),
        tooltip=[alt.Tooltip("x:Q", title=x_title, format=".2f"), alt.Tooltip("series:N", title="מה"),
                 alt.Tooltip("value:Q", title=y_title, format=".2f")],
    ))
    return alt.layer(*layers)


def bars_chart(data: pd.DataFrame, label: str, value: str, x_title: str, colour: str, fmt: str = ".3f") -> alt.LayerChart:
    """Horizontal bars with their numbers, in the order of the rows."""
    base = alt.Chart(data).encode(
        y=alt.Y(f"{label}:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=260)),
        x=alt.X(f"{value}:Q", title=x_title, scale=alt.Scale(domain=[0, float(data[value].max()) * 1.2])),
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=18, color=colour)
    labels = base.mark_text(align="left", baseline="middle", dx=4, color=INK).encode(text=alt.Text(f"{value}:Q", format=fmt))
    return bars + labels


def still_improving(report: dict) -> bool:
    """Whether the learning curve still falls at its last step (by more than 0.002° while the shoulder moves)."""
    curve = report["learning_curve"]
    return curve[-1]["mae_moving"] < curve[-2]["mae_moving"] - 0.002


def model_tab() -> None:
    table, info, report = load_comparison(), load_info(), load_analysis()
    best, base = table.loc[info["chosen"]], table.loc["mean"]

    st.subheader("M3: כמה הכתף תפגר, עוד לפני שהתנועה רצה")
    st.markdown(
        "המודל חוזה את **y**, הפיגור של הכתף (`shoulder_lift`) במעלות, ורואה רק את **הפקודות**: איפה כל מפרק צריך "
        "להיות, באיזו מהירות הפקודה שלו זזה, וכמה הפקודה של הכתף זזה ב־2, 4 ו־6 המחזורים האחרונים. את כל אלה יודעים "
        f"עוד לפני שהזרוע זזה. המודל הוא **{best['name']}** בתוך sklearn Pipeline: קודם סקיילינג, ואחריו המודל. "
        "הוא אומן על כל 45 ההרצות ונשמר ב-`models/shoulder_lift_m3.joblib`, והאפליקציה טוענת אותו מהקובץ הזה, "
        "יחד עם טבלה של הטעויות שלו עצמו בהרצות שלא ראה, שנותנת טווח סביב כל חיזוי (`models/shoulder_lift_m3_band.json`)."
    )
    first, second, third, fourth = st.columns(4)
    first.metric("MAE על הרצות שהמודל לא ראה", f"{best['mae_all']:.3f}°", **versus(best['mae_all'] - base['mae_all']),
                 help="ה-KPI: הטעות הממוצעת במעלות, בחמישה קיפולים לפי הרצה, כמו ב-baseline.md.")
    second.metric("MAE כשהכתף זזה", f"{best['mae_moving']:.3f}°", **versus(best['mae_moving'] - base['mae_moving']),
                  help="רק המחזורים שבהם הפקודה של הכתף זזה מ־1° בשנייה (17% מהמחזורים).")
    third.metric("R²", f"{best['r2_all']:.3f}", help="כמה מהפיזור של y המודל מסביר: 1 הוא חיזוי מושלם, 0 הוא הממוצע.")
    fourth.metric("פיגורים שנפלו בתוך הטווח", f"{info['band']['all']:.0%}",
                  help="הטווח סביב החיזוי צריך להכיל 8 פיגורים מתוך 10. זה כמה הוא הכיל בהרצות שהמודל לא ראה.")

    plan, compare, check, learned, life, after = st.tabs(
        ["🎯 מתכננים תנועה", "⚖️ ההשוואה והבחירה", "🔍 בדיקה על הרצה", "🧠 מה המודל למד", "📡 ניטור ו-drift",
         "🆕 אחרי האימון"])
    with plan:
        plan_section(info)
    with compare:
        compare_section(table, info, report)
    with check:
        check_section(table, info, report)
    with learned:
        learned_section(table, info, report)
    with life:
        lifecycle_section(info, report)
    with after:
        after_section()


def plan_section(info: dict) -> None:
    seen = what_the_model_saw()
    st.markdown("#### נסו בעצמכם: מתכננים תנועה של הכתף, והמודל חוזה את הפיגור ואת הטווח שלו")
    st.caption("שאר המפרקים נשארים בתנוחה הרגילה שלהם. המהירות עולה ויורדת במשך 0.2 שנייה, כמו בתנועות ש-Dummy מבצע.")
    low, high = int(seen["low"]), int(seen["high"])
    first, second, third = st.columns(3)
    start = first.slider("מאיזו זווית (מעלות)", low, high, max(low, -65))
    end = second.slider("לאיזו זווית (מעלות)", low, high, min(high, -45))
    speed = third.slider("באיזו מהירות (מעלות בשנייה)", 5, 60, 20)
    if start == end:
        st.info("זווית ההתחלה וזווית הסיום זהות, ולכן אין תנועה לחזות.")
        return

    model, band = load_model(), load_band()
    move = plan_move(start, end, speed, seen["rest"])
    frame = from_commands(move)
    lag = predict_lag(model, frame)
    low_band, high_band = predict_band(band, lag)
    peak = int(lag.argmax())
    back = predict_lag(model, from_commands(plan_move(end, start, speed, seen["rest"]))).max()
    slower = predict_lag(model, from_commands(plan_move(start, end, speed / 2, seen["rest"]))).max()
    moves = frame[f"{Y}_speed"].abs() >= 1
    lifts = lifting(frame[f"{Y}_cmd"], frame[f"{Y}_speed"])[moves.to_numpy()].mean() > 0.5

    first, second, third, fourth = st.columns(4)
    first.metric("הפיגור הגדול ביותר הצפוי", f"{lag.max():.1f}°")
    second.metric("הטווח באותו רגע", f"בין \u2066{low_band[peak]:.1f}°\u2069 ל־\u2066{high_band[peak]:.1f}°\u2069",
                  help=f"בהרצות שהמודל לא ראה, {info['band']['all']:.0%} מהפיגורים נפלו בטווח כזה.")
    third.metric("אותה תנועה בכיוון ההפוך", f"{back:.1f}°",
                 help="הכבידה: להרים את הזרוע לוקח יותר זמן מלהוריד אותה. ראו בלשונית 'מה המודל למד'.")
    fourth.metric("אותה תנועה בחצי מהמהירות", f"{slower:.1f}°")
    st.caption(
        f"משך התנועה: {abs(end - start) / speed + 0.2:.1f} שניות. התנועה הזו "
        + ("מרימה את הזרוע העליונה לכיוון זקוף, נגד הכבידה, ולכן בכיוון ההפוך הפיגור הצפוי קטן יותר."
           if lifts else "מורידה את הזרוע העליונה, עם הכבידה, ולכן בכיוון ההפוך הפיגור הצפוי גדול יותר.")
    )

    status, inputs = familiarity(frame, info["input_ranges"])
    names = ", ".join(dict.fromkeys(input_name(f) for f in inputs))
    if status == "familiar":
        st.success("✅ **בדיקת drift לקלט:** כל הקלטים של התנועה הזו בטווח הרגיל של מה שהמודל ראה באימון.")
    elif status == "rare":
        st.warning(f"⚠️ **בדיקת drift לקלט:** {names}: ערכים כאלה נדירים בנתוני האימון (פחות ממחזור אחד מכל 200). "
                   "החיזוי פחות אמין.")
    else:
        st.error(f"⛔ **בדיקת drift לקלט:** {names}: מחוץ לכל מה שהמודל ראה באימון. כאן החיזוי הוא ניחוש, לא ידע.")
    if speed > FEW_ABOVE:
        st.caption(f"רק {seen['few']:.1%} מהתנועות של הכתף בנתונים היו מהירות מ־{FEW_ABOVE}° בשנייה, "
                   f"ואף אחת לא הייתה מהירה מ־{seen['top']:.0f}°.")

    seconds = np.arange(len(move)) * CYCLE
    data = pd.DataFrame({"x": seconds, "lag": lag, "low": low_band, "high": high_band})
    show(lines_chart(data, "שניות (התנועה מתחילה אחרי שנייה אחת)", "פיגור צפוי, מעלות",
                     {"lag": ("פיגור צפוי", PREDICTED)}, band=True), 260)
    st.caption("הקו הוא החיזוי, והאזור הצבוע סביבו הוא הטווח שבו הפיגור צפוי ליפול 8 פעמים מתוך 10. "
               "החיזוי הוא לזרוע בלי משא בצבת.")
    with st.expander("איך בנוי הטווח"):
        st.markdown(
            "מהטעויות של המודל עצמו: לכל מחזור בהרצה שהמודל לא ראה, כמה הפיגור שנמדד היה מעל החיזוי או מתחתיו. "
            "חיזוי של 0.05° טועה אחרת מחיזוי של 3°, ולכן החיזויים מחולקים ל־9 קבוצות לפי הגודל שלהם, ובכל קבוצה "
            f"הטווח מכסה את האמצע של הטעויות. האמצע של 80% מהטעויות הכיל רק {info['band']['plain_all']:.0%} מהפיגורים "
            "בהרצות חדשות, כי כל הרצה טועה קצת אחרת. לכן הרוחב נבחר כמו הגדרה של מודל, בלי ההרצות שבודקים עליהן: "
            f"{info['band']['level']:.0%} מהטעויות. כך הטווח הכיל {info['band']['all']:.0%} מהפיגורים בהרצות שלא "
            "השתתפו לא בבנייה שלו ולא בבחירת הרוחב שלו.\n\n" + band_table(band)
        )
    with st.expander("הפקודה של הכתף בתנועה הזו"):
        st.line_chart(pd.DataFrame({"פקודה": move[:, SHOULDER]}, index=pd.Index(seconds, name="t")),
                      color=[COMMAND], x_label="שניות", y_label="מעלות")

    st.markdown("#### יועץ המהירות: הכי מהר שאפשר, בלי לעבור את הסף")
    limit = st.slider("הפיגור המרבי שמותר בתנועה הזו (מעלות)", 0.5, 5.0, 2.0, 0.25)
    curve = speed_curve(float(start), float(end))
    fastest = curve.loc[(curve["lag"] <= limit).cumprod().astype(bool), "speed"].max()
    safest = curve.loc[(curve["high"] <= limit).cumprod().astype(bool), "speed"].max()
    first, second, third = st.columns(3)
    first.metric("המהירות הגבוהה ביותר מתחת לסף", f"{fastest:.0f}° בשנייה" if pd.notna(fastest) else "אין כזו",
                 help="המהירות הגבוהה ביותר שבה הפיגור הצפוי, וגם בכל מהירות איטית ממנה, לא עובר את הסף.")
    second.metric("וגם הקצה העליון של הטווח", f"{safest:.0f}° בשנייה" if pd.notna(safest) else "אין כזו",
                  help="זהירה יותר: גם הקצה העליון של הטווח לא עובר את הסף.")
    third.metric("משך התנועה במהירות הזו", f"{abs(end - start) / fastest + 0.2:.1f} שניות" if pd.notna(fastest) else "—")
    data = curve.rename(columns={"speed": "x"})
    rule = alt.Chart(pd.DataFrame({"value": [limit]})).mark_rule(color=QUIET, strokeDash=[5, 4], strokeWidth=2).encode(y="value:Q")
    show(lines_chart(data, "מהירות הפקודה, מעלות בשנייה", "פיגור, מעלות",
                     {"lag": ("הפיגור הגדול ביותר הצפוי", PREDICTED), "high": ("הקצה העליון של הטווח", QUIET)}) + rule, 240)
    st.caption("לכל מהירות, אותה תנועה בדיוק. הקו המקווקו הוא הסף. מעל 30° בשנייה כמעט אין דוגמאות בנתונים, "
               "ולכן שם העקומה פחות אמינה."
               + (" בהרמה, גם תנועה איטית מאוד מפגרת: הכבידה והחיכוך מחזיקים את הכתף מאחור גם כשהיא כמעט לא זזה, "
                  "ולכן מתחת לכמה מעלות בשנייה להאט עוד כבר לא עוזר." if lifts else ""))


def compare_section(table: pd.DataFrame, info: dict, report: dict) -> None:
    chosen = info["chosen"]
    best, base, line, ridge, knn, tree, forest = (
        table.loc[key] for key in (chosen, "mean", "line", "ridge", "knn", "tree", "forest"))
    win = {row["other"]: row for row in report["win"]}
    st.markdown(f"#### {int((table['kind'] == 'algorithm').sum())} אלגוריתמים על אותה חלוקה, מול קו הבסיס")
    st.markdown(
        "כל אלגוריתם הוא Pipeline משלו (סקיילינג ואחריו המודל), וכולם נבדקו על **אותה חלוקה** שבה נמדד קו הבסיס "
        "ב-`baseline.md`: חמישה קיפולים לפי הרצה (`GroupKFold`). כך כל הרצה נחזתה על ידי מודל שלא ראה אותה באימון. "
        "**לכל אלגוריתם אותו סיכוי:** כמה הגדרות לבחור מהן, ובכל קיפול ההגדרה נבחרה בחלוקה פנימית של הרצות האימון "
        "בלבד (nested cross-validation). כך הרצות הבדיקה לא השפיעו גם על בחירת ההגדרה. "
        "**ה-KPI הוא MAE:** הטעות הממוצעת במעלות, על כל המחזורים, וגם רק כשהכתף זזה (מ־1° בשנייה, 17% מהמחזורים). "
        "לידו RMSE ו-R², המדדים של רגרסיה מהקורס. את ההשוואה מריצים עם `scripts/train_m3.py`."
    )
    rows = [
        "| | ההגדרה שנבחרה | MAE, כל המחזורים | פיזור בין הקיפולים | MAE, כשהכתף זזה | RMSE | R² | MAE על הרצות שהמודל ראה | גודל הקובץ | חיזוי של 1,000 מחזורים |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, row in table.iterrows():
        name = f"⭐ **{row['name']}**" if row["chosen"] else row["name"]
        common = (f"{row['mae_all']:.3f}° | {row['mae_all_sd']:.3f}° | {row['mae_moving']:.3f}° | "
                  f"{row['rmse_all']:.3f}° | {row['r2_all']:.3f}")
        if row["kind"] == "baseline":
            rows.append(f"| {name} | — | {common} | — | — | — |")
        else:
            rows.append(f"| {name} | `{row['setting']}` | {common} | {row['train_mae_all']:.3f}° | "
                        f"{row['file_kb']:,.0f} KB | {ms(row['predict_ms_1000'])} |")
    st.markdown("\n".join(rows))
    st.caption("פיזור בין הקיפולים: סטיית התקן של ה-MAE בחמשת הקיפולים. MAE על הרצות שהמודל ראה: אותם מודלים, "
               "על הרצות האימון שלהם. פער גדול בינו לבין ה-MAE על הרצות חדשות הוא התאמת יתר (overfitting).")

    seen_new = ["על הרצות שהמודל ראה", "על הרצות חדשות"]
    data = pd.DataFrame([
        {"model": SHORT_NAMES[key], "where": where, "mae": float(table.loc[key, column])}
        for key in ("ridge", "knn", "tree", "forest", chosen)
        for where, column in zip(seen_new, ("train_mae_all", "mae_all"))
    ])
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=4, height=14).encode(
        y=alt.Y("model:N", sort=None, title=None),
        yOffset=alt.YOffset("where:N", sort=seen_new),
        x=alt.X("mae:Q", title="MAE, מעלות"),
        color=alt.Color("where:N", title=None, sort=seen_new, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=seen_new, range=[QUIET, PREDICTED])),
        tooltip=[alt.Tooltip("model:N", title="מודל"), alt.Tooltip("where:N", title="איפה"),
                 alt.Tooltip("mae:Q", title="MAE", format=".3f")],
    )
    show(bars, 320)
    st.caption("לכל אלגוריתם: הטעות על ההרצות שהוא אומן עליהן, ועל הרצות שלא ראה. ככל שהפער גדול יותר, הוא שינן יותר.")

    knn_moving_clear = win["knn"]["high_moving"] < 0
    knn_all_clear = win["knn"]["high_all"] < 0
    forest_tied = win["forest"]["high_all"] >= 0  # the 95% range of the difference reaches 0
    st.markdown(
        f"**למה {best['name']}:**\n"
        f"- **הטעות הקטנה ביותר על כל המחזורים,** הכלל שנקבע לפני שראינו תוצאות: {best['mae_all']:.3f}°, "
        f"ו־{best['mae_moving']:.3f}° כשהכתף זזה, ו-R² של {best['r2_all']:.2f}. קו הבסיס טועה ב־{base['mae_all']:.2f}° וב־{base['mae_moving']:.2f}°, והקו הישר "
        f"על המהירות ב־{line['mae_all']:.2f}° וב־{line['mae_moving']:.2f}°.\n"
        f"- **הניצחון אמיתי, לא מזל של חלוקה:** הרצה מול הרצה, הוא טוב מ-KNN ב־{win['knn']['wins']} מתוך "
        f"{win['knn']['runs']} ההרצות, ומ-Ridge ב־{win['ridge']['wins']}. על כל המחזורים הוא טועה ב־"
        f"{-win['knn']['diff_all']:.3f}° פחות מ-KNN, ובטווח של 95% (bootstrap על ההרצות) בין "
        f"{-win['knn']['high_all']:.3f}° ל־{-win['knn']['low_all']:.3f}° פחות"
        + (": הטווח לא מגיע ל־0.\n" if knn_all_clear else ": הטווח מגיע ל־0, ולכן ההבדל לא בטוח.\n")
        +
        f"- **Ridge פשוט מדי:** הוא מחבר את הקלטים בקו ישר, וכשהכתף זזה הוא טועה ב־{ridge['mae_moving']:.2f}°. "
        f"אין לו כמעט פער בין הרצות שראה להרצות חדשות ({ridge['train_mae_all']:.3f}° מול {ridge['mae_all']:.3f}°): "
        "הוא לא משנן, אבל גם לא לומד מספיק.\n"
        f"- **KNN קרוב כשהכתף זזה** ({knn['mae_moving']:.3f}° מול {best['mae_moving']:.3f}°"
        + ("" if knn_moving_clear else ", הפרש שבתוך הרעש של החלוקה")
        + f"), אבל טועה יותר על כל המחזורים ({knn['mae_all']:.3f}°). כשהזרוע עומדת, אלפי מחזורים מקבלים בדיוק אותם "
        f"קלטים עם פיגור שונה, ו-KNN ממצע את {knn['setting'].removeprefix('k=')} השכנים שלהם. הקובץ שלו גדול "
        f"פי {knn['file_kb'] / best['file_kb']:.1f}, כי הוא שומר את כל נתוני האימון, והחיזוי איטי "
        f"פי {knn['predict_ms_1000'] / best['predict_ms_1000']:.1f}.\n"
        f"- **עץ החלטה אחד משנן:** על ההרצות שראה הוא טועה ב־{tree['train_mae_all']:.3f}°, ועל הרצות חדשות ב־"
        f"{tree['mae_all']:.3f}° (ו־{tree['mae_moving']:.3f}° כשהכתף זזה). עץ אחד מחלק את הקלטים לקופסאות, וחוזה מספר "
        f"אחד בכל קופסה. {best['name']} טובים ממנו ב־{win['tree']['wins']} מתוך {win['tree']['runs']} ההרצות"
        + (", והטווח של 95% לא מגיע ל־0.\n" if win["tree"]["high_all"] < 0 else ", אבל הטווח של 95% מגיע ל־0.\n")
        + "- **יער אקראי** (הרבה עצים, כל אחד על מדגם אחר של הנתונים, והחיזוי הוא הממוצע שלהם): "
        f"{forest['mae_all']:.3f}° על כל המחזורים ו־{forest['mae_moving']:.3f}° כשהכתף זזה"
        + (f", אפילו קצת פחות מ־{best['mae_moving']:.3f}°" if forest["mae_moving"] < best["mae_moving"] else "")
        + f". הרצה מול הרצה, {best['name']} טובים ממנו ב־{win['forest']['wins']} מתוך {win['forest']['runs']}"
        + (", והטווח של 95% של ההפרש מגיע ל־0: בתוך הרעש של החלוקה, **השניים שווים**. מה שמכריע הוא הכלל שנקבע "
           "מראש, ומה שקורה בענן: " if forest_tied else ", והטווח של 95% לא מגיע ל־0. ועוד: ")
        + f"הקובץ של היער גדול פי {forest['file_kb'] / best['file_kb']:.0f} ({forest['file_kb'] / 1024:.1f} MB), "
        f"והחיזוי שלו איטי פי {forest['predict_ms_1000'] / best['predict_ms_1000']:.1f}. בגרסת האינטרנט, כל מי שפותח "
        "את האפליקציה היה מוריד את הקובץ הזה.\n"
        f"- **התאמת יתר (overfitting):** על ההרצות שאומן עליהן המודל טועה ב־{best['train_mae_all']:.3f}°, ועל הרצות "
        f"חדשות ב־{best['mae_all']:.3f}°. בגלל הפער הזה המספר שקובע הוא זה של ההרצות החדשות, וזה המספר בטבלה. "
        "סיבוב אחרי סיבוב של העצים, בלשונית 'מה המודל למד'.\n"
        f"- **לענן:** קובץ של {best['file_kb']:,.0f} KB, וחיזוי של 1,000 מחזורים (33 שניות של תנועה) ב־"
        f"{ms(best['predict_ms_1000'])}. הזמנים נמדדו במחשב שאימן, ומשתנים קצת מריצה לריצה."
    )
    with st.expander("ההגדרות שנוסו, ומה כל אחת נתנה"):
        for key in ("ridge", "knn", "tree", "forest", "hgb"):
            tried = pd.DataFrame(info["settings_tried"][key])
            st.markdown(f"**{table.loc[key, 'name']}:** נבחרה `{table.loc[key, 'setting']}`. "
                        f"בבחירה הפנימית של חמשת הקיפולים היא נבחרה {int(table.loc[key, 'folds_same_setting'])} פעמים מתוך 5.")
            st.dataframe(tried.rename(columns={"setting": "הגדרה", "mae": "MAE בחמישה קיפולים על כל ההרצות"}).round(4),
                         hide_index=True)
        trees = pd.DataFrame(info["settings_tried"]["hgb"])
        st.caption(f"בעצים בבוסטינג כל ההגדרות נתנו בין {trees['mae'].min():.3f}° ל־{trees['mae'].max():.3f}°: ההגדרה כמעט לא משנה, "
                   "ולכן הקיפולים בחרו הגדרות שונות. 127 עלים בכל עץ גרוע מעט מ־31 ומ־63: עצים גדולים מדי משננים.")


def check_section(table: pd.DataFrame, info: dict, report: dict) -> None:
    chosen = info["chosen"]
    threshold = report["monitor"]["threshold"]
    st.markdown("#### הרצה שהמודל לא ראה: מה נמדד, מה נחזה, ואיפה המוניטור היה מתריע")
    pred = load_predictions()
    names = pred.groupby("run")["test"].first()  # a show run is named by its run, an edge test by its test
    names = names.where(names != "show", names.index.to_series()).sort_values()
    first_run = int((names == "speed-shoulder").to_numpy().argmax())  # a run where the shoulder moves at four speeds
    run = st.selectbox("הרצה (בדיקת קצה, או הרצה של ההצגה)", list(names.index), index=first_run, format_func=names.get)
    one = pred[pred["run"] == run]
    keys = list(table.index)
    for start in range(0, len(keys), 4):  # four in a row, so that every number fits also on a narrow screen
        for column, key in zip(st.columns(4), keys[start:start + 4]):
            column.metric(SHORT_NAMES[key], f"{(one['lag'] - one[f'pred_{key}']).abs().mean():.3f}°")
    st.caption("הטעות הממוצעת (MAE) של כל אחד בהרצה הזו, במעלות. כל אחד מהם אומן בלי ההרצה הזו.")

    alarm = alarm_mask((one["lag"] - one[f"pred_{chosen}"]).to_numpy(), threshold)
    inside = ((one["band_low"] <= one["lag"]) & (one["lag"] <= one["band_high"])).mean()
    every = max(1, len(one) // 4000)  # a long run: draw one cycle in every few, so the page stays quick
    drawn = one.iloc[::every]
    if every > 1:
        st.caption(f"זו הרצה ארוכה ({len(one):,} מחזורים), ולכן בגרפים מצויר מחזור אחד מכל {every}. המספרים מחושבים על כולם.")
    data = pd.DataFrame({"x": drawn["t"], "lag": drawn["lag"], "pred": drawn[f"pred_{chosen}"],
                         "low": drawn["band_low"], "high": drawn["band_high"]})
    show(lines_chart(data, "שניות מתחילת ההרצה", "פיגור, מעלות",
                     {"lag": ("פיגור שנמדד", MEASURED), "pred": ("פיגור שהמודל חזה", PREDICTED)},
                     band=True, alarms=stripes(alarm, one["t"].to_numpy())), 300)
    st.caption(f"האזור הצבוע סביב החיזוי הוא הטווח, ובהרצה הזו {inside:.0%} מהפיגורים נפלו בתוכו. "
               "פס אדום ברקע: המוניטור היה מתריע.")
    if alarm.any():
        events = int((alarm & ~np.r_[False, alarm[:-1]]).sum())
        st.warning(f"🚨 **המוניטור היה מתריע כאן {events} פעמים ({alarm.sum() * CYCLE:.1f} שניות):** הפיגור שנמדד עבר את "
                   f"מה שהמודל צפה ביותר מ־{threshold:.2f}°, במשך {ALARM_CYCLES} מחזורים ברצף לפחות. בזרוע אמיתית זה "
                   "הרגע לבדוק מה עוצר אותה: משא, מכשול, או מנוע חם.")
    else:
        st.success(f"✅ **המוניטור לא היה מתריע בהרצה הזו:** הפיגור שנמדד לא עבר את מה שהמודל צפה ביותר מ־{threshold:.2f}° "
                   f"במשך {ALARM_CYCLES} מחזורים ברצף.")
    with st.expander("הפקודה והמיקום של הכתף בהרצה הזו"):
        st.line_chart(
            drawn.set_index("t")[["command", "position"]].rename(columns={"command": "פקודה", "position": "מיקום אמיתי"}),
            color=[COMMAND, MEASURED], x_label="שניות מתחילת ההרצה", y_label="מעלות",
        )
    with st.expander("המספרים של ההרצה הזו, בטבלה"):
        shown = {"t": "שניות", "command": "פקודה", "position": "מיקום אמיתי", "lag": "פיגור שנמדד"}
        shown |= {f"pred_{key}": SHORT_NAMES[key] for key in table.index}
        shown |= {"band_low": "הטווח: מ־", "band_high": "הטווח: עד"}
        st.dataframe(one[list(shown)].rename(columns=shown).round(3), hide_index=True)


def learned_section(table: pd.DataFrame, info: dict, report: dict) -> None:
    best = table.loc[info["chosen"]]
    gravity = report["errors"]["gravity"]
    up, down = gravity["lifting"], gravity["lowering"]
    sides = {(side["side"], side["direction"]): side for side in report["errors"]["sides"]}
    flips = (sides[("behind", 1)]["lag"] > sides[("behind", -1)]["lag"]) and (sides[("front", -1)]["lag"] > sides[("front", 1)]["lag"])
    st.markdown("#### הכבידה: להרים את הזרוע לוקח יותר זמן מלהוריד אותה")
    st.markdown(
        f"כשהפקודה מרימה את הזרוע העליונה לכיוון זקוף, נגד הכבידה, הכתף מפגרת בממוצע ב־{up['lag']:.2f}°. כשהיא מורידה "
        f"אותה, ב־{down['lag']:.2f}°. לכל מעלה בשנייה של מהירות, היא רצה {up['seconds']:.3f} שניות מאחורי הפקודה בהרמה, "
        f"ו־{down['seconds']:.3f} שניות בהורדה. "
        + ("**וזו באמת הכבידה, לא כיוון אחד של המנוע:** כשהזרוע העליונה עוברת את הזקיפות (פקודה של "
           f"\u2066{report['errors']['upright']:g}°\u2069, לפי המידות של ה-SO-101), "
           "הכיוון שמפגר מתהפך. " if flips else "")
        + (f"**המודל למד את זה לבד** מהפקודות: הוא חוזה {up['predicted']:.2f}° בהרמה ו־{down['predicted']:.2f}° בהורדה."
           if up["predicted"] > down["predicted"] else
           f"המודל חוזה {up['predicted']:.2f}° בהרמה ו־{down['predicted']:.2f}° בהורדה.")
    )
    words = {("behind", 1): ("מאחורי הזקיפות", "עולה: מרימה"), ("behind", -1): ("מאחורי הזקיפות", "יורדת: מורידה"),
             ("front", 1): ("לפני הזקיפות", "עולה: מורידה"), ("front", -1): ("לפני הזקיפות", "יורדת: מרימה")}
    rows = ["| הזרוע העליונה | הפקודה | מחזורים | פיגור שנמדד | פיגור שהמודל חזה |", "|---|---|---|---|---|"]
    for side in report["errors"]["sides"]:
        where, how = words[(side["side"], side["direction"])]
        rows.append(f"| {where} | {how} | {side['rows']:,} | {side['lag']:.2f}° | {side['predicted']:.2f}° |")
    st.markdown("\n".join(rows))
    st.caption("רק מחזורים שבהם הכתף זזה. לפני הזקיפות יש מעט מחזורים, אבל ההיפוך ברור גם שם.")

    st.markdown("#### במה המודל מסתכל: מה קורה כשמערבבים קבוצה של קלטים")
    importance = pd.DataFrame(report["importance"])
    show(bars_chart(importance, "group", "all", "בכמה ה-MAE גדל, מעלות", PREDICTED), 220)
    top = importance.iloc[0]
    st.caption(f"מערבבים את הערכים של קבוצה אחת בין המחזורים, שלוש פעמים, ומודדים בכמה הטעות גדלה (permutation importance, "
               f"על הרצות שהמודל לא ראה). הכי חשוב: {top['group']}. מה שאין לו כמעט השפעה, המודל כמעט לא משתמש בו.")

    st.markdown("#### איפה הוא טועה: לפי המהירות של הכתף")
    by_speed = pd.DataFrame(report["errors"]["by_speed"])
    who = {"mean": "קו הבסיס", "line": "הקו הישר", info["chosen"]: "המודל"}
    long = by_speed.melt(id_vars=["speed", "share"], value_vars=list(who), var_name="key", value_name="mae")
    long["who"] = long["key"].map(who)
    grouped = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("speed:N", sort=None, title="המהירות של פקודת הכתף, מעלות בשנייה"),
        xOffset=alt.XOffset("who:N", sort=list(who.values())),
        y=alt.Y("mae:Q", title="MAE, מעלות"),
        color=alt.Color("who:N", title=None, sort=list(who.values()), legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(who.values()), range=[QUIET, COMMAND, PREDICTED])),
        tooltip=[alt.Tooltip("speed:N", title="מהירות"), alt.Tooltip("who:N", title="מי"),
                 alt.Tooltip("mae:Q", title="MAE", format=".3f"), alt.Tooltip("share:Q", title="חלק מהמחזורים", format=".1%")],
    )
    show(grouped, 260)
    fast = by_speed.iloc[-1]
    st.caption(f"ככל שהתנועה מהירה, הטעות גדלה, אצל כולם. מעל 30° בשנייה יש רק {fast['share']:.2%} מהמחזורים, "
               f"ושם המודל טועה ב־{fast[info['chosen']]:.2f}° בממוצע.")

    st.markdown("#### כמה קרוב, וכמה קרוב בכלל אפשר להגיע")
    close, floor = report["close"], report["floor"]
    first, second, third = st.columns(3)
    first.metric("מחזורים שבהם הטעות עד 0.1°", f"{close['all']['0.1']:.0%}")
    second.metric("כשהכתף זזה: טעות עד 0.5°", f"{close['moving']['0.5']:.0%}")
    third.metric("הרצפה: הטעות של מודל מושלם", f"{floor['mae_all']:.3f}°")
    st.caption(f"ל־{floor['shared_share']:.0%} מהמחזורים יש בדיוק אותם 19 קלטים כמו למחזור אחר, עם פיגור שונה (עד "
               f"{floor['spread_max']:.2f}° הפרש). שום מודל של הקלטים האלה לא יבדיל ביניהם, ולכן גם מודל מושלם יטעה ב־"
               f"{floor['mae_all']:.3f}°. המודל שלנו ב־{best['mae_all']:.3f}°.")

    st.markdown("#### האם עוד נתונים יעזרו? עקומת הלמידה")
    curve = pd.DataFrame(report["learning_curve"]).rename(columns={"runs": "x"})
    show(lines_chart(curve, "מספר ההרצות שהמודל למד מהן", "MAE, מעלות",
                     {"mae_all": ("כל המחזורים", PREDICTED), "mae_moving": ("כשהכתף זזה", COMMAND)}), 240)
    last, before = curve.iloc[-1], curve.iloc[-2]
    st.caption(f"בכל קיפול המודל לומד רק חלק מהרצות האימון, ונבדק על אותן הרצות בדיקה. מ־{curve['x'].iloc[0]:.0f} הרצות "
               f"ל־{last['x']:.0f}, הטעות כשהכתף זזה ירדה מ־{curve['mae_moving'].iloc[0]:.2f}° ל־{last['mae_moving']:.2f}°. "
               + (f"גם בצעד האחרון היא עוד ירדה ({before['mae_moving']:.3f}° ל־{last['mae_moving']:.3f}°): עוד הרצות, "
                  "במיוחד מהירות, צפויות לעזור." if still_improving(report) else
                  f"בצעד האחרון היא כמעט לא זזה ({before['mae_moving']:.3f}° ל־{last['mae_moving']:.3f}°): עוד הרצות מאותו "
                  "סוג לא יעזרו הרבה, הרצות מסוג חדש כן."))

    st.markdown("#### התאמת יתר, סיבוב אחרי סיבוב")
    rounds = pd.DataFrame(report["rounds"]).rename(columns={"rounds": "x"})
    if len(rounds):
        show(lines_chart(rounds, "סיבובים של העצים", "MAE, מעלות",
                         {"train": ("על הרצות שהמודל ראה", QUIET), "test": ("על הרצות חדשות", PREDICTED)}), 240)
        lowest = rounds.loc[rounds["test"].idxmin()]
        extra = rounds["test"].iloc[-1] - lowest["test"]
        st.caption(f"כל סיבוב מוסיף עץ שמתקן את הטעויות של הקודמים. על הרצות שראה, הטעות ממשיכה לרדת עד "
                   f"{rounds['train'].iloc[-1]:.3f}°. על הרצות חדשות היא הכי נמוכה בסיבוב {lowest['x']:.0f} "
                   f"({lowest['test']:.3f}°), ובסיבוב 300 היא {rounds['test'].iloc[-1]:.3f}°: "
                   + ("הסיבובים הנוספים כמעט לא מזיקים. " if extra < 0.005 else
                      f"הסיבובים הנוספים מוסיפים {extra:.3f}° של התאמת יתר. ")
                   + "הפער בין שני הקווים הוא ההתאמת היתר.")


def lifecycle_section(info: dict, report: dict) -> None:
    st.markdown("#### מחזור החיים של המודל: deploy, monitor, drift")
    st.markdown("##### 1. Deploy: איפה המודל רץ, ואיך יודעים שזה בדיוק המודל שנבדק")
    model_ok = file_hash(MODEL) == info["files"][MODEL.name]["sha256"]
    band_ok = file_hash(BAND) == info["files"][BAND.name]["sha256"]
    data_ok = file_hash(CLEAN) == info["data"]["sha256"]
    versions = info["versions"]
    same_sklearn = sklearn.__version__ == versions["scikit-learn"]
    check = info["check"]  # 40 fixed cycles, and what the model predicted for them when it was trained
    again = predict_lag(load_model(), pd.DataFrame(check["inputs"], columns=info["features"]))
    gap = float(np.abs(again - np.asarray(check["lag"])).max())
    same_predictions = gap < 1e-6
    st.markdown(
        f"- {'✅' if model_ok else '❌'} **קובץ המודל** `{MODEL.name}`: טביעת האצבע שלו (SHA-256) מתחילה ב-"
        f"`{info['files'][MODEL.name]['sha256'][:12]}`, " + ("בדיוק כמו בקובץ שנבדק באימון." if model_ok else
                                                           "**שונה** מהקובץ שנבדק באימון: הריצו שוב את scripts/train_m3.py.") + "\n"
        f"- {'✅' if band_ok else '❌'} **קובץ הטווח** `{BAND.name}`: " + ("זהה לזה שנבדק." if band_ok else "**שונה** מזה שנבדק.") + "\n"
        f"- {'✅' if data_ok else 'ℹ️'} **הנתונים:** " + (f"בדיוק הקובץ שהמודל אומן עליו ({info['data']['rows']:,} מחזורים, "
                                                          f"{info['data']['runs']} הרצות)." if data_ok else
                                                          "כאן יש עותק אחר של קובץ הנתונים (בגרסת האינטרנט הקובץ נכתב מחדש), "
                                                          "אבל המודל לא קורא אותו: הוא צריך רק את הפקודות.") + "\n"
        f"- {'✅' if same_sklearn else 'ℹ️'} **הגרסה של scikit-learn:** המודל אומן ב-{versions['scikit-learn']}, "
        f"ופה רצה {sklearn.__version__}." + ("" if same_sklearn else " קובץ joblib נשמר בגרסה מסוימת, ולכן בודקים את "
                                             "החיזויים עצמם, בשורה הבאה.") + "\n"
        f"- {'✅' if same_predictions else '❌'} **החיזויים:** " + (
            f"על {len(check['lag'])} מחזורים קבועים מהנתונים (חצי מהם בתנועה), המודל חוזה כאן בדיוק מה שחזה באימון: "
            f"ההפרש הגדול ביותר הוא {gap:.6f}°." if same_predictions else
            f"על {len(check['lag'])} מחזורים קבועים, המודל חוזה כאן **אחרת** מבאימון, עד {gap:.3f}°. "
            f"התקינו את scikit-learn {versions['scikit-learn']}, או אמנו מחדש.")
    )
    st.markdown(
        "| | |\n|---|---|\n"
        f"| האלגוריתם | `{info['algorithm']}` בתוך Pipeline עם `StandardScaler` |\n"
        f"| ההגדרה | `{info['setting']}`, 300 סיבובים |\n"
        f"| אומן ב- | {info['trained_on']}, על {info['data']['rows']:,} מחזורים מ־{info['data']['runs']} הרצות |\n"
        f"| הקלטים | {len(info['features'])}, כולם מהפקודות (`features.py`) |\n"
        f"| הטווח | מהטעויות של המודל בהרצות שלא ראה, ב־9 קבוצות לפי גודל החיזוי: הכיל {info['band']['all']:.0%} מהפיגורים בהרצות חדשות |\n"
        f"| הקבצים | {info['files'][MODEL.name]['kb']:,.0f} KB למודל, {info['files'][BAND.name]['kb']:,.1f} KB לטבלת הטווח |\n"
        f"| הגרסאות | Python {versions['python']}, scikit-learn {versions['scikit-learn']}, numpy {versions['numpy']}, "
        f"pandas {versions['pandas']}, joblib {versions['joblib']} |"
    )
    st.caption("המודל רץ מאותו קובץ בשני מקומות: במחשב (`streamlit run app.py`), ובדפדפן של מי שפותח את גרסת האינטרנט "
               "(stlite, בלי שרת). אותו קוד מוכן גם ל-Streamlit Community Cloud (מפגש 10): `requirements.txt` נעול לגרסאות, "
               "ואין בו סודות. כרטיס המודל המלא: `docs/m3/model_card.md`.")

    monitor = report["monitor"]
    st.markdown("##### 2. Monitor: התראה כשהזרוע מפגרת יותר ממה שהמודל צופה")
    st.markdown(
        "המודל יודע כמה הזרוע **אמורה** לפגר בכל רגע, לפי הפקודות בלבד. בזמן אמת משווים לזה את הפיגור שנמדד. "
        f"**הכלל:** אם הפיגור שנמדד גדול מהחיזוי ביותר מ־{monitor['threshold']:.2f}°, במשך {monitor['cycles']} מחזורים "
        "ברצף (שישית שנייה), יש התראה: משהו מפריע לזרוע. **הסף נקבע מעבודה רגילה:** בהרצות ההצגה רק מחזור אחד מכל "
        f"1,000 עבר אותו. על כל 45 ההרצות, בחיזויים של מודלים שלא ראו אותן, המוניטור היה מתריע ב־"
        f"{monitor['alarm_share']:.2%} מהזמן ({monitor['events']} התראות ב־{monitor['runs_with_alarms']} הרצות), "
        f"ובהרצות ההצגה ב־{monitor['alarm_share_show']:.2%} מהזמן.\n\n"
        f"**התראות שווא בעבודה רגילה:** {monitor['show_events_held_out']} ב־{monitor['show_minutes']:.0f} דקות של ההצגה, "
        "כשהסף שמשגיח על כל הרצת הצגה נקבע מתשע ההרצות האחרות בלבד (ואז הסף יצא בין "
        f"{monitor['show_thresholds_held_out'][0]:.2f}° ל־{monitor['show_thresholds_held_out'][1]:.2f}°). "
        "ככה ההרצה שבודקים לא השפיעה על הסף שבודק אותה."
    )
    if monitor["top"]:
        top = pd.DataFrame(monitor["top"])[["label", "events", "seconds", "max_excess"]].rename(columns={
            "label": "הרצה", "events": "התראות", "seconds": "שניות בהתראה", "max_excess": "הכי הרבה מעל הצפוי, מעלות"})
        st.dataframe(top.round(2), hide_index=True)
        st.caption("ההרצות עם הכי הרבה זמן בהתראה. בלשונית 'בדיקה על הרצה' רואים כל התראה כפס אדום על הגרף.")

    drift = report["drift"]
    new_kind = report["new_kind"]
    st.markdown("##### 3. Drift: כשהקלטים זזים ממה שהמודל ראה")
    rows = ["| המודל אומן על | ונבדק על | MAE | כשהכתף זזה | המודל הרגיל, על אותן הרצות | מחזורים עם קלט מחוץ לטווח | MAE בתוך הטווח | MAE מחוץ לטווח |",
            "|---|---|---|---|---|---|---|---|"]
    for key, (seen, new) in {"show_to_edge": ("10 הרצות ההצגה", "35 בדיקות הקצה"),
                             "edge_to_show": ("35 בדיקות הקצה", "10 הרצות ההצגה")}.items():
        d = drift[key]
        inside = f"{d['mae_inside']:.3f}°" if d["mae_inside"] is not None else "—"
        outside = f"{d['mae_outside']:.3f}°" if d["mae_outside"] is not None else "—"
        rows.append(f"| {seen} | {new} | {d['mae_all']:.3f}° | {d['mae_moving']:.3f}° | {d['reference_all']:.3f}° | "
                    f"{d['outside_share']:.0%} | {inside} | {outside} |")
    st.markdown("\n".join(rows))
    show_edge = drift["show_to_edge"]
    st.markdown(
        f"**ניסוי ה-drift:** מודל שלמד רק את ההצגה הרגועה טועה בבדיקות הקצה ב־{show_edge['mae_all']:.3f}°, פי "
        f"{show_edge['mae_all'] / show_edge['reference_all']:.1f} מהמודל הרגיל ({show_edge['reference_all']:.3f}°), שראה גם "
        f"בדיקות קצה אחרות. **בדיקת ה-drift תופסת את זה מראש:** ב־{show_edge['outside_share']:.0%} מהמחזורים של בדיקות "
        "הקצה יש קלט מחוץ לטווח שהמודל ראה, ושם הטעות גדולה בהרבה. זו אותה בדיקה שרצה על כל תנועה שמתכננים בלשונית "
        "הראשונה. "
        f"**וסוג תנועה חדש לגמרי:** כשכל קיפול מסתיר סוגים שלמים של בדיקות ({new_kind['kinds']} סוגים, GroupKFold לפי "
        f"בדיקה), המודל טועה ב־{new_kind['mae_all']:.3f}° ({new_kind['mae_moving']:.3f}° כשהכתף זזה), ועדיין טוב בהרבה "
        f"מהקו הישר באותה חלוקה ({new_kind['line_all']:.3f}°)."
    )
    st.markdown(
        "**מה עושים כשיש drift:** אוספים הרצות חדשות מהסוג שהמודל לא ראה, מוסיפים אותן לנתונים הנקיים "
        "(`scripts/clean_data.py`), ומאמנים מחדש: `python scripts/train_m3.py` ואחריו `python scripts/analyze_m3.py`. "
        "הבדיקות (`pytest`) מוודאות שהמודל החדש עדיין מנצח את קו הבסיס ושהאפליקציה עולה. "
        + ("עקומת הלמידה אומרת שעוד הרצות צפויות לעזור." if still_improving(report) else
           "עקומת הלמידה אומרת שצריך הרצות מסוג חדש, לא עוד מאותו סוג.")
    )
    st.info("🆕 **ומה קרה באמת:** בלשונית 'אחרי האימון' המודל פוגש 24 הרצות שבאו אחריו, עד העגלה של דצמבר. שם גם "
            "התראה איטית, שתופסת drift שההתראה הזו מפספסת, וניסוי של אימון מחדש.")


def day(stamp: str) -> str:
    """A date for people: 2026-12-12T20:51:48 -> 12.12 (strftime's %-d is not on every system, nor in the browser)."""
    when = pd.Timestamp(stamp)
    return f"{when.day}.{when.month}"


def deg(value: float, fmt: str = ".2f") -> str:
    """Degrees inside a Hebrew sentence, isolated left to right, so a minus stays on the left of its number."""
    return f"\u2066{value:{fmt}}°\u2069"


def after_section() -> None:
    if not (AFTER.exists() and AFTER_REPORT.exists()):
        st.info("הקבצים של ההרצות שאחרי האימון לא נמצאים כאן. הריצו `python scripts/build_new_runs.py` ואחריו "
                "`python scripts/check_new_runs.py`.")
        return
    rows, after = load_after()
    runs = pd.DataFrame(after["runs"])
    groups = pd.DataFrame(after["groups"]).set_index("group")
    names, watch, stand, retrain = after["group_names"], after["watch"], after["stand"], after["retrain"]
    first, last = day(after["all"]["first"]), day(after["all"]["last"])
    st.markdown("#### הבחינה האמיתית: ההרצות של Dummy שבאו אחרי האימון")
    st.markdown(
        f"המודל אומן על {after['model']['trained_runs']} הרצות מ־10–11.11.2026, ומאז לא השתנה. Dummy המשיך לעבוד: עוד הצגות "
        "על אותו שולחן, הזרוע הימנית, teleop (אדם מזיז את זרוע ה-leader), ובדצמבר שתי הזרועות על העגלה. כאן "
        f"{after['all']['runs']} הרצות כאלה של זרוע אחת ({after['all']['minutes']:.0f} דקות, {after['all']['rows']:,} מחזורים, "
        f"מ־{first} עד {last}). המודל לא ראה אף אחת מהן, והן לא שינו אותו. זה המבחן של מפגש 8: מודל הוא דבר חי. "
        "האם הוא עדיין מחזיק? איך נדע כשלא? ומה יתקן אותו?"
    )
    for column, key in zip(st.columns(len(groups)), groups.index):
        g = groups.loc[key]
        column.metric(GROUP_SHORT[key], f"{g['mae_all']:.3f}°", **versus(g["mae_all"] - g["mean_all"]),
                      help=f"{names[key]}: {int(g['runs'])} הרצות, {g['minutes']:.0f} דקות. MAE של המודל, מול קו הבסיס "
                           "(הממוצע של y ב־45 ההרצות של האימון).")
    table = ["| הקבוצה | הרצות | דקות | MAE | כשהכתף זזה | קו הבסיס | הקו הישר | בתוך הטווח | התראה איטית |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key, g in groups.iterrows():
        table.append(f"| {names[key]} | {int(g['runs'])} | {g['minutes']:.0f} | **{g['mae_all']:.3f}°** | {g['mae_moving']:.3f}° | "
                     f"{g['mean_all']:.3f}° | {g['line_all']:.3f}° | {g['in_band']:.0%} | {int(g['runs_drift'])} מתוך {int(g['runs'])} |")
    st.markdown("\n".join(table))
    st.caption("קו הבסיס והקו הישר חושבו מ־45 ההרצות של האימון בלבד, כמו ב-baseline.md. בתוך הטווח: כמה מהפיגורים "
               "נפלו בטווח שסביב החיזוי (באימון: 8 מתוך 10).")
    desk, right, teleop, cart = (groups.loc[key] for key in ("later", "right", "teleop", "cart"))
    st.markdown(
        f"- **על השולחן המודל מחזיק:** בהצגות המאוחרות {desk['mae_all']:.3f}°, גם מהמחשב השני (ה-Lenovo). שתי הצגות טובות "
        "פחות, ושתיהן הצגות שבהן HANDS (שכבת הבטיחות של Dummy) עצר את הזרוע: R054 ו-R055.\n"
        f"- **הזרוע הימנית, שהמודל לא ראה אף פעם:** {right['mae_all']:.3f}°. מה שלמד על זרוע אחת עובר לשנייה.\n"
        f"- **teleop הוא סוג תנועה אחר:** {teleop['mae_all']:.3f}°, עדיין טוב מקו הבסיס ({teleop['mean_all']:.3f}°) ומהקו "
        "הישר. אדם מזיז את הזרוע במסלולים ובמהירויות שלא היו בהצגה, ובדיקת הקלטים מסמנת את זה: כמעט בכל מחזור של teleop "
        "יש קלט מחוץ לטווח שהמודל ראה.\n"
        f"- **על העגלה המודל נכשל:** {cart['mae_all']:.3f}°, **גרוע מקו הבסיס** ({cart['mean_all']:.3f}°). כאן באמת משהו אחר, "
        "והוא לא נראה בשום קלט של המודל. למטה: מה."
    )
    order = runs.sort_values("start", kind="stable")
    bars = order.assign(label=order["run"] + " · " + order["start"].map(day))
    base = alt.Chart(bars).encode(y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=200)))
    model_bars = base.mark_bar(cornerRadiusEnd=4, height=12, color=PREDICTED).encode(
        x=alt.X("mae_all:Q", title="MAE, מעלות"),
        tooltip=[alt.Tooltip("label:N", title="הרצה"), alt.Tooltip("what:N", title="מה היה"),
                 alt.Tooltip("mae_all:Q", title="המודל", format=".3f"), alt.Tooltip("line_all:Q", title="הקו הישר", format=".3f"),
                 alt.Tooltip("mean_all:Q", title="קו הבסיס", format=".3f")])
    line_ticks = base.mark_tick(color=INK, thickness=2, size=16).encode(x="line_all:Q")
    show(model_bars + line_ticks, 520)
    st.caption("הטעות של המודל בכל הרצה, לפי הסדר שבו הן רצו (פס), והטעות של הקו הישר באותה הרצה (קו אפור). "
               "פס שעובר את הקו האפור: שם המודל גרוע מהקו הישר.")

    st.markdown("##### למה העגלה שונה: הצד שממנו הכתף מגיעה")
    by = {(row["group"], row["side"]): row for row in stand["by_group"]}
    tall = deg(stand["tall"], "g")
    lines = ["| הנתונים | הפקודה של הכתף הגיעה | פעמים | בהרצות | כמה הכתף נעצרה לפני הפקודה (חציון) | הכי הרבה |",
             "|---|---|---|---|---|---|"]
    where = {"train": "45 ההרצות של האימון", "later": "הצגות אחרי האימון", "right": "הזרוע הימנית", "cart": "העגלה"}
    for (group, side), row in by.items():
        lines.append(f"| {where.get(group, group)} | {'מלמטה' if side == 'up' else 'מלמעלה'} | {row['stretches']} | {row['runs']} | "
                     f"{row['short_median']:.2f}° | {row['short_max']:.2f}° |")
    came_up = pd.DataFrame(stand["came_up"])
    train_up = came_up[came_up["group"] == "train"]
    cart_up = came_up[came_up["group"] == "cart"]
    st.markdown(
        f"כל פעם שזרוע עמדה לפחות שנייה עם הפקודה של הכתף על {tall} (הכתף בתנוחה הגבוהה של ההצגה), בדקנו מאיזה צד הפקודה "
        "הגיעה, וכמה הכתף נעצרה לפני הפקודה (אחרי חצי שנייה של עמידה):"
    )
    st.markdown("\n".join(lines))
    st.markdown(
        f"**מלמעלה הכתף מגיעה, ומלמטה היא נעצרת לפני הפקודה.** כשהיא עולה, היא מרימה את הזרוע נגד הכובד, והבקר של המנוע "
        "(בקר P) נעצר כשהכוח שלו שווה למשקל ולחיכוך, לפני היעד. כשהיא יורדת, הכובד עוזר. זו לא תקלה: כך בקר P עובד עם כובד. "
        f"**באימון** הזרוע הגיעה לעמידה הזו מלמעלה {by[('train', 'down')]['stretches']} פעמים, ומלמטה רק "
        f"{len(train_up)} פעמים ({', '.join(f'{r.run}: {r.short:.2f}°' for r in train_up.itertuples())}). **על העגלה** היא "
        f"תמיד עולה אליה מלמטה, ושתי הזרועות נעצרות {cart_up['short'].min():.2f}°–{cart_up['short'].max():.2f}° לפני "
        "הפקודה, כל הזמן שהן עומדות. 19 הקלטים של המודל מסתכלים רק 0.2 שנייה אחורה, ולכן אחרי רגע של עמידה הם לא יודעים "
        "מאיזה צד הזרוע הגיעה: המודל חוזה את מה שראה כמעט תמיד, בערך 0.05°. "
        f"ועוד דבר חדש בעגלה: המרפק והפרק עומדים שם בתנוחה שהמודל לא ראה ({deg(cart_up['elbow'].iat[0], 'g')} ו־"
        f"{deg(cart_up['wrist'].iat[0], 'g')}, במקום {deg(-12, 'g')} ו־{deg(75, 'g')} בהצגה)."
    )

    st.markdown("##### שתי התראות: אירוע קצר, ו-drift איטי")
    cart_runs = runs[runs["group"] == "cart"]
    after_s = cart_runs["drift_after_s"]
    shows = runs[runs["group"].isin(["later", "right"])]
    show_alarms = shows[shows["drift_after_s"].notna()]["run"].tolist()
    held = watch["held_out_crossed"]
    st.markdown(
        f"ההתראה של M3 (פיגור מעל החיזוי ביותר מ־{after['alarm']['threshold']:.2f}° במשך {after['alarm']['cycles']} מחזורים) "
        f"**לא התריעה על העגלה אף פעם** ({int(cart_runs['alarm_events'].sum())} התראות): שם הטעות קטנה וקבועה, בערך 1.6°, "
        f"ולא עוברת את {after['alarm']['threshold']:.2f}°. בשביל זה **התראה איטית:** הממוצע של (הפיגור שנמדד פחות החיזוי) "
        f"ב־{DRIFT_WINDOW:.0f} השניות האחרונות (`features.slow_excess`). "
        f"**הקו שלה נקבע מעבודה רגילה בלבד, לפני שהסתכלנו על ההרצות החדשות:** בעשר הרצות ההצגה של האימון, בחיזויים של "
        f"מודלים שלא ראו אותן, הממוצע הזה לא עבר את {max(watch['worst_by_show_run'].values()):.2f}°, ולכן הקו הוא "
        f"{watch['line']:.2f}°.\n\n"
        f"**בהרצות החדשות** היא התריעה בכל {len(cart_runs)} ההרצות של העגלה (אחרי {after_s.min():.0f}–{after_s.max():.0f} "
        f"שניות), בכל {int(groups.loc['teleop', 'runs_drift'])} הרצות ה-teleop, ובהצגות רק ב־{', '.join(show_alarms) or 'אף אחת'} "
        f"(מתוך {len(shows)}). **בבדיקה הוגנת**, כשהקו שמשגיח על כל הצגה של האימון נקבע מתשע האחרות בלבד, הקו עבר רק "
        f"ב-{', '.join(held) or 'אף אחת'}: ההצגה שבה הזרוע עלתה לתנוחה הגבוהה מלמטה, אותו דבר כמו בעגלה."
    )
    st.caption("ההתראות רק מראות. הן לא עוצרות את הזרוע ולא משנות כלום ב-Dummy.")

    labels = {r["run"]: f"{r['run']} · {GROUP_SHORT[r['group']]} · {day(r['start'])}"
              for r in order.to_dict("records")}
    choices = list(labels)
    pick = st.selectbox("הרצה שבאה אחרי האימון", choices, index=choices.index("12.12 left") if "12.12 left" in choices else 0,
                        format_func=labels.get)
    one = rows[rows["run"] == pick]
    r = runs.set_index("run").loc[pick]
    a, b, c, d = st.columns(4)
    a.metric("MAE של המודל", f"{r['mae_all']:.3f}°", **versus(r["mae_all"] - r["mean_all"]))
    b.metric("הקו הישר", f"{r['line_all']:.3f}°")
    c.metric("בתוך הטווח", f"{r['in_band']:.0%}")
    d.metric("ההתראה האיטית, הכי גבוה", f"{r['slow_max']:.2f}°" if pd.notna(r["slow_max"]) else "—",
             help=f"הקו: {watch['line']:.2f}°.")
    st.caption(f"{r['what']}. מחשב: {r['computer']}.")
    fixed = pick.startswith("12.12") and st.checkbox("הראו גם את המודל המתוקן (קלט 20 ועוד ההרצה של 8.12)", value=True)
    every = max(1, len(one) // 4000)
    drawn = one.iloc[::every]
    data = pd.DataFrame({"x": drawn["t"] - one["t"].iat[0], "lag": drawn["lag"], "pred": drawn["pred"],
                         "low": drawn["band_low"], "high": drawn["band_high"]})
    shown_lines = {"lag": ("פיגור שנמדד", MEASURED), "pred": ("המודל של M3", PREDICTED)}
    if fixed:
        data["fixed"] = drawn["pred_fixed"].to_numpy()
        shown_lines["fixed"] = ("המודל המתוקן", COMMAND)
    x = (one["t"] - one["t"].iat[0]).to_numpy()
    show(lines_chart(data, "שניות מתחילת ההרצה", "פיגור, מעלות", shown_lines, band=True,
                     alarms=stripes(one["alarm"].to_numpy(), x)), 280)
    slow = pd.DataFrame({"x": x[::every], "slow": one["slow"].to_numpy()[::every]}).dropna()
    watch_layers = []
    drift_on = stripes(one["drift"].to_numpy(), x)
    if len(drift_on):
        watch_layers.append(alt.Chart(drift_on).mark_rect(color=ALARM, opacity=0.2).encode(
            x=alt.X("start:Q", title="שניות מתחילת ההרצה"), x2="end:Q"))
    watch_layers.append(alt.Chart(pd.DataFrame({"y": [watch["line"], -watch["line"]]})).mark_rule(
        color=QUIET, strokeDash=[6, 4]).encode(y="y:Q"))
    watch_layers.append(alt.Chart(slow).mark_line(color=MEASURED, strokeWidth=2).encode(
        x=alt.X("x:Q", title="שניות מתחילת ההרצה"),
        y=alt.Y("slow:Q", title=f"ממוצע {DRIFT_WINDOW:.0f} שניות, מעלות"),
        tooltip=[alt.Tooltip("x:Q", title="שניות", format=".1f"), alt.Tooltip("slow:Q", title="ממוצע", format=".2f")]))
    show(alt.layer(*watch_layers), 200)
    if one["drift"].any():
        st.warning(f"📉 **ההתראה האיטית התריעה בהרצה הזו אחרי {r['drift_after_s']:.0f} שניות:** במשך {DRIFT_WINDOW:.0f} שניות "
                   f"הזרוע פיגרה בממוצע יותר מ־{watch['line']:.2f}° מעבר למה שהמודל צפה. זה drift: הזרוע, או מה שעושים "
                   "איתה, כבר לא מה שהמודל למד.")
    else:
        st.success(f"✅ **ההתראה האיטית לא התריעה בהרצה הזו:** הממוצע של {DRIFT_WINDOW:.0f} שניות נשאר בין הקווים המקווקווים.")
    st.caption("למעלה: הפיגור שנמדד, החיזוי והטווח סביבו, ופס אדום איפה שההתראה של M3 הייתה מתריעה. למטה: ההתראה האיטית, "
               "והקווים המקווקווים הם הקו שלה. פס אדום: היא מתריעה.")

    st.markdown("##### מה יתקן את זה: אימון מחדש, ובדיקה על מה שלא נלמד")
    tests = retrain["tests"]
    header = "| המודל | קלטים | " + " | ".join(f"{tests[t]}: MAE / כשהכתף זזה" for t in tests) + " |"
    lines = [header, "|---|---|" + "---|" * len(tests)]
    for row in retrain["rows"]:
        cells = " | ".join(f"{row[f'{t}_all']:.3f}° / {row[f'{t}_moving']:.3f}°" for t in tests)
        lines.append(f"| {row['name']} | {row['inputs']} | {cells} |")
    st.markdown("\n".join(lines))
    rt = {row["key"]: row for row in retrain["rows"]}
    st.markdown(
        f"כל המודלים כאן הם אותו Pipeline ואותה הגדרה של M3. הם נבדקו רק על מה שלא למדו: ההרצה השנייה על העגלה (12.12), "
        "ההצגות על השולחן אחרי האימון, ו-teleop.\n"
        f"- **לאמן מחדש עם ההרצה של 8.12, באותם 19 קלטים:** על 12.12 הטעות ירדה מ־{rt['frozen']['cart_all']:.2f}° ל־"
        f"{rt['cart']['cart_all']:.2f}°, וכשההרצה החדשה שוקלת כמו כל 45 ההרצות יחד ('משקל גדול לנתונים החדשים', מפגש 8) ל־"
        f"{rt['cart_weighted']['cart_all']:.2f}°. אבל על השולחן היא עלתה ({rt['frozen']['desk_all']:.3f}° ל־"
        f"{rt['cart']['desk_all']:.3f}°–{rt['cart_weighted']['desk_all']:.3f}°): אותם קלטים בדיוק צריכים לתת שתי תשובות, "
        "והמודל מתפשר ביניהן.\n"
        f"- **קלט אחד נוסף: מאיזה צד הפקודה של הכתף הגיעה** (עדיין רק מהפקודות). בלי אף הרצה חדשה, רק מאותן 45 הרצות, "
        f"הטעות על העגלה ירדה ל־{rt['side']['cart_all']:.2f}°. ועם ההרצה של 8.12 היא ירדה ל־**{rt['side_cart']['cart_all']:.2f}°**, "
        f"והשולחן נשאר קרוב ({rt['side_cart']['desk_all']:.3f}°; כשהכתף זזה על השולחן {rt['side_cart']['desk_moving']:.2f}° "
        f"במקום {rt['frozen']['desk_moving']:.2f}°).\n"
        "- **מה נשאר פתוח:** המודל שבאפליקציה נשאר המודל של M3, כמו שהוגש. להחליף אותו במודל של 20 קלטים זו החלטה של "
        "הצוות, כי זה משנה את הווקטור שהמודל מקבל: כל מקום שבונה את הקלטים צריך לבנות גם את הקלט החדש."
    )


st.set_page_config(page_title="Dummy Arm Watch", page_icon="🦾", layout="wide")
st.markdown(  # Hebrew text reads right to left, a row of columns (and of tabs) starts from the right, and code
    # inside a Hebrew sentence stays left to right (else `data/` shows as /data and `<joint>_lag` as joint>_lag<)
    "<style>h2, h3, h4, .stMarkdown, .stCaption, .stAlert, .stMetric, .stExpander summary, "
    "[data-testid='stWidgetLabel'], [data-testid='stSidebar'] h2 {direction: rtl; text-align: right;} "
    "[data-baseweb='tab-list'] {direction: rtl;} .stMarkdown td {unicode-bidi: plaintext; text-align: right;} "
    ":not(pre) > code {direction: ltr; unicode-bidi: isolate;} "
    "[data-testid='stHorizontalBlock'] {direction: rtl;} [data-testid='stHorizontalBlock'] > div {direction: ltr;}</style>",
    unsafe_allow_html=True,
)

df = load_clean()
k, c, r = speed_rule()
st.title("🦾 Dummy Arm Watch")
st.subheader("איפה הזרוע של Dummy מפגרת אחרי הפקודה, ומתי?")
st.markdown(
    "**y = הפיגור של מפרק:** כמה מעלות יש בין הפקודה למיקום האמיתי שנמדד. זה מספר, ולכן זו **רגרסיה**. "
    "המטרה הראשונה: `shoulder_lift`, הכתף שנושאת את רוב משקל הזרוע. "
    f"**הנתונים:** {len(df):,} מחזורי בקרה נקיים (30 בשנייה) מ־45 הרצות של הזרוע האמיתית של Dummy, 10–11.11.2026."
)
st.success(
    f"💡 **גילינו שהפיגור נקבע כמעט רק במהירות של הפקודה:** כל חמשת המפרקים רצים כעשירית שנייה אחרי הפקודה "
    f"(פיגור ≈ {k:.2f} שניות × מהירות + {c:.1f}°, מתאם {r:.2f}), וגם הכתף, שנושאת את משקל הזרוע, לא מפגרת יותר מהאחרים. "
    f"למשתמש זה אומר: כדי שהפיגור יישאר מתחת ל־2°, משאירים כל מפרק מתחת לכ־{(2 - c) / k:.0f}° בשנייה."
)

with st.sidebar:
    st.header("סינון")
    st.caption("משפיע על הלשונית של הדשבורד.")
    sources = st.multiselect("מקור", list(SOURCES), default=list(SOURCES), format_func=SOURCES.get)
    joint = st.selectbox("מפרק", ARM, index=ARM.index(Y), format_func=lambda j: f"{j} (y)" if j == Y else j)
    threshold = st.slider("סף פיגור, מעלות", 0.5, 5.0, 2.0, 0.5,
                          help="מעל כמה מעלות פיגור נחשב בעיה. משנה את ה-KPI ואת הגרפים.")
    only_moving = st.checkbox("רק כשהמפרק זז", help=f"רק מחזורים שבהם הפקודה של המפרק זזה מהר מ־{MOVING:g}° בשנייה.")

tab_dashboard, tab_data, tab_model = st.tabs(["📊 הדשבורד", "🧹 הנתונים ומה תיקנו", "🔮 M3: המודל"])
with tab_dashboard:
    if sources:
        dashboard(df, sources, joint, threshold, only_moving)
    else:
        st.warning("בחרו לפחות מקור אחד בסינון שבצד.")
with tab_data:
    data_card()
with tab_model:
    model_tab()
