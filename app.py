"""Dummy Arm Watch: where and when the real arm of Dummy lags behind its command.

Three tabs:
  the dashboard (M2)               the clean data of the real arm as numbers and charts, with the filters in the sidebar
  the data and what was fixed (M2) the Data Card and every cleaning step of scripts/clean_data.py
  a look at M3 (built 11.11)       what the first model predicted for the shoulder, and its prediction for a planned move
Run: streamlit run app.py
"""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
DATA = ROOT / "data"
CLEAN = DATA / "dummy_arm_clean.parquet"  # written by scripts/clean_data.py
CLEAN_LOG = DATA / "dummy_arm_clean_log.csv"  # the same script: every cleaning step, what was done and why
PREDICTIONS = DATA / "shoulder_lift_predictions.parquet"  # written by scripts/train_deep.py
NET = ROOT / "models" / "shoulder_lift_net_A.npz"  # the deep net as numpy arrays, also from train_deep.py

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM = JOINTS[:5]  # in degrees; the gripper is on a 0-100 scale, so it stays out of the comparisons
Y = "shoulder_lift"  # the model's first target: y = the lag of this joint
SHOULDER = JOINTS.index(Y)
MOVING = 5.0  # deg/s: a joint whose command moves faster than this counts as moving
FEW_ABOVE = 40  # deg/s: the net saw only a few moves of the shoulder faster than this
SOURCES = {"show": "ההצגה", "edge": "בדיקות הקצה"}  # 10 runs and 35 runs
# Chart colours: what was measured, what was commanded, what a model predicted. Checked with the dataviz
# validator to stay apart on a light and on a dark page, also for colour-blind readers.
MEASURED, COMMAND, PREDICTED = "#C98500", "#3987E5", "#D55181"
QUIET = "#9AA4B2"  # the joints that are not selected, and the threshold line
INK = "#8A94A6"  # numbers written next to the bars: readable on a light and on a dark page
MODELS = {"קו הבסיס: לפי המהירות": "predicted_baseline", "עצי החלטה": "predicted_trees", "רשת עמוקה": "predicted_net"}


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
    """One row per cycle of Dummy's real arm (45 runs, 30 per second), for the shoulder (shoulder_lift):
    the command, the measured position, the lag between them, and the lag that three models predicted
    from the commands alone. Every run was predicted by models that never saw it in training."""
    return pd.read_parquet(PREDICTIONS)


@st.cache_data
def load_net() -> dict:
    """The deep net that sees commands only, as plain numpy arrays. The app computes it without torch."""
    with np.load(NET) as arrays:
        return {name: arrays[name] for name in arrays.files}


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
    st.markdown(f"#### קו הבסיס ל-M3: לנחש תמיד את החציון של y")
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
               "המודל הראשון ב-M3 יחזה את הפיגור מהפקודות, וייבדק על הרצות שלא ראה באימון.")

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
        "- `shoulder_lift_predictions.parquet`: זו לא מדידה, אלא מה שהמודל של M3 חזה."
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


def plan_move(start: float, end: float, speed: float, rest: np.ndarray, hold: float = 1.0, ramp: float = 0.2) -> np.ndarray:
    """The commands of a planned move, 30 per second, for the 6 joints. Only the shoulder moves.

    Hold for `hold` seconds, go from `start` to `end` at `speed` degrees per second, hold again. The speed
    rises and falls over `ramp` seconds, like in the routines of Dummy that the net learned from.
    """
    steps = max(1, round(abs(end - start) / speed * 30))
    still = round(hold * 30)
    line = np.concatenate([np.full(still, start), np.linspace(start, end, steps + 1), np.full(still, end)])
    width = round(ramp * 30)  # averaging over 0.2 s turns the sudden start and stop into a rise and a fall of the speed
    smooth = np.convolve(np.pad(line, width, mode="edge"), np.ones(width) / width, mode="same")[width:-width]
    command = np.tile(rest.astype(float), (len(smooth), 1))
    command[:, SHOULDER] = smooth
    return command


def net_lag(net: dict, command: np.ndarray) -> np.ndarray:
    """The lag of the shoulder, in degrees, that the net predicts for every cycle of the commands (cycles x 6 joints).

    The same steps as scripts/train_deep.py: the window of each cycle (30 cycles back, 15 ahead), scaled,
    then 4 layers that each look at 5 cycles, and the output of the cycle itself.
    """
    past, future, cycles = int(net["past"]), int(net["future"]), len(command)
    speed = np.vstack([np.zeros((1, command.shape[1])), np.diff(command, axis=0) * 30])  # deg/s
    wanted = np.arange(cycles)[:, None] + np.arange(-past, future + 1)
    inside = ((wanted >= 0) & (wanted < cycles))[:, :, None]  # False where the window sticks out of the move
    where = wanted.clip(0, cycles - 1)
    scaled = [(command[where] - net["command_mean"]) / net["command_std"], speed[where] / net["speed_std"] * inside, inside]
    x = np.concatenate(scaled, axis=2).astype(np.float32)  # (cycles, window, 13 channels)
    for i, spread in enumerate(net["spread"]):  # each layer: 5 cycles that are `spread` apart, side by side, times one matrix
        padded = np.pad(x, ((0, 0), (2 * spread, 2 * spread), (0, 0)))
        side_by_side = np.concatenate([padded[:, k * spread : k * spread + x.shape[1]] for k in range(5)], axis=2)
        x = np.maximum(side_by_side @ net[f"w{i}"] + net[f"b{i}"], 0)
    return np.maximum(x[:, past] @ net["w_head"] + net["b_head"], 0)  # a lag is never negative


def model_preview() -> None:
    st.info("מבט קדימה: את המודל הזה בניתי ב־11.11, לפני הניקוי של M2, והוא נבדק ב-M3. "
            "הסינון שבצד לא משפיע על הלשונית הזו.")
    st.subheader("המודל: כמה הכתף תפגר, עוד לפני שהתנועה רצה")
    st.markdown(
        "המודל רואה רק את **הפקודות** של הזרוע (שנייה אחורה וחצי שנייה קדימה), וחוזה בכמה מעלות "
        "הכתף (`shoulder_lift`) תפגר אחרי הפקודה. כאן 45 הרצות של הזרוע האמיתית של Dummy, "
        "וכל אחת מהן נחזתה על ידי מודל **שלא ראה אותה** באימון."
    )
    pred = load_predictions()
    names = pred.groupby("run")["test"].first()  # a show run is named by its run, an edge test by its test
    names = names.where(names != "show", names.index.to_series()).sort_values()
    start = int((names == "speed-shoulder").to_numpy().argmax())  # a run where the shoulder moves at four speeds
    run = st.selectbox("הרצה (בדיקת קצה, או הרצה של ההצגה)", list(names.index), index=start, format_func=names.get)
    one = pred[pred["run"] == run]

    for column, (title, model) in zip(st.columns(len(MODELS)), MODELS.items()):
        column.metric(title, f"{(one['lag'] - one[model]).abs().mean():.3f}°")
    st.caption("הטעות הממוצעת של כל מודל בהרצה הזו, במעלות (MAE). מספר קטן יותר = חיזוי טוב יותר.")

    every = max(1, len(one) // 4000)  # a long run: draw one cycle in every few, so the page stays quick
    drawn = one.iloc[::every].set_index("t")
    if every > 1:
        st.caption(f"זו הרצה ארוכה ({len(one):,} מחזורים), ולכן בגרפים מצויר מחזור אחד מכל {every}. המספרים למעלה מחושבים על כולם.")
    st.line_chart(
        drawn[["lag", "predicted_net"]].rename(columns={"lag": "פיגור שנמדד", "predicted_net": "פיגור שהרשת חזתה"}),
        color=[MEASURED, PREDICTED],
        x_label="שניות מתחילת ההרצה",
        y_label="פיגור, מעלות",
    )
    with st.expander("הפקודה והמיקום של הכתף בהרצה הזו"):
        st.line_chart(
            drawn[["command", "position"]].rename(columns={"command": "פקודה", "position": "מיקום אמיתי"}),
            color=[COMMAND, MEASURED],
            x_label="שניות מתחילת ההרצה",
            y_label="מעלות",
        )
    with st.expander("המספרים של ההרצה הזו, בטבלה"):
        table = one[["t", "command", "position", "lag", *MODELS.values()]]
        st.dataframe(table.rename(columns={"t": "שניות", "command": "פקודה", "position": "מיקום אמיתי", "lag": "פיגור שנמדד"} | {v: k for k, v in MODELS.items()}), hide_index=True)

    st.subheader("תכנון תנועה: כמה הכתף תפגר?")
    st.markdown(
        "מזינים תנועה של הכתף, והרשת חוזה את הפיגור **לפני** שהזרוע זזה. "
        "שאר המפרקים נשארים בתנוחת המנוחה, והמהירות עולה ויורדת במשך 0.2 שנייה, כמו בתנועות ש-Dummy מבצע."
    )
    net = load_net()
    low, high = (int(angle) for angle in net["shoulder_range"])
    first, second, third = st.columns(3)
    start = first.slider("מאיזו זווית (מעלות)", low, high, -65)
    end = second.slider("לאיזו זווית (מעלות)", low, high, -45)
    speed = third.slider("באיזו מהירות (מעלות בשנייה)", 5, 60, 20)
    if start == end:
        st.info("זווית ההתחלה וזווית הסיום זהות, ולכן אין תנועה לחזות.")
        return
    move = plan_move(start, end, speed, net["rest_pose"])
    lag = net_lag(net, move)
    slower = net_lag(net, plan_move(start, end, speed / 2, net["rest_pose"]))
    first, second, third = st.columns(3)
    first.metric("הפיגור הגדול ביותר הצפוי", f"{lag.max():.1f}°")
    second.metric("אותה תנועה בחצי מהמהירות", f"{slower.max():.1f}°")
    third.metric("משך התנועה", f"{abs(end - start) / speed + 0.2:.1f} שניות")
    if speed > FEW_ABOVE:
        st.warning(
            f"הרשת ראתה רק מעט תנועות של הכתף שמהירות מ־{FEW_ABOVE}° בשנייה, "
            f"ואף אחת מעל {net['shoulder_top_speed']:.0f}°. החיזוי כאן פחות אמין."
        )
    seconds = pd.Index(np.arange(len(move)) / 30, name="t")
    st.line_chart(
        pd.DataFrame({"פיגור צפוי": lag}, index=seconds),
        color=[PREDICTED],
        x_label="שניות (התנועה מתחילה אחרי שנייה אחת)",
        y_label="פיגור צפוי, מעלות",
    )
    with st.expander("הפקודה של הכתף בתנועה הזו"):
        st.line_chart(
            pd.DataFrame({"פקודה": move[:, SHOULDER]}, index=seconds),
            color=[COMMAND],
            x_label="שניות",
            y_label="מעלות",
        )
    st.caption(
        "החיזוי הוא לזרוע בלי משא בצבת, ורק לכתף. הרשת למדה מ־45 הרצות של הזרוע האמיתית של Dummy. "
        "בהרצות שהיא לא ראתה, היא טעתה בזמן תנועה ב־0.16° בממוצע."
    )


st.set_page_config(page_title="Dummy Arm Watch", page_icon="🦾", layout="wide")
st.markdown(  # Hebrew text reads right to left, and a row of columns (and of tabs) starts from the right
    "<style>h2, h3, h4, .stMarkdown, .stCaption, .stAlert, .stMetric, .stExpander summary, "
    "[data-testid='stWidgetLabel'], [data-testid='stSidebar'] h2 {direction: rtl; text-align: right;} "
    "[data-baseweb='tab-list'] {direction: rtl;} "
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

tab_dashboard, tab_data, tab_model = st.tabs(["📊 הדשבורד", "🧹 הנתונים ומה תיקנו", "🔮 מבט ל-M3: המודל הראשון"])
with tab_dashboard:
    if sources:
        dashboard(df, sources, joint, threshold, only_moving)
    else:
        st.warning("בחרו לפחות מקור אחד בסינון שבצד.")
with tab_data:
    data_card()
with tab_model:
    model_preview()
