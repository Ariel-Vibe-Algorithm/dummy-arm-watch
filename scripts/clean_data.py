"""Builds the clean data file of M2 from the two files of Dummy's real arm that hold the measured position.

In:   data/dummy_real_show_2026-11-11.parquet  (10 runs of the show)
      data/dummy_real_edge_2026-11-11.parquet  (35 edge tests)
Out:  data/dummy_arm_clean.parquet      one row per control cycle (30 a second), 45 runs
      data/dummy_arm_clean_log.csv      every cleaning step: rows before and after, what was done and why

Run:  python scripts/clean_data.py      (a few seconds; it prints the log and the checks)

The other files in data/ do not go in, and why (also in the README):
  dummy_real_teleop_2026-11-09.parquet  no measured position, so the target (the lag) cannot be computed
  dummy_sim_point.parquet               a simulation: its lag is clipped at 1.2 degrees, it is not the real arm
  so101_pickplace.parquet               another arm, and its units are probably not degrees (data/README.md, 2)
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
SHOW = DATA / "dummy_real_show_2026-11-11.parquet"
EDGE = DATA / "dummy_real_edge_2026-11-11.parquet"
OUT = DATA / "dummy_arm_clean.parquet"
LOG = DATA / "dummy_arm_clean_log.csv"

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM = JOINTS[:5]  # the five joints in degrees; the gripper is on a 0-100 scale
FASTEST = 300.0  # deg/s: a reading that moves faster than this between two cycles would be a glitch (the servo cannot)

log: list[dict] = []


def note(step: str, before: int, after: int, what: str, why: str) -> None:
    log.append({"step": step, "rows_before": before, "rows_after": after, "rows_removed": before - after,
                "what": what, "why": why})


def unify(raw: pd.DataFrame, source: str) -> pd.DataFrame:
    """The columns of both files under one set of names (no dots: the web version of the app cannot read them)."""
    out = pd.DataFrame({
        "source": source,
        "run": source + "-" + raw["run_index"].astype(str),
        "run_start": pd.to_datetime(raw["run"], format="%Y%m%d-%H%M%S"),
        "test": raw["test"] if "test" in raw else "show",
        "step": raw["step"],
        "t": raw["t"],
    })
    if "target.shoulder_pan" in raw:  # edge tests: did HANDS send something else than the routine asked?
        out["held"] = np.column_stack([raw[f"action.{j}"] != raw[f"target.{j}"] for j in JOINTS]).any(axis=1)
    else:  # the show: HANDS changed no command in any of its rows (data/README.md, 5)
        out["held"] = False
    for j in JOINTS:
        out[f"{j}_cmd"] = raw[f"action.{j}"]
        out[f"{j}_pos"] = raw[f"state.{j}"]
    for j in JOINTS:  # measured only in the edge tests; in the show they stay empty, never 0
        out[f"{j}_load"] = raw[f"load.{j}"] if f"load.{j}" in raw else np.nan
        out[f"{j}_current"] = raw[f"current.{j}"] if f"current.{j}" in raw else np.nan
    return out


def main() -> None:
    show, edge = pd.read_parquet(SHOW), pd.read_parquet(EDGE)
    assert not show.isna().any().any() and not edge.isna().any().any(), "the raw files had no empty cells; now they do"

    # 1. One table
    df = pd.concat([unify(show, "show"), unify(edge, "edge")], ignore_index=True)
    engaging = edge["mode"].eq("engaging")
    assert (edge.loc[engaging].filter(like="action.").to_numpy() != edge.loc[engaging].filter(like="target.").to_numpy()).any(axis=1).all()
    note("1. שני הקבצים לטבלה אחת", len(show) + len(edge), len(df),
         f"ההצגה ({len(show):,} שורות, 10 הרצות) ובדיקות הקצה ({len(edge):,} שורות, 35 הרצות) באותם שמות עמודות. "
         "עמודה חדשה `source` (show / edge), ושם הרצה חד-משמעי `run` (למשל `edge-8`). "
         "הוסרו: `hands` (ערך אחד בכל השורות), `what` (תיאור חופשי של הרצת הצגה, נשאר ב-data/README.md), "
         "`mode` ושש העמודות `target.*`. במקומן יש עמודה אחת, `held`: האם HANDS שלח משהו אחר ממה שהרצף ביקש.",
         "כדי שכל ההרצות עם המיקום האמיתי יהיו בטבלה אחת. `held` אומר את מה ש-`target` ו-`mode` אמרו "
         f"ביחד: {int(df['held'].sum())} שורות, וביניהן כל {int(engaging.sum())} השורות של `engaging`.")

    # 2. Lag (the target) and command speed, per run, before any row is removed
    by = df.groupby("run", sort=False)
    dt = by["t"].diff()
    for j in JOINTS:
        df[f"{j}_lag"] = (df[f"{j}_cmd"] - df[f"{j}_pos"]).abs()
        df[f"{j}_speed"] = by[f"{j}_cmd"].diff() / dt
    gaps = int((dt > 0.05).sum())
    note("2. הפיגור ומהירות הפקודה", len(df), len(df),
         "לכל מפרק: `<joint>_lag` = |פקודה − מיקום| במעלות (זה ה-y), ו-`<joint>_speed` = כמה הפקודה זזה "
         "מהמחזור הקודם, חלקי הזמן שעבר (מעלות בשנייה, הסימן הוא הכיוון). מחושב בתוך כל הרצה לחוד.",
         f"לפי הזמן שנמדד ולא לפי 1/30 שנייה קבוע: יש {gaps} הפסקות של 3 שניות (בבדיקה `keys-pause`), "
         "ושם חלוקה ב-1/30 הייתה מנפחת את המהירות פי 90.")

    # 3. The first second and a half of every run: the command is the position that was just read
    zero = np.column_stack([df[f"{j}_lag"].eq(0) for j in JOINTS]).all(axis=1)
    leading = pd.Series(~zero, index=df.index).groupby(df["run"]).cumsum().eq(0)
    per_run = leading.groupby(df["run"]).sum()
    before = len(df)
    df = df[~leading].reset_index(drop=True)
    note("3. השנייה וחצי הראשונות של כל הרצה", before, len(df),
         f"הוסרו השורות שבתחילת כל הרצה שבהן הפיגור של כל ששת המפרקים הוא בדיוק 0: {int(per_run.min())}–{int(per_run.max())} "
         f"שורות בכל הרצה (כשנייה וחצי). אחרי השורות האלה אין יותר אף שורה עם 0 מדויק בכל המפרקים.",
         "כל הרצה מתחילה בצעד `asleep`: הזרוע שוכבת, והפקודה היא בדיוק המיקום שנקרא ממנה רגע לפני "
         "(\"תישאר איפה שאתה\"). לכן הפיגור שם 0 מעצם ההגדרה, ולא כי הזרוע עקבה טוב. "
         "השארת השורות הייתה מוסיפה ערימה של אפסים מלאכותיים ומורידה את קו הבסיס.")
    assert not np.column_stack([df[f"{j}_lag"].eq(0) for j in JOINTS]).all(axis=1).any()
    assert not df.filter(like="_speed").isna().any().any(), "every speed has a cycle before it now"

    # 4. Load and current: empty where they were not measured, never 0
    lc = [f"{j}_{m}" for j in JOINTS for m in ("load", "current")]
    edge_rows = df["source"].eq("edge")
    unread = edge_rows & df[lc].eq(0).all(axis=1)
    first_read = (~unread).groupby(df["run"]).cumsum().eq(0) & edge_rows  # still before the first read of the run
    df.loc[first_read, lc] = np.nan
    note("4. עומס וזרם שלא נמדדו", len(df), len(df),
         f"בהצגה העומס והזרם לא נשמרו, ולכן הם ריקים (NaN) ב-{int((~edge_rows).sum()):,} השורות שלה. "
         f"בבדיקות הקצה, {int(first_read.sum())} שורות בתחילת ההרצות (אחרי שלב 3) עוד היו עם 0 בכל 12 הערכים, "
         "לפני הקריאה הראשונה של המנועים, וגם הן סומנו כריקות.",
         "0 היה אומר \"המנוע לא דוחף\", וזה לא נכון: פשוט לא מדדו. לכן לא ממלאים ב-0. "
         "ה-y (הפיגור) לא תלוי בעמודות האלה, והן לא נכנסות לחישובים של הדשבורד.")

    # 5. Duplicates
    before = len(df)
    same_row = int(df.duplicated().sum())
    same_time = int(df.duplicated(["run", "t"]).sum())
    df = df.drop_duplicates().reset_index(drop=True)
    note("5. כפילויות", before, len(df),
         f"שורות זהות: {same_row}. אותה הרצה ואותו זמן פעמיים: {same_time}. "
         f"{df['run'].nunique()} ההרצות התחילו ב-{df['run_start'].nunique()} זמנים שונים, כך שאף הרצה לא נכנסה פעמיים.",
         "לא נמצאו כפילויות, ולכן לא הוסר כלום. מה שכן חוזר: עשר הרצות ההצגה והבדיקה `class-show` "
         "מבצעות את אותו רצף תנועות. הן נשארות, כי כל אחת היא מדידה אמיתית, אבל הן לא דוגמאות בלתי תלויות. "
         "לכן ב-M3 מחלקים ל-train/test לפי הרצה, ולא לפי שורה.")

    # 6. Outliers: impossible readings would be a glitch; large lags are the events the project looks for
    step = pd.DataFrame({j: df.groupby("run")[f"{j}_pos"].diff().abs() / df.groupby("run")["t"].diff() for j in ARM})
    fastest = step.max()
    assert (fastest < FASTEST).all(), f"a reading moved faster than {FASTEST} deg/s: {fastest.to_dict()}"
    worst = {j: df.loc[df[f"{j}_lag"].idxmax(), ["test", f"{j}_lag"]] for j in ARM}
    biggest = max(ARM, key=lambda j: worst[j][f"{j}_lag"])
    note("6. ערכים חריגים", len(df), len(df),
         f"נבדק שאף קריאה של מיקום לא קופצת יותר מ-{FASTEST / 30:.0f}° בין שני מחזורים ({FASTEST:.0f}° בשנייה). "
         "כך הייתה נראית קריאה שבורה. "
         f"הקפיצה המהירה ביותר שנמצאה: {fastest.max():.0f}° בשנייה, כלומר פחות מ-3° במחזור. "
         f"הפיגור הגדול ביותר: {worst[biggest][f'{biggest}_lag']:.2f}° ב-`{biggest}`, "
         f"בבדיקה `{worst[biggest]['test']}`. לא הוסרה אף שורה.",
         "אין קריאות שבורות. הפיגורים הגדולים הם אירועים אמיתיים (מפרק שנתקע או נלחץ, למשל הבסיס מול המלחציים "
         "שמחזיקים את הזרוע לשולחן), ובדיוק אותם הפרויקט רוצה למצוא. מחיקה שלהם הייתה מסתירה את הבעיה.")

    # 7. Types, and what the gripper is
    df["source"] = df["source"].astype("category")
    df["test"] = df["test"].astype("category")
    df["step"] = df["step"].astype("string")
    df["held"] = df["held"].astype(bool)
    floats = [c for c in df.columns if c.endswith(("_cmd", "_pos", "_lag", "_speed", "_load", "_current"))]
    df[floats] = df[floats].astype("float64").round(4)
    df = df[["source", "run", "run_start", "test", "step", "t", "held"]
            + [f"{j}_{m}" for j in JOINTS for m in ("cmd", "pos", "lag", "speed")]
            + [f"{j}_{m}" for j in JOINTS for m in ("load", "current")]]
    note("7. סוגי עמודות ויחידות", len(df), len(df),
         "`run_start` תאריך ושעה, `source` ו-`test` קטגוריות, `held` אמת/שקר, וכל המדידות מספרים. "
         "יחידות: מעלות, חוץ מהצבת (`gripper`, סולם 0–100), העומס (אחוזים) והזרם (mA).",
         "שהטבלה תיקרא נכון בכל כלי. הצבת נשארת בטבלה, אבל לא נכנסת להשוואות במעלות בדשבורד, "
         "כי 1 ביחידות שלה הוא לא מעלה אחת. היא הייתה ריקה בכל ההרצות.")

    df.to_parquet(OUT, index=False)
    pd.DataFrame(log).to_csv(LOG, index=False, encoding="utf-8-sig")

    # What to put in the README's Data Card
    y = df["shoulder_lift_lag"]
    print(f"wrote {OUT.relative_to(DATA.parent)}: {len(df):,} rows x {len(df.columns)} columns, {df['run'].nunique()} runs "
          f"({(df['source'] == 'show').sum():,} show rows, {(df['source'] == 'edge').sum():,} edge rows), "
          f"{OUT.stat().st_size / 1e6:.1f} MB")
    print(f"wrote {LOG.relative_to(DATA.parent)}: {len(log)} steps")
    for row in log:
        print(f"  {row['step']:40} {row['rows_before']:>7,} -> {row['rows_after']:>7,}")
    print("leading rows removed per run:", per_run.value_counts().sort_index().to_dict())
    print("empty cells per column group:", {g: int(df.filter(like=g).isna().sum().sum()) for g in ("_cmd", "_pos", "_lag", "_speed", "_load", "_current")})
    print(f"y = shoulder_lift_lag: mean {y.mean():.3f}, median {y.median():.3f}, 95% {y.quantile(0.95):.3f}, max {y.max():.3f} deg")
    print("fastest reading per joint (deg/s):", fastest.round(0).to_dict())
    print("largest lag per joint:", {j: (str(w['test']), round(float(w[f'{j}_lag']), 2)) for j, w in worst.items()})


if __name__ == "__main__":
    main()
