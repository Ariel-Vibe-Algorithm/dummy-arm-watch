"""Build data/dummy_new_runs.parquet: the runs of Dummy's real arms that were recorded AFTER the 45 runs the M3
model learned from (10-11.11.2026), to check the model on data it could never have seen.

Every run named in RUNS below, from Dummy's own logs (the Dummy repo, measurements/), one arm at a time:
  later shows of the left arm, the same desk   R054-R062 (11-12.11, from the Mac and from the Lenovo)
  the right arm, which the model never saw     R064-R066 (13.11, the show on both arms at once)
  teleop: a person moves the leader arm         R063, R067-R070 (12.11-26.11, left and right)
  on the cart, a month later                    the first full movement (8.12) and the systems check (12.12)
R054-R070 are the run numbers of Dummy's run index (measurements/RUNS.md). The cart's two runs were logged by
scripts/bench/full_move.py, which is not in that index.

The rows are built exactly like the clean data of M2 (scripts/clean_data.py, steps 2 and 3):
  lag   = |command - measured position|, per joint (y = shoulder_lift_lag)
  speed = the change of the command from the cycle before, over the measured time between them (deg/s, signed)
  the first cycles of a run in which all six lags are exactly 0 are removed (the command is the position just read)
Before writing, the same code rebuilds two of the 45 training runs from their own logs and checks that they come out
exactly as in data/dummy_arm_clean.parquet (to 0.0001: the clean data is rounded to 4 decimals). So the inputs the
model gets here are built like the ones it learned from.

Two differences, kept in columns, not hidden:
  read  "before": the position was read just before the command was sent, as in all the training data.
        "after": the cart's script (full_move.py) logs the position read just after sending, and runs at about
        25 cycles a second, not 30. Both make its lag a little different from the training's, apart from the arm.
  held  in a show, whether HANDS (Dummy's safety layer) sent something else than the routine asked for that cycle
        (it holds a joint that stalls). The teleop logs have no routine to compare with, and the cart's script stops
        at the first hold, so there it is False.

Run (reads the Dummy repo, writes one file here; nothing talks to the robot):
  .venv/bin/python scripts/build_new_runs.py [path to the Dummy repo, default ~/Dummy]
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "dummy_new_runs.parquet"
CLEAN = ROOT / "data" / "dummy_arm_clean.parquet"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# Each group, in the order the app shows them: its key, and its name for people.
GROUPS = {
    "later": "הזרוע השמאלית, אותו שולחן, הצגות מאוחרות יותר",
    "right": "הזרוע הימנית, שהמודל לא ראה אף פעם",
    "teleop": "teleop: אדם מזיז את זרוע ה-leader",
    "cart": "על העגלה, חודש אחרי האימון",
}
# The runs: (name, log in the Dummy repo, arms, group, kind, computer, what it was, in Hebrew for the app). A run is in only if named here,
# so that a later run never changes the file by itself. "read" is "after" for the cart's logs (see the top).
RUNS = [
    ("R054", "measurements/2026-11-11/show-logs/20261111-124737.jsonl.gz", ["left"], "later", "show", "Mac",
     "ההצגה הארוכה, 40 דקות אחרי ההרצה האחרונה של האימון; HANDS החזיק מפרק אחד כמעט מההתחלה"),
    ("R055", "measurements/2026-11-11/show-logs/20261111-144120.jsonl.gz", ["left"], "later", "show", "Mac",
     "ההצגה הארוכה, שלוש עצירות ש-HANDS החזיק"),
    ("R056", "measurements/2026-11-11/show-logs/20261111-182012.jsonl.gz", ["left"], "later", "show", "Mac",
     "ההצגה הארוכה, בערב"),
    ("R057", "measurements/2026-11-11/show-logs/20261111-191518.jsonl.gz", ["left"], "later", "show", "Mac",
     "ההצגה הארוכה, נעצרה אחרי 31 שניות"),
    ("R058", "measurements/2026-11-11/show-logs/20261111-205610.jsonl.gz", ["left"], "later", "show", "Lenovo",
     "ההצגה הקצרה, ההרצה הראשונה מה-Lenovo"),
    ("R059", "measurements/2026-11-12/show-logs/20261112-041009.jsonl.gz", ["left"], "later", "show", "Lenovo",
     "ההצגה הקצרה עם קול, מה-Lenovo"),
    ("R060", "measurements/2026-11-12/show-logs/20261112-042527.jsonl.gz", ["left"], "later", "show", "Lenovo",
     "ההצגה הארוכה עם קול, מה-Lenovo"),
    ("R061", "measurements/2026-11-12/show-logs/20261112-044220.jsonl.gz", ["left"], "later", "show", "Lenovo",
     "ההצגה הקצרה, עם עצירה של 5 שניות באמצע"),
    ("R062", "measurements/2026-11-12/show-logs/20261112-045019.jsonl.gz", ["left"], "later", "show", "Lenovo",
     "ההצגה הקצרה, עצירה ואחריה סיום ב-q"),
    ("R063", "measurements/2026-11-12/teleop-logs/20261112-064936.jsonl.gz", ["left"], "teleop", "teleop", "Lenovo",
     "ה-teleop הראשון מרחוק: ה-leader על ה-Mac, הזרוע על ה-Lenovo"),
    ("R064", "measurements/2026-11-13/show-logs/20261113-070511.jsonl.gz", ["left", "right"], None, "show", "Lenovo",
     "ההצגה הארוכה על שתי הזרועות יחד"),
    ("R065", "measurements/2026-11-13/show-logs/20261113-080559.jsonl.gz", ["left", "right"], None, "show", "Lenovo",
     "ההצגה הקצרה על שתי הזרועות; פרק היד הימני ברח, HANDS החזיק אותו, סיום ב-q"),
    ("R066", "measurements/2026-11-13/show-logs/20261113-082736.jsonl.gz", ["left", "right"], None, "show", "Lenovo",
     "ההצגה הקצרה על שתי הזרועות, אחרי התיקון"),
    ("R067", "measurements/2026-11-13/teleop-logs/20261113-120539.jsonl.gz", ["left"], "teleop", "teleop", "Lenovo",
     "teleop מרחוק; HANDS החזיק את הכתף בחלק גדול ממנו"),
    ("R068", "measurements/2026-11-13/teleop-logs/20261113-135415.jsonl.gz", ["right"], "teleop", "teleop", "Lenovo",
     "teleop מרחוק של הזרוע הימנית"),
    ("R069", "measurements/2026-11-26/teleop-logs/20261126-170043.jsonl.gz", ["right"], "teleop", "teleop", "Mac",
     "ה-teleop הראשון של הזוג הימני"),
    ("R070", "measurements/2026-11-26/teleop-logs/20261126-170855.jsonl.gz", ["right"], "teleop", "teleop", "Mac",
     "ה-teleop השני של הזוג הימני, באותו ערב"),
    ("8.12", "measurements/2026-12-08/fullmove/2026-12-08-184309.jsonl", ["left", "right"], "cart", "cart", "Lenovo",
     "התנועה המלאה הראשונה על העגלה: למעלה לתנוחה הגבוהה, מבט מסביב, נפנוף, ריקוד, וחזרה"),
    ("12.12", "measurements/2026-12-12/syscheck/1-head-arms/cycles.jsonl", ["left", "right"], "cart", "cart", "Lenovo",
     "בדיקת המערכות על העגלה: אותה עלייה למעלה, משחק, ורוב הדרך למטה"),
]
# Two of the 45 training runs, rebuilt by the same code to check it (a show run and an edge test).
CHECK = ["measurements/2026-11-11/show-logs/20261111-082806.jsonl.gz",
         "measurements/2026-11-11/edge-logs/20261111-114258.jsonl.gz"]


def read_log(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def cycles(lines: list[dict], arm: str) -> pd.DataFrame:
    """One row per control cycle of one arm: the time, and per joint the command HANDS sent and the position it read.
    The show, teleop and edge logs name the position '<arm>_arm_<joint>.pos', the cart's script '<arm>_arm_<joint>'."""
    rows = []
    for c in lines:
        sent, present = c.get("sent"), c.get("present")
        if not isinstance(sent, dict) or not isinstance(present, dict) or "t" not in c:
            continue
        keys = [f"{arm}_arm_{j}.pos" for j in JOINTS]
        if not all(k in sent for k in keys):
            continue  # a cycle that sent nothing to this arm
        read = keys if keys[0] in present else [k.removesuffix(".pos") for k in keys]
        if not all(k in present for k in read):
            continue
        target = c.get("target") or {}
        held = any(k in target and target[k] != sent[k] for k in keys)
        rows.append([c["t"], held, *[sent[k] for k in keys], *[present[k] for k in read]])
    return pd.DataFrame(rows, columns=["t", "held", *[f"{j}_cmd" for j in JOINTS], *[f"{j}_pos" for j in JOINTS]])


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Steps 2 and 3 of scripts/clean_data.py, for one run of one arm: the lag and the command speed of every joint,
    then the cycles at the start in which all six lags are exactly 0 are removed."""
    df = df.copy()
    dt = df["t"].diff()
    for j in JOINTS:
        df[f"{j}_lag"] = (df[f"{j}_cmd"] - df[f"{j}_pos"]).abs()
        df[f"{j}_speed"] = df[f"{j}_cmd"].diff() / dt
    zero = np.column_stack([df[f"{j}_lag"].eq(0) for j in JOINTS]).all(axis=1)
    leading = pd.Series(~zero).cumsum().eq(0).to_numpy()
    # In the training runs the first cycle was always one of those zeros. A teleop run can start with a lag already:
    # then its first cycle has no cycle before it, so no speed, and it goes too (one row).
    out = df[~leading & df["t"].diff().notna().to_numpy()].reset_index(drop=True)
    assert not out.filter(like="_speed").isna().any().any(), "every speed has a cycle before it now"
    return out


def start_of(path: Path, lines: list[dict]) -> pd.Timestamp:
    """When a run started: the show and teleop logs say it in their first line; the cart's script writes no such line,
    so its file name (2026-12-08-184309.jsonl) or the results.json beside its cycles.jsonl ("time") says it."""
    for line in lines:
        if "start" in line:
            return pd.Timestamp(line["start"])
    stamp = path.name.split(".")[0]
    if stamp[:4].isdigit():
        return pd.to_datetime(stamp, format="%Y-%m-%d-%H%M%S")
    return pd.to_datetime(json.loads((path.parent / "results.json").read_text())["time"], format="%Y-%m-%d-%H%M%S")


def check_against_training(dummy: Path) -> None:
    """The same code on two of the 45 training runs must give the rows of the clean data, value for value."""
    data = pd.read_parquet(CLEAN)
    for log in CHECK:
        path = dummy / log
        start = pd.to_datetime(path.name.split(".")[0], format="%Y%m%d-%H%M%S")
        mine = clean(cycles(read_log(path), "left"))
        theirs = data[data["run_start"] == start].reset_index(drop=True)
        assert len(mine) == len(theirs) > 0, f"{path.name}: {len(mine)} rows here, {len(theirs)} in the clean data"
        for column in [f"{j}_{m}" for j in JOINTS for m in ("cmd", "pos", "lag", "speed")]:
            gap = float(np.abs(mine[column].to_numpy() - theirs[column].to_numpy()).max())
            assert gap < 1e-4, f"{path.name}: {column} differs by {gap}"
        print(f"checked: {path.name} rebuilt exactly as in the clean data ({len(mine):,} rows)")


def main() -> None:
    dummy = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "Dummy"
    check_against_training(dummy)
    frames = []
    for name, log, arms, group, kind, computer, what in RUNS:
        path = dummy / log
        lines = read_log(path)
        start = start_of(path, lines)
        for arm in arms:
            df = clean(cycles(lines, arm))
            df.insert(0, "run", f"{name} {arm}")
            df.insert(1, "run_id", name)
            df.insert(2, "group", group or ("right" if arm == "right" else "later"))
            df.insert(3, "kind", kind)
            df.insert(4, "arm", arm)
            df.insert(5, "computer", computer)
            df.insert(6, "read", "after" if kind == "cart" else "before")
            df.insert(7, "run_start", start)
            df.insert(8, "what", what)
            frames.append(df)
            print(f"{name} {arm:5} {df['group'].iat[0]:6} {len(df):6,} rows  {df['t'].iat[-1] - df['t'].iat[0]:5.0f} s  "
                  f"held {df['held'].mean():4.0%}  {what}")
    df = pd.concat(frames, ignore_index=True)
    for column in ("run", "run_id", "group", "kind", "arm", "computer", "read", "what"):
        df[column] = df[column].astype("category")
    floats = [c for c in df.columns if c.endswith(("_cmd", "_pos", "_lag", "_speed"))]
    df[floats] = df[floats].astype("float64").round(4)
    df.to_parquet(OUT, index=False)
    training = pd.read_parquet(CLEAN, columns=["run_start"])["run_start"]
    assert not df["run_start"].isin(set(training)).any(), "a run of the training data is in the new runs"
    assert df["run_start"].min() > training.max(), "every new run must start after the last training run"
    print(f"\n{OUT.relative_to(ROOT)}: {len(df):,} rows x {len(df.columns)} columns, {df['run'].nunique()} runs of one arm, "
          f"{OUT.stat().st_size / 1024:.0f} kB; all after {training.max():%d.%m.%Y %H:%M}, the last training run")


if __name__ == "__main__":
    main()
