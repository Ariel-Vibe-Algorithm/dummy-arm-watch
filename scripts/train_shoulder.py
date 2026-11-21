"""M3, first model: predict how far shoulder_lift lags behind its command, in degrees.

Data: Dummy's real arm with the measured position (the show, 10 runs, and the edge tests, 35 runs).
Target: |action.shoulder_lift - state.shoulder_lift|.
Features, all known before the move: the command of the 6 joints, and the commanded speed of each
joint (change from the previous cycle, in degrees per second), and how far each joint's command went
in the last 2, 4 and 6 cycles (the joint reaches its command about 4 cycles later).

Split by run, never by row: the rows of one run are near copies of each other (30 per second).
Two tests:
  1. five folds by run: every run is predicted once, by a model that never saw that run;
  2. a routine the model never saw: train on the edge tests, test on the 10 show runs
     (class-show, the show inside the edge tests, is left out of training).
KPI: MAE in degrees, on all rows and on the rows where the shoulder moves (> 5 deg/s).

Run:  .venv/bin/python scripts/train_shoulder.py
Saves the model trained on all 45 runs to models/shoulder_lift.joblib (not in git).
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
JOINT = "shoulder_lift"
MOVING = 5.0  # deg/s: above this the shoulder counts as moving
MOVE_CYCLES = (2, 4, 6)  # the joint reaches the command about 4 cycles (0.12-0.14 s) later
FEATURES = (
    [f"action.{j}" for j in JOINTS]
    + [f"speed.{j}" for j in JOINTS]
    + [f"move{n}.{j}" for n in MOVE_CYCLES for j in JOINTS]
)


def load() -> pd.DataFrame:
    """One row per control cycle, from both files, with the commanded speed and the lag."""
    parts = []
    for name, source in [("show", "dummy_real_show_2026-11-11.parquet"), ("edge", "dummy_real_edge_2026-11-11.parquet")]:
        df = pd.read_parquet(ROOT / "data" / source)
        df["source"] = name
        df["test"] = df["test"] if "test" in df else "show"
        df["group"] = name + "-" + df["run_index"].astype(str)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True).sort_values(["group", "t"])

    # A stretch = cycles with no pause between them (a gap over 0.1 s starts a new stretch).
    dt = df.groupby("group")["t"].diff()
    df["stretch"] = df["group"] + "/" + ((dt.isna()) | (dt <= 0) | (dt > 0.1)).cumsum().astype(str)
    by = df.groupby("stretch")
    for j in JOINTS:
        df[f"speed.{j}"] = by[f"action.{j}"].diff() / dt
        for n in MOVE_CYCLES:  # how far the command went in the last n cycles
            df[f"move{n}.{j}"] = df[f"action.{j}"] - by[f"action.{j}"].shift(n)
    # Drop the first cycles of each stretch, where there are not yet enough cycles behind.
    df = df.dropna(subset=FEATURES).copy()
    df["lag"] = (df[f"action.{JOINT}"] - df[f"state.{JOINT}"]).abs()
    df["moving"] = df[f"speed.{JOINT}"].abs() > MOVING
    return df


def folds_by_run(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Test 1: five folds by run. Each pair is (row numbers to train on, row numbers to test on)."""
    return list(GroupKFold(n_splits=5).split(df, groups=df["group"]))


def unseen_routine(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Test 2: train on the edge tests (without class-show), test on the show runs. Row numbers, as in test 1."""
    train = (df["source"] == "edge") & (df["test"] != "class-show")
    return np.flatnonzero(train), np.flatnonzero(df["source"] == "show")


def baseline_fit(train: pd.DataFrame) -> float:
    """The simple line from the pitch: lag = k x |commanded speed|. k (seconds) fitted on train only."""
    s = train[f"speed.{JOINT}"].abs()
    return float((s * train["lag"]).sum() / (s * s).sum())


def new_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.05, random_state=0)


def score(test: pd.DataFrame, pred: np.ndarray) -> tuple[float, float]:
    err = np.abs(test["lag"].to_numpy() - pred)
    return err.mean(), err[test["moving"].to_numpy()].mean()


def compare(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    k = baseline_fit(train)
    model = new_model().fit(train[FEATURES], train["lag"])
    return {
        "always the average": score(test, np.full(len(test), train["lag"].mean())),
        f"k x speed (k={k:.3f} s)": score(test, k * test[f"speed.{JOINT}"].abs().to_numpy()),
        "model": score(test, model.predict(test[FEATURES])),
    }


def show(title: str, results: dict) -> None:
    print(f"\n{title}")
    print(f"  {'':28} {'MAE all':>9} {'MAE moving':>11}")
    for name, (all_rows, moving) in results.items():
        print(f"  {name:28} {all_rows:8.3f}° {moving:10.3f}°")


def main() -> None:
    df = load()
    print(f"{len(df):,} rows, {df['group'].nunique()} runs, {df['moving'].mean():.0%} of rows with the shoulder moving")
    print(f"lag of {JOINT}: mean {df['lag'].mean():.3f}°, max {df['lag'].max():.2f}°")

    # Test 1: five folds by run. Every row is predicted by a model that never saw its run.
    pred = {}
    for train_idx, test_idx in folds_by_run(df):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        k = baseline_fit(train)
        model = new_model().fit(train[FEATURES], train["lag"])
        for name, p in [
            ("always the average", np.full(len(test), train["lag"].mean())),
            ("k x speed", k * test[f"speed.{JOINT}"].abs().to_numpy()),
            ("model", model.predict(test[FEATURES])),
        ]:
            pred.setdefault(name, pd.Series(index=df.index, dtype=float)).iloc[test_idx] = p
    show("Test 1: five folds by run (45 runs)", {name: score(df, p.to_numpy()) for name, p in pred.items()})

    # Test 2: a routine the model never saw.
    train_idx, test_idx = unseen_routine(df)
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    show(f"Test 2: train on {train['group'].nunique()} edge tests, test on the {test['group'].nunique()} show runs", compare(train, test))

    # Final model on all the runs, for the app.
    out = ROOT / "models" / f"{JOINT}.joblib"
    out.parent.mkdir(exist_ok=True)
    joblib.dump({"model": new_model().fit(df[FEATURES], df["lag"]), "features": FEATURES, "joint": JOINT}, out)
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
