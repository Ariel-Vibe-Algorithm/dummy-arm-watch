"""After M3: the model as it was handed in, on the runs of the arm that came after its training data.

The M3 model (models/shoulder_lift_m3.joblib) learned from 45 runs of 10-11.11.2026, all on one desk, all of the left
arm. Dummy kept working after that: more shows, the right arm, people moving the arm by teleop, and in December both
arms on the cart. data/dummy_new_runs.parquet (scripts/build_new_runs.py) holds 24 of those runs, one arm each, from
11.11 to 12.12. The model never saw any of them, and nothing here changes it: this is the test of meeting 8, "a model
is alive": does it still hold, how would we know if it did not, and what would fix it.

  1. Each new run: MAE on all rows and while the shoulder moves (the KPI of baseline.md), against the two baselines
     made from the 45 training runs only (their mean of y, and the straight line on the command speed). How many
     lags fell inside the range (8 in 10 on the 45 runs), and how many of the inputs were outside what the model saw.
  2. The two watches. The alarm of M3: the lag above the prediction by more than 1.85 degrees for 5 cycles in a row
     (a short event: the arm stuck). And a slow watch, new here: the mean of (measured lag - predicted) over the last
     10 seconds (features.slow_excess). Its line is set from normal work only, before looking at a new run: the
     largest the 10-second mean ever got in the 10 show runs of the training data (as predicted by models that never
     saw the run, data/m3_predictions.parquet), rounded up to 0.05 degrees.
  3. Why the cart is different: every time the arm stood still for a second or more with the shoulder told to be at
     -65 degrees (the shoulder of the show's tall pose), from which side its command had come (by at least half a
     degree), and how far short of it the shoulder stopped.
  4. What would fix it, tried on data the fix never saw: the same pipeline and setting, trained again (a) with the
     first cart run (8.12), as is and with its rows weighing as much as all 45 runs together ("more weight to the
     recent data", meeting 8); (b) with one more input, which way the shoulder's command last moved (still from the
     commands only); (c) both. Each is tested on the second cart run (12.12), on the desk runs after training, and
     on teleop. The app's model stays the M3 model: switching is the team's decision (it changes the vector).

Run from the repo root, after build_new_runs.py:  .venv/bin/python scripts/check_new_runs.py   (about a minute)
Writes models/m3_new_runs.json (the numbers) and data/m3_new_runs_predictions.parquet (every row), which the app reads.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # features.py is in the repo root, next to app.py
sys.path.insert(0, str(ROOT / "scripts"))
from build_new_runs import GROUPS  # noqa: E402  (the groups of the new runs, and their names for people)
from features import (  # noqa: E402
    ALARM_CYCLES, DRIFT_WINDOW, FEATURES, JOINT, MOVING, Y, add_features, alarm_mask, predict_band, predict_lag,
    slow_excess,
)

CLEAN = ROOT / "data" / "dummy_arm_clean.parquet"
NEW = ROOT / "data" / "dummy_new_runs.parquet"
PREDICTIONS = ROOT / "data" / "m3_predictions.parquet"
MODEL = ROOT / "models" / f"{JOINT}_m3.joblib"
BAND = ROOT / "models" / f"{JOINT}_m3_band.json"
INFO = ROOT / "models" / "m3_model_info.json"
ANALYSIS = ROOT / "models" / "m3_analysis.json"
OUT = ROOT / "models" / "m3_new_runs.json"
OUT_ROWS = ROOT / "data" / "m3_new_runs_predictions.parquet"

TALL = -65.0  # degrees: the shoulder's command in the show's tall pose, where the arm stands longest
STILL = 1.0  # seconds: a stretch counts as standing still if the shoulder's command did not change for this long
SETTLE = 0.5  # seconds: how far short the shoulder stopped is read after it had half a second to settle
MIN_MOVE = 0.5  # degrees: the command must have come at least this far to count as coming from a side (not a jitter)
SIDE = "shoulder_lift_side"  # the one new input of the retraining: +1 if the command last moved up, -1 if down
TRAIN_RUN = "8.12"  # the cart run the retrained models may learn from
TEST_SETS = {  # where every retrained model is tested: never on a row it learned from
    "cart": ("הריצה השנייה על העגלה (12.12)", lambda df: df["run_id"] == "12.12"),
    "desk": ("השולחן, אחרי האימון (הצגות, שתי הזרועות)", lambda df: df["group"].isin(["later", "right"])),
    "teleop": ("teleop", lambda df: df["group"] == "teleop"),
}


def mae(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(pred, dtype=float)))) if len(y) else float("nan")


def side_of_last_move(df: pd.DataFrame) -> np.ndarray:
    """Per run: +1 where the shoulder's command last moved up, -1 where it last moved down, 0 before its first move.
    It remembers for as long as the arm stands still; the moves of features.py look back only 0.2 seconds."""
    out = np.zeros(len(df))
    command = df[f"{JOINT}_cmd"].to_numpy()
    for idx in df.groupby("run", sort=False, observed=True).indices.values():
        step = np.sign(np.diff(command[idx], prepend=command[idx][0]))
        out[idx] = pd.Series(step).replace(0.0, np.nan).ffill().fillna(0.0).to_numpy()
    return out


def watch_line(pred: pd.DataFrame, chosen: str) -> dict:
    """The line of the slow watch, from normal work only: the largest |10-second mean of the excess| in the show runs
    of the training data, out of fold, rounded up to 0.05. Graded honestly too: each show run against a line set
    from the other nine only."""
    worst = {}
    for run, g in pred[pred["source"] == "show"].groupby("run"):
        mean = slow_excess(g["t"].to_numpy(), (g["lag"] - g[f"pred_{chosen}"]).to_numpy())
        worst[run] = float(np.nanmax(np.abs(mean)))
    line = round(float(np.ceil(max(worst.values()) / 0.05) * 0.05), 2)
    held_out = {run: round(float(np.ceil(max(v for r, v in worst.items() if r != run) / 0.05) * 0.05), 2) for run in worst}
    crossed = sorted(run for run, own in held_out.items() if worst[run] > own)
    return {"window": DRIFT_WINDOW, "line": line, "worst_by_show_run": {k: round(v, 3) for k, v in sorted(worst.items())},
            "held_out_lines": [min(held_out.values()), max(held_out.values())], "held_out_crossed": crossed}


def still_stretches(df: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    """Every stretch in which the shoulder's command stayed at TALL for at least STILL seconds: from which side its
    command came, and the median of (command - position) after SETTLE seconds (how far short it stopped)."""
    rows = []
    for run, g in df.groupby("run", sort=False, observed=True):
        command, position, t = (g[c].to_numpy() for c in (f"{JOINT}_cmd", f"{JOINT}_pos", "t"))
        step = np.diff(command, prepend=command[0])
        for idx in pd.Series(np.arange(len(g))).groupby(np.cumsum(step != 0)).indices.values():
            first = idx[0]
            if t[idx[-1]] - t[first] < STILL or abs(command[first] - TALL) > 0.5 or first == 0:
                continue
            settled = idx[t[idx] >= t[first] + SETTLE]
            back = first
            while back > 0 and np.sign(step[back]) == np.sign(step[first]) and step[back] != 0:
                back -= 1
            if abs(command[first] - command[back]) < MIN_MOVE:
                continue
            rows.append({"group": group or str(g["group"].iat[0]), "run": str(run), "t": round(float(t[first]), 1),
                         "from": round(float(command[back]), 1), "side": "up" if step[first] > 0 else "down",
                         "seconds": round(float(t[idx[-1]] - t[first]), 1),
                         "short": round(float(np.median(command[settled] - position[settled])), 2),
                         "elbow": round(float(g["elbow_flex_cmd"].iat[first])), "wrist": round(float(g["wrist_flex_cmd"].iat[first]))})
    return pd.DataFrame(rows)


def main() -> None:
    started = time.perf_counter()
    model = joblib.load(MODEL)
    band = json.loads(BAND.read_text(encoding="utf-8"))
    info = json.loads(INFO.read_text(encoding="utf-8"))
    threshold = json.loads(ANALYSIS.read_text(encoding="utf-8"))["monitor"]["threshold"]
    chosen = info["chosen"]

    old = add_features(pd.read_parquet(CLEAN))
    new = add_features(pd.read_parquet(NEW))
    assert not set(new["run_start"]) & set(old["run_start"]), "a training run is in the new runs"
    y_old = old[Y].to_numpy()
    mean_y = float(y_old.mean())
    line = LinearRegression().fit(old[[f"{JOINT}_speed"]].abs(), y_old)  # the two baselines, from the 45 runs only

    # 1. The model as it was handed in, on every new row.
    y = new[Y].to_numpy()
    moving = (new[f"{JOINT}_speed"].abs() >= MOVING).to_numpy()
    pred = predict_lag(model, new)
    low, high = predict_band(band, pred)
    line_pred = line.predict(new[[f"{JOINT}_speed"]].abs())
    ranges = info["input_ranges"]
    outside = np.zeros(len(new), dtype=bool)
    for f in FEATURES:
        values = new[f].to_numpy()
        outside |= (values < ranges[f][1]) | (values > ranges[f][2])  # past the 0.5th / 99.5th percentile of training

    # 2. The two watches, run by run in time order.
    watch = watch_line(pd.read_parquet(PREDICTIONS), chosen)
    excess = y - pred
    alarm = np.zeros(len(new), dtype=bool)
    slow = np.full(len(new), np.nan)
    for idx in new.groupby("run", sort=False, observed=True).indices.values():
        alarm[idx] = alarm_mask(excess[idx], threshold)
        slow[idx] = slow_excess(new["t"].to_numpy()[idx], excess[idx])
    drift = np.abs(np.nan_to_num(slow)) > watch["line"]

    runs = []
    for run, idx in new.groupby("run", sort=False, observed=True).indices.items():
        g = new.iloc[idx]
        m = moving[idx]
        t = g["t"].to_numpy()
        first_drift = t[drift[idx]][0] - t[0] if drift[idx].any() else None
        starts = int((alarm[idx] & ~np.r_[False, alarm[idx][:-1]]).sum())
        runs.append({
            "run": str(run), "run_id": str(g["run_id"].iat[0]), "group": str(g["group"].iat[0]), "kind": str(g["kind"].iat[0]),
            "arm": str(g["arm"].iat[0]), "computer": str(g["computer"].iat[0]), "read": str(g["read"].iat[0]),
            "start": g["run_start"].iat[0].isoformat(), "what": str(g["what"].iat[0]),
            "rows": len(idx), "minutes": float((t[-1] - t[0]) / 60), "moving_share": float(m.mean()), "held_share": float(g["held"].mean()),
            "mae_all": mae(y[idx], pred[idx]), "mae_moving": mae(y[idx][m], pred[idx][m]),
            "mean_all": mae(y[idx], mean_y), "mean_moving": mae(y[idx][m], mean_y),
            "line_all": mae(y[idx], line_pred[idx]), "line_moving": mae(y[idx][m], line_pred[idx][m]),
            "in_band": float(((low[idx] <= y[idx]) & (y[idx] <= high[idx])).mean()),
            "above_band": float((y[idx] > high[idx]).mean()),  # the arm lagged more than the range allowed
            "below_band": float((y[idx] < low[idx]).mean()),
            "outside_share": float(outside[idx].mean()),
            "alarm_events": starts, "alarm_seconds": float(alarm[idx].sum() * np.median(np.diff(t))),
            "slow_max": float(np.nanmax(np.abs(slow[idx]))) if np.isfinite(slow[idx]).any() else None,
            "drift_after_s": None if first_drift is None else round(float(first_drift), 1),
        })
    table = pd.DataFrame(runs)
    groups = []
    for key, g in table.groupby("group", sort=False):
        rows = new["group"].isin([key]).to_numpy()
        m = rows & moving
        groups.append({"group": key, "runs": len(g), "rows": int(rows.sum()), "minutes": float(g["minutes"].sum()),
                       "mae_all": mae(y[rows], pred[rows]), "mae_moving": mae(y[m], pred[m]),
                       "mean_all": mae(y[rows], mean_y), "line_all": mae(y[rows], line_pred[rows]),
                       "line_moving": mae(y[m], line_pred[m]),
                       "in_band": float(((low[rows] <= y[rows]) & (y[rows] <= high[rows])).mean()),
                       "runs_drift": int(g["drift_after_s"].notna().sum()), "runs_alarm": int((g["alarm_events"] > 0).sum())})

    # 3. Standing at the tall pose: which side the command came from, and how short the shoulder stopped.
    old["group"] = "train"
    stretches = pd.concat([still_stretches(old, "train"), still_stretches(new)], ignore_index=True)
    stand = []
    for (group, side), g in stretches.groupby(["group", "side"], sort=False):
        stand.append({"group": group, "side": side, "stretches": len(g), "runs": int(g["run"].nunique()),
                      "short_median": float(g["short"].median()), "short_max": float(g["short"].max())})
    came_up = stretches[stretches["side"] == "up"].to_dict("records")

    # 4. Retraining, tested where it never learned.
    old[SIDE] = side_of_last_move(old)
    new[SIDE] = side_of_last_move(new)
    cart = new[new["run_id"] == TRAIN_RUN]
    same, more = list(FEATURES), [*FEATURES, SIDE]
    variants = {
        "frozen": ("המודל של M3 כמו שהוגש", same, None, None),
        "cart": ("אותם 19 קלטים, אימון מחדש עם 8.12", same, cart, 1.0),
        "cart_weighted": ("אותם 19 קלטים, עם 8.12 במשקל של כל 45 הריצות", same, cart, len(old) / len(cart)),
        "side": ("קלט 20: הצד שממנו הגיעה הכתף, אותן 45 ריצות", more, None, None),
        "side_cart": ("קלט 20 וגם 8.12", more, cart, 1.0),
    }
    retrain, fixed = [], None
    for key, (name, inputs, extra, weight) in variants.items():
        if key == "frozen":
            fitted = model
        else:
            data = old if extra is None else pd.concat([old, extra], ignore_index=True)
            weights = np.ones(len(old)) if extra is None else np.r_[np.ones(len(old)), np.full(len(extra), weight)]
            fitted = clone(model).fit(data[inputs], data[Y], model__sample_weight=weights)
        row = {"key": key, "name": name, "inputs": len(inputs), "learned_8_12": extra is not None}
        for test, (_, where) in TEST_SETS.items():
            rows = where(new).to_numpy()
            p = np.clip(fitted.predict(new.loc[rows, inputs]), 0.0, None)
            row[f"{test}_all"] = mae(y[rows], p)
            row[f"{test}_moving"] = mae(y[rows & moving], p[moving[rows]])
        retrain.append(row)
        if key == "side_cart":
            fixed = np.clip(fitted.predict(new[inputs]), 0.0, None)
        print(f"  {key:14s} " + "  ".join(f"{t} {row[f'{t}_all']:.3f}/{row[f'{t}_moving']:.3f}" for t in TEST_SETS), flush=True)

    out = {
        "model": {"file": MODEL.name, "chosen": chosen, "trained_runs": int(old["run"].nunique()),
                  "trained_until": str(pd.read_parquet(CLEAN, columns=["run_start"])["run_start"].max().isoformat())},
        "baselines": {"mean_y": mean_y, "line": [float(line.coef_[0]), float(line.intercept_)]},
        "alarm": {"threshold": threshold, "cycles": ALARM_CYCLES},
        "watch": watch,
        "runs": table.astype(object).where(table.notna(), None).to_dict("records"),  # null, not NaN, in the json
        "groups": groups,
        "group_names": GROUPS,
        "all": {"runs": len(table), "rows": len(new), "minutes": float(table["minutes"].sum()),
                "first": str(new["run_start"].min().isoformat()), "last": str(new["run_start"].max().isoformat())},
        "stand": {"tall": TALL, "still_s": STILL, "settle_s": SETTLE, "min_move": MIN_MOVE, "by_group": stand,
                  "came_up": came_up},
        "retrain": {"train_run": TRAIN_RUN, "tests": {k: v[0] for k, v in TEST_SETS.items()}, "rows": retrain,
                    "cart_rows": len(cart), "weight": len(old) / len(cart)},
        "seconds": round(time.perf_counter() - started),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")

    rows = new[["run", "run_id", "group", "t", f"{JOINT}_cmd", f"{JOINT}_pos", f"{JOINT}_speed"]].rename(
        columns={f"{JOINT}_cmd": "command", f"{JOINT}_pos": "position", f"{JOINT}_speed": "speed"})
    rows["lag"] = y
    rows["moving"] = moving
    rows["pred"], rows["band_low"], rows["band_high"] = pred, low, high
    rows["alarm"], rows["slow"], rows["drift"] = alarm, slow, drift
    rows["pred_fixed"] = fixed  # the model with input 20 and the 8.12 run: on 8.12 itself it is not a test
    rows["outside"] = outside
    floats = rows.select_dtypes("float").columns.drop("t")
    rows[floats] = rows[floats].astype("float32")
    rows.to_parquet(OUT_ROWS, index=False)

    pd.set_option("display.width", 250)
    shown = ["run", "group", "minutes", "mae_all", "mae_moving", "mean_all", "line_all", "in_band", "outside_share",
             "alarm_events", "slow_max", "drift_after_s"]
    print(table[shown].to_string(float_format=lambda v: f"{v:.3f}"))
    print(pd.DataFrame(groups).to_string(float_format=lambda v: f"{v:.3f}"))
    print(pd.DataFrame(stand).to_string())
    print(f"the slow watch: line {watch['line']}° over {DRIFT_WINDOW:.0f} s; show runs at most "
          f"{max(watch['worst_by_show_run'].values()):.3f}; held out, crossed: {watch['held_out_crossed']}")
    print(f"saved {OUT.relative_to(ROOT)} and {OUT_ROWS.relative_to(ROOT)} ({OUT_ROWS.stat().st_size / 1e3:.0f} KB), "
          f"{time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
