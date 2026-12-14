"""M3, the second half: is the win real, what the chosen model learned, how far it holds, and how to watch it.

Reads what scripts/train_m3.py wrote (data/m3_predictions.parquet, models/shoulder_lift_m3.joblib,
models/m3_model_info.json) and the clean data. Every number is on runs the model never saw, unless written otherwise.
  1. Is the win real? Run by run: in how many of the 45 runs the chosen model beat each other one, and a 95% range
     for the difference in MAE (a bootstrap over runs: the runs, not the rows, are the independent examples).
  2. The floor: rows with exactly the same 19 inputs and a different lag. No model of these inputs can tell them
     apart, so even a perfect one errs by this much.
  3. Where it errs: MAE by the speed of the shoulder's command; and gravity: lifting the arm toward upright against
     lowering it, measured and as the model predicts it.
  4. A new kind of move: GroupKFold(5) by test instead of by run, so whole kinds of tests are never seen.
  5. Drift: a model trained only on the calm show runs, tested on the edge tests (and the other way round), and how
     many of its inputs were outside what it saw.
  6. More data? The learning curve: MAE as the share of the training runs grows.
  7. Overfitting, round by round: MAE on the train runs and on the test runs after every 10 rounds of the trees.
  8. What it looks at: permutation importance by group of inputs (how much MAE grows when a group is shuffled).
  9. The monitor: where the measured lag was much larger than the model expected (an alarm), run by run.
Run from the repo root, after train_m3.py:  .venv/bin/python scripts/analyze_m3.py   (a few minutes)
Writes models/m3_analysis.json, which the app reads.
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
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # features.py is in the repo root, next to app.py
from features import (  # noqa: E402
    ALARM_CYCLES, CYCLE, FEATURES, JOINT, JOINTS, MOVES, MOVING, UPRIGHT, Y, add_features, alarm_mask, lifting, predict_lag,
)

CLEAN = ROOT / "data" / "dummy_arm_clean.parquet"
PREDICTIONS = ROOT / "data" / "m3_predictions.parquet"
MODEL = ROOT / "models" / f"{JOINT}_m3.joblib"
INFO = ROOT / "models" / "m3_model_info.json"
OUT = ROOT / "models" / "m3_analysis.json"

KEYS = ["mean", "line", "ridge", "knn", "tree", "forest", "hgb"]  # the columns pred_<key> of the predictions
GROUPS = {  # the inputs, in groups that mean something on the arm (every one of the 19 is in exactly one group)
    "המהירות של הכתף עכשיו": [f"{JOINT}_speed", f"{JOINT}_speed_abs"],
    "כמה הכתף זזה במחזורים האחרונים": [f"{JOINT}_move{n}{s}" for n in MOVES for s in ("", "_abs")],
    "הזווית של הכתף": [f"{JOINT}_cmd"],
    "התנוחה של שאר המפרקים": [f"{j}_cmd" for j in JOINTS if j != JOINT],
    "המהירות של שאר המפרקים": [f"{j}_speed" for j in JOINTS if j != JOINT],
}
SPEED_BINS = [0, 1, 5, 10, 20, 30, np.inf]  # deg/s, of the shoulder's command
SPEED_LABELS = ["0–1", "1–5", "5–10", "10–20", "20–30", "30+"]
SHARES = [0.1, 0.25, 0.5, 0.75, 1.0]  # of the train runs of a fold, for the learning curve
BOOTSTRAP = 2000


def mae(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(pred))))


def labels(pred: pd.DataFrame) -> pd.Series:
    """A run for people, as in the app: an edge test by its test, a run of the show by its run."""
    first = pred.groupby("run")["test"].first()
    return first.where(first != "show", first.index.to_series())


def is_the_win_real(pred: pd.DataFrame, chosen: str) -> list[dict]:
    """Run by run against each other model: wins, and a 95% bootstrap range of the MAE difference (chosen - other)."""
    err = {key: (pred["lag"] - pred[f"pred_{key}"]).abs() for key in KEYS}
    runs, moving = pred["run"], pred["moving"]
    sums = pd.DataFrame({key: e.groupby(runs).sum() for key, e in err.items()})
    sums_moving = pd.DataFrame({key: e[moving].groupby(runs[moving]).sum() for key, e in err.items()}).reindex(sums.index, fill_value=0)
    count = runs.value_counts().reindex(sums.index).to_numpy()
    count_moving = runs[moving].value_counts().reindex(sums.index, fill_value=0).to_numpy()
    per_run = sums.div(count, axis=0)
    picks = np.random.default_rng(0).integers(0, len(sums), size=(BOOTSTRAP, len(sums)))  # 2,000 draws of 45 runs
    out = []
    for other in KEYS:
        if other == chosen:
            continue
        row = {"other": other, "runs": len(sums), "wins": int((per_run[chosen] < per_run[other]).sum())}
        for name, table, n in (("all", sums, count), ("moving", sums_moving, count_moving)):
            gap = table[chosen].to_numpy() - table[other].to_numpy()
            draws = gap[picks].sum(axis=1) / n[picks].sum(axis=1)
            row |= {f"diff_{name}": float(gap.sum() / n.sum()), f"low_{name}": float(np.percentile(draws, 2.5)),
                    f"high_{name}": float(np.percentile(draws, 97.5))}
        out.append(row)
    return out


def the_floor(df: pd.DataFrame) -> dict:
    """The error of the best possible model of these inputs: for rows with the same 19 inputs, their median lag."""
    same = df.groupby(FEATURES, sort=False)[Y]
    off = (df[Y] - same.transform("median")).abs()
    moving = df[f"{JOINT}_speed"].abs() >= MOVING
    return {"mae_all": float(off.mean()), "mae_moving": float(off[moving].mean()),
            "shared_share": float((same.transform("size") > 1).mean()),
            "spread_max": float((same.transform("max") - same.transform("min")).max())}


def how_close(pred: pd.DataFrame, chosen: str) -> dict:
    """The share of cycles where the chosen model was within 0.1°, 0.25°, 0.5° and 1° of the measured lag."""
    off = (pred["lag"] - pred[f"pred_{chosen}"]).abs()
    return {name: {f"{d:g}": float((part <= d).mean()) for d in (0.1, 0.25, 0.5, 1.0)}
            for name, part in (("all", off), ("moving", off[pred["moving"]]))}


def where_it_errs(pred: pd.DataFrame, chosen: str) -> dict:
    """MAE by the speed of the shoulder's command, and gravity: lifting toward upright against lowering."""
    speed = pred["speed"].abs()
    bins = pd.cut(speed, SPEED_BINS, right=False, labels=SPEED_LABELS)
    by_speed = []
    for label in SPEED_LABELS:
        part = pred[bins == label]
        by_speed.append({"speed": label, "share": float(len(part) / len(pred)), "lag": float(part["lag"].mean()),
                         **{key: mae(part["lag"], part[f"pred_{key}"]) for key in ("mean", "line", chosen)}})
    moving = pred["moving"].to_numpy()
    up = lifting(pred["command"].to_numpy(), pred["speed"].to_numpy()) & moving
    down = ~up & moving
    gravity = {}
    for name, rows in (("lifting", up), ("lowering", down)):
        part = pred[rows]
        slope, _ = np.polyfit(part["speed"].abs(), part["lag"], 1)
        slope_model, _ = np.polyfit(part["speed"].abs(), part[f"pred_{chosen}"], 1)
        gravity[name] = {"rows": int(rows.sum()), "lag": float(part["lag"].mean()), "predicted": float(part[f"pred_{chosen}"].mean()),
                         "speed": float(part["speed"].abs().mean()), "seconds": float(slope), "seconds_model": float(slope_model),
                         "mae": mae(part["lag"], part[f"pred_{chosen}"])}
    sides = []
    for side, mask in (("behind", pred["command"] < UPRIGHT), ("front", pred["command"] >= UPRIGHT)):
        for direction in (1, -1):
            part = pred[mask & pred["moving"] & (np.sign(pred["speed"]) == direction)]
            sides.append({"side": side, "direction": direction, "rows": len(part), "lag": float(part["lag"].mean()),
                          "predicted": float(part[f"pred_{chosen}"].mean())})
    return {"by_speed": by_speed, "gravity": gravity, "sides": sides, "upright": UPRIGHT}


def new_kind_of_move(df: pd.DataFrame, blueprint) -> dict:
    """The same model, but every fold hides whole kinds of tests (GroupKFold by test), not just runs."""
    X, y, kind = df[FEATURES], df[Y].to_numpy(), df["test"].astype(str)
    moving = (df[f"{JOINT}_speed"].abs() >= MOVING).to_numpy()
    speed = df[[f"{JOINT}_speed"]].abs()
    scores, line_scores, oof = [], [], np.zeros(len(df))
    for train, test in GroupKFold(n_splits=5).split(X, y, groups=kind):
        oof[test] = predict_lag(clone(blueprint).fit(X.iloc[train], y[train]), df.iloc[test])
        line = LinearRegression().fit(speed.iloc[train], y[train]).predict(speed.iloc[test])
        scores.append((mae(y[test], oof[test]), mae(y[test][moving[test]], oof[test][moving[test]])))
        line_scores.append((mae(y[test], line), mae(y[test][moving[test]], line[moving[test]])))
    per_kind = pd.Series(np.abs(y - oof)).groupby(kind.to_numpy()).mean().sort_values(ascending=False)
    return {"kinds": int(kind.nunique()), "mae_all": float(np.mean([s[0] for s in scores])),
            "mae_moving": float(np.mean([s[1] for s in scores])), "line_all": float(np.mean([s[0] for s in line_scores])),
            "line_moving": float(np.mean([s[1] for s in line_scores])),
            "hardest": [{"test": t, "mae": float(v)} for t, v in per_kind.head(5).items()]}


def drift(df: pd.DataFrame, blueprint, pred: pd.DataFrame, chosen: str) -> dict:
    """Train on one source only and test on the other: the error, and the rows whose inputs were outside the range
    of what the model saw (the rule of the app's drift check), against the model of the main split, which saw both."""
    X, y = df[FEATURES], df[Y].to_numpy()
    moving = (df[f"{JOINT}_speed"].abs() >= MOVING).to_numpy()
    source = df["source"].astype(str).to_numpy()
    out = {}
    for name, seen in (("show_to_edge", source == "show"), ("edge_to_show", source == "edge")):
        new = ~seen
        p = predict_lag(clone(blueprint).fit(X[seen], y[seen]), df[new])
        low, high = X[seen].min(), X[seen].max()
        past = (X[new] < low) | (X[new] > high)
        outside = past.any(axis=1).to_numpy()
        ref = pred.loc[new, f"pred_{chosen}"].to_numpy()
        out[name] = {
            "train_runs": int(df.loc[seen, "run"].nunique()), "test_runs": int(df.loc[new, "run"].nunique()),
            "mae_all": mae(y[new], p), "mae_moving": mae(y[new][moving[new]], p[moving[new]]),
            "reference_all": mae(y[new], ref), "reference_moving": mae(y[new][moving[new]], ref[moving[new]]),
            "outside_share": float(outside.mean()),
            "mae_outside": mae(y[new][outside], p[outside]) if outside.any() else None,
            "mae_inside": mae(y[new][~outside], p[~outside]) if (~outside).any() else None,
            "inputs_outside": {f: float(v) for f, v in past.mean().sort_values(ascending=False).head(4).items() if v > 0},
        }
    return out


def learning_curve(df: pd.DataFrame, blueprint) -> list[dict]:
    """MAE on the test runs of each fold when the model learns only a share of that fold's train runs."""
    X, y, runs = df[FEATURES], df[Y].to_numpy(), df["run"].astype(str).to_numpy()
    moving = (df[f"{JOINT}_speed"].abs() >= MOVING).to_numpy()
    points = {share: [] for share in SHARES}
    for fold, (train, test) in enumerate(GroupKFold(n_splits=5).split(X, y, groups=runs)):
        order = np.random.default_rng(fold).permutation(np.unique(runs[train]))  # the smaller sets are inside the larger
        for share in SHARES:
            keep = train[np.isin(runs[train], order[: max(2, round(share * len(order)))])]
            p = predict_lag(clone(blueprint).fit(X.iloc[keep], y[keep]), df.iloc[test])
            points[share].append((len(np.unique(runs[keep])), mae(y[test], p), mae(y[test][moving[test]], p[moving[test]])))
        print(f"  learning curve: fold {fold + 1} of 5", flush=True)
    return [{"share": share, "runs": float(np.mean([p[0] for p in got])), "mae_all": float(np.mean([p[1] for p in got])),
             "mae_moving": float(np.mean([p[2] for p in got]))} for share, got in points.items()]


def rounds_and_importance(df: pd.DataFrame, blueprint) -> tuple[list[dict], list[dict]]:
    """Per fold, one model: its MAE on the train and test runs after every 10 rounds of boosting (overfitting), and
    how much its MAE on the test runs grows when one group of inputs is shuffled (3 times, the rows of the group
    together), which breaks what that group tells the model (permutation importance)."""
    X, y = df[FEATURES], df[Y].to_numpy()
    moving = (df[f"{JOINT}_speed"].abs() >= MOVING).to_numpy()
    curves = {"train": {}, "test": {}}
    grows = {group: {"all": [], "moving": []} for group in GROUPS}
    for fold, (train, test) in enumerate(GroupKFold(n_splits=5).split(X, y, groups=df["run"])):
        model = clone(blueprint).fit(X.iloc[train], y[train])
        scale, trees = model[:-1], model[-1]
        for split, rows in (("train", train), ("test", test)):
            if not hasattr(trees, "staged_predict"):  # only boosted trees have rounds
                break
            for i, p in enumerate(trees.staged_predict(scale.transform(X.iloc[rows])), 1):
                if i == 1 or i % 10 == 0:
                    curves[split].setdefault(i, []).append(mae(y[rows], np.clip(p, 0.0, None)))
        base = predict_lag(model, df.iloc[test])
        rng = np.random.default_rng(fold)
        for group, columns in GROUPS.items():
            for _ in range(3):
                shuffled = X.iloc[test].copy()
                shuffled[columns] = shuffled[columns].to_numpy()[rng.permutation(len(test))]
                p = np.clip(model.predict(shuffled), 0.0, None)
                grows[group]["all"].append(mae(y[test], p) - mae(y[test], base))
                grows[group]["moving"].append(mae(y[test][moving[test]], p[moving[test]]) - mae(y[test][moving[test]], base[moving[test]]))
        print(f"  overfitting and importance: fold {fold + 1} of 5", flush=True)
    rounds = [{"rounds": i, "train": float(np.mean(curves["train"][i])), "test": float(np.mean(curves["test"][i]))}
              for i in sorted(curves["test"])]
    importance = [{"group": group, "inputs": len(GROUPS[group]), "all": float(np.mean(g["all"])), "moving": float(np.mean(g["moving"]))}
                  for group, g in GROUPS.items() for g in [grows[group]]]
    return rounds, sorted(importance, key=lambda row: -row["all"])


def monitor(pred: pd.DataFrame, chosen: str) -> dict:
    """The alarm of the app: the measured lag above the model's prediction by more than a threshold, for
    ALARM_CYCLES cycles in a row. The threshold comes from normal work, the show runs: the excess that only 1 cycle
    in 1,000 of the show passed, rounded up to 0.05°."""
    excess = (pred["lag"] - pred[f"pred_{chosen}"]).to_numpy()
    normal = (pred["source"] == "show").to_numpy()
    threshold = round(float(np.ceil(np.quantile(excess[normal].astype(float), 0.999) / 0.05) * 0.05), 2)
    names = labels(pred)
    rows, on = [], np.zeros(len(pred), dtype=bool)
    for run, idx in pred.groupby("run").indices.items():
        mask = alarm_mask(excess[idx], threshold)
        on[idx] = mask
        starts = int((mask & ~np.r_[False, mask[:-1]]).sum())
        if starts:
            rows.append({"run": run, "label": names[run], "events": starts, "seconds": float(mask.sum() * CYCLE),
                         "max_excess": float(excess[idx][mask].max())})
    rows.sort(key=lambda row: -row["seconds"])
    show_runs = sorted(set(pred.loc[normal, "run"]))
    # False alarms in normal work, graded honestly: the threshold that watches each show run is set from the other
    # nine show runs only, so the run it watches had no say in it.
    held_out_events, thresholds = 0, []
    for run in show_runs:
        others = normal & (pred["run"] != run).to_numpy()
        own = round(float(np.ceil(np.quantile(excess[others].astype(float), 0.999) / 0.05) * 0.05), 2)
        thresholds.append(own)
        mask = alarm_mask(excess[pred.groupby("run").indices[run]], own)
        held_out_events += int((mask & ~np.r_[False, mask[:-1]]).sum())
    return {"threshold": threshold, "quantile": 0.999, "cycles": ALARM_CYCLES, "alarm_share": float(on.mean()),
            "alarm_share_show": float(on[normal].mean()), "events": int(sum(r["events"] for r in rows)),
            "runs_with_alarms": len(rows), "top": rows[:10],
            # false alarms in normal work: alarms in the show runs, against how long the show ran
            "show_events": int(sum(r["events"] for r in rows if r["run"] in show_runs)),
            "show_events_held_out": held_out_events, "show_thresholds_held_out": [min(thresholds), max(thresholds)],
            "show_minutes": float(normal.sum() * CYCLE / 60)}


def main() -> None:
    started = time.perf_counter()
    info = json.loads(INFO.read_text(encoding="utf-8"))
    chosen = info["chosen"]
    blueprint = clone(joblib.load(MODEL))  # the chosen Pipeline with its setting, not trained: the experiments retrain it
    df = add_features(pd.read_parquet(CLEAN))
    pred = pd.read_parquet(PREDICTIONS)
    assert len(pred) == len(df) and (pred["run"].to_numpy() == df["run"].astype(str).to_numpy()).all(), "run train_m3.py again"

    out = {"chosen": chosen, "setting": info["setting"]}
    out["win"] = is_the_win_real(pred, chosen)
    out["floor"] = the_floor(df)
    out["close"] = how_close(pred, chosen)
    out["errors"] = where_it_errs(pred, chosen)
    out["monitor"] = monitor(pred, chosen)
    print(f"  checks on the predictions done ({time.perf_counter() - started:.0f} s)", flush=True)
    out["new_kind"] = new_kind_of_move(df, blueprint)
    print(f"  a new kind of move done ({time.perf_counter() - started:.0f} s)", flush=True)
    out["drift"] = drift(df, blueprint, pred, chosen)
    print(f"  drift done ({time.perf_counter() - started:.0f} s)", flush=True)
    out["learning_curve"] = learning_curve(df, blueprint)
    out["rounds"], out["importance"] = rounds_and_importance(df, blueprint)
    out["seconds"] = round(time.perf_counter() - started)

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("floor", "close", "new_kind", "drift", "monitor")}, ensure_ascii=False, indent=1)[:4000])
    for row in out["win"]:
        print(f"  vs {row['other']:5s}: wins {row['wins']}/{row['runs']} runs, MAE diff {row['diff_all']:+.3f}° "
              f"[{row['low_all']:+.3f}, {row['high_all']:+.3f}]")
    print("  gravity:", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in out["errors"]["gravity"].items()})
    print("  importance:", [(r["group"], round(r["all"], 3)) for r in out["importance"]])
    print("  learning curve:", [(round(r["runs"], 1), round(r["mae_all"], 3)) for r in out["learning_curve"]])
    print("  rounds (test):", [(r["rounds"], round(r["test"], 3)) for r in out["rounds"] if r["rounds"] in (1, 50, 100, 200, 300)])
    print(f"saved {OUT.relative_to(ROOT)} ({time.perf_counter() - started:.0f} s)")


if __name__ == "__main__":
    main()
