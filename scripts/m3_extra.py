"""The numbers of the M3 page (version 2) that need training: about a minute, so scripts/m3_page_v2.py stays fast.

1. Is the win too good to be true? (meeting 8: a win that is too large means a weak baseline, overfitting or a leak)
   The chosen pipeline with its setting (models/shoulder_lift_m3.joblib, not fitted again from it: a clone), on the
   same GroupKFold(5) by run as scripts/train_m3.py, twice more, each time with one thing done wrong on purpose:
     a. a leak: the measured position of the shoulder as a 20th input (the command and the position give the lag)
     b. split by rows instead of by runs (KFold(5), shuffled): neighbours of the same run on both sides
   Next to them, the honest way, from the saved predictions: 19 inputs from the commands, split by run.
2. The future test: all five algorithms, each with the setting scripts/train_m3.py chose over all 45 runs
   (models/m3_comparison.csv), trained on all 45 runs, and the two baselines made from the same 45 runs, on the 24 runs
   of the arm that came after the training data (data/dummy_new_runs.parquet), by group. The boosted trees are the
   saved model itself, and their predictions must equal those of scripts/check_new_runs.py.

Run from the repo root:  .venv/bin/python scripts/m3_extra.py   (about a minute; every core)
Writes models/m3_extra.json, which scripts/m3_page_v2.py reads.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # features.py is in the repo root
sys.path.insert(0, str(ROOT / "scripts"))
from features import FEATURES, JOINT, MOVING, Y, add_features, predict_lag  # noqa: E402
from train_m3 import ALGORITHMS, FAST, SHORT  # noqa: E402  (the five pipelines and the names of their settings)

CLEAN = ROOT / "data" / "dummy_arm_clean.parquet"
NEW = ROOT / "data" / "dummy_new_runs.parquet"
PREDICTIONS = ROOT / "data" / "m3_predictions.parquet"
NEW_PREDICTIONS = ROOT / "data" / "m3_new_runs_predictions.parquet"
COMPARISON = ROOT / "models" / "m3_comparison.csv"
MODEL = ROOT / "models" / f"{JOINT}_m3.joblib"
OUT = ROOT / "models" / "m3_extra.json"

POSITION = f"{JOINT}_pos"  # the measured position: never an input (it is half of the answer)
WRONG_BY = 0.5  # degrees: an under- or over-prediction counts past this, as on the page and in baseline.md


def scores(y: np.ndarray, pred: np.ndarray, moving: np.ndarray) -> dict:
    err = np.asarray(pred, dtype=float) - np.asarray(y, dtype=float)  # + said more than was, - said less
    return {
        "rows": int(len(y)),
        "mae_all": float(np.abs(err).mean()),
        "mae_moving": float(np.abs(err[moving]).mean()) if moving.any() else None,
        "under": float((err < -WRONG_BY).mean()),
        "over": float((err > WRONG_BY).mean()),
        "bias": float(err.mean()),
    }


def params_of(setting: str) -> dict:
    """'learning_rate=0.05, leaves=63' -> {'model__learning_rate': 0.05, 'model__max_leaf_nodes': 63}."""
    names = {short: full for full, short in SHORT.items()}
    out = {}
    for part in setting.split(","):
        short, value = part.strip().split("=")
        number = float(value)
        out[names[short]] = int(number) if number.is_integer() and short != "learning_rate" else number
    return out


def cross_validate(model, X: pd.DataFrame, y: np.ndarray, frame: pd.DataFrame, moving: np.ndarray, splits) -> dict:
    """Out-of-fold predictions for every row, then the scores over all of them together and fold by fold."""
    pred = np.zeros(len(y))
    by_fold = []
    for train, test in splits:
        fitted = clone(model).fit(X.iloc[train], y[train])
        pred[test] = np.clip(fitted.predict(X.iloc[test]), 0.0, None)
        by_fold.append(float(np.abs(pred[test] - y[test]).mean()))
    return {**scores(y, pred, moving), "by_fold": by_fold}


def too_good(df: pd.DataFrame, model) -> dict:
    y, moving, groups = df[Y].to_numpy(), (df[f"{JOINT}_speed"].abs() >= MOVING).to_numpy(), df["run"]
    honest = pd.read_parquet(PREDICTIONS)
    assert np.allclose(honest["lag"].to_numpy(), y), "the saved predictions are not in the rows' order"
    by_run = list(GroupKFold(n_splits=5).split(df, y, groups=groups))  # exactly the folds of train_m3.py
    started = time.perf_counter()
    leak = cross_validate(model, df[FEATURES + [POSITION]], y, df, moving, by_run)
    print(f"  a leak (the position as an input): MAE {leak['mae_all']:.4f}° ({time.perf_counter() - started:.0f} s)", flush=True)
    gap = df[FEATURES].assign(gap=df[f"{JOINT}_cmd"] - df[POSITION])  # the command minus the position: the answer, signed
    leak_gap = cross_validate(model, gap, y, df, moving, by_run)
    print(f"  a leak (command minus position): MAE {leak_gap['mae_all']:.4f}° ({time.perf_counter() - started:.0f} s)", flush=True)
    by_rows = cross_validate(model, df[FEATURES], y, df, moving, KFold(n_splits=5, shuffle=True, random_state=0).split(df))
    print(f"  split by rows: MAE {by_rows['mae_all']:.4f}° ({time.perf_counter() - started:.0f} s)", flush=True)
    return {
        "honest": scores(y, honest["pred_hgb"].to_numpy(), moving),
        "split_by_rows": by_rows,
        "leak_position": leak,
        "leak_gap": leak_gap,
    }


def future(old: pd.DataFrame, new: pd.DataFrame, model) -> dict:
    """Every algorithm and both baselines, made from the 45 training runs only, on the runs that came after."""
    table = pd.read_csv(COMPARISON).set_index("key")
    X, y = old[FEATURES], old[Y].to_numpy()
    preds = {
        "mean": np.full(len(new), y.mean()),
        "line": LinearRegression().fit(old[[f"{JOINT}_speed_abs"]], y).predict(new[[f"{JOINT}_speed_abs"]]),
    }
    for key, (_, pipeline, _) in ALGORITHMS.items():
        started = time.perf_counter()
        if key == "hgb":
            fitted = model  # the saved model: the one the app runs and the page shows
        else:
            fitted = clone(pipeline).set_params(**params_of(table.loc[key, "setting"]), **FAST.get(key, {})).fit(X, y)
        preds[key] = predict_lag(fitted, new)
        print(f"  {key}: trained and predicted in {time.perf_counter() - started:.1f} s", flush=True)
    saved = pd.read_parquet(NEW_PREDICTIONS)
    assert np.abs(saved["pred"].to_numpy(float) - preds["hgb"]).max() < 1e-6, "not the predictions of check_new_runs.py"

    lag = new[Y].to_numpy()
    moving = (new[f"{JOINT}_speed"].abs() >= MOVING).to_numpy()
    groups = new["group"].astype(str).to_numpy()
    out = {"all": {key: scores(lag, p, moving) for key, p in preds.items()}, "groups": {}}
    for group in pd.unique(groups):
        rows = groups == group
        out["groups"][str(group)] = {
            "runs": int(new.loc[rows, "run"].nunique()),
            **{key: scores(lag[rows], p[rows], moving[rows]) for key, p in preds.items()},
        }
    return out


def main() -> None:
    started = time.perf_counter()
    model = joblib.load(MODEL)
    old = add_features(pd.read_parquet(CLEAN))
    new = add_features(pd.read_parquet(NEW))
    print(f"{len(old):,} training rows, {len(new):,} later rows")
    result = {
        "too_good": too_good(old, model),
        "future": future(old, new, model),
        "wrong_by": WRONG_BY,
        "seconds": round(time.perf_counter() - started),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"saved {OUT.relative_to(ROOT)} ({time.perf_counter() - started:.0f} s)")


if __name__ == "__main__":
    main()
