"""M3: five algorithms, each in an sklearn Pipeline, tuned fairly and compared on the same split as the baseline;
the chosen one saved with joblib, with a range around its prediction.

y = shoulder_lift_lag (degrees), from the commands only (the inputs are built in features.py).
Data: data/dummy_arm_clean.parquet, the clean data of M2 (89,587 rows, 45 runs).
Split: GroupKFold(5) by run, exactly as in m2_eda.ipynb and baseline.md: a run is either in train or in test.
  Every model below is trained 5 times, each time on 4/5 of the runs, and tested on the runs it did not see.
  The numbers are the average over the 5 folds, as in baseline.md.
Tuning, fairly (nested cross-validation): each algorithm has a few settings to choose from (the grid in ALGORITHMS).
  In every fold the setting is chosen by a second GroupKFold(4) inside the runs that train, never by the runs that
  test. So the runs a fold tests are never seen, neither by the model nor by the choice of its setting.
KPI: MAE in degrees, on all rows (the baseline, the mean of y: 0.49°), and while the shoulder moves
  (|command speed| >= 1°/s, 17% of rows: 1.35°). A model must beat the straight line too (0.20° / 0.63°).
  RMSE and R² (the course's regression metrics) are written next to it, but the choice is by MAE.
The choice: the algorithm with the lowest MAE on all rows, if it also beats the straight line while the shoulder moves.
The range: made of the chosen model's own errors (measured minus predicted) on the runs it never saw. The predictions
  are put in 9 groups by size (EDGES), because a prediction of 0.05° errs differently from one of 3°, and in each
  group the range spans the middle of the errors. How much of the middle (the level) is chosen like the setting of a
  model, with the runs it is graded on left out: the smallest level whose range, made without a fold, held at least
  8 lags in 10 of that fold. The middle 80% alone holds fewer on new runs, because every run errs a bit differently.
  (Two boosted-tree models of the 10th and 90th percentile were tried first: the low one stayed at about 0.03°
  everywhere, so the range said "from 0°" in the middle of every move.)

Run from the repo root:  .venv/bin/python scripts/train_m3.py   (5 to 10 minutes: the search uses every core)
Writes:
  models/m3_comparison.csv             the comparison table: the baselines and the 5 algorithms
  data/m3_predictions.parquet          for the app: every row, as predicted by models that never saw its run
  models/shoulder_lift_m3.joblib       the chosen Pipeline, trained on all 45 runs. In git: the app loads it.
  models/shoulder_lift_m3_band.json    the range: the table of the errors, 9 groups, from all 45 runs. In git too.
  models/m3_model_info.json            the model card in numbers: the settings, the versions, the data, the
                                       ranges of the inputs (for the drift check of the app), the hashes of the files
Then run scripts/analyze_m3.py: what the model learned, how far it holds, monitoring and drift.
"""

import hashlib
import io
import json
import platform
import sys
import time
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # features.py is in the repo root, next to app.py
from features import FEATURES, JOINT, MOVING, Y, add_features, predict_band, predict_lag  # noqa: E402

CLEAN = ROOT / "data" / "dummy_arm_clean.parquet"
TABLE = ROOT / "models" / "m3_comparison.csv"
PREDICTIONS = ROOT / "data" / "m3_predictions.parquet"
MODEL = ROOT / "models" / f"{JOINT}_m3.joblib"
BAND = ROOT / "models" / f"{JOINT}_m3_band.json"
INFO = ROOT / "models" / "m3_model_info.json"

TREES = {"max_iter": 300, "early_stopping": False, "random_state": 0}  # always 300 rounds, and no randomness
# The five algorithms, from three families: a line, the nearest neighbours, and trees (one tree, a forest of trees
# that vote, and trees in boosting, each one fixing the errors of those before it: the three the lecturer named in
# meeting 8). Each is a Pipeline: first the scaler (fitted on the train runs only), then the model. Each has the same
# chance: a few settings to choose from.
ALGORITHMS = {
    "ridge": (
        "רגרסיה ליניארית (Ridge)",
        Pipeline([("scale", StandardScaler()), ("model", Ridge())]),
        {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
    ),
    "knn": (
        "השכנים הקרובים (KNN)",
        Pipeline([("scale", StandardScaler()), ("model", KNeighborsRegressor())]),
        {"model__n_neighbors": [5, 10, 20, 50]},
    ),
    "tree": (
        "עץ החלטה (Decision Tree)",
        Pipeline([("scale", StandardScaler()), ("model", DecisionTreeRegressor(random_state=0))]),
        {"model__min_samples_leaf": [5, 20, 50, 100]},
    ),
    "forest": (
        "יער אקראי (Random Forest)",
        # 100 trees, each on a bootstrap of the rows and half of the inputs at every split. One core each inside the
        # search, which already runs the settings side by side; the refits below use every core (same trees).
        Pipeline([("scale", StandardScaler()),
                  ("model", RandomForestRegressor(n_estimators=100, max_features=0.5, random_state=0, n_jobs=1))]),
        {"model__min_samples_leaf": [5, 20]},
    ),
    "hgb": (
        "עצים בבוסטינג (HistGradientBoosting)",
        Pipeline([("scale", StandardScaler()), ("model", HistGradientBoostingRegressor(**TREES))]),
        {"model__learning_rate": [0.05, 0.1, 0.2], "model__max_leaf_nodes": [31, 63, 127]},
    ),
}
BASELINES = {"mean": "קו הבסיס: הממוצע של y", "line": "קו ישר על מהירות הפקודה"}
SHORT = {"model__alpha": "alpha", "model__n_neighbors": "k", "model__learning_rate": "learning_rate",
         "model__max_leaf_nodes": "leaves", "model__min_samples_leaf": "min_leaf"}
FAST = {"forest": {"model__n_jobs": -1}}  # for a refit outside the search: every core, and exactly the same trees
TARGET = 0.8  # the range should hold 8 lags in 10 of the runs the model never saw
EDGES = [0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]  # degrees: the predictions in 9 groups by size, for the range
LEVELS = [round(0.80 + 0.01 * i, 2) for i in range(16)]  # the share of the errors the range may span: 80% to 95%


def clipped_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The KPI as the app computes it: the prediction is clipped at 0, because a lag is never negative."""
    return float(np.mean(np.abs(y_true - np.clip(y_pred, 0.0, None))))


SCORER = make_scorer(clipped_mae, greater_is_better=False)


def setting(params: dict) -> str:
    """A setting for people: {'model__n_neighbors': 20} -> 'k=20'."""
    return ", ".join(f"{SHORT[name]}={value:g}" for name, value in sorted(params.items()))


def metrics(y: np.ndarray, pred: np.ndarray, moving: np.ndarray) -> dict:
    """MAE on all the rows and while the shoulder moves (the KPI), and RMSE and R² on all the rows."""
    err = y - pred
    return {
        "mae_all": float(np.abs(err).mean()),
        "mae_moving": float(np.abs(err[moving]).mean()),
        "rmse_all": float(np.sqrt((err**2).mean())),
        "r2_all": float(1 - (err**2).sum() / ((y - y.mean()) ** 2).sum()),
    }


def search(key: str, X: pd.DataFrame, y: np.ndarray, groups: pd.Series, folds: int) -> GridSearchCV:
    """Try every setting of one algorithm with GroupKFold by run inside the rows given, and keep the scores."""
    _, pipeline, grid = ALGORITHMS[key]
    return GridSearchCV(pipeline, grid, cv=GroupKFold(n_splits=folds), scoring=SCORER, n_jobs=-1, refit=False).fit(
        X, y, groups=groups
    )


def band_from(errors: np.ndarray, pred: np.ndarray, level: float) -> dict:
    """The range from the errors (measured minus predicted) of some rows: in each group of predictions of a similar
    size, from the (1-level)/2 quantile of the errors to the (1+level)/2 one. As features.predict_band reads it."""
    group = np.searchsorted(EDGES, pred, side="right")
    counts = np.bincount(group, minlength=len(EDGES) + 1)
    assert counts.min() >= 200, f"too few predictions in a group of the range: {counts}"
    edge = (1 - level) / 2
    q = np.array([np.quantile(errors[group == g], [edge, 1 - edge]) for g in range(len(EDGES) + 1)])
    return {"edges": EDGES, "below": q[:, 0].tolist(), "above": q[:, 1].tolist(), "level": level,
            "rows": counts.tolist()}


def held_out(errors: np.ndarray, pred: np.ndarray, y: np.ndarray, fold_of: np.ndarray, folds, level: float) -> np.ndarray:
    """For the rows of the folds given: whether each lag fell in the range made from the errors of the other folds only."""
    rows = np.isin(fold_of, folds)
    inside = np.zeros(len(y), dtype=bool)
    for fold in folds:
        here, other = fold_of == fold, rows & (fold_of != fold)
        low, high = predict_band(band_from(errors[other], pred[other], level), pred[here])
        inside[here] = (low <= y[here]) & (y[here] <= high)
    return inside[rows]


def pick_level(errors: np.ndarray, pred: np.ndarray, y: np.ndarray, fold_of: np.ndarray, folds) -> float:
    """The smallest level whose range, made without each fold, held at least TARGET of the lags of that fold."""
    return next((level for level in LEVELS if held_out(errors, pred, y, fold_of, folds, level).mean() >= TARGET), LEVELS[-1])


def file_kb(model) -> float:
    """How big the model is as a joblib file, in KB (the app and the cloud have to load it)."""
    buffer = io.BytesIO()
    joblib.dump(model, buffer, compress=3)
    return len(buffer.getvalue()) / 1e3


def predict_ms(model, frame: pd.DataFrame) -> float:
    """Milliseconds to predict 1,000 cycles (33 seconds of the arm). The best of 5 tries."""
    rows = frame.iloc[:1000]
    times = []
    for _ in range(5):
        start = time.perf_counter()
        predict_lag(model, rows)
        times.append(time.perf_counter() - start)
    return min(times) * 1e3


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    started = time.perf_counter()
    df = add_features(pd.read_parquet(CLEAN))  # the same rows, in the same order, as in m2_eda.ipynb
    X, y, groups = df[FEATURES], df[Y].to_numpy(), df["run"]
    moving = (df[f"{JOINT}_speed"].abs() >= MOVING).to_numpy()
    speed = df[[f"{JOINT}_speed"]].abs()  # the one input of the straight line, as in the notebook
    print(f"{len(df):,} rows, {groups.nunique()} runs, {len(FEATURES)} inputs, the shoulder moves in {moving.mean():.0%} of rows")

    scores = {key: [] for key in [*BASELINES, *ALGORITHMS]}
    seen_scores = {key: [] for key in ALGORITHMS}
    picked = {key: [] for key in ALGORITHMS}
    out_of_fold = {key: np.zeros(len(df)) for key in scores}
    fold_of = np.zeros(len(df), dtype=int)
    for fold, (train, test) in enumerate(GroupKFold(n_splits=5).split(X, y, groups=groups), 1):
        fold_of[test] = fold
        guesses = {
            "mean": np.full(len(test), y[train].mean()),
            "line": LinearRegression().fit(speed.iloc[train], y[train]).predict(speed.iloc[test]),
        }
        for key, pred in guesses.items():
            out_of_fold[key][test] = pred
            scores[key].append(metrics(y[test], pred, moving[test]))
        for key, (_, pipeline, _) in ALGORITHMS.items():
            # The setting is chosen inside the train runs only (4 folds of them), then the model learns all of them.
            params = search(key, X.iloc[train], y[train], groups.iloc[train], folds=4).best_params_
            picked[key].append(params)
            model = clone(pipeline).set_params(**params, **FAST.get(key, {})).fit(X.iloc[train], y[train])
            pred = predict_lag(model, df.iloc[test])
            out_of_fold[key][test] = pred
            scores[key].append(metrics(y[test], pred, moving[test]))
            # The same model on the runs it was trained on: a large gap to the test runs means overfitting.
            seen_scores[key].append(metrics(y[train], predict_lag(model, df.iloc[train]), moving[train]))
            print(f"  fold {fold}: {key:5s} {setting(params):30s} MAE {scores[key][-1]['mae_all']:.3f}°", flush=True)
        print(f"  fold {fold} of 5 done: {groups.iloc[test].nunique()} runs tested ({time.perf_counter() - started:.0f} s)", flush=True)

    rows = {}
    for key, folds in scores.items():
        frame = pd.DataFrame(folds)
        rows[key] = {**frame.mean().to_dict(), "mae_all_sd": float(frame["mae_all"].std(ddof=1))}
        if key in ALGORITHMS:
            seen = pd.DataFrame(seen_scores[key]).mean()
            rows[key] |= {"train_mae_all": seen["mae_all"], "train_mae_moving": seen["mae_moving"]}
    table = pd.DataFrame(rows).T
    table.insert(0, "name", {**BASELINES, **{key: name for key, (name, _, _) in ALGORITHMS.items()}})
    table.insert(1, "kind", ["baseline"] * len(BASELINES) + ["algorithm"] * len(ALGORITHMS))

    # Each algorithm once more on all 45 runs: the setting chosen by 5 folds over all of them, then one model on all.
    final, tried = {}, {}
    for key, (_, pipeline, _) in ALGORITHMS.items():
        found = search(key, X, y, groups, folds=5)
        params = found.best_params_
        tried[key] = [
            {"setting": setting(p), "mae": float(-s)}
            for p, s in zip(found.cv_results_["params"], found.cv_results_["mean_test_score"])
        ]
        start = time.perf_counter()
        final[key] = clone(pipeline).set_params(**params, **FAST.get(key, {})).fit(X, y)
        table.loc[key, "fit_seconds"] = time.perf_counter() - start
        table.loc[key, "setting"] = setting(params)
        table.loc[key, "folds_same_setting"] = sum(p == params for p in picked[key])
        table.loc[key, "predict_ms_1000"] = predict_ms(final[key], df)
        table.loc[key, "file_kb"] = file_kb(final[key])
        print(f"  final {key}: {setting(params)}", flush=True)

    # The choice, by the KPI.
    algorithms = table[table["kind"] == "algorithm"]
    chosen = str(pd.to_numeric(algorithms["mae_all"]).idxmin())
    line = table.loc["line"]
    assert table.loc[chosen, "mae_all"] < line["mae_all"], "the chosen model does not beat the straight line"
    assert table.loc[chosen, "mae_moving"] < line["mae_moving"], "the chosen model does not beat the straight line while moving"
    table["chosen"] = table.index == chosen

    # The range around the chosen model's prediction, from its errors on the runs it never saw. Graded honestly, like
    # the setting of a model: the rows of each fold get a range made without them, of a level chosen without them.
    pred = out_of_fold[chosen]
    errors = y - pred
    folds = list(range(1, 6))
    honest = {"low": np.zeros(len(df)), "high": np.zeros(len(df))}
    levels = []
    for fold in folds:
        others = [f for f in folds if f != fold]
        levels.append(pick_level(errors, pred, y, fold_of, others))
        here, other = fold_of == fold, fold_of != fold
        honest["low"][here], honest["high"][here] = predict_band(band_from(errors[other], pred[other], levels[-1]), pred[here])
    level = pick_level(errors, pred, y, fold_of, folds)  # for the saved range: chosen over all five folds
    band = band_from(errors, pred, level)

    def held(b: dict) -> dict:
        inside = (b["low"] <= y) & (y <= b["high"])
        return {"all": float(inside.mean()), "moving": float(inside[moving].mean()), "still": float(inside[~moving].mean()),
                "width_moving": float((b["high"] - b["low"])[moving].mean()), "width_still": float((b["high"] - b["low"])[~moving].mean()),
                "by_fold": [float(inside[fold_of == fold].mean()) for fold in folds]}

    plain = held_out(errors, pred, y, fold_of, folds, TARGET)  # the middle 80% of the errors, as is
    coverage = {**held(honest), "levels_by_fold": levels, "plain_level": TARGET, "plain_all": float(plain.mean())}

    pd.set_option("display.width", 250)
    shown = ["setting", "folds_same_setting", "mae_all", "mae_all_sd", "mae_moving", "rmse_all", "r2_all", "train_mae_all"]
    print("\nMAE in degrees, the average of the 5 folds (train_ = the same models on the runs they were trained on):")
    print(table[shown].to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nchosen: {chosen} ({table.loc[chosen, 'name']}), {table.loc[chosen, 'setting']}")
    print(f"the range: the middle {TARGET:.0%} of the errors held {coverage['plain_all']:.1%} of the lags of runs never "
          f"seen, so the level is chosen (in each fold without it: {', '.join(f'{v:.0%}' for v in levels)}; saved: "
          f"{level:.0%}). Honestly: {coverage['all']:.1%} held ({coverage['moving']:.1%} moving, {coverage['still']:.1%} "
          f"still), {coverage['width_moving']:.2f}° wide while moving, {coverage['width_still']:.2f}° still")

    TABLE.parent.mkdir(exist_ok=True)
    order = ["name", "kind", "setting", "folds_same_setting", "mae_all", "mae_all_sd", "mae_moving", "rmse_all", "r2_all",
             "train_mae_all", "train_mae_moving", "fit_seconds", "predict_ms_1000", "file_kb", "chosen"]
    table[order].rename_axis("key").reset_index().round(4).to_csv(TABLE, index=False)
    print(f"saved {TABLE.relative_to(ROOT)}")

    kept = df[["run", "source", "test", "t", f"{JOINT}_cmd", f"{JOINT}_pos", f"{JOINT}_speed"]].rename(
        columns={f"{JOINT}_cmd": "command", f"{JOINT}_pos": "position", f"{JOINT}_speed": "speed"})
    kept["lag"] = y
    kept["moving"] = moving
    for key, pred in out_of_fold.items():
        kept[f"pred_{key}"] = pred
    kept["band_low"], kept["band_high"] = honest["low"], honest["high"]
    floats = kept.select_dtypes("float").columns.drop("t")
    kept[floats] = kept[floats].astype("float32")
    kept[["source", "test"]] = kept[["source", "test"]].astype(str)
    kept.to_parquet(PREDICTIONS, index=False)
    print(f"saved {PREDICTIONS.relative_to(ROOT)} ({PREDICTIONS.stat().st_size / 1e3:.0f} KB)")

    joblib.dump(final[chosen], MODEL, compress=3)
    BAND.write_text(json.dumps(band, indent=1) + "\n", encoding="utf-8")
    print(f"saved {MODEL.relative_to(ROOT)} ({MODEL.stat().st_size / 1e3:.0f} KB) and {BAND.relative_to(ROOT)} "
          f"({BAND.stat().st_size / 1e3:.0f} KB), trained on all {groups.nunique()} runs")

    values = df[FEATURES]
    # A fixed check for wherever the model runs (here, the web, the cloud): 40 cycles of the data, 20 with the shoulder
    # moving and 20 still, and what the saved model predicts for them. The app predicts them again when it runs, so a
    # model file that loads but predicts differently (another scikit-learn, say) is caught, not only a changed file.
    rng = np.random.default_rng(0)
    check_rows = np.sort(np.r_[rng.choice(np.flatnonzero(moving), 20, replace=False),
                               rng.choice(np.flatnonzero(~moving), 20, replace=False)])
    check = {"inputs": values.iloc[check_rows].to_numpy().tolist(),
             "lag": predict_lag(joblib.load(MODEL), df.iloc[check_rows]).tolist()}
    info = {
        "target": Y,
        "unit": "degrees",
        "features": FEATURES,
        "chosen": chosen,
        "algorithm": type(final[chosen][-1]).__name__,
        "setting": table.loc[chosen, "setting"],
        "settings_tried": tried,
        "metrics": {key: float(table.loc[chosen, key]) for key in ["mae_all", "mae_all_sd", "mae_moving", "rmse_all", "r2_all", "train_mae_all"]},
        "band": {"target": TARGET, "level": level, **coverage},
        "data": {"file": str(CLEAN.relative_to(ROOT)), "sha256": sha256(CLEAN), "rows": len(df),
                 "runs": int(groups.nunique()), "moving_share": float(moving.mean())},
        "split": "GroupKFold(5) by run; the setting chosen by GroupKFold(4) inside the train runs of each fold",
        # What the model saw, for the drift check of the app: the smallest and largest value of each input, and the
        # 0.5th and 99.5th percentiles (a value past them is rare in the data).
        "input_ranges": {f: [float(values[f].min()), float(values[f].quantile(0.005)), float(values[f].quantile(0.995)),
                             float(values[f].max())] for f in FEATURES},
        "files": {path.name: {"sha256": sha256(path), "kb": round(path.stat().st_size / 1e3, 1)} for path in (MODEL, BAND)},
        "check": check,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "joblib": joblib.__version__},
        "trained_on": date.today().isoformat(),
        "train_seconds": round(time.perf_counter() - started),
    }
    INFO.write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"saved {INFO.relative_to(ROOT)} ({time.perf_counter() - started:.0f} s in all)")


if __name__ == "__main__":
    main()
