"""Write docs/: the M3 hand-in page, the main one. Version 1 (scripts/m3_page.py), the short first page, is kept
at docs/v1/index.html, and the footer here links to it.

The same four things the brief asks for (the slide of 16.12), each done more fully, and then more:
  1. the five models against the baseline and the simple rule, in one table on the test, with both errors
     (under- and over-prediction), MAE and RMSE, a 95% range for every MAE by runs, all rows or only while moving
  2. the choice and why, in the operator's own words, and under them only facts: the close call with the forest, the
     code's rule, which error is costlier (a slider), and the numbers of four ways to get a number too good to be true
  3. the same 30 random rows of the test as version 1 (seed 23), whether the model was right in each (an error of at
     most 0.5 deg), and a button that draws 30 others in the browser
  4. the 30 against the whole test and one row the model got wrong, in the operator's own words, and the numbers
     behind them: 10,000 draws, where the spread comes from, and how many rows the number needs
  and, beyond the brief: where the model errs, one run moment by moment, the model itself running in the page
  (300 trees in a small file, checked against Python), the test on the future (24 runs after training, all five
  models), what the model learned, and how to reproduce every number.

Every number is computed here from files the scripts wrote, none typed by hand:
  data/m3_predictions.parquet, models/m3_comparison.csv  (scripts/train_m3.py)
  models/m3_analysis.json                                (scripts/analyze_m3.py)
  models/m3_new_runs.json                                (scripts/check_new_runs.py)
  models/m3_extra.json                                   (scripts/m3_extra.py)
  models/shoulder_lift_m3.joblib, models/m3_model_info.json, models/shoulder_lift_m3_band.json
  data/dummy_arm_clean.parquet                           (the usual pose of the arm, for the planned move)
It also rewrites version 1 (docs/v1/index.html, by scripts/m3_page.py), which shows the same words: so the one
command in docs/m3/my_words.md keeps both pages up to date.
It writes three files: docs/index.html, and two it loads only when asked: docs/rows.bin (every row of the test,
for the draws and the run view) and docs/model.bin (the chosen model's trees, for the model in the page).
The style and the code of the page are in scripts/m3_page_v2.css and scripts/m3_page_v2.js, put inside the page,
and so is its typeface (the two font files in scripts/m3_fonts/): the page asks no other server for anything.

The words in parts 2 and 4 are the operator's: the brief says the students write the choice and the explanation.
They are read as written from docs/m3/my_words.md (read_words), and a part not written yet shows as a marked place.

Run from the repo root:  .venv/bin/python scripts/m3_page_v2.py        (a few seconds)
tests/test_m3_page_v2.py checks that the three files are what this script writes now, and that model.bin predicts
exactly like the saved model.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import json
import re
import struct
import sys
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # features.py is in the repo root
from features import CYCLE, FEATURES, JOINT, JOINTS, MOVES, MOVING, UPRIGHT, Y  # noqa: E402

OUT_DIR = ROOT / "docs"  # the main hand-in page; version 1 is kept at docs/v1/
PAGE = OUT_DIR / "index.html"
ROWS_BIN = OUT_DIR / "rows.bin"
MODEL_BIN = OUT_DIR / "model.bin"
CSS_FILE = ROOT / "scripts" / "m3_page_v2.css"
JS_FILE = ROOT / "scripts" / "m3_page_v2.js"
FONT_DIR = ROOT / "scripts" / "m3_fonts"
FONT_FACES = [  # the page's typeface, Noto Sans Hebrew (scripts/m3_fonts/README.md): each file, and the characters it holds
    ("NotoSansHebrew-hebrew.woff2", "U+0307-0308, U+0590-05FF, U+200C-2010, U+20AA, U+25CC, U+FB1D-FB4F"),
    ("NotoSansHebrew-latin.woff2", "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, "
                                   "U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD"),
]

PREDICTIONS = ROOT / "data" / "m3_predictions.parquet"
CLEAN = ROOT / "data" / "dummy_arm_clean.parquet"
COMPARISON = ROOT / "models" / "m3_comparison.csv"
ANALYSIS = ROOT / "models" / "m3_analysis.json"
AFTER = ROOT / "models" / "m3_new_runs.json"
EXTRA = ROOT / "models" / "m3_extra.json"
INFO = ROOT / "models" / "m3_model_info.json"
BAND = ROOT / "models" / f"{JOINT}_m3_band.json"
MODEL = ROOT / "models" / f"{JOINT}_m3.joblib"

ROWS = 30  # the brief: 30 random rows of the test
SEED_ROWS = 23  # the same 30 rows as version 1: fixed once, before the rows were looked at
DRAWS = 10_000  # other draws of 30 rows, for the spread (as version 1)
SEED_DRAWS = 0
SEED_STRATA = 1  # draws that keep the share of moving rows of the whole test
BOOT = 2_000  # bootstrap draws of the 45 runs, for the 95% range of each MAE
SEED_BOOT = 0
WRONG_BY = 0.5  # degrees: the default line for "an error" (as in baseline.md and version 1)
LINES = (0.25, 0.5, 1.0)  # the lines a reader can pick for the two errors
FUNNEL = (10, 30, 100, 300, 1_000, 3_000, 10_000)  # rows in a draw, for "how many rows does the number need"
FUNNEL_DRAWS = 2_000
RATIOS = np.geomspace(0.1, 10.0, 41)  # how much costlier an under-prediction is than an over-prediction
FEW_ABOVE = 30  # deg/s: as in app.py, only ~1% of the shoulder's moves were faster
TOP = 0.01  # the largest 1% of the errors
HERO_SECONDS = 10.0  # the stretch of one run drawn at the top of the page

REPO = "https://github.com/Ariel-Vibe-Algorithm/dummy-arm-watch"
APP = "https://dummy-arm-watch.vercel.app/app/"
CARD = f"{REPO}/blob/main/docs/m3/model_card.md"
BASELINE_MD = f"{REPO}/blob/main/baseline.md"
NOTEBOOK = f"{REPO}/blob/main/m3_models.ipynb"
# What each of the two errors does to Dummy: under the table of part 1, and next to the decision in part 2.
UNDER_COSTS = ("הזרוע מאחור יותר ממה שציפינו, ועלולה לפגוע במשהו בלי שמישהו מצפה לזה. גם ההתראה עלולה לקפוץ סתם, "
               "כי היא קופצת כשהפיגור גדול בהרבה מהחזוי.")
OVER_COSTS = "מאטים בלי צורך, וההתראה עלולה לפספס תקיעה קטנה."
TURN_WINDOW = 1.0  # seconds: how far back to count the turns of the shoulder's command (turns)
# The operator's own words in parts 2 and 4 (the brief: "the choice and the explanation, you write them"), read as written.
WORDS = ROOT / "docs" / "m3" / "my_words.md"
WORDS_PARTS = {"choice": "הבחירה", "explain": "30 השורות מול כל ה-test", "wrong": "השורה שהמודל טעה בה"}  # part: its heading
WORDS_WAIT = {  # what the page says in a part that is not written yet
    "choice": "כאן איתן כותב איזה מודל הוא מגיש, ולמה.",
    "explain": "כאן איתן כותב כמה קרובה הטעות על 30 השורות לטעות על כל ה-test, ולמה.",
    "wrong": "כאן איתן כותב על השורה הזו: למה לדעתו המודל טעה בה.",
}

KEYS = ["mean", "line", "ridge", "knn", "tree", "forest", "hgb"]
SHORT = {  # the names in the table
    "mean": "ה-baseline: תמיד הממוצע",
    "line": "הכלל הפשוט: קו ישר על מהירות הפקודה",
    "ridge": "רגרסיה ליניארית (Ridge)",
    "knn": "השכנים הקרובים (KNN)",
    "tree": "עץ החלטה (Decision Tree)",
    "forest": "יער אקראי (Random Forest)",
    "hgb": "עצים בבוסטינג (HistGradientBoosting)",
}
TINY = {  # the names on the charts
    "mean": "ה-baseline", "line": "הכלל הפשוט", "ridge": "Ridge", "knn": "KNN", "tree": "עץ החלטה",
    "forest": "יער אקראי", "hgb": "בוסטינג",
}
JOINT_NAMES = {"shoulder_pan": "הבסיס", "shoulder_lift": "הכתף", "elbow_flex": "המרפק", "wrist_flex": "כיפוף פרק היד",
               "wrist_roll": "סיבוב פרק היד", "gripper": "הצבת"}


# ---------------------------------------------------------------------------------------------- small helpers


def deg(x: float, places: int = 3) -> str:
    """Degrees, kept as one piece inside a Hebrew line: after a Latin word a bare number joins the word and is read
    before it ("ה-baseline 0.494°" came out as "0.494° baseline"), and a minus would jump to the other side."""
    return iso(f"{x:.{places}f}°".replace("-", "−"))


def signed(x: float, places: int = 3) -> str:
    """A difference with its sign: +0.012° or −0.017°, always kept whole."""
    return f'<bdi dir="ltr">{f"{x:+.{places}f}°".replace("-", "−")}</bdi>'


def pct(x: float, places: int = 1) -> str:
    return f"{100 * x:.{places}f}%"


def times(a: float, b: float) -> str:
    """'פי 7.0': how many times a is larger than b, with one decimal under 10."""
    r = a / b
    return f"{r:.1f}" if r < 10 else f"{r:.0f}"


def how_many(count: int, one: str, many: str) -> str:
    """A count before a noun, in Hebrew: one is singular and comes after the noun ("הערכת יתר אחת"); any other count
    comes first, with the plural ("0 הערכות יתר", "2 הערכות יתר")."""
    return one if count == 1 else f"{count} {many}"


def and_(text: str) -> str:
    """'and' before a word or a number: "והערכת יתר אחת", "ו-2 הערכות יתר"."""
    return ("ו-" if text[:1].isdigit() else "ו") + text


def ltr(text: str) -> str:
    """Latin inside a Hebrew line (a run name, a file name): kept left to right."""
    return f'<bdi dir="ltr">{escape(text)}</bdi>'


def iso(text: str) -> str:
    """Plain text kept left to right inside a Hebrew line (a tooltip): 20°/s, not s/20°."""
    return f"\u2066{text}\u2069"


def code(text: str) -> str:
    return f'<code dir="ltr">{escape(text)}</code>'


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_name(feature: str) -> str:
    """An input for people, as app.py names it: shoulder_lift_move6_abs -> 'כמה הכתף זזה ב-6 מחזורים (בלי כיוון)'."""
    joint = next(j for j in JOINTS if feature.startswith(f"{j}_"))
    what = feature.removeprefix(f"{joint}_")
    plain = what.removesuffix("_abs")
    if plain.startswith("move"):
        text = f"כמה הכתף זזה ב-{plain.removeprefix('move')} מחזורים"
    elif plain == "cmd":
        text = "הפתיחה של הצבת" if joint == "gripper" else f"הזווית של {JOINT_NAMES[joint]}"
    else:
        text = f"המהירות של {JOINT_NAMES[joint]}"
    return text + (" (בלי כיוון)" if what.endswith("_abs") else "")


# ---------------------------------------------------------------------------------------------- the numbers


def metrics(err: np.ndarray, y: np.ndarray) -> dict:
    """err = predicted - measured (+ said more than was, - said less)."""
    a = np.abs(err)
    return {
        "mae": float(a.mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "med": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
        "bias": float(err.mean()),
        "r2": float(1 - (err**2).sum() / ((y - y.mean()) ** 2).sum()),
        "under": {f"{t:g}": float((err < -t).mean()) for t in LINES},
        "over": {f"{t:g}": float((err > t).mean()) for t in LINES},
        "U": float(np.where(err < 0, -err, 0.0).mean()),  # the mean size of the under-predictions, over all rows
        "O": float(np.where(err > 0, err, 0.0).mean()),
    }


def turns(t: np.ndarray, speed: np.ndarray, window: float = TURN_WINDOW) -> np.ndarray:
    """For one run in time order: how many times the shoulder's command turned round (from up to down, or back) in the
    last `window` seconds, cycle by cycle. A cycle that hardly moves (below MOVING) has no direction, and is skipped."""
    out = np.zeros(len(t), dtype=int)
    moves = np.flatnonzero(np.abs(speed) >= MOVING)
    if len(moves) == 0:
        return out
    turned = np.r_[0, np.cumsum(np.diff(np.sign(speed[moves])) != 0)]  # the turns up to each moving cycle
    first = np.searchsorted(moves, np.searchsorted(t, t - window))  # the first moving cycle inside the window
    last = np.searchsorted(moves, np.arange(len(t)), side="right") - 1  # and the last one, up to this cycle
    seen = last >= first
    out[seen] = turned[last[seen]] - turned[first[seen]]
    return out


def run_bootstrap(a: np.ndarray, run_of: np.ndarray, rows: np.ndarray, picks: np.ndarray) -> tuple[float, float]:
    """A 95% range for the MAE over the rows given, drawing whole runs (a run is the independent example, not a row)."""
    n_runs = picks.shape[1]
    sums = np.bincount(run_of[rows], weights=a[rows], minlength=n_runs)
    counts = np.bincount(run_of[rows], minlength=n_runs).astype(float)
    weights = np.stack([np.bincount(p, minlength=n_runs) for p in picks])
    draws = (weights @ sums) / (weights @ counts)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def numbers() -> dict:
    pred = pd.read_parquet(PREDICTIONS)
    table = pd.read_csv(COMPARISON).set_index("key")
    analysis, after, extra, info, band = load(ANALYSIS), load(AFTER), load(EXTRA), load(INFO), load(BAND)
    assert list(table.index) == KEYS, list(table.index)
    chosen = str(table.index[table["chosen"].astype(bool)][0])
    lag = pred["lag"].to_numpy(float)
    moving = pred["moving"].to_numpy(bool)
    runs = pred["run"].astype(str).to_numpy()
    n = len(pred)

    # Each run's rows are together, in time order (the clean data's order): rows.bin and the run view rely on it.
    order = list(pd.unique(runs))
    starts = np.r_[0, np.flatnonzero(runs[1:] != runs[:-1]) + 1]
    assert len(starts) == len(order), "a run's rows are not together"
    names, run_of = np.unique(runs, return_inverse=True)  # sorted names: the order of the bootstrap in analyze_m3.py

    err = {key: pred[f"pred_{key}"].to_numpy(float) - lag for key in KEYS}
    picks = np.random.default_rng(SEED_BOOT).integers(0, len(names), size=(BOOT, len(names)))
    win = {w["other"]: w for w in analysis["win"]}
    models = {}
    for key in KEYS:
        row = table.loc[key]
        entry = {
            "key": key, "name": SHORT[key], "tiny": TINY[key], "kind": str(row["kind"]), "chosen": key == chosen,
            "setting": "" if row["kind"] == "baseline" else str(row["setting"]),
            "all": metrics(err[key], lag), "moving": metrics(err[key][moving], lag[moving]),
        }
        for scope, rows in (("all", np.ones(n, bool)), ("moving", moving)):
            entry[scope]["low"], entry[scope]["high"] = run_bootstrap(np.abs(err[key]), run_of, rows, picks)
            if key in win:
                w = win[key]
                entry[scope] |= {"diff": -w[f"diff_{scope}"], "diff_low": -w[f"high_{scope}"], "diff_high": -w[f"low_{scope}"]}
        if key in win:
            entry["wins"] = int(win[key]["wins"])  # in how many of the 45 runs the chosen model erred less than this one
        if row["kind"] != "baseline":
            entry |= {"file_kb": float(row["file_kb"]), "predict_ms": float(row["predict_ms_1000"]),
                      "train_mae": float(row["train_mae_all"]), "fold_mae": float(row["mae_all"]),
                      "fold_mae_moving": float(row["mae_moving"])}
        else:
            entry |= {"fold_mae": float(row["mae_all"]), "fold_mae_moving": float(row["mae_moving"])}
        models[key] = entry

    # Which error is costlier? A score like MAE in which an under-prediction weighs `ratio` times an over-prediction,
    # scaled so that at 1:1 it is exactly the MAE.
    cost = {key: [(r * models[key]["all"]["U"] + models[key]["all"]["O"]) / ((r + 1) / 2) for r in RATIOS] for key in KEYS}
    algorithms = [k for k in KEYS if table.loc[k, "kind"] != "baseline"]
    best_at = [min(algorithms, key=lambda k, i=i: cost[k][i]) for i in range(len(RATIOS))]

    # The 30 rows of version 1, and the 10,000 other draws of 30.
    absolute = {key: np.abs(err[key]) for key in KEYS}
    pick = np.sort(np.random.default_rng(SEED_ROWS).choice(n, ROWS, replace=False))
    draws = np.random.default_rng(SEED_DRAWS).integers(0, n, size=(DRAWS, ROWS))
    spread = absolute[chosen][draws].mean(axis=1)
    k_moving = round(ROWS * moving.mean())
    rng = np.random.default_rng(SEED_STRATA)
    in_moving, in_still = np.flatnonzero(moving), np.flatnonzero(~moving)
    strata = (absolute[chosen][in_moving[rng.integers(0, len(in_moving), (DRAWS, k_moving))]].sum(axis=1)
              + absolute[chosen][in_still[rng.integers(0, len(in_still), (DRAWS, ROWS - k_moving))]].sum(axis=1)) / ROWS
    funnel = []
    for size in FUNNEL:
        if size == ROWS:
            means = spread
        else:
            r = np.random.default_rng(size)
            means = np.concatenate([absolute[chosen][r.integers(0, n, (200, size))].mean(axis=1)
                                    for _ in range(FUNNEL_DRAWS // 200)])
        funnel.append({"rows": size, "low": float(np.percentile(means, 2.5)), "mid": float(np.median(means)),
                       "high": float(np.percentile(means, 97.5)), "draws": int(len(means))})
    a = absolute[chosen]
    biggest = np.sort(a)[::-1]
    top_rows = int(round(n * TOP))
    top_index = np.argsort(a)[::-1][:top_rows]
    sd = float(a.std())

    sample = pred.iloc[pick].copy()
    sample["said"] = sample[f"pred_{chosen}"]
    sample["err"] = (sample["said"] - sample["lag"]).abs()
    worst = sample.loc[sample["err"].idxmax()]

    # The runs: their folds (the folds of train_m3.py), labels and errors.
    fold_of_row = np.zeros(n, dtype=int)
    for fold, (_, test) in enumerate(GroupKFold(n_splits=5).split(pred, lag, groups=pred["run"]), 1):
        fold_of_row[test] = fold
    tests = pred.groupby("run", sort=False)["test"].first()
    run_list = []
    for i, name in enumerate(order):
        lo = int(starts[i])
        hi = int(starts[i + 1]) if i + 1 < len(starts) else n
        test = str(tests[name])
        run_list.append({
            "name": name, "test": test, "label": name if test == "show" else f"{name} · {test}",
            "source": str(pred["source"].iloc[lo]), "start": lo, "rows": hi - lo, "fold": int(fold_of_row[lo]),
            "mean_pred": float(pred["pred_mean"].iloc[lo]),
            **{f"mae_{key}": float(absolute[key][lo:hi].mean()) for key in ("mean", "line", chosen)},
            "seconds": float(pred["t"].iloc[hi - 1] - pred["t"].iloc[lo]),
        })

    # The wrong row: how many moves like it had its model seen? It learned from the runs of the other four folds.
    turned = np.concatenate([turns(g["t"].to_numpy(), g["speed"].to_numpy()) for _, g in pred.groupby("run", sort=False)])
    at = int(np.flatnonzero(pred.index == worst.name)[0])
    learned = fold_of_row != fold_of_row[at]
    as_fast = learned & (pred["speed"].abs().to_numpy() >= round(abs(worst["speed"])))  # the speed as the page shows it
    like_worst = {
        "learned": int(learned.sum()), "speed": round(abs(worst["speed"])), "as_fast": int(as_fast.sum()),
        "as_fast_runs": [r["label"] for r in run_list if as_fast[r["start"]:r["start"] + r["rows"]].any()],
        "turns": int(turned[at]), "turns_learned": int(turned[learned].max()),
    }

    clean = pd.read_parquet(CLEAN)
    speed = clean[f"{JOINT}_speed"].abs()
    model = joblib.load(MODEL)

    return {
        "n": n, "runs": len(order), "moving_share": float(moving.mean()), "chosen": chosen, "table": table,
        "models": models, "algorithms": algorithms, "cost": cost, "best_at": best_at,
        "pick": pick, "sample": sample, "worst": worst, "worst_share": float(worst["err"] / sample["err"].sum()),
        "sample_mae": {key: float(absolute[key][pick].mean()) for key in KEYS},
        "sample_moving": int(sample["moving"].sum()),
        "sample_right": int((sample["err"] <= WRONG_BY).sum()),  # "right": an error of at most WRONG_BY
        "right_all": float((absolute[chosen] <= WRONG_BY).mean()),
        "worst_pos": int(list(sample.index).index(worst.name)) + 1,  # its number in the table of part 3
        "like_worst": like_worst,
        "sample_under": int(((sample["said"] - sample["lag"]) < -WRONG_BY).sum()),
        "sample_over": int(((sample["said"] - sample["lag"]) > WRONG_BY).sum()),
        "spread": spread, "spread_low": float(np.percentile(spread, 2.5)), "spread_high": float(np.percentile(spread, 97.5)),
        "spread_median": float(np.median(spread)),
        "below_all": float((spread < models[chosen]["all"]["mae"]).mean()),
        "beats_mean": float((spread < absolute["mean"][draws].mean(axis=1)).mean()),
        "beats_line": float((spread < absolute["line"][draws].mean(axis=1)).mean()),
        "strata_k": k_moving, "strata_low": float(np.percentile(strata, 2.5)), "strata_high": float(np.percentile(strata, 97.5)),
        "funnel": funnel, "sd": sd, "rows_for_10": int(np.ceil((1.96 * sd / (0.1 * a.mean())) ** 2)),
        "median_err": float(np.median(a)),
        "top_rows": top_rows, "top_min": float(biggest[top_rows - 1]),
        "top_share": float(biggest[:top_rows].sum() / a.sum()),
        "top5_share": float(biggest[: int(round(n * 0.05))].sum() / a.sum()),
        "top_moving": float(moving[top_index].mean()),
        "top_in_30": float(1 - (1 - TOP) ** ROWS),
        "run_list": run_list, "fold_of_row": fold_of_row,
        "pred": pred, "absolute": absolute,
        "analysis": analysis, "after": after, "extra": extra, "info": info, "band": band, "model": model,
        "rest": clean[[f"{j}_cmd" for j in JOINTS]].median().to_numpy().tolist(),
        "low": float(clean[f"{JOINT}_cmd"].min()), "high": float(clean[f"{JOINT}_cmd"].max()),
        "top_speed": float(speed.max()), "few": float((speed[speed >= 1] > FEW_ABOVE).mean()),
    }


# ---------------------------------------------------------------------------------------------- the two data files


def model_bytes(model) -> bytes:
    """The chosen Pipeline as the page runs it: the scaler, then the trees of the boosting, node by node.

    b"HGB1", uint32 trees, uint32 inputs, float64 start value, float64 mean[inputs], float64 scale[inputs], then for
    every tree: uint32 nodes, and per node: int8 input (-1 = a leaf), uint8 0, uint16 left, uint16 right, float64
    threshold (or the leaf's value). Little-endian. A row goes left when its scaled input <= the threshold, as in
    scikit-learn; the prediction is the start value plus every tree's leaf, added in order, clipped at 0."""
    scaler, boost = model[0], model[-1]
    assert type(boost).__name__ == "HistGradientBoostingRegressor" and boost.n_trees_per_iteration_ == 1
    out = [b"HGB1", struct.pack("<II", len(boost._predictors), len(FEATURES)),
           struct.pack("<d", float(np.ravel(boost._baseline_prediction)[0])),
           np.asarray(scaler.mean_, "<f8").tobytes(), np.asarray(scaler.scale_, "<f8").tobytes()]
    for (tree,) in boost._predictors:
        nodes = tree.nodes
        assert not nodes["is_categorical"].any() and len(nodes) < 65_536
        record = np.zeros(len(nodes), dtype=[("f", "i1"), ("pad", "u1"), ("l", "<u2"), ("r", "<u2"), ("v", "<f8")])
        leaf = nodes["is_leaf"].astype(bool)
        record["f"] = np.where(leaf, -1, nodes["feature_idx"])
        record["l"], record["r"] = np.where(leaf, 0, nodes["left"]), np.where(leaf, 0, nodes["right"])
        record["v"] = np.where(leaf, nodes["value"], nodes["num_threshold"])
        out += [struct.pack("<I", len(nodes)), record.tobytes()]
    return b"".join(out)


def read_model(blob: bytes) -> dict:
    """model.bin back into arrays (for the test, and as a written-down copy of what the page's code does)."""
    assert blob[:4] == b"HGB1"
    trees, inputs = struct.unpack_from("<II", blob, 4)
    (start,) = struct.unpack_from("<d", blob, 12)
    mean = np.frombuffer(blob, "<f8", inputs, 20)
    scale = np.frombuffer(blob, "<f8", inputs, 20 + 8 * inputs)
    at, nodes = 20 + 16 * inputs, []
    kind = np.dtype([("f", "i1"), ("pad", "u1"), ("l", "<u2"), ("r", "<u2"), ("v", "<f8")])
    for _ in range(trees):
        (count,) = struct.unpack_from("<I", blob, at)
        nodes.append(np.frombuffer(blob, kind, count, at + 4))
        at += 4 + count * kind.itemsize
    assert at == len(blob)
    return {"start": start, "mean": mean, "scale": scale, "trees": nodes}


def walk(model: dict, rows: np.ndarray) -> np.ndarray:
    """The page's prediction, written in Python: scale, walk every tree, add the leaves in order, clip at 0."""
    x = (np.asarray(rows, dtype=float) - model["mean"]) / model["scale"]
    out = np.full(len(x), model["start"])
    for tree in model["trees"]:
        node = np.zeros(len(x), dtype=int)
        while True:
            feature = tree["f"][node]
            inner = feature >= 0
            if not inner.any():
                break
            go_left = x[np.arange(len(x)), np.where(inner, feature, 0)] <= tree["v"][node]
            node = np.where(inner, np.where(go_left, tree["l"][node], tree["r"][node]), node)
        out += tree["v"][node]
    return np.clip(out, 0.0, None)


ROW_COLUMNS = (  # rows.bin, column after column, every row of the test in the order of the predictions file
    ("t", "<u2", 100.0),  # the run's clock, 0.01 s (the longest run ends at 617.9 s)
    ("command", "<i2", 100.0),  # the shoulder's command, 0.01 degree
    ("speed", "<i2", 10.0),  # its speed, 0.1 degree a second
    ("lag", "<u2", 1000.0),  # what was: 0.001 degree
    ("model", "<u2", 1000.0),  # what the chosen model said
    ("line", "<u2", 1000.0),  # what the simple rule said
)


def rows_bytes(n: dict) -> bytes:
    """b"ROW1", uint32 rows, then each column of ROW_COLUMNS as whole numbers (value x scale, rounded), then one byte
    a row: 1 if the shoulder moved. The page divides back; the baseline's guess is one number per run (in the page)."""
    pred, chosen = n["pred"], n["chosen"]
    values = {"t": pred["t"], "command": pred["command"], "speed": pred["speed"], "lag": pred["lag"],
              "model": pred[f"pred_{chosen}"], "line": pred["pred_line"]}
    out = [b"ROW1", struct.pack("<I", n["n"])]
    for name, kind, scale in ROW_COLUMNS:
        whole = np.round(values[name].to_numpy(float) * scale)
        info = np.iinfo(np.dtype(kind))
        assert whole.min() >= info.min and whole.max() <= info.max, name
        out.append(whole.astype(kind).tobytes())
    out.append(pred["moving"].to_numpy(bool).astype("u1").tobytes())
    return b"".join(out)


# ---------------------------------------------------------------------------------------------- charts (SVG)


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    span = hi - lo
    raw = span / count
    mag = 10 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if span / (m * mag) <= count)
    first = np.floor(lo / step + 1e-9) * step
    last = np.ceil(hi / step - 1e-9) * step  # the top tick covers hi, so no line leaves the chart
    return [round(float(v), 10) + 0.0 for v in np.arange(first, last + step / 2, step)]  # + 0.0: no "-0"


def tick_text(v: float, step: float, unit: str = "°") -> str:
    places = 0 if step >= 1 else (1 if step >= 0.1 else (2 if step >= 0.01 else 3))
    return f"{v:.{places}f}{unit}"


def t(x: float, y: float, s: str, cls: str = "tick", anchor: str = "middle", rtl: bool = False) -> str:
    d = ' direction="rtl"' if rtl else ""
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{d}>{escape(s)}</text>'


def spread(ys: list[float], gap: float = 14.0) -> list[float]:
    """Heights of labels at the end of lines, moved apart so no two are closer than gap (a lower label moves down)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return out


def tip(text: str) -> str:
    return f' tabindex="0" data-tip="{escape(text)}" aria-label="{escape(text)}"'


def column(x: float, w: float, top: float, bottom: float, r: float = 4.0) -> str:
    """A bar from the baseline at `bottom` up to `top`: a rounded data end, square at the baseline."""
    r = max(0.0, min(r, w / 2, bottom - top))
    return (f"M{x:.1f},{bottom:.1f} V{top + r:.1f} Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f} H{x + w - r:.1f} "
            f"Q{x + w:.1f},{top:.1f} {x + w:.1f},{top + r:.1f} V{bottom:.1f} Z")


def row_bar(x0: float, x1: float, y: float, h: float, r: float = 4.0) -> str:
    """A horizontal bar from x0 (the baseline) to x1: rounded at the data end."""
    r = max(0.0, min(r, h / 2, x1 - x0))
    return (f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} V{y + h - r:.1f} "
            f"Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z")


def y_grid(ticks: list[float], y, x0: float, x1: float, unit: str = "°") -> str:
    step = ticks[1] - ticks[0] if len(ticks) > 1 else 1
    return "".join(f'<line class="grid" x1="{x0}" x2="{x1}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   + t(x0 - 8, y(v) + 4, tick_text(v, step, unit), anchor="end") for v in ticks)


def figure(fig_id: str, svg_body: str, width: int, height: int, caption: str, table_html: str, legend: str = "",
           names_right: bool = False) -> str:
    """A chart on its screen, its caption and its numbers as a table. On a phone a chart scrolls sideways inside the
    screen and opens at its y axis (the left); names_right is for a chart whose row names stand on the right."""
    return f"""
  <figure class="chart" id="{fig_id}">
    <div class="screen">{legend}
      <div class="plot{" names-right" if names_right else ""}"><svg viewBox="0 0 {width} {height}" role="img" aria-labelledby="{fig_id}-cap" dir="ltr">{svg_body}</svg></div>
    </div>
    <figcaption id="{fig_id}-cap">{caption}</figcaption>
    <details class="table-view"><summary>המספרים של הגרף</summary><div class="scroll">{table_html}</div></details>
  </figure>"""


def small_table(head: list[str], rows: list[list[str]]) -> str:
    th = "".join(f'<th scope="col">{h}</th>' for h in head)
    body = "".join("<tr>" + "".join(f'<td class="num">{c}</td>' if i else f'<th scope="row">{c}</th>'
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<table class="small"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def legend(items: list[tuple[str, str, str]]) -> str:
    """items: (css class of the series, the name, 'line' or 'dot' or 'box')."""
    keys = "".join(f'<span class="lg"><i class="key {shape} {cls}"></i>{escape(name)}</span>' for cls, name, shape in items)
    return f'<div class="legend">{keys}</div>'


def opening(sid: str, kind: str, mark: str, title: str) -> str:
    """The start of a numbered section: its plate (1 to 4 for what the brief asked, a Hebrew letter beyond it), and
    its heading at the top of the column beside the plate."""
    return (f'<section id="{sid}" class="{kind}" aria-labelledby="h-{sid}">\n  <div class="plate" aria-hidden="true">{mark}</div>\n'
            f'  <div class="sec">\n  <h2 id="h-{sid}"><span class="vh">{mark}. </span>{title}</h2>')


def state(kind: str, text: str) -> str:
    """A state as an icon and a word (the style draws the icon from data-state): good, warn or bad."""
    return f'<span class="status" data-state="{kind}">{escape(text)}</span>'


def hero_window(n: dict) -> dict:
    """The stretch of one run drawn at the top of the page, picked by a rule and not by eye: of the show's runs the
    one in the middle by the chosen model's error, and in it the HERO_SECONDS with the most measured lag."""
    chosen, pred, runs = n["chosen"], n["pred"], n["run_list"]
    shows = sorted((i for i, r in enumerate(runs) if r["source"] == "show"), key=lambda i: runs[i][f"mae_{chosen}"])
    index = shows[len(shows) // 2]
    lo, hi = runs[index]["start"], runs[index]["start"] + runs[index]["rows"]
    lag = pred["lag"].to_numpy(float)[lo:hi]
    rows = min(len(lag), int(round(HERO_SECONDS / CYCLE)))
    total = np.concatenate([[0.0], np.cumsum(lag)])
    a = int(np.argmax(total[rows:] - total[:-rows]))
    said = pred[f"pred_{chosen}"].to_numpy(float)[lo + a:lo + a + rows]
    lag = lag[a:a + rows]
    return {"index": index, "run": runs[index], "t": pred["t"].to_numpy(float)[lo + a:lo + a + rows], "lag": lag, "said": said,
            "mae": float(np.abs(said - lag).mean())}


def chart_hero(n: dict) -> str:
    """The top of the page: a stretch of one run, what was measured against what the chosen model said."""
    h = hero_window(n)
    tt, lag, said, run = h["t"], h["lag"], h["said"], h["run"]
    width, height, left, right, top, bottom = 560, 300, 46, 14, 12, 250
    ticks = nice_ticks(0, max(lag.max(), said.max()) * 1.02, 4)
    y = lambda v: bottom - (bottom - top) * v / ticks[-1]  # noqa: E731
    x = lambda v: left + (width - left - right) * (v - tt[0]) / (tt[-1] - tt[0])  # noqa: E731
    parts = [y_grid(ticks, y, left, width - right)]
    parts += [t(x(v), bottom + 18, f"{v:.0f}") for v in nice_ticks(tt[0], tt[-1], 5) if tt[0] <= v <= tt[-1]]
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{bottom}" y2="{bottom}"/>')
    parts.append(t(left + (width - left - right) / 2, height - 6, "שניות בהרצה", cls="title", rtl=True))
    # the model's line is wide and under, the measured one fine and over it: where the two agree, both are still seen
    for values, cls in ((said, "s-model trace second"), (lag, "s-measured trace")):
        d = " ".join(f"{'M' if i == 0 else 'L'}{x(a):.1f},{y(b):.1f}" for i, (a, b) in enumerate(zip(tt, values)))
        parts.append(f'<path class="series {cls}" pathLength="1" d="{d}"/>')
    step = max(1, int(round(0.2 / CYCLE)))  # a strip every 0.2 s for the pointer; the keyboard reads the run in chapter b
    for i in range(0, len(tt), step):
        j = min(len(tt), i + step)
        x_a = x(tt[i]) if i == 0 else (x(tt[i - 1]) + x(tt[i])) / 2
        x_b = x(tt[j - 1]) if j == len(tt) else (x(tt[j - 1]) + x(tt[j])) / 2
        k = (i + j) // 2
        text = f"שנייה {tt[k]:.1f}: נמדד {iso(f'{lag[k]:.2f}°')}, המודל אמר {iso(f'{said[k]:.2f}°')}"
        parts.append(f'<rect class="hit-area col" x="{x_a:.1f}" y="{top}" width="{max(x_b - x_a, 1.0):.1f}" height="{bottom - top}" '
                     f'data-tip="{escape(text)}"/>')
    caption = (f'{HERO_SECONDS:g} שניות מההרצה {ltr(run["label"])}: בכמה מעלות הכתף פיגרה אחרי הפקודה, ומה שאמר המודל, שלא ראה את '
               f'ההרצה הזו. בקטע הזה הוא טעה בממוצע {deg(h["mae"])}. הקטע נבחר לפי כלל ולא לפי העין: ההרצה האמצעית של ההצגה '
               f'לפי הטעות, ובה {HERO_SECONDS:g} השניות עם הכי הרבה פיגור. '
               f'<a href="#run" class="jump" data-run="{h["index"]}" data-t="{(tt[0] + tt[-1]) / 2:.3f}" '
               f'data-label="הקטע שבראש העמוד">לראות את כל ההרצה בפרק ב</a>.')
    return f"""
      <figure class="hero-screen" id="fig-hero">
        <div class="screen">{legend([("s-measured", "מה שנמדד", "line"), ("s-model", "מה שהמודל אמר", "line")])}
          <div class="plot"><svg viewBox="0 0 {width} {height}" role="img" aria-labelledby="fig-hero-cap" dir="ltr">{"".join(parts)}</svg></div>
        </div>
        <figcaption id="fig-hero-cap">{caption}</figcaption>
      </figure>"""


def chart_folds(n: dict) -> str:
    """The five folds: each run a block as wide as its rows. A run is in exactly one fold."""
    runs = n["run_list"]
    by_fold = {f: [r for r in runs if r["fold"] == f] for f in range(1, 6)}
    width, label_w, row_h, gap = 720, 132, 26, 12
    x0, x1 = 12, width - label_w
    biggest = max(sum(r["rows"] for r in rs) for rs in by_fold.values())
    parts, y = [], 8
    for fold, rs in by_fold.items():
        rs = sorted(rs, key=lambda r: -r["rows"])
        total = sum(r["rows"] for r in rs)
        span = (x1 - x0) * total / biggest
        x = x1  # the blocks go from the right (where the label is) to the left, as the page reads
        for r in rs:
            w = span * r["rows"] / total
            label = f"{r['label']}: {r['rows']:,} שורות, {r['seconds']:.0f} שניות, קבוצה {fold}"
            parts.append(f'<rect class="run-block {r["source"]}" x="{x - w + 1:.1f}" y="{y}" width="{max(w - 2, 1):.1f}" '
                         f'height="{row_h}" rx="3"{tip(label)}/>')
            if w > 70:
                parts.append(t(x - w / 2, y + row_h / 2 + 4, r["name"], cls=f"in-block {r['source']}"))
            x -= w
        parts.append(t(width - 4, y + row_h / 2 - 2, f"קבוצה {fold}", cls="label", anchor="start", rtl=True))
        parts.append(t(width - 4, y + row_h / 2 + 12, f"{'הרצה אחת' if len(rs) == 1 else f'{len(rs)} הרצות'}, {total:,} שורות", cls="tick", anchor="start", rtl=True))
        y += row_h + gap
    height = y + 4
    rows = [[f"קבוצה {f}", str(len(rs)), f"{sum(r['rows'] for r in rs):,}", ", ".join(r["name"] for r in rs)]
            for f, rs in by_fold.items()]
    return figure("fig-folds", "".join(parts), width, height,
                  "חמש הקבוצות של ה-test. כל מלבן הוא הרצה אחת, ורוחבו כמספר השורות שלה.",
                  small_table(["קבוצה", "הרצות", "שורות", "ההרצות"], rows),
                  legend([("show", "הרצה של ההצגה", "box"), ("edge", "בדיקת קצה", "box")]), names_right=True)


def chart_mae(n: dict, scope: str = "all") -> str:
    """Every model's MAE on the test, with its 95% range by runs. One row a model."""
    width, left, right, row_h = 720, 118, 64, 30
    top, rows = 26, KEYS
    height = top + row_h * len(rows) + 40
    hi = max(n["models"][k][scope]["high"] for k in rows)
    ticks = nice_ticks(0, hi * 1.02, 6)
    x_max = ticks[-1]
    x = lambda v: left + (width - left - right) * v / x_max  # noqa: E731
    parts = []
    step = ticks[1] - ticks[0]
    for v in ticks:
        parts.append(f'<line class="grid" x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top - 6}" y2="{top + row_h * len(rows)}"/>')
        parts.append(t(x(v), top + row_h * len(rows) + 18, tick_text(v, step)))
    chosen = n["chosen"]
    for i, key in enumerate(rows):
        m = n["models"][key][scope]
        yc = top + row_h * i + row_h / 2
        cls = "s-model" if key == chosen else ("s-rule" if key == "line" else ("s-base" if key == "mean" else "s-other"))
        parts.append(t(left - 12, yc + 4, TINY[key], cls="label strong" if key == chosen else "label", anchor="start", rtl=True))
        text = (f"{TINY[key]}: MAE {iso(f'{m['mae']:.3f}°')}\n"
                f"ב-95% מההגרלות של ההרצות: בין {m['low']:.3f}° ל-{m['high']:.3f}°")
        parts.append(f'<g class="hit"{tip(text)}><rect class="hit-area" x="{left}" y="{yc - row_h / 2:.1f}" '
                     f'width="{width - left - right}" height="{row_h}"/>'
                     f'<line class="whisker {cls}" x1="{x(m["low"]):.1f}" x2="{x(m["high"]):.1f}" y1="{yc:.1f}" y2="{yc:.1f}"/>'
                     f'<circle class="dot {cls}" cx="{x(m["mae"]):.1f}" cy="{yc:.1f}" r="5.5"/></g>')
        parts.append(t(x(m["high"]) + 8, yc + 4, f"{m['mae']:.3f}°", cls="value strong" if key == chosen else "value", anchor="start"))
    parts.append(t(left + (width - left - right) / 2, height - 4, "הטעות הממוצעת (MAE) על ה-test, מעלות", cls="title", rtl=True))
    table_rows = [[TINY[k], f"{n['models'][k][scope]['mae']:.3f}°", f"{n['models'][k][scope]['low']:.3f}°",
                   f"{n['models'][k][scope]['high']:.3f}°"] for k in rows]
    scope_text = "על כל השורות" if scope == "all" else "רק כשהכתף זזה"
    return figure(f"fig-mae-{scope}", "".join(parts), width, height,
                  f"ה-MAE של כל מודל {scope_text}, והקו סביבו: הטווח שבו הוא יוצא ב-95% מ-{BOOT:,} הגרלות של 45 ההרצות "
                  "(bootstrap). הטווחים חופפים כי יש הרצות קשות וקלות לכולם; את ההשוואה עצמה עושים הרצה מול הרצה, בטבלה.",
                  small_table(["המודל", "MAE", "2.5%", "97.5%"], table_rows),
                  legend([("s-model", "המודל שבחרתי", "dot"), ("s-rule", TINY["line"], "dot"), ("s-base", TINY["mean"], "dot"),
                          ("s-other", "שאר המודלים", "dot")]))


COST_CHART = {"left": 56, "plot": 720 - 56 - 158}  # where the ratios sit in chart_cost, for the slider's marker


def chart_cost(n: dict) -> str:
    """The score of each model as an under-prediction gets costlier than an over-prediction (or cheaper)."""
    width, height, left, right, top, bottom = 720, 300, COST_CHART["left"], 720 - COST_CHART["left"] - COST_CHART["plot"], 20, 250
    keys = [k for k in KEYS if k != "mean"]
    hi = max(max(n["cost"][k]) for k in keys)
    ticks = nice_ticks(0, hi * 1.02, 5)
    y = lambda v: bottom - (bottom - top) * v / ticks[-1]  # noqa: E731
    lx = np.log10(RATIOS)
    x = lambda v: left + (width - left - right) * (v - lx[0]) / (lx[-1] - lx[0])  # noqa: E731
    parts = [y_grid(ticks, y, left, width - right)]
    for r, label in ((0.1, "יתר ×10"), (0.2, "×5"), (0.5, "×2"), (1, "1:1"), (2, "×2"), (5, "×5"), (10, "חסר ×10")):
        parts.append(t(x(np.log10(r)), bottom + 18, label, rtl=True))
    parts.append(f'<line class="ref" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top}" y2="{bottom}"/>')
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{bottom}" y2="{bottom}"/>')
    parts.append(t(left, bottom + 38, "הערכת יתר יקרה יותר", cls="title", anchor="start", rtl=False))
    parts.append(t(width - right, bottom + 38, "הערכת חסר יקרה יותר", cls="title", anchor="end", rtl=False))
    order = sorted(keys, key=lambda k: (k == n["chosen"], k == "line"))  # the chosen model and the rule on top
    ends = dict(zip(order, spread([y(n["cost"][k][-1]) for k in order])))
    for key in order:
        cls = "s-model" if key == n["chosen"] else ("s-rule" if key == "line" else "s-other")
        d = " ".join(f"{'M' if i == 0 else 'L'}{x(lx[i]):.1f},{y(v):.1f}" for i, v in enumerate(n["cost"][key]))
        parts.append(f'<path class="series {cls}" d="{d}"/>')
        x_end, y_end = width - right, y(n["cost"][key][-1])  # the name sits where there is room; a thin line ties it to its line
        parts.append(f'<path class="leader" d="M{x_end + 5:.1f},{y_end:.1f} L{x_end + 15:.1f},{ends[key]:.1f} H{x_end + 21:.1f}"/>')
        parts.append(f'<circle class="dot {cls}" cx="{x_end:.1f}" cy="{y_end:.1f}" r="4"/>')
        parts.append(t(x_end + 25, ends[key] + 4, f"{TINY[key]} {n['cost'][key][-1]:.3f}°",
                       cls="end-label strong" if key == n["chosen"] else "end-label", anchor="start"))
    parts.append(f'<g id="cost-marker"><line class="cross" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top}" y2="{bottom}"/></g>')
    # the hit areas: one a ratio, with every model's score
    step = (width - left - right) / (len(RATIOS) - 1)
    for i, r in enumerate(RATIOS):
        best = sorted(keys, key=lambda k: n["cost"][k][i])
        text = f"{ratio_words(r)}\n" + "\n".join(f"{TINY[k]}: {iso(f'{n['cost'][k][i]:.3f}°')}" for k in best)
        parts.append(f'<rect class="hit-area col" x="{x(lx[i]) - step / 2:.1f}" y="{top}" width="{step:.1f}" '
                     f'height="{bottom - top}"{tip(text)}/>')
    rows = [[ratio_words(r)] + [f"{n['cost'][k][i]:.3f}°" for k in keys] for i, r in enumerate(RATIOS) if i % 5 == 0]
    return figure("fig-cost", "".join(parts), width, height,
                  "הציון של כל מודל לפי היחס בין המחירים של שתי הטעויות. באמצע (1:1) הציון הוא בדיוק ה-MAE. "
                  "הקו המקווקו: הסמן שלמעלה. ה-baseline (כ-0.49°) גבוה מכדי להופיע כאן.",
                  small_table(["היחס"] + [TINY[k] for k in keys], rows),
                  legend([("s-model", TINY[n["chosen"]], "line"), ("s-rule", TINY["line"], "line"),
                          ("s-other", "שאר המודלים", "line")]))


def ratio_words(r: float) -> str:
    if abs(r - 1) < 1e-9:
        return "שתי הטעויות באותו מחיר"
    if r > 1:
        return f"הערכת חסר יקרה פי {r:.2g}"
    return f"הערכת יתר יקרה פי {1 / r:.2g}"


def chart_rounds(n: dict) -> str:
    rounds = n["analysis"]["rounds"]
    rising = any(b["test"] > a["test"] + 1e-9 for a, b in zip(rounds, rounds[1:]))
    width, height, left, right, top, bottom = 720, 260, 56, 190, 16, 214
    hi = max(r["test"] for r in rounds)
    ticks = nice_ticks(0, hi * 1.02, 5)
    y = lambda v: bottom - (bottom - top) * v / ticks[-1]  # noqa: E731
    last = rounds[-1]["rounds"]
    x = lambda v: left + (width - left - right) * v / last  # noqa: E731
    parts = [y_grid(ticks, y, left, width - right)]
    for v in nice_ticks(0, last, 6):
        parts.append(t(x(v), bottom + 18, f"{v:.0f}"))
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{bottom}" y2="{bottom}"/>')
    for key, cls, name in (("train", "s-base", "על ההרצות שלמד מהן"), ("test", "s-model", "על הרצות שלא ראה")):
        d = " ".join(f"{'M' if i == 0 else 'L'}{x(r['rounds']):.1f},{y(r[key]):.1f}" for i, r in enumerate(rounds))
        parts.append(f'<path class="series {cls}" d="{d}"/>')
        parts.append(f'<circle class="dot {cls}" cx="{x(last):.1f}" cy="{y(rounds[-1][key]):.1f}" r="4"/>')
        parts.append(t(x(last) + 10, y(rounds[-1][key]) + 4, f"{name}: {rounds[-1][key]:.3f}°", cls="end-label",
                       anchor="start", rtl=False))
    parts.append(t(left + (width - left - right) / 2, height - 6, "סבבים של העצים (כל סבב: עץ נוסף שמתקן את הקודמים)",
                   cls="title", rtl=True))
    step = (width - left - right) / (len(rounds) - 1)
    for r in rounds:
        text = f"אחרי {r['rounds']} סבבים: {r['test']:.3f}° על הרצות שלא ראה, {r['train']:.3f}° על אלה שלמד מהן"
        parts.append(f'<rect class="hit-area col" x="{x(r["rounds"]) - step / 2:.1f}" y="{top}" width="{step:.1f}" '
                     f'height="{bottom - top}"{tip(text)}/>')
    rows = [[str(r["rounds"]), f"{r['test']:.3f}°", f"{r['train']:.3f}°"] for r in rounds if r["rounds"] in (1, 10, 50, 100, 200, 300)]
    return figure("fig-rounds", "".join(parts), width, height,
                  "הטעות לאורך האימון, בממוצע על 5 הקבוצות: על הרצות שלא ראה (test) ועל ההרצות שלמד מהן (train). "
                  + ("על הרצות שלא ראה היא לא עולה באף סבב." if not rising else "על הרצות שלא ראה היא עולה בחלק מהסבבים."),
                  small_table(["סבבים", "על הרצות שלא ראה", "על ההרצות שלמד מהן"], rows),
                  legend([("s-model", "על הרצות שלא ראה (test)", "line"), ("s-base", "על ההרצות שלמד מהן (train)", "line")]))


def chart_histogram(n: dict) -> str:
    """The 10,000 draws of 30 rows (as in version 1), with a layer for the reader's own draws."""
    spread, mae = n["spread"], n["models"][n["chosen"]]["all"]["mae"]
    step, top_x = 0.005, 0.25
    edges = np.arange(0, top_x + step / 2, step)
    counts = np.histogram(np.minimum(spread, top_x - 1e-9), bins=edges)[0]
    width, height, left, right, top, bottom = 720, 300, 56, 16, 44, 232
    plot_w = width - left - right
    x = lambda v: left + plot_w * v / top_x  # noqa: E731
    y_max = int(np.ceil(counts.max() / 200) * 200)
    y = lambda v: bottom - (bottom - top) * v / y_max  # noqa: E731
    slot = plot_w / len(counts)
    parts = []
    for v in range(0, y_max + 1, 200):
        parts.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>')
        parts.append(t(left - 8, y(v) + 4, f"{v:,}", anchor="end"))
    for i, count in enumerate(counts):
        if not count:
            continue
        lo, hi = edges[i], edges[i + 1]
        inside = hi > n["spread_low"] and lo < n["spread_high"]
        last = i == len(counts) - 1
        label = f"{lo:.3f}° ומעלה" if last else f"בין {lo:.3f}° ל-{hi:.3f}°"
        text = f"{label}: {count:,} הגרלות ({count / DRAWS:.1%})"
        parts.append(f'<path class="bar{"" if inside else " out"}" d="{column(x(lo) + 1, slot - 2, y(count), bottom)}"{tip(text)}/>')
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{bottom}" y2="{bottom}"/>')
    for v in np.arange(0, top_x + 1e-9, 0.05):
        parts.append(t(x(v), bottom + 18, f"{v:.2f}°"))
    parts.append(t(left + plot_w / 2, bottom + 52, "הטעות הממוצעת על 30 שורות", cls="title", rtl=True))
    parts.append(t(left - 8, top - 16, "הגרלות", cls="title", anchor="start", rtl=True))
    xr = x(mae)
    parts.append(f'<line class="ref" x1="{xr:.1f}" x2="{xr:.1f}" y1="{top - 8}" y2="{bottom}"/>')
    parts.append(t(xr + 6, top - 16, f"כל ה-test: {iso(f'{mae:.3f}°')}", cls="ref-label", anchor="end", rtl=True))
    xs = x(n["sample_mae"][n["chosen"]])
    parts.append(f'<g id="hist-live" data-left="{left}" data-width="{plot_w}" data-top-x="{top_x}" data-y="{bottom + 30}"></g>')
    parts.append(f'<circle class="dot ink" cx="{xs:.1f}" cy="{bottom}" r="5.5"{tip(f"30 השורות שבעמוד (seed={SEED_ROWS}): {n["sample_mae"][n["chosen"]]:.3f}°")}/>')
    pcts = [(2.5, "2.5%"), (25, "25%"), (50, "50% (החציון)"), (75, "75%"), (97.5, "97.5%")]
    rows = [[name, f"{np.percentile(spread, p):.3f}°"] for p, name in pcts]
    return figure("fig-hist", "".join(parts), width, height,
                  f"{DRAWS:,} הגרלות של 30 שורות מה-test, והטעות הממוצעת של המודל בכל אחת. העמודות המלאות: 95% מההגרלות, "
                  f"בין {n['spread_low']:.3f}° ל-{n['spread_high']:.3f}°. הקווים הקטנים מתחת לציר: ההגרלות שלכם (הכפתור בפרק 3).",
                  small_table(["מההגרלות", "טעו פחות מ-"], rows),
                  legend([("bar-in", "95% מההגרלות", "box"), ("bar-out", "שאר ההגרלות", "box"), ("ref", "כל ה-test", "ref"),
                          ("ink", f"30 השורות שבעמוד ({n['sample_mae'][n['chosen']]:.3f}°)", "dot"),
                          ("tick-mark", "ההגרלות שלכם", "tick-mark")]))


def chart_funnel(n: dict) -> str:
    """How the mean error of a draw closes in on the whole test as the draw grows."""
    f = n["funnel"]
    mae = n["models"][n["chosen"]]["all"]["mae"]
    width, height, left, right, top, bottom = 720, 300, 56, 24, 24, 238
    lx0, lx1 = np.log10(f[0]["rows"]), np.log10(n["n"])
    x = lambda v: left + (width - left - right) * (np.log10(v) - lx0) / (lx1 - lx0)  # noqa: E731
    hi = max(p["high"] for p in f)
    ticks = nice_ticks(0, hi * 1.02, 5)
    y = lambda v: bottom - (bottom - top) * v / ticks[-1]  # noqa: E731
    parts = [y_grid(ticks, y, left, width - right)]
    for p in f:
        parts.append(t(x(p["rows"]), bottom + 18, f"{p['rows']:,}"))
    parts.append(t(x(n["n"]), bottom + 18, f"{n['n']:,}"))
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{bottom}" y2="{bottom}"/>')
    upper = " ".join(f"{'M' if i == 0 else 'L'}{x(p['rows']):.1f},{y(p['high']):.1f}" for i, p in enumerate(f))
    lower = " ".join(f"L{x(p['rows']):.1f},{y(p['low']):.1f}" for p in reversed(f))
    parts.append(f'<path class="area s-model" d="{upper} L{x(n["n"]):.1f},{y(mae):.1f} {lower} Z"/>')
    for key in ("high", "low"):
        d = " ".join(f"{'M' if i == 0 else 'L'}{x(p['rows']):.1f},{y(p[key]):.1f}" for i, p in enumerate(f))
        parts.append(f'<path class="series thin s-model" d="{d} L{x(n["n"]):.1f},{y(mae):.1f}"/>')
    parts.append(f'<line class="ref" x1="{left}" x2="{width - right}" y1="{y(mae):.1f}" y2="{y(mae):.1f}"/>')
    parts.append(t(width - right, y(mae) - 8, f"כל ה-test: {iso(f'{mae:.3f}°')}", cls="ref-label", anchor="start", rtl=True))
    thirty = next(p for p in f if p["rows"] == ROWS)
    parts.append(f'<line class="mark" x1="{x(ROWS):.1f}" x2="{x(ROWS):.1f}" y1="{y(thirty["high"]):.1f}" y2="{y(thirty["low"]):.1f}"/>')
    parts.append(t(x(ROWS) + 8, y(thirty["high"]) - 2, f"30 שורות: בין {thirty['low']:.3f}° ל-{thirty['high']:.3f}°",
                   cls="ref-label", anchor="end", rtl=True))
    parts.append(f'<circle class="dot ink" cx="{x(n["n"]):.1f}" cy="{y(mae):.1f}" r="5"/>')
    parts.append(t(left + (width - left - right) / 2, height - 6, "כמה שורות בכל הגרלה (קנה מידה לוגריתמי)", cls="title", rtl=True))
    for i, p in enumerate(f):
        nxt = x(f[i + 1]["rows"]) if i + 1 < len(f) else x(n["n"])
        prv = x(f[i - 1]["rows"]) if i else left
        x_a, x_b = (prv + x(p["rows"])) / 2, (x(p["rows"]) + nxt) / 2
        text = f"{p['rows']:,} שורות: ב-95% מההגרלות בין {p['low']:.3f}° ל-{p['high']:.3f}° (החציון {p['mid']:.3f}°)"
        parts.append(f'<rect class="hit-area col" x="{x_a:.1f}" y="{top}" width="{x_b - x_a:.1f}" height="{bottom - top}"{tip(text)}/>')
    rows = [[f"{p['rows']:,}", f"{p['low']:.3f}°", f"{p['mid']:.3f}°", f"{p['high']:.3f}°"] for p in f]
    rows.append([f"{n['n']:,} (כל ה-test)", f"{mae:.3f}°", f"{mae:.3f}°", f"{mae:.3f}°"])
    return figure("fig-funnel", "".join(parts), width, height,
                  "האזור הצבוע: איפה יוצאת הטעות הממוצעת ב-95% מההגרלות, לפי מספר השורות בהגרלה. "
                  "ככל שההגרלה גדלה הוא נסגר על המספר של כל ה-test.",
                  small_table(["שורות", "2.5%", "החציון", "97.5%"], rows))


def chart_speed(n: dict) -> str:
    bins = n["analysis"]["errors"]["by_speed"]
    chosen = n["chosen"]
    width, height, left, right, top, bottom = 720, 300, 56, 24, 20, 226
    hi = max(max(b["mean"], b["line"], b[chosen]) for b in bins)
    ticks = nice_ticks(0, hi * 1.02, 5)
    y = lambda v: bottom - (bottom - top) * v / ticks[-1]  # noqa: E731
    slot = (width - left - right) / len(bins)
    x = lambda i: left + slot * (i + 0.5)  # noqa: E731
    parts = [y_grid(ticks, y, left, width - right)]
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{bottom}" y2="{bottom}"/>')
    for i, b in enumerate(bins):
        parts.append(t(x(i), bottom + 18, f"{b['speed']}°/s"))
        parts.append(t(x(i), bottom + 34, f"{b['share']:.1%} מהשורות", cls="tick small", rtl=True))
    for key, cls in (("mean", "s-base"), ("line", "s-rule"), (chosen, "s-model")):
        d = " ".join(f"{'M' if i == 0 else 'L'}{x(i):.1f},{y(b[key]):.1f}" for i, b in enumerate(bins))
        parts.append(f'<path class="series {cls}" d="{d}"/>')
        parts += [f'<circle class="dot {cls}" cx="{x(i):.1f}" cy="{y(b[key]):.1f}" r="4.5"/>' for i, b in enumerate(bins)]
    for i, b in enumerate(bins):
        text = (f"{iso(b['speed'] + '°/s')} ({b['share']:.1%} מהשורות, הפיגור הממוצע {b['lag']:.2f}°)\n"
                f"{TINY[chosen]}: {iso(f'{b[chosen]:.3f}°')}\n{TINY['line']}: {iso(f'{b['line']:.3f}°')}\n"
                f"{TINY['mean']}: {iso(f'{b['mean']:.3f}°')}")
        parts.append(f'<rect class="hit-area col" x="{x(i) - slot / 2:.1f}" y="{top}" width="{slot:.1f}" height="{bottom - top}"{tip(text)}/>')
    parts.append(t(left + (width - left - right) / 2, height - 4, "מהירות הפקודה של הכתף, מעלות בשנייה", cls="title", rtl=True))
    rows = [[iso(f"{b['speed']}°/s"), f"{b['share']:.1%}", f"{b['lag']:.2f}°", f"{b[chosen]:.3f}°", f"{b['line']:.3f}°", f"{b['mean']:.3f}°"]
            for b in bins]
    return figure("fig-speed", "".join(parts), width, height,
                  "הטעות הממוצעת לפי מהירות הפקודה של הכתף, על ה-test.",
                  small_table(["מהירות", "מהשורות", "הפיגור הממוצע", TINY[chosen], "הכלל", "baseline"], rows),
                  legend([("s-model", TINY[chosen], "line"), ("s-rule", TINY["line"], "line"), ("s-base", TINY["mean"], "line")]))


def chart_runs(n: dict) -> str:
    """Run by run: the chosen model against the simple rule (a dumbbell for each of the 45 runs)."""
    chosen = n["chosen"]
    runs = sorted(n["run_list"], key=lambda r: r[f"mae_{chosen}"])
    width, height, left, right, top, bottom = 720, 280, 56, 16, 16, 226
    hi = max(max(r["mae_line"], r[f"mae_{chosen}"]) for r in runs)
    ticks = nice_ticks(0, hi * 1.02, 5)
    y = lambda v: bottom - (bottom - top) * v / ticks[-1]  # noqa: E731
    slot = (width - left - right) / len(runs)
    x = lambda i: left + slot * (i + 0.5)  # noqa: E731
    parts = [y_grid(ticks, y, left, width - right)]
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{bottom}" y2="{bottom}"/>')
    for i, r in enumerate(runs):
        a, b = r[f"mae_{chosen}"], r["mae_line"]
        text = (f"{iso(r['label'])} ({r['rows']:,} שורות)\n{TINY[chosen]}: {iso(f'{a:.3f}°')}\n{TINY['line']}: {iso(f'{b:.3f}°')}\n"
                f"{TINY['mean']}: {iso(f'{r['mae_mean']:.3f}°')}")
        parts.append(f'<g class="hit"{tip(text)}><rect class="hit-area" x="{x(i) - slot / 2:.1f}" y="{top}" width="{slot:.1f}" height="{bottom - top}"/>'
                     f'<line class="stem" x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{y(a):.1f}" y2="{y(b):.1f}"/>'
                     f'<circle class="dot s-rule" cx="{x(i):.1f}" cy="{y(b):.1f}" r="4"/>'
                     f'<circle class="dot s-model" cx="{x(i):.1f}" cy="{y(a):.1f}" r="4"/></g>')
    parts.append(t(left + (width - left - right) / 2, bottom + 22, "45 ההרצות, מהקלה לקשה (לפי הטעות של המודל)", cls="title", rtl=True))
    parts.append(t(left - 8, top - 4, "", cls="title"))
    rows = [[r["label"], f"{r[f'mae_{chosen}']:.3f}°", f"{r['mae_line']:.3f}°", f"{r['mae_mean']:.3f}°", f"{r['rows']:,}"] for r in runs]
    wins = sum(r[f"mae_{chosen}"] < r["mae_line"] for r in runs)
    return figure("fig-runs", "".join(parts), width, height - 24,
                  f"כל עמודה היא הרצה: הנקודה הצהובה היא הטעות של המודל שבחרתי, הכחולה של הכלל הפשוט. המודל טעה פחות ב-{wins} מתוך {len(runs)} ההרצות.",
                  small_table(["ההרצה", TINY[chosen], "הכלל", "baseline", "שורות"], rows),
                  legend([("s-model", TINY[chosen], "dot"), ("s-rule", TINY["line"], "dot")]))


def chart_importance(n: dict) -> str:
    groups = n["analysis"]["importance"]
    width, left, right, row_h, top = 720, 260, 90, 34, 8
    height = top + row_h * len(groups) + 34
    hi = max(g["all"] for g in groups)
    ticks = nice_ticks(0, hi * 1.02, 4)
    x = lambda v: left + (width - left - right) * v / ticks[-1]  # noqa: E731
    parts = []
    step = ticks[1] - ticks[0]
    for v in ticks:
        parts.append(f'<line class="grid" x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top}" y2="{top + row_h * len(groups)}"/>')
        parts.append(t(x(v), top + row_h * len(groups) + 16, ("+" if v > 0 else "") + tick_text(v, step)))
    for i, g in enumerate(groups):
        yc = top + row_h * i + row_h / 2
        parts.append(t(left - 12, yc + 4, f"{g['group']} ({g['inputs']})", cls="label", anchor="start", rtl=True))
        text = f"{g['group']}: כשמערבבים אותם, ה-MAE גדל ב-{g['all']:.3f}° (וכשהכתף זזה ב-{g['moving']:.3f}°)"
        parts.append(f'<path class="bar"{tip(text)} d="{row_bar(x(0), max(x(g["all"]), x(0) + 2), yc - 10, 20)}"/>')
        parts.append(t(x(g["all"]) + 8, yc + 4, f"+{g['all']:.3f}°", cls="value", anchor="start"))
    rows = [[g["group"], str(g["inputs"]), f"+{g['all']:.3f}°", f"+{g['moving']:.3f}°"] for g in groups]
    return figure("fig-importance", "".join(parts), width, height,
                  "בכמה גדלה הטעות כשמערבבים קבוצת קלטים בין השורות (permutation importance), על הרצות שהמודל לא ראה. "
                  "בסוגריים: כמה קלטים בקבוצה.",
                  small_table(["הקבוצה", "קלטים", "על כל השורות", "כשהכתף זזה"], rows))


def chart_learning(n: dict) -> str:
    curve = n["analysis"]["learning_curve"]
    width, height, left, right, top, bottom = 720, 250, 56, 120, 16, 204
    hi = max(c["mae_all"] for c in curve)
    ticks = nice_ticks(0, hi * 1.02, 5)
    y = lambda v: bottom - (bottom - top) * v / ticks[-1]  # noqa: E731
    xmax = 40
    x = lambda v: left + (width - left - right) * v / xmax  # noqa: E731
    parts = [y_grid(ticks, y, left, width - right)]
    for v in range(0, xmax + 1, 10):
        parts.append(t(x(v), bottom + 18, str(v)))
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{bottom}" y2="{bottom}"/>')
    d = " ".join(f"{'M' if i == 0 else 'L'}{x(c['runs']):.1f},{y(c['mae_all']):.1f}" for i, c in enumerate(curve))
    parts.append(f'<path class="series s-model" d="{d}"/>')
    for c in curve:
        text = f"{c['runs']:.1f} הרצות לאימון (בממוצע)\nMAE {iso(f'{c['mae_all']:.3f}°')}, כשהכתף זזה {c['mae_moving']:.3f}°"
        parts.append(f'<g class="hit"{tip(text)}><circle class="hit-area" cx="{x(c["runs"]):.1f}" cy="{y(c["mae_all"]):.1f}" r="14"/>'
                     f'<circle class="dot s-model" cx="{x(c["runs"]):.1f}" cy="{y(c["mae_all"]):.1f}" r="4.5"/></g>')
    end = curve[-1]
    parts.append(t(x(end["runs"]) + 10, y(end["mae_all"]) + 4, f"{end['mae_all']:.3f}°, עוד יורד", cls="end-label", anchor="end", rtl=True))
    parts.append(t(left + (width - left - right) / 2, height - 6, "כמה הרצות היו לאימון", cls="title", rtl=True))
    rows = [[f"{c['runs']:.1f}", f"{c['mae_all']:.3f}°", f"{c['mae_moving']:.3f}°"] for c in curve]
    return figure("fig-learning", "".join(parts), width, height,
                  "עקומת הלמידה: אותו מודל, כשהוא לומד מחלק מההרצות של כל קבוצה בלבד. הטעות עוד יורדת: עוד הרצות יעזרו.",
                  small_table(["הרצות לאימון", "MAE", "כשהכתף זזה"], rows))


# ---------------------------------------------------------------------------------------------- the sections


def table_rows(n: dict, scope: str, line: float, full: bool) -> str:
    """The rows of the comparison table, as the page's code writes them too (m3_page_v2.js, renderTable)."""
    models, chosen = n["models"], n["chosen"]
    algorithms = [k for k in KEYS if models[k]["kind"] != "baseline"]
    lk = f"{line:g}"

    def best(col):
        values = {k: col(models[k][scope]) for k in algorithms}
        return min(values, key=values.get)

    best_of = {"mae": best(lambda m: m["mae"]), "rmse": best(lambda m: m["rmse"]),
               "under": best(lambda m: m["under"][lk]), "over": best(lambda m: m["over"][lk])}
    out = []
    for key in KEYS:
        m, e = models[key][scope], models[key]
        cls = ' class="chosen"' if key == chosen else (' class="base"' if e["kind"] == "baseline" else "")

        def cell(name, text, extra=""):
            strong = best_of.get(name) == key and e["kind"] != "baseline"
            return f'<td class="num">{"<strong>" if strong else ""}{text}{"</strong>" if strong else ""}{extra}</td>'

        star = '<span class="star">נבחר</span> ' if key == chosen else ""
        setting = f'<span class="setting">{ltr(e["setting"])}</span>' if e["setting"] else ""
        row = (f'<tr{cls} data-key="{key}"><th scope="row">{star}{escape(e["name"])}{setting}</th>'
               + cell("mae", deg(m["mae"]), f'<span class="ci"><bdi dir="ltr">{m["low"]:.3f}–{m["high"]:.3f}</bdi></span>')
               + cell("rmse", deg(m["rmse"]))
               + cell("under", pct(m["under"][lk]))
               + cell("over", pct(m["over"][lk])))
        if full:
            vs = ("—" if key == chosen else
                  f'{signed(m["diff"])}<span class="ci">{signed(m["diff_low"])} עד {signed(m["diff_high"])}</span>')
            wins = "—" if key == chosen else f"{e['wins']} מתוך 45"
            row += (f'<td class="num full">{deg(m["med"])}</td><td class="num full">{deg(m["p90"])}</td>'
                    f'<td class="num full">{deg(m["p99"])}</td><td class="num full">{deg(m["max"], 2)}</td>'
                    f'<td class="num full">{signed(m["bias"])}</td><td class="num full">{f"{m['r2']:.3f}".replace("-", "−")}</td>'
                    f'<td class="num full">{vs}</td><td class="num full">{wins}</td>')
        out.append(row + "</tr>")
    return "".join(out)


def section_table(n: dict) -> str:
    models, chosen = n["models"], n["chosen"]
    c = models[chosen]
    base_over_zero = all(models["mean"]["all"]["over"][f"{t:g}"] == 0 for t in LINES)
    return f"""
{opening("table", "must", "1", "ההשוואה: חמישה מודלים מול ה-baseline והכלל הפשוט")}
  <p>כל המספרים על ה-test, כלומר על כל {n["n"]:,} השורות, וכל שורה חוזתה על ידי מודל שלא ראה את ההרצה שלה. המשימה ביקשה שלושה מודלים, והשוויתי חמישה, משלוש משפחות: קו ישר, שכנים קרובים, ועצים (עץ אחד, יער, ועצים בבוסטינג).</p>
  <div class="controls" role="group" aria-label="מה הטבלה מראה">
    <div class="seg" data-control="scope"><span class="seg-label">השורות:</span>
      <button type="button" aria-pressed="true" data-value="all">כולן</button><button type="button" aria-pressed="false" data-value="moving">רק כשהכתף זזה</button></div>
    <div class="seg" data-control="line"><span class="seg-label">טעות נחשבת מעל:</span>
      {"".join(f'<button type="button" aria-pressed="{str(t == WRONG_BY).lower()}" data-value="{t:g}">{t:g}°</button>' for t in LINES)}</div>
    <label class="check"><input type="checkbox" id="full-metrics"> כל המדדים</label>
  </div>
  <div class="scroll"><table class="compare" id="compare">
    <thead><tr>
      <th scope="col">המודל</th><th scope="col">MAE<span class="ci">טווח 95%</span></th><th scope="col">RMSE</th>
      <th scope="col">הערכת חסר<span class="ci" data-line-label>מעל {WRONG_BY:g}°</span></th><th scope="col">הערכת יתר<span class="ci" data-line-label>מעל {WRONG_BY:g}°</span></th>
      <th scope="col" class="full">חציון</th><th scope="col" class="full">90%</th><th scope="col" class="full">99%</th><th scope="col" class="full">הכי גרוע</th>
      <th scope="col" class="full">הטיה</th><th scope="col" class="full">R²</th><th scope="col" class="full">מול המודל שנבחר<span class="ci">טווח 95%</span></th><th scope="col" class="full">המודל שנבחר טוב ממנו</th>
    </tr></thead>
    <tbody>{table_rows(n, "all", WRONG_BY, True)}</tbody>
  </table></div>
  <p class="note" id="table-note">מודגש: הטוב ביותר מבין חמשת המודלים בכל עמודה. שתי הטעויות הן באחוזים מהשורות.</p>
  <dl class="defs">
    <div><dt>הערכת חסר</dt><dd>המודל אמר פחות פיגור ממה שהיה, ביותר מהסף. {UNDER_COSTS}</dd></div>
    <div><dt>הערכת יתר</dt><dd>המודל אמר יותר פיגור ממה שהיה, ביותר מהסף. {OVER_COSTS}</dd></div>
    <div><dt>MAE ו-RMSE</dt><dd>MAE: בכמה מעלות החיזוי רחוק מהפיגור שנמדד, בממוצע. RMSE: אותו דבר, אבל כל טעות עולה בריבוע לפני הממוצע, ולכן טעות גדולה שוקלת הרבה יותר. במפגש 8: בודקים את שניהם, ובוחרים לפי אחד (כאן MAE).</dd></div>
    <div><dt>טווח 95%</dt><dd>מתחת לכל MAE: אם היו מגרילים שוב את 45 ההרצות ({BOOT:,} פעמים, bootstrap), ב-95% מהפעמים ה-MAE היה בטווח הזה. מגרילים הרצות ולא שורות, כי הרצה היא הדוגמה הבלתי תלויה.</dd></div>
    <div class="full-def"><dt>שאר העמודות</dt><dd>חציון, 90% ו-99%: הטעות שמתחתיה נמצאות חצי, 90% ו-99% מהשורות. הטיה: הממוצע של הטעות עם הסימן (פלוס: אומר יותר מדי בממוצע). "מול המודל שנבחר": בכמה ה-MAE שלו גבוה משל המודל שבחרתי, וטווח 95% להפרש בהגרלה של ההרצות. אם הטווח לא כולל 0, ההבדל אמיתי.</dd></div>
  </dl>
  <p class="note">{"ה-baseline אף פעם לא טועה בהערכת יתר: הוא תמיד אומר אותו מספר קטן (" + deg(n["pred"]["pred_mean"].mean(), 2) + " בערך), ולכן כל הטעויות הגדולות שלו הן הערכת חסר. " if base_over_zero else ""}ב-README וב-{ltr("baseline.md")} ה-MAE הוא הממוצע של 5 הקבוצות ({c["fold_mae"]:.4f}° למודל שבחרתי). כאן הוא על כל השורות יחד ({c["all"]["mae"]:.4f}°). כשהכתף זזה ההבדל גדול יותר ({c["fold_mae_moving"]:.3f}° מול {c["moving"]["mae"]:.3f}°), כי השורות של תנועה לא מתחלקות שווה בין הקבוצות. הבחירה יוצאת אותו דבר בשתי הדרכים.</p>
  <div class="swap" data-scope-show="all">{chart_mae(n, "all")}</div>
  <div class="swap" data-scope-show="moving" hidden>{chart_mae(n, "moving")}</div>
  </div>
</section>"""


def read_words(path: Path = WORDS) -> dict[str, str]:
    """The operator's own words, by part (WORDS_PARTS), as written in docs/m3/my_words.md: the text under each "## "
    heading, without the hints between <!-- and -->. A part not written yet is "". The headings must be exactly the
    three of WORDS_PARTS, so a renamed one stops the build instead of dropping the words without a sign."""
    text = re.sub(r"<!--.*?-->", "", path.read_text(encoding="utf-8"), flags=re.S)
    parts: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            if current in parts:
                raise ValueError(f"{path}: the heading '{current}' is there twice")
            parts[current] = []
        elif current is not None:
            parts[current].append(line)
    if sorted(parts) != sorted(WORDS_PARTS.values()):
        raise ValueError(f"{path}: the headings must be exactly {sorted(WORDS_PARTS.values())}, found {sorted(parts)}")
    return {key: "\n".join(parts[heading]).strip() for key, heading in WORDS_PARTS.items()}


def own_words(key: str, text: str) -> str:
    """One part of the operator's words as a card on the page: the text as written (a blank line starts a paragraph,
    **bold** is bold, nothing else is read as markup), or, while the part is empty, a marked place that waits for it."""
    who = '<p class="own-who">במילים של איתן</p>'
    if not text:
        return (f'<div class="own waiting" id="own-{key}">{who}<p class="own-wait">עוד לא נכתב. {escape(WORDS_WAIT[key])} '
                f'(החלק "{escape(WORDS_PARTS[key])}" בקובץ {code("docs/m3/my_words.md")})</p></div>')
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        html = escape(" ".join(line.strip() for line in block.splitlines()))
        paragraphs.append("<p>" + re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html) + "</p>")
    return f'<div class="own" id="own-{key}">{who}{"".join(paragraphs)}</div>'


def section_choice(n: dict, words: dict) -> str:
    """Part 2: the choice and why, in the operator's own words (the brief: the students write them), and under them
    only facts: numbers for the choice, the cost slider, and the numbers of the honest check, with no reasons given."""
    models, chosen = n["models"], n["chosen"]
    c, mean, line = models[chosen], models["mean"], models["line"]
    algorithms = n["algorithms"]
    runner = min((k for k in algorithms if k != chosen), key=lambda k: models[k]["all"]["mae"])
    r = models[runner]
    lk = f"{WRONG_BY:g}"
    rule_beaten = all(models[k]["all"]["mae"] < line["all"]["mae"] for k in algorithms)
    tie = r["all"]["diff_low"] <= 0 <= r["all"]["diff_high"]
    always = all(b == chosen for b in n["best_at"])
    tg = n["extra"]["too_good"]
    honest = tg["honest"]["mae_all"]
    floor = n["analysis"]["floor"]
    tree = models["tree"]
    name, other = escape(TINY[chosen]), escape(TINY[runner])  # the short names; the first fact gives the full ones
    facts = [
        f'<li><strong>הטעות הממוצעת על כל ה-test:</strong> {escape(SHORT[chosen])} {deg(c["all"]["mae"])}, {escape(SHORT[runner])} {deg(r["all"]["mae"])}, '
        f'ה-baseline {deg(mean["all"]["mae"])} והכלל הפשוט {deg(line["all"]["mae"])}. '
        f'{"הכלל הפשוט טועה יותר מכל חמשת המודלים." if rule_beaten else "יש מודל שטועה יותר מהכלל הפשוט."} '
        f'הרצה מול הרצה, {name} טועה פחות מהכלל הפשוט ב-{line["wins"]} מתוך 45 הרצות.</li>',
        f'<li><strong>כשהכתף זזה:</strong> {name} {deg(c["moving"]["mae"])}, {other} {deg(r["moving"]["mae"])}, '
        f'והכלל הפשוט {deg(line["moving"]["mae"])}.</li>',
        f'<li><strong>שתי הטעויות, בסף של {WRONG_BY:g}°:</strong> {name} {pct(c["all"]["under"][lk])} הערכת חסר '
        f'ו-{pct(c["all"]["over"][lk])} הערכת יתר; {other} {pct(r["all"]["under"][lk])} ו-{pct(r["all"]["over"][lk])}.</li>',
        f'<li><strong>{name} מול {other}:</strong> הרצה מול הרצה, {name} טועה פחות ב-{r["wins"]} מתוך 45. '
        f'הטווח של ההפרש ביניהם (95%, בהגרלה חוזרת של 45 ההרצות): {signed(r["all"]["diff_low"])} עד {signed(r["all"]["diff_high"])}, '
        f'{"כולל את 0: בדיוק אין ביניהם הבדל ברור" if tie else "לא כולל את 0"}. '
        f'ההבדל בגודל ברור: הקובץ של {other} {r["file_kb"] / 1000:.1f} MB, ושל {name} {c["file_kb"]:.0f} KB, '
        f'קטן פי {r["file_kb"] / c["file_kb"]:.0f}. החיזוי של {other} איטי פי {r["predict_ms"] / c["predict_ms"]:.1f}.</li>',
        f'<li><strong>הכלל שבקוד:</strong> {code("scripts/train_m3.py")} בוחר את המודל עם ה-MAE הקטן ביותר על כל השורות, '
        f'אם הוא טועה פחות מהכלל הפשוט גם כשהכתף זזה. לפי הכלל הזה הוא בחר במודל {escape(SHORT[chosen])}, ובו משתמשים העמוד הזה '
        f'ולשונית "M3: המודל" ב<a href="{APP}">אפליקציה</a>.</li>',
    ]
    ways = [
        ("הדרך שבעמוד", "19 קלטים מהפקודות בלבד, וחלוקה לפי הרצה", honest),
        ("חלוקה לפי שורות", "אותו מודל, אבל שורות מאותה הרצה נמצאות גם ב-train וגם ב-test", tg["split_by_rows"]["mae_all"]),
        ("המיקום שנמדד, כקלט", "אותו מודל, ועוד קלט אחד: המיקום של הכתף שנמדד באותו רגע", tg["leak_position"]["mae_all"]),
        ("הפקודה פחות המיקום, כקלט", "אותו מודל, ועוד קלט אחד: הפקודה פחות המיקום שנמדד", tg["leak_gap"]["mae_all"]),
    ]
    rows = "".join(f'<tr{" class=\"chosen\"" if i == 0 else ""}><th scope="row">{escape(a)}</th><td>{escape(b)}</td>'
                   f'<td class="num">{deg(m)}</td><td class="num">{"—" if i == 0 else f"פי {honest / m:.1f}"}</td></tr>'
                   for i, (a, b, m) in enumerate(ways))
    return f"""
{opening("choice", "must", "2", "הבחירה, ולמה")}
  {own_words("choice", words["choice"])}

  <h3>עובדות לבחירה</h3>
  <p>מספרים שעוזרים לבחור. כולם על ה-test, מאותם חיזויים כמו הטבלה בפרק 1.</p>
  <ul class="reasons">{"".join(facts)}</ul>

  <h3>איזו טעות יקרה יותר?</h3>
  <p>במפגש 8 ראינו שלא לכל טעות אותו מחיר. מה יקר יותר ל-Dummy, הערכת חסר או הערכת יתר? זו החלטה של הצוות. מה כל אחת מהן גורמת:</p>
  <ul class="reasons">
    <li><strong>הערכת חסר:</strong> {UNDER_COSTS}</li>
    <li><strong>הערכת יתר:</strong> {OVER_COSTS}</li>
  </ul>
  <p>הכלי הזה מראה אם הבחירה תלויה בהחלטה הזו: הזיזו את הסמן, וכל מודל מקבל ציון שבו הטעות היקרה שוקלת יותר. ביחס 1:1 הציון הוא בדיוק ה-MAE.</p>
  <div class="slider-row">
    <span class="end">הערכת יתר יקרה פי 10</span>
    <input type="range" id="cost-ratio" min="0" max="{len(RATIOS) - 1}" step="1" value="{len(RATIOS) // 2}" dir="ltr" aria-label="היחס בין המחיר של הערכת חסר למחיר של הערכת יתר">
    <span class="end">הערכת חסר יקרה פי 10</span>
  </div>
  <p class="readout" id="cost-readout" aria-live="polite">שתי הטעויות באותו מחיר: {escape(TINY[chosen])} ראשון ({n["cost"][chosen][len(RATIOS) // 2]:.3f}°).</p>
  <ol class="rank" id="cost-rank"></ol>
  {chart_cost(n)}
  <p>{f"בכל יחס, מ-1:10 ועד 10:1, {name} במקום הראשון." if always else f"{name} לא במקום הראשון בכל יחס: בגרף רואים איפה זה מתהפך."}</p>

  <h3>טוב מדי בשביל להיות אמיתי?</h3>
  <p>במפגש 8: שיפור גדול מדי על ה-baseline אומר שה-baseline חלש, או שיש התאמת יתר. ויש גם סיבה שלישית: דליפה. כאן המספרים של שלושתן. מה הם אומרים, במשפט אחד על התאמת יתר ובמשפט אחד על דליפה, כותב איתן <a href="{NOTEBOOK}">במחברת של M3</a> (פרק 6).</p>
  <ul class="reasons">
    <li><strong>ה-baseline:</strong> הוא תמיד אומר את הממוצע, ולא מסתכל על המהירות. מולו הטעות של {name} קטנה ב-{pct(1 - c["all"]["mae"] / mean["all"]["mae"], 0)}. מול הכלל הפשוט, שכן מסתכל על המהירות, היא קטנה ב-{pct(1 - c["all"]["mae"] / line["all"]["mae"], 0)}.</li>
    <li><strong>התאמת יתר:</strong> על ההרצות שלמד מהן {name} טועה {deg(c["train_mae"])}, ועל הרצות שלא ראה {deg(c["fold_mae"])}. עץ החלטה בודד: {deg(tree["train_mae"])} מול {deg(tree["fold_mae"])}. בגרף בסוף הפרק: הטעות אחרי כל סבב של העצים.</li>
    <li><strong>דליפה, וחלוקה אחרת:</strong> שלוש דרכים אחרות לאמן ולבדוק את אותו מודל, והטעות שיוצאת בכל אחת:</li>
  </ul>
  <div class="scroll"><table class="small ways">
    <thead><tr><th scope="col">הדרך</th><th scope="col">מה שונה בה</th><th scope="col">MAE על ה-test</th><th scope="col">נראה טוב יותר</th></tr></thead>
    <tbody>{rows}</tbody>
  </table></div>
  <p class="note">כל השורות בטבלה הזו: אותו מודל ואותה הגדרה, 5 קבוצות. הן מחושבות מחדש ב-{code("scripts/m3_extra.py")}. והרצפה: גם מודל מושלם של 19 הקלטים האלה היה טועה {deg(floor["mae_all"])}, כי ב-{pct(floor["shared_share"], 0)} מהשורות יש שורה אחרת עם אותם 19 קלטים ופיגור אחר.</p>
  {chart_rounds(n)}
  </div>
</section>"""


def visual(lag: float, said: float, top: float) -> str:
    """A small picture of one row: what was (a ring) and what the model said (a dot), on 0..top degrees."""
    w = 120
    xa, xb = 6 + (w - 12) * min(lag, top) / top, 6 + (w - 12) * min(said, top) / top
    return (f'<svg class="mini" viewBox="0 0 {w} 16" aria-hidden="true"><line class="mini-axis" x1="6" x2="{w - 6}" y1="8" y2="8"/>'
            f'<line class="mini-gap" x1="{min(xa, xb):.1f}" x2="{max(xa, xb):.1f}" y1="8" y2="8"/>'
            f'<circle class="mini-was" cx="{xa:.1f}" cy="8" r="4"/><circle class="mini-said" cx="{xb:.1f}" cy="8" r="3"/></svg>')


def shoulder_words(moving: bool, speed: float) -> str:
    arrow = "↑" if speed > 0 else "↓"
    return f'זזה {arrow} <bdi dir="ltr">{abs(speed):.0f}°/s</bdi>' if moving else "עומדת"


def row_html(i: int, r, top: float) -> str:
    diff = r["said"] - r["lag"]
    way = "אמר יותר" if diff > 0.005 else ("אמר פחות" if diff < -0.005 else "בדיוק")
    big = abs(diff) > WRONG_BY
    tag = f' <span class="tag">{"הערכת יתר" if diff > 0 else "הערכת חסר"}</span>' if big else ""
    cls = ' class="big"' if big else (' class="moving"' if r["moving"] else "")
    label = str(r["run"]) if r["test"] == "show" else f'{r["run"]} · {r["test"]}'
    return (f"<tr{cls}>"
            f'<td class="num">{i}</td><td>{ltr(label)}</td><td class="num">{r["t"]:.1f}</td><td>{shoulder_words(r["moving"], r["speed"])}</td>'
            f'<td class="num">{deg(r["lag"], 2)}</td><td class="num">{deg(r["said"], 2)}</td>'
            f'<td class="num">{deg(abs(diff), 2)} <span class="way">{way}</span>{tag}</td>'
            f'<td>{state("bad", "לא") if big else state("good", "כן")}</td>'
            f'<td class="vis">{visual(r["lag"], r["said"], top)}</td>'
            f'<td class="num extra">{deg(r["pred_mean"], 2)}</td><td class="num extra">{deg(r["pred_line"], 2)}</td></tr>')


def rows_table_body(n: dict) -> tuple[str, str, float]:
    s = n["sample"]
    top = float(np.ceil(max(s["lag"].max(), s["said"].max()) * 2) / 2)
    body = "".join(row_html(i, r, top) for i, (_, r) in enumerate(s.iterrows(), 1))
    sm = n["sample_mae"]
    foot = (f'<tr><th scope="row" colspan="4">הממוצע של 30 השורות</th><td class="num">{deg(s["lag"].mean(), 3)}</td>'
            f'<td class="num">{deg(s["said"].mean(), 3)}</td><td class="num"><strong>{deg(sm[n["chosen"]])}</strong> <span class="way">MAE</span></td>'
            f'<td class="num"><strong>{n["sample_right"]}</strong> <span class="way">מתוך {ROWS}</span></td><td class="vis"></td>'
            f'<td class="num extra">{deg(sm["mean"])} <span class="way">MAE</span></td><td class="num extra">{deg(sm["line"])} <span class="way">MAE</span></td></tr>')
    return body, foot, top


def section_rows(n: dict) -> str:
    body, foot, top = rows_table_body(n)
    return f"""
{opening("rows", "must", "3", "30 שורות אקראיות מה-test: מה היה, מה המודל אמר, והאם צדק")}
  <p>כל שורה היא רגע אחד (1/30 שנייה) בהרצה. <strong>מה היה:</strong> בכמה מעלות הכתף באמת פיגרה אחרי הפקודה. <strong>מה המודל אמר:</strong> החיזוי של מודל שלא ראה את ההרצה הזו. <strong>צדק?</strong> כן, כשהמודל טעה עד {WRONG_BY:g}°, ולא, כשטעה יותר (אותו קו כמו בטבלה של פרק 1). השורות הוגרלו מכל {n["n"]:,} השורות של ה-test, עם seed={SEED_ROWS} שנקבע לפני שראיתי אותן, והן ממוינות לפי ההרצה.</p>
  <div class="controls">
    <label class="check"><input type="checkbox" id="show-extra"> להראות גם מה אמרו ה-baseline והכלל הפשוט</label>
    <button type="button" class="btn" id="draw-30" data-icon="dice">להגריל 30 שורות אחרות</button>
    <button type="button" class="btn ghost" id="back-30" data-icon="back" hidden>חזרה ל-30 השורות של ההגשה</button>
  </div>
  <p class="readout" id="draw-status" aria-live="polite">אלה 30 השורות של ההגשה (seed={SEED_ROWS}).</p>
  <div class="scroll"><table class="rows" id="rows-table" data-top="{top:g}">
    <thead><tr>
      <th scope="col">#</th><th scope="col">ההרצה</th><th scope="col">שנייה</th><th scope="col">הכתף</th>
      <th scope="col">מה היה</th><th scope="col">מה המודל אמר</th><th scope="col">הטעות</th><th scope="col">צדק?</th>
      <th scope="col" class="vis"><span class="key-inline"><i class="key ring"></i>היה</span> <span class="key-inline"><i class="key dot s-model"></i>אמר</span></th>
      <th scope="col" class="extra">ה-baseline אמר</th><th scope="col" class="extra">הכלל אמר</th>
    </tr></thead>
    <tbody id="rows-body">{body}</tbody>
    <tfoot id="rows-foot">{foot}</tfoot>
  </table></div>
  <p class="note">{ltr("show")}: הרצה של ההצגה. {ltr("edge")}: בדיקת קצה, תנועה שנבנתה כדי לדחוק את הזרוע, ושמה אחרי הנקודה. "זזה": הפקודה של הכתף זזה לפחות {MOVING:g}° בשנייה (↑ למעלה, ↓ למטה). שורה צבועה: טעות של יותר מ-{WRONG_BY:g}°. בתמונה הקטנה, הסקאלה מ-0° עד <span id="mini-top">{top:g}</span>°.</p>
  <p id="rows-summary">ב-30 השורות האלה: המודל צדק ב-{n["sample_right"]} מתוך {ROWS}, {how_many(n["sample_moving"], "שורה אחת של תנועה", "שורות של תנועה")}, {how_many(n["sample_under"], "הערכת חסר אחת", "הערכות חסר")} {and_(how_many(n["sample_over"], "הערכת יתר אחת", "הערכות יתר"))} של יותר מ-{WRONG_BY:g}°.</p>
  </div>
</section>"""


def section_explain(n: dict, words: dict) -> str:
    """Part 4: the 30 rows against the whole test, and one row the model got wrong. The explanation is the operator's
    own words (the brief: the students write it); here only the numbers behind it, and the row itself."""
    chosen, models = n["chosen"], n["models"]
    s, w = n["sample_mae"], n["worst"]
    mae = models[chosen]["all"]["mae"]
    right = n["sample_right"]
    compare = [
        (escape(SHORT[chosen]), deg(s[chosen]), deg(mae)),
        ("ה-baseline", deg(s["mean"]), deg(models["mean"]["all"]["mae"])),
        ("הכלל הפשוט", deg(s["line"]), deg(models["line"]["all"]["mae"])),
        ("שורות שבהן הכתף זזה", f"{n['sample_moving']} מתוך {ROWS} ({n['sample_moving'] / ROWS:.0%})", pct(n["moving_share"])),
        (f"המודל צדק (טעה עד {WRONG_BY:g}°)", f"{right} מתוך {ROWS} ({right / ROWS:.0%})", pct(n["right_all"])),
    ]
    rows = "".join(f'<tr><th scope="row">{a}</th><td class="num">{b}</td><td class="num">{c}</td></tr>' for a, b, c in compare)
    f = {p["rows"]: p for p in n["funnel"]}
    w_label = str(w["run"]) if w["test"] == "show" else f'{w["run"]} · {w["test"]}'
    w_index = next(i for i, r in enumerate(n["run_list"]) if r["name"] == w["run"])
    diff = w["said"] - w["lag"]
    wrong = ROWS - right
    if wrong == 0:
        head, lead = "השורה עם הטעות הגדולה ביותר", f"ב-30 השורות אין שורה שהמודל טעה בה ביותר מ-{WRONG_BY:g}°. זו השורה עם הטעות הגדולה ביותר:"
    elif wrong == 1:
        head, lead = "השורה שהמודל טעה בה", f"ב-30 השורות יש שורה אחת שהמודל טעה בה ביותר מ-{WRONG_BY:g}°:"
    else:
        head, lead = "שורה שהמודל טעה בה", f"ב-30 השורות יש {wrong} שורות שהמודל טעה בהן ביותר מ-{WRONG_BY:g}°. זו עם הטעות הגדולה ביותר:"
    card = [
        ("בטבלה של פרק 3", f"שורה {n['worst_pos']}"), ("ההרצה", ltr(w_label)), ("השנייה", f"{w['t']:.1f}"),
        ("הכתף", shoulder_words(w["moving"], w["speed"])), ("מה היה", deg(w["lag"], 2)), ("מה המודל אמר", deg(w["said"], 2)),
        ("הטעות", f"{deg(w['err'], 2)}, {'הערכת יתר: אמר יותר ממה שהיה' if diff > 0 else 'הערכת חסר: אמר פחות ממה שהיה'}"),
        ("מהטעות של 30 השורות", pct(n["worst_share"], 0)),
    ]
    card_html = "".join(f"<div><dt>{a}</dt><dd>{b}</dd></div>" for a, b in card)
    k = n["like_worst"]
    where = f'כולן מהרצה אחת (<span class="whole">{ltr(k["as_fast_runs"][0])}</span>)' if len(k["as_fast_runs"]) == 1 else f"מ-{len(k['as_fast_runs'])} הרצות"
    seen = (f'<p id="like-worst"><strong>כמה תנועות כאלה המודל ראה:</strong> המודל שחזה את השורה הזו למד מ-{k["learned"]:,} שורות. '
            f'ב-{k["as_fast"]} מהן ({pct(k["as_fast"] / k["learned"], 2)}) הפקודה של הכתף זזה ב-{k["speed"]}° בשנייה ומעלה, {where}. '
            f'הנענוע: בשנייה שלפני השורה הזו הפקודה הפכה כיוון {k["turns"]} פעמים. בשורות שמהן המודל למד היא הפכה כיוון '
            f'לכל היותר {k["turns_learned"]} פעמים בשנייה.</p>')
    facts = [
        f"<li><strong>הטעויות בכל ה-test:</strong> בחצי מהשורות המודל טועה פחות מ-{deg(n['median_err'])}. 1% הטעויות הגדולות "
        f"({n['top_rows']:,} שורות, כל אחת יותר מ-{deg(n['top_min'], 2)}) הן {pct(n['top_share'], 0)} מכל הטעות, ו-5% הגדולות הן "
        f"{pct(n['top5_share'], 0)} ממנה.</li>",
        f"<li><strong>30 שורות אקראיות:</strong> הסיכוי שתהיה ביניהן לפחות אחת מ-1% הטעויות הגדולות הוא {pct(n['top_in_30'], 0)}.</li>",
        f"<li><strong>{DRAWS:,} הגרלות של 30 שורות:</strong> הטעות הממוצעת של המודל יצאה בין {deg(n['spread_low'])} ל-{deg(n['spread_high'])} "
        f"ב-95% מהן, וב-{pct(n['below_all'], 0)} מהן היא יצאה קטנה מ-{deg(mae)} (הגרף הראשון למטה). גם כשבכל הגרלה יש בדיוק "
        f"{n['strata_k']} שורות של תנועה, כמו בכל ה-test: בין {deg(n['strata_low'])} ל-{deg(n['strata_high'])}.</li>",
        f"<li><strong>מי טוב יותר:</strong> {share_of_draws(n['beats_mean'])} המודל טעה פחות מה-baseline, "
        f"ו{share_of_draws(n['beats_line'])} פחות מהכלל הפשוט.</li>",
        f"<li><strong>יותר שורות:</strong> ב-95% מההגרלות, עם 100 שורות הטעות יוצאת בין {deg(f[100]['low'])} ל-{deg(f[100]['high'])}, "
        f"עם 1,000 בין {deg(f[1000]['low'])} ל-{deg(f[1000]['high'])}, ועם 10,000 בין {deg(f[10000]['low'])} ל-{deg(f[10000]['high'])} "
        f"(הגרף השני). לטווח של ±10% צריך בערך {n['rows_for_10']:,} שורות.</li>",
    ]
    return f"""
{opening("explain", "must", "4", "ההסבר: ה-30 מול כל ה-test, ושורה שהמודל טעה בה")}
  <div class="scroll"><table class="small">
    <thead><tr><th scope="col"></th><th scope="col">על 30 השורות</th><th scope="col">על כל ה-test ({n["n"]:,} שורות)</th></tr></thead>
    <tbody>{rows}</tbody>
  </table></div>
  {own_words("explain", words["explain"])}

  <h3>{head}</h3>
  <p>{lead}</p>
  <div class="row-card">
    <dl>{card_html}</dl>
    <p><a href="#run" class="jump" data-run="{w_index}" data-t="{w["t"]:.3f}">לראות את הרגע הזה בפרק ב</a></p>
  </div>
  {own_words("wrong", words["wrong"])}
  {seen}

  <h3>המספרים מאחורי ההסבר</h3>
  <ul class="reasons">{"".join(facts)}</ul>
  {chart_histogram(n)}
  {chart_funnel(n)}
  </div>
</section>"""


def share_of_draws(share: float) -> str:
    """'in all the draws' only when it is all of them; otherwise the share, never rounded up to 100%."""
    if share == 1.0:
        return f"בכל {DRAWS:,} ההגרלות"
    return f"ב-{np.floor(share * 1000) / 10:.1f}% מההגרלות"


def section_where(n: dict) -> str:
    chosen = n["chosen"]
    bins = n["analysis"]["errors"]["by_speed"]
    still, fastest = bins[0], bins[-1]
    beats = all(b[chosen] < b["line"] and b[chosen] < b["mean"] for b in bins)
    g = n["analysis"]["errors"]["gravity"]
    hardest = n["analysis"]["new_kind"]["hardest"]
    return f"""
{opening("where", "beyond", "א", "איפה המודל טועה")}
  <p>ב-{pct(still["share"], 0)} מהשורות הכתף כמעט לא זזה (פחות מ-1° בשנייה), ושם המודל טועה רק {deg(still[chosen])}. ככל שהתנועה מהירה יותר הטעות גדלה, עד {deg(fastest[chosen])} מעל {fastest["speed"].replace("+", "")}° בשנייה. בתנועות כאלה יש רק {pct(fastest["share"])} מהשורות, כך שהמודל ראה מעט דוגמאות שלהן. {"בכל טווח מהירות המודל מנצח גם את ה-baseline וגם את הכלל הפשוט." if beats else ""}</p>
  {chart_speed(n)}
  <p>הכובד: כשהכתף מרימה את הזרוע לכיוון זקוף, נגד הכובד, היא מפגרת בממוצע {deg(g["lifting"]["lag"], 2)}, וכשהיא מורידה אותה, {deg(g["lowering"]["lag"], 2)}. המודל אומר {deg(g["lifting"]["predicted"], 2)} ו-{deg(g["lowering"]["predicted"], 2)}: הוא למד את הכובד מהפקודות בלבד, מהזווית ומהכיוון.</p>
  {chart_runs(n)}
  <p>ההרצות הקשות ביותר הן בדיקות קצה שנבנו כדי לדחוק את הזרוע: {", ".join(ltr(h["test"]) for h in hardest[:4])}. כשמחלקים לפי <em>סוג</em> הבדיקה ולא לפי הרצה, כך שהמודל אף פעם לא ראה את סוג התנועה שעליו הוא נבדק, הוא טועה {deg(n["analysis"]["new_kind"]["mae_all"])} (מול {deg(n["models"][chosen]["fold_mae"])}): הוא מחזיק גם בתנועה מסוג חדש.</p>
  </div>
</section>"""


def section_run(n: dict) -> str:
    runs = n["run_list"]
    default = n["worst"]["run"]
    options = []
    for source, title in (("show", "ההצגה"), ("edge", "בדיקות הקצה")):
        opts = "".join(f'<option value="{i}"{" selected" if r["name"] == default else ""}>{escape(r["label"])}</option>'
                       for i, r in enumerate(runs) if r["source"] == source)
        options.append(f'<optgroup label="{title}">{opts}</optgroup>')
    return f"""
{opening("run", "beyond", "ב", "הרצה אחת, רגע אחרי רגע")}
  <p>בחרו הרצה, ותראו כל 1/30 שנייה שלה: מה שנמדד מול מה שהמודל אמר, ממודל שלא ראה את ההרצה הזו. מתחת: הפקודה של הכתף, כדי לראות מתי היא זזה. (בפעם הראשונה נטען קובץ של כל שורות ה-test, {ROWS_SIZE_PLACEHOLDER}.)</p>
  <div class="controls">
    <label class="field">ההרצה <select id="run-select">{"".join(options)}</select></label>
    <label class="field">החלון <select id="run-window"><option value="0">כל ההרצה</option><option value="60">60 שניות</option><option value="20">20 שניות</option></select></label>
    <label class="field grow" id="run-start-wrap" hidden>מאיפה <input type="range" id="run-start" min="0" max="100" value="0" dir="ltr"></label>
    <label class="check"><input type="checkbox" id="run-rule"> גם הכלל הפשוט</label>
  </div>
  <p class="readout" id="run-stats" aria-live="polite"></p>
  <figure class="chart live" id="fig-run">
    <div class="screen">
    {legend([("s-measured", "מה שנמדד", "line"), ("s-model", "מה שהמודל אמר", "line"), ("s-rule", "הכלל הפשוט", "line")])}
    <div class="plot"><svg id="run-chart" viewBox="0 0 720 260" role="img" aria-label="הפיגור שנמדד והחיזוי, לאורך ההרצה" dir="ltr"></svg></div>
    <div class="plot"><svg id="run-command" viewBox="0 0 720 156" role="img" aria-label="הפקודה של הכתף לאורך ההרצה" dir="ltr"></svg></div>
    </div>
    <figcaption>למעלה: הפיגור של הכתף, מעלות. למטה: הפקודה של הכתף, מעלות. הזיזו את העכבר (או את האצבע) על הגרף כדי לראות כל רגע.</figcaption>
  </figure>
  </div>
</section>"""


ROWS_SIZE_PLACEHOLDER = "__ROWS_SIZE__"


def section_live(n: dict) -> str:
    info = n["info"]
    trees = len(n["model"][-1]._predictors)
    nodes = sum(len(p[0].nodes) for p in n["model"][-1]._predictors)
    low, high = int(n["low"]), int(n["high"])
    return f"""
{opening("live", "beyond", "ג", "המודל רץ כאן, בתוך העמוד")}
  <p>בלי שרת ובלי Python: {trees} העצים של המודל ({nodes:,} צמתים) נשמרו בקובץ קטן ({MODEL_SIZE_PLACEHOLDER}), והדפדפן מחשב איתם את החיזוי. וקטור של {len(FEATURES)} מספרים נכנס, ומספר אחד יוצא, בדיוק כמו באפליקציה. כמו באפליקציה, החיזוי הוא לזרוע בלי משא בצבת.</p>
  <p class="check-line" id="live-check" data-state="wait" aria-live="polite">המודל ייטען כשתגיעו לכאן.</p>
  <h3>מתכננים תנועה של הכתף</h3>
  <p class="note">שאר המפרקים נשארים בתנוחה הרגילה שלהם (החציון של כל מפרק בנתונים). המהירות עולה ויורדת במשך 0.2 שנייה, כמו בתנועות של Dummy.</p>
  <div class="controls sliders">
    <label class="field grow">מאיזו זווית: <output id="o-start" dir="ltr">−65°</output><input type="range" id="p-start" min="{low}" max="{high}" value="{max(low, -65)}" dir="ltr"></label>
    <label class="field grow">לאיזו זווית: <output id="o-end" dir="ltr">−45°</output><input type="range" id="p-end" min="{low}" max="{high}" value="{min(high, -45)}" dir="ltr"></label>
    <label class="field grow">באיזו מהירות: <output id="o-speed" dir="ltr">20°/s</output><input type="range" id="p-speed" min="5" max="60" value="20" dir="ltr"></label>
  </div>
  <div class="tiles four" id="live-tiles">
    <div class="tile"><div class="v" id="t-peak">—</div><div class="l">הפיגור הגדול ביותר הצפוי</div></div>
    <div class="tile"><div class="v" id="t-band">—</div><div class="l">הטווח באותו רגע (8 פעמים מתוך 10)</div></div>
    <div class="tile"><div class="v" id="t-back">—</div><div class="l">אותה תנועה בכיוון ההפוך</div></div>
    <div class="tile"><div class="v" id="t-slow">—</div><div class="l">אותה תנועה בחצי מהמהירות</div></div>
  </div>
  <p class="readout" id="live-words" aria-live="polite"></p>
  <figure class="chart live" id="fig-live">
    <div class="screen">
    {legend([("s-model", "הפיגור הצפוי", "line"), ("s-model", "הטווח, 8 פעמים מתוך 10", "box"), ("s-command", "הפקודה של הכתף", "line")])}
    <div class="plot"><svg id="live-chart" viewBox="0 0 720 240" role="img" aria-label="הפיגור הצפוי בתנועה המתוכננת" dir="ltr"></svg></div>
    <div class="plot"><svg id="live-command" viewBox="0 0 720 138" role="img" aria-label="הפקודה של הכתף בתנועה המתוכננת" dir="ltr"></svg></div>
    </div>
    <figcaption>הקו הצהוב: החיזוי, כל 1/30 שנייה. האזור הצבוע סביבו: הטווח שבו הפיגור צפוי ליפול 8 פעמים מתוך 10 (בהרצות שהמודל לא ראה, {pct(info["band"]["all"], 0)} מהפיגורים נפלו בטווח כזה). למטה: הפקודה.</figcaption>
  </figure>
  <h3>יועץ המהירות: הכי מהר שאפשר, בלי לעבור סף</h3>
  <p>לאותה תנועה, בכל מהירות מ-2° עד 60° בשנייה: הפיגור הגדול ביותר הצפוי, והקצה העליון של הטווח. בוחרים סף, והיועץ מוצא את המהירות הגבוהה ביותר שעוד נשארת מתחתיו (וגם כל מהירות איטית ממנה).</p>
  <div class="controls sliders">
    <label class="field grow">הפיגור המרבי שמותר: <output id="o-limit">2.00°</output><input type="range" id="p-limit" min="0.5" max="5" step="0.25" value="2" dir="ltr"></label>
  </div>
  <div class="tiles three">
    <div class="tile"><div class="v" id="t-fast">—</div><div class="l">המהירות הגבוהה ביותר מתחת לסף</div></div>
    <div class="tile"><div class="v" id="t-safe">—</div><div class="l">וגם הקצה העליון של הטווח מתחת לסף</div></div>
    <div class="tile"><div class="v" id="t-time">—</div><div class="l">משך התנועה במהירות הראשונה</div></div>
  </div>
  <figure class="chart live" id="fig-advisor">
    <div class="screen">
    {legend([("s-model", "הפיגור הגדול ביותר הצפוי", "line"), ("s-base", "הקצה העליון של הטווח", "line"), ("ref", "הסף", "ref")])}
    <div class="plot"><svg id="advisor-chart" viewBox="0 0 720 238" role="img" aria-label="הפיגור הצפוי לפי מהירות התנועה" dir="ltr"></svg></div>
    </div>
    <figcaption>לכל מהירות, אותה תנועה בדיוק. מעל {FEW_ABOVE}° בשנייה כמעט אין דוגמאות בנתונים ({pct(n["few"])} מהתנועות), ולכן שם העקומה פחות אמינה.</figcaption>
  </figure>
  <details class="vector" id="live-vector-wrap" open>
    <summary>הווקטור שנכנס למודל ברגע של הפיגור הגדול ביותר, והמספר שיצא</summary>
    <div class="scroll"><table class="small" id="live-vector"><thead><tr><th scope="col">הקלט</th><th scope="col">השם בקוד</th><th scope="col">הערך</th></tr></thead><tbody></tbody></table></div>
  </details>
  </div>
</section>"""


MODEL_SIZE_PLACEHOLDER = "__MODEL_SIZE__"
CLEAR_WIN = 0.8  # part ד: "beats the rule" = at least 20% under the simple rule's error
FAR_FROM_TEST = 2.0  # part ד: "holds" = at most this many times the chosen model's error on the test


def future_status(model: float, line: float, mean: float, test: float) -> tuple[str, str, str]:
    """Part ד's verdict on the chosen model in a group of runs after training, from its MAE there, the simple rule's,
    the baseline's, and its own MAE on the test: (the state, the word, why, or "" when it holds). It holds only when it
    clearly beats the rule AND stays near its level on the test; beating the rule far above that level is weak."""
    if model > mean:
        return "bad", "נכשל", "גרוע מה-baseline"
    if model >= CLEAR_WIN * line:
        return "warn", "חלש", "הכלל הפשוט טוב ממנו" if model > line else "קרוב לכלל הפשוט"
    if model > FAR_FROM_TEST * test:
        return "warn", "חלש", "מנצח את הכלל, אבל רחוק מה-test"
    return "good", "מחזיק", ""


def section_future(n: dict) -> str:
    fut, after, chosen = n["extra"]["future"], n["after"], n["chosen"]
    test = n["models"][chosen]["all"]["mae"]
    groups = ["later", "right", "teleop", "cart"]
    names = after["group_names"]
    order = ["mean", "line", "ridge", "knn", "tree", "forest", chosen]
    head = "".join(f'<th scope="col"{" class=\"chosen-col\"" if k == chosen else ""}>{escape(TINY[k])}'
                   f'{"<span class=\"sub\"><span class=\"star\">נבחר</span></span>" if k == chosen else ""}</th>' for k in order)
    minutes = {g["group"]: g["minutes"] for g in after["groups"]}

    def row(title, data, rows, runs, extra=""):
        algs = [k for k in order if k not in ("mean", "line")]
        best = min(algs, key=lambda k: data[k]["mae_all"])
        base_best = min(order, key=lambda k: data[k]["mae_all"])
        cells = "".join(
            f'<td class="num{" win" if k == best else ""}{" chosen-col" if k == chosen else ""}">'
            f'{"<strong>" if k == best else ""}{deg(data[k]["mae_all"])}{"</strong>" if k == best else ""}</td>' for k in order)
        kind, word, why = future_status(data[chosen]["mae_all"], data["line"]["mae_all"], data["mean"]["mae_all"], test)
        held = state(kind, word) + (f'<span class="sub">{escape(why)}</span>' if why else "")
        best_note = f'<span class="sub">{escape(TINY[base_best])} הכי טוב כאן</span>' if base_best in ("mean", "line") else ""
        return (f'<tr{extra}><th scope="row">{escape(title)}<span class="setting">{runs} הרצות, {rows:,} שורות</span></th>{cells}'
                f'<td>{held}{best_note}</td></tr>')

    body = "".join(row(names[g], fut["groups"][g], fut["groups"][g][chosen]["rows"], fut["groups"][g]["runs"]) for g in groups)
    body += row("כל 24 ההרצות", fut["all"], fut["all"][chosen]["rows"], sum(fut["groups"][g]["runs"] for g in groups), ' class="total"')
    cart = fut["groups"]["cart"]
    stand = {(s["group"], s["side"]): s for s in after["stand"]["by_group"]}
    up_train, down_train, cart_up = stand[("train", "up")], stand[("train", "down")], stand[("cart", "up")]
    cart_runs = [r for r in after["runs"] if r["group"] == "cart"]
    caught = [r["drift_after_s"] for r in cart_runs if r["drift_after_s"] is not None]
    retrain = {r["key"]: r for r in after["retrain"]["rows"]}
    best_fix = min(after["retrain"]["rows"], key=lambda r: r["cart_all"])
    later, teleop = fut["groups"]["later"], fut["groups"]["teleop"]
    best_teleop = min((k for k in order if k not in ("mean", "line")), key=lambda k: teleop[k]["mae_all"])
    best_all = min((k for k in order if k not in ("mean", "line")), key=lambda k: fut["all"][k]["mae_all"])
    return f"""
{opening("future", "beyond", "ד", "אחרי האימון: test על העתיד")}
  <p>המודל למד מ-45 הרצות מ-10 ו-11 בנובמבר, כולן על אותו שולחן ועם הזרוע השמאלית. Dummy המשיך לעבוד: עוד הצגות, הזרוע הימנית, teleop, ובדצמבר שתי הזרועות על העגלה. 24 ההרצות האלה ({fut["all"][chosen]["rows"]:,} שורות, {sum(minutes.values()):.0f} דקות) הן test אמיתי על העתיד: אף מודל לא ראה אותן, ושום דבר במודלים לא שונה בגללן. כל חמשת המודלים וה-baseline והכלל למדו מאותן 45 הרצות.</p>
  <div class="scroll"><table class="compare future">
    <thead><tr><th scope="col">ההרצות</th>{head}<th scope="col">המודל שבחרתי</th></tr></thead>
    <tbody>{body}</tbody>
  </table></div>
  <p class="note">MAE על כל השורות. מודגש: המודל הטוב ביותר בכל שורה. <strong>מחזיק:</strong> טועה לפחות {1 - CLEAR_WIN:.0%} פחות מהכלל הפשוט, ועד פי {FAR_FROM_TEST:g} מהטעות שלו על ה-test ({deg(test)}). <strong>חלש:</strong> טוב מה-baseline, אבל לא מחזיק. <strong>נכשל:</strong> גרוע מה-baseline.</p>
  <ul class="reasons">
    <li><strong>על השולחן הוא מחזיק:</strong> {deg(later[chosen]["mae_all"])} בהצגות המאוחרות, ו-{deg(fut["groups"]["right"][chosen]["mae_all"])} על הזרוע הימנית, שאף מודל לא ראה.</li>
    <li><strong>ב-teleop</strong> אדם מזיז את זרוע ה-leader, בתנועות שלא היו באימון. כל המודלים חלשים שם, ו{escape(TINY[best_teleop])} קצת טוב יותר ({deg(teleop[best_teleop]["mae_all"])} מול {deg(teleop[chosen]["mae_all"])}). {"על כל 24 ההרצות יחד " + escape(TINY[best_all]) + " ראשון, בהפרש קטן: כמו ב-test, הם בתיקו." if best_all != chosen else ""}</li>
    <li><strong>על העגלה כולם נכשלים</strong>, גרוע אפילו מה-baseline ({deg(cart["mean"]["mae_all"])}): זה drift. כשהכתף עומדת בפקודה של {deg(after["stand"]["tall"], 0)}, היא נעצרת לפני הפקודה רק כשהפקודה הגיעה מלמטה, נגד הכובד. באימון זה קרה רק {up_train["stretches"]} פעמים (עד {deg(up_train["short_max"], 2)}), מול {down_train["stretches"]} עמידות שהגיעו מלמעלה (עד {deg(down_train["short_max"], 2)}). על העגלה כל {cart_up["stretches"]} העמידות הגיעו מלמטה, וחסרו בהן כ-{deg(cart_up["short_median"], 1)}. 19 הקלטים מסתכלים רק 0.2 שנייה אחורה, ולכן הם לא יודעים מאיזה צד הכתף הגיעה.</li>
    <li><strong>איך יודעים שזה קורה:</strong> שומר איטי, הממוצע של (מה שנמדד פחות מה שנחזה) ב-10 השניות האחרונות, עם קו של {deg(after["watch"]["line"], 2)} שנקבע מההצגות של האימון בלבד. הוא תפס {"את כל " + str(len(cart_runs)) if len(caught) == len(cart_runs) else f"{len(caught)} מתוך {len(cart_runs)}"} ההרצות על העגלה, אחרי {min(caught):.0f} עד {max(caught):.0f} שניות.</li>
    <li><strong>מה יתקן:</strong> אימון מחדש עם קלט עשרים, הצד שממנו הגיעה הכתף, ועם ההרצה הראשונה על העגלה: על ההרצה השנייה על העגלה הוא טועה {deg(best_fix["cart_all"])} במקום {deg(retrain["frozen"]["cart_all"])}. ההחלטה להחליף מודל היא של הצוות, ולכן באפליקציה עדיין רץ המודל של M3.</li>
  </ul>
  </div>
</section>"""


def section_inside(n: dict) -> str:
    imp = n["analysis"]["importance"]
    lc = n["analysis"]["learning_curve"]
    return f"""
{opening("inside", "beyond", "ה", "מה המודל למד")}
  <p>המודל מסתכל בעיקר על <strong>{escape(imp[0]["group"])}</strong>: כשמערבבים את הקלטים האלה בין השורות, הטעות גדלה ב-{deg(imp[0]["all"])}. אחריהם {escape(imp[1]["group"])} (+{imp[1]["all"]:.3f}°) ו{escape(imp[2]["group"])} (+{imp[2]["all"]:.3f}°). {escape(imp[3]["group"])} נראית לא חשובה (+{imp[3]["all"]:.3f}°), אבל רק כי {escape(imp[0]["group"])} כבר אומרים כמעט אותו דבר: כשמערבבים אחת מהן, השנייה מחפה עליה.</p>
  {chart_importance(n)}
  <p>עוד נתונים יעזרו: עם {lc[0]["runs"]:.0f} הרצות לאימון המודל טועה {deg(lc[0]["mae_all"])}, ועם {lc[-1]["runs"]:.0f} הרצות {deg(lc[-1]["mae_all"])}, והקו עוד יורד.</p>
  {chart_learning(n)}
  </div>
</section>"""


def section_reproduce(n: dict) -> str:
    info, chosen = n["info"], n["chosen"]
    files = [
        ("data/dummy_arm_clean.parquet", info["data"]["sha256"]),
        (f"models/{MODEL.name}", info["files"][MODEL.name]["sha256"]),
        (f"models/{BAND.name}", info["files"][BAND.name]["sha256"]),
    ]
    file_rows = "".join(f'<tr><td>{code(p)}</td><td><code dir="ltr" class="hash">{h[:16]}…</code></td></tr>' for p, h in files)
    v = info["versions"]
    return f"""
{opening("reproduce", "beyond", "ו", "לשחזר כל מספר")}
  <p>שום מספר בעמוד לא הוקלד ביד. כל מספר מחושב על ידי סקריפט מהקבצים שהסקריפטים הקודמים כתבו, ובדיקה אוטומטית נכשלת אם העמוד לא מעודכן. מהתיקייה הראשית של הריפו:</p>
<pre dir="ltr"><code>.venv/bin/python scripts/train_m3.py        # 5 models, 5 folds by run, nested settings (~5 min)
.venv/bin/python scripts/analyze_m3.py      # run-by-run wins, the floor, curves, importance (~2 min)
.venv/bin/python scripts/check_new_runs.py  # the 24 runs after training (~1 min)
.venv/bin/python scripts/m3_extra.py        # too good to be true + every model on the future (~1 min)
.venv/bin/python scripts/m3_page_v2.py      # this page and its two data files (seconds)
.venv/bin/pytest                            # the tests, among them: this page is up to date</code></pre>
  <div class="cols">
    <div><h3>הקבצים שנבדקו</h3><div class="scroll"><table class="small"><thead><tr><th scope="col">הקובץ</th><th scope="col">SHA-256</th></tr></thead><tbody>{file_rows}</tbody></table></div>
      <p class="note">אימון מחדש מייצר את קובץ המודל זהה עד הבית האחרון. אותם hash-ים בדיוק כתובים ב-{code("models/m3_model_info.json")}.</p></div>
    <div><h3>ההגרלות והגרסאות</h3><ul class="plain">
      <li>30 השורות: {code(f"seed={SEED_ROWS}")}. {DRAWS:,} ההגרלות: {code(f"seed={SEED_DRAWS}")}. ה-bootstrap של ההרצות: {BOOT:,} הגרלות, {code(f"seed={SEED_BOOT}")}.</li>
      <li>הגרסאות: {ltr(f'Python {v["python"]}, scikit-learn {v["scikit-learn"]}, numpy {v["numpy"]}, pandas {v["pandas"]}')}.</li>
      <li>המודל: {code(info["algorithm"])} עם {code(info["setting"])}. {len(FEATURES)} קלטים. אומן ב-{info["trained_on"]}.</li>
    </ul></div>
  </div>
  </div>
</section>"""


NAV = {"table": "ההשוואה", "choice": "הבחירה", "rows": "30 שורות", "explain": "ההסבר", "where": "איפה טועה",
       "run": "הרצה אחת", "live": "המודל חי", "future": "העתיד", "inside": "מה למד", "reproduce": "שחזור"}  # the bar at the top


def section_head(n: dict) -> str:
    models, chosen = n["models"], n["chosen"]
    c, mean, line = models[chosen]["all"], models["mean"]["all"], models["line"]["all"]
    lk = f"{WRONG_BY:g}"
    wrong = c["under"][lk] + c["over"][lk]
    return f"""
<header class="hero">
  <div class="wrap">
    <div class="hero-bar">
      <p class="wordmark" dir="ltr">Dummy Arm Watch</p>
      <ul class="hero-links">
        <li><a href="{APP}">האפליקציה</a></li><li><a href="{REPO}">הקוד ב-GitHub</a></li><li><a href="{CARD}">כרטיס המודל</a></li><li><a href="{BASELINE_MD}">{ltr("baseline.md")}</a></li>
      </ul>
      <button type="button" class="theme" id="theme" aria-label="בהיר או כהה"></button>
    </div>
    <div class="hero-grid">
      <div class="hero-text">
        <p class="who">אבן דרך M3 בקורס וייב קודינג עם קלוד, אוניברסיטת אריאל. איתן ג'וסף (לבד, בכל התפקידים).</p>
        <h1><span class="vh">{ltr("Dummy Arm Watch")}: </span>מודל שחוזה בכמה מעלות הכתף של הזרוע תפגר אחרי הפקודה</h1>
        <p class="lead">הזרוע של Dummy מגיעה לכל פקודה קצת באיחור. המודל מקבל רק את הפקודות, שידועות עוד לפני שהזרוע זזה, וחוזה בכמה מעלות הכתף תהיה מאחור, 30 פעמים בשנייה. העמוד הזה הוא ההגשה של M3: ארבעת הדברים שהמשימה מבקשת, ואחריהם הבדיקות שעשיתי מעבר לזה.</p>
      </div>{chart_hero(n)}
    </div>
    <div class="stats">
      <div class="main"><div class="v">{deg(c["mae"])}</div><div class="l">הטעות הממוצעת של המודל שבחרתי, על ה-test</div></div>
      <div><div class="v">פי {times(mean["mae"], c["mae"])}</div><div class="l">פחות מה-baseline, שתמיד אומר את הממוצע ({deg(mean["mae"])})</div></div>
      <div><div class="v">פי {times(line["mae"], c["mae"])}</div><div class="l">פחות מהכלל הפשוט של 2.12 ({deg(line["mae"])})</div></div>
      <div><div class="v">{pct(wrong)}</div><div class="l">מהשורות טעה ביותר מ-{WRONG_BY:g}°: {pct(c["under"][lk])} חסר, {pct(c["over"][lk])} יתר</div></div>
    </div>
  </div>
</header>"""


def section_sentence(n: dict) -> str:
    mean, line = n["models"]["mean"]["all"], n["models"]["line"]["all"]
    return f"""
<div class="sentence" role="group" aria-labelledby="h-sentence">
  <h2 class="small-h" id="h-sentence">השאלה במשפט אחד (מפגש 8)</h2>
  <dl>
    <div><dt>מי שואל</dt><dd>מי שמפעיל את Dummy, ותוכנת הבטיחות שלו.</dd></div>
    <div><dt>מה הוא רוצה לדעת</dt><dd>בכמה מעלות הכתף תהיה מאחורי הפקודה.</dd></div>
    <div><dt>מתי</dt><dd>לפני שהתנועה יוצאת, 30 פעמים בשנייה. המודל רואה רק את הפקודות של 0.2 השניות האחרונות.</dd></div>
    <div><dt>מה יעשה עם זה</dt><dd>יאט תנועה שתפגר יותר מדי, ויקבל התראה כשהזרוע מפגרת הרבה יותר ממה שנחזה: תקיעה, עומס או drift.</dd></div>
    <div><dt>ה-baseline</dt><dd>לחזות תמיד את הממוצע ({deg(mean["mae"])}), וגם הכלל הפשוט: קו ישר על מהירות הפקודה ({deg(line["mae"])}).</dd></div>
  </dl>
</div>"""


def section_brief(n: dict, words: dict) -> str:
    rule_beaten = all(n["models"][k]["all"]["mae"] < n["models"]["line"]["all"]["mae"] for k in n["algorithms"])
    must = [("table", "1", "שלושה מודלים (כאן חמישה) מול ה-baseline והכלל, בטבלה אחת על ה-test, עם שתי הטעויות"),
            ("choice", "2", "הבחירה, ולמה (במילים של איתן)"),
            ("rows", "3", "30 שורות אקראיות מה-test: מה היה, מה המודל אמר, והאם צדק"),
            ("explain", "4", "ההסבר: ה-30 מול כל ה-test, ושורה שהמודל טעה בה (במילים של איתן)")]
    written = {"choice": bool(words["choice"]), "explain": bool(words["explain"] and words["wrong"])}
    chip = lambda a: ('<span class="ok">יש</span>' if written.get(a, True)  # noqa: E731
                      else '<span class="ok wait">מחכה למילים של איתן</span>')
    beyond = [("where", "א", "איפה המודל טועה"), ("run", "ב", "הרצה אחת, רגע אחרי רגע"), ("live", "ג", "המודל רץ בתוך העמוד"),
              ("future", "ד", "test על העתיד: 24 הרצות אחרי האימון"), ("inside", "ה", "מה המודל למד"), ("reproduce", "ו", "לשחזר כל מספר")]
    m = "".join(f'<li><a href="#{a}"><span class="n">{b}</span> <span class="t">{c}</span></a>{chip(a)}</li>' for a, b, c in must)
    b = "".join(f'<li><a href="#{a}"><span class="n">{x}</span> <span class="t">{c}</span></a></li>' for a, x, c in beyond)
    bar = lambda items: "".join(f'<a href="#{a}"><b>{x}</b> {NAV[a]}</a>' for a, x, _ in items)  # noqa: E731
    return f"""
<nav class="brief" aria-label="מה המשימה ביקשה, ואיפה זה בעמוד">
  <div><h2 class="small-h">מה המשימה ביקשה</h2><ol class="toc">{m}</ol>
    <p class="note">{"הכלל הפשוט מ-2.12 לא ניצח אף אחד מהמודלים." if rule_beaten else "הכלל הפשוט מ-2.12 ניצח לפחות מודל אחד."}</p></div>
  <div><h2 class="small-h">ומעבר לזה</h2><ol class="toc beyond">{b}</ol></div>
</nav>
<nav class="sticky" aria-label="ניווט בעמוד"><div class="nav-in">{bar(must)}<span class="sep"></span>{bar(beyond)}</div><span class="progress" aria-hidden="true"></span></nav>"""


def section_method(n: dict) -> str:
    return f"""
<section class="method" aria-labelledby="h-method">
  <div class="sec">
  <h2 id="h-method" class="small-h">מה זה ה-test כאן</h2>
  <p>יש {n["n"]:,} שורות, כל אחת רגע של 1/30 שנייה, מ-{n["runs"]} הרצות של הזרוע. חילקתי את ההרצות ל-5 קבוצות. בכל פעם מודל למד מ-4 קבוצות ונבדק על החמישית, שאת ההרצות שלה לא ראה. גם ההגדרות של כל מודל (למשל כמה עלים יש לעץ) נבחרו בתוך 4 הקבוצות בלבד. כך כל שורה קיבלה חיזוי ממודל שלא ראה את ההרצה שלה, וכל השורות יחד הן ה-test.</p>
  <p>החלוקה היא לפי הרצה ולא לפי שורה: שורות סמוכות באותה הרצה כמעט זהות, ומודל שראה אחת מהן "מכיר" את השנייה. בפרק 2 רואים כמה זה היה מייפה את התוצאה.</p>
  {chart_folds(n)}
  </div>
</section>"""


def steady(values) -> list[float]:
    """The values with 12 significant digits. A power (RATIOS) can end in another 16th digit on Linux than on a Mac,
    and then the page built on GitHub would not be the page built here, to the byte."""
    return [float(f"{v:.12g}") for v in values]


def page_data(n: dict) -> dict:
    """What the page's code needs, as JSON inside the page."""
    chosen = n["chosen"]
    info = n["info"]
    keep = ("mae", "rmse", "med", "p90", "p99", "max", "bias", "r2", "under", "over", "low", "high", "diff", "diff_low", "diff_high")
    models = []
    for key in KEYS:
        e = n["models"][key]
        models.append({
            "key": key, "name": e["name"], "tiny": e["tiny"], "kind": e["kind"], "setting": e["setting"],
            "chosen": e["chosen"], "wins": e.get("wins"),
            **{scope: {k: e[scope][k] for k in keep if k in e[scope]} for scope in ("all", "moving")},
        })
    return {
        "chosen": chosen, "keys": KEYS, "models": models, "lines": [f"{t:g}" for t in LINES], "wrongBy": WRONG_BY,
        "n": n["n"], "nMoving": int(n["pred"]["moving"].sum()),
        "ratios": steady(RATIOS), "cost": {k: steady(n["cost"][k]) for k in KEYS}, "costChart": COST_CHART,
        "rows": ROWS, "seedRows": SEED_ROWS, "official": n["pick"].tolist(),
        "sampleMae": n["sample_mae"][chosen], "testMae": n["models"][chosen]["all"]["mae"],
        "baseMae": n["models"]["mean"]["all"]["mae"], "ruleMae": n["models"]["line"]["all"]["mae"],
        "moving": MOVING,
        "runs": [{k: r[k] for k in ("name", "label", "source", "start", "rows", "fold", "mean_pred", "seconds")}
                 | {"mae_model": r[f"mae_{chosen}"], "mae_line": r["mae_line"], "mae_mean": r["mae_mean"]} for r in n["run_list"]],
        "rowColumns": [[name, kind[1:], scale] for name, kind, scale in ROW_COLUMNS],
        "live": {
            "features": FEATURES, "names": [feature_name(f) for f in FEATURES], "joints": JOINTS, "joint": JOINT,
            "shoulder": JOINTS.index(JOINT), "moves": list(MOVES), "cycle": CYCLE, "upright": UPRIGHT,
            "rest": n["rest"], "low": n["low"], "high": n["high"], "topSpeed": n["top_speed"], "few": n["few"],
            "fewAbove": FEW_ABOVE, "ranges": info["input_ranges"], "band": {k: n["band"][k] for k in ("edges", "below", "above")},
            "bandHeld": info["band"]["all"], "check": info["check"],
        },
    }


def font_css() -> str:
    """The page's typeface, inside the page itself: no other server is asked for anything, and the title never shows
    in another font first. The ranges are the ones Google's own stylesheet gives the two files."""
    faces = []
    for name, chars in FONT_FACES:
        data = base64.b64encode((FONT_DIR / name).read_bytes()).decode("ascii")
        faces.append('@font-face { font-family: "Noto Sans Hebrew"; font-style: normal; font-weight: 100 900; font-stretch: 62.5% 100%; '
                     f'font-display: swap; src: url(data:font/woff2;base64,{data}) format("woff2"); unicode-range: {chars}; }}')
    return "\n".join(faces)


def page(n: dict, rows_size: int, model_size: int) -> str:
    css = CSS_FILE.read_text(encoding="utf-8")
    js = JS_FILE.read_text(encoding="utf-8")
    data = json.dumps(page_data(n), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    words = read_words()
    body = "".join([
        section_sentence(n), section_brief(n, words), section_method(n), section_table(n), section_choice(n, words), section_rows(n),
        section_explain(n, words),
        '\n<div class="band"><div class="wrap"><p class="band-t">מעבר למבוקש</p>'
        '<p>פרקים א עד ו: מה שבדקתי אחרי ארבעת הדברים שהמשימה ביקשה.</p></div></div>',
        section_where(n), section_run(n), section_live(n), section_future(n), section_inside(n), section_reproduce(n),
    ])
    body = body.replace(ROWS_SIZE_PLACEHOLDER, f"{rows_size / 1e6:.1f} MB").replace(MODEL_SIZE_PLACEHOLDER, f"{model_size / 1e3:.0f} KB")
    html = f"""<!doctype html>
<html lang="he" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dummy Arm Watch, M3: מודל שחוזה את הפיגור של הכתף</title>
<meta name="description" content="M3 של איתן ג'וסף בקורס וייב קודינג עם קלוד: חמישה מודלים מול ה-baseline והכלל הפשוט, הבחירה, 30 שורות מה-test וההסבר, ומעבר לזה: test על העתיד, והמודל עצמו רץ בעמוד.">
<meta name="color-scheme" content="light dark">
<meta name="theme-color" content="#f3c300">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='6' fill='%23f3c300'/%3E%3Cpath d='M5 21c4 0 4-10 8-10s4 6 7 6 3-3 7-3' fill='none' stroke='%231d1d1f' stroke-width='3' stroke-linecap='round'/%3E%3C/svg%3E">
<script>try{{var m=localStorage.getItem("m3-theme");if(m)document.documentElement.dataset.theme=m}}catch(e){{}}</script>
<style>{font_css()}
{css}</style>
</head>
<body>
<div class="tip" id="tip" role="tooltip" hidden></div>
{section_head(n)}
<main>
{body}
</main>
<footer class="foot"><div class="wrap">
  <p>כל מספר בעמוד מחושב על ידי {code("scripts/m3_page_v2.py")} מהקבצים שכתבו הסקריפטים של M3, ובדיקה אוטומטית ({code("tests/test_m3_page_v2.py")}) מוודאת שהעמוד ושני קובצי הנתונים שלו מעודכנים, ושהמודל שבעמוד חוזה בדיוק כמו המודל השמור. <a href="v1/">עמוד קצר יותר</a>: ארבעת החלקים של המשימה בלבד, בלי הפרקים שמעבר למבוקש.</p>
</div></footer>
<script id="page-data" type="application/json">{data}</script>
<script>{js}</script>
</body>
</html>
"""
    # "ה-baseline", "ב-README": a Hebrew prefix, a hyphen and a Latin word are one word, never broken after the hyphen.
    return re.sub(r"(?<=[\u05d0-\u05ea])-(?=[A-Za-z]|<(?:bdi|code)\b)", "-\u2060", html)


@functools.lru_cache(maxsize=1)
def build() -> dict[Path, bytes]:
    """The three files, by where they go."""
    n = numbers()
    rows = rows_bytes(n)
    model = model_bytes(n["model"])
    return {PAGE: page(n, len(rows), len(model)).encode("utf-8"), ROWS_BIN: rows, MODEL_BIN: model}


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, blob in build().items():
        path.write_bytes(blob)
        print(f"wrote {path.relative_to(ROOT)} ({len(blob) / 1e3:,.0f} KB)")
    import m3_page  # version 1, at docs/v1/: it shows the same words, so it is written again with them

    m3_page.PAGE.parent.mkdir(parents=True, exist_ok=True)
    m3_page.PAGE.write_text(m3_page.build(), encoding="utf-8")
    print(f"wrote {m3_page.PAGE.relative_to(ROOT)}")
