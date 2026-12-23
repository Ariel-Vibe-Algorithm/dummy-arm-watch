"""The M3 model and what the scripts wrote: the files are the ones that were checked, the table tells the truth,
the model beats the baseline, and it behaves like the arm."""

import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from conftest import ROOT
from features import FEATURES, from_commands, plan_move, predict_band, predict_lag


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_model_files_are_the_ones_that_were_checked(info):
    for name, entry in info["files"].items():
        assert sha256(ROOT / "models" / name) == entry["sha256"], f"{name} changed after train_m3.py checked it"


def test_the_data_is_the_data_it_learned(info):
    assert sha256(ROOT / info["data"]["file"]) == info["data"]["sha256"]


def test_the_model_is_a_pipeline_that_scales_first(model, info):
    assert isinstance(model, Pipeline)
    assert isinstance(model.steps[0][1], StandardScaler)
    assert type(model[-1]).__name__ == info["algorithm"]
    assert list(model.feature_names_in_) == FEATURES


def test_the_baselines_are_the_ones_of_baseline_md(comparison):
    assert comparison.loc["mean", "mae_all"] == pytest.approx(0.495, abs=0.001)
    assert comparison.loc["mean", "mae_moving"] == pytest.approx(1.346, abs=0.001)
    assert comparison.loc["line", "mae_all"] == pytest.approx(0.195, abs=0.001)
    assert comparison.loc["line", "mae_moving"] == pytest.approx(0.635, abs=0.001)


def test_five_algorithms_and_the_best_one_was_chosen(comparison, info):
    algorithms = comparison[comparison["kind"] == "algorithm"]
    assert list(algorithms.index) == ["ridge", "knn", "tree", "forest", "hgb"] and algorithms["chosen"].sum() == 1
    assert info["chosen"] == algorithms["mae_all"].idxmin() == algorithms.index[algorithms["chosen"]][0]
    chosen = comparison.loc[info["chosen"]]
    for baseline in ("mean", "line"):
        assert chosen["mae_all"] < comparison.loc[baseline, "mae_all"]
        assert chosen["mae_moving"] < comparison.loc[baseline, "mae_moving"]


def test_the_table_is_what_the_predictions_say(clean, predictions, comparison):
    """The KPI again, from the prediction of every row, with the same 5 folds by run: the table must agree."""
    assert (predictions["run"].to_numpy() == clean["run"].astype(str).to_numpy()).all()
    folds = [test for _, test in GroupKFold(n_splits=5).split(clean, groups=clean["run"])]
    moving = predictions["moving"].to_numpy()
    for key in comparison.index:
        err = (predictions["lag"] - predictions[f"pred_{key}"]).abs().to_numpy()
        assert np.mean([err[t].mean() for t in folds]) == pytest.approx(comparison.loc[key, "mae_all"], abs=1e-3), key
        assert np.mean([err[t][moving[t]].mean() for t in folds]) == pytest.approx(comparison.loc[key, "mae_moving"], abs=1e-3), key


def test_the_model_predicts_as_in_training(model, info):
    """The 40 fixed cycles of the card: the saved model predicts exactly what it predicted when it was trained (the app
    runs the same check wherever it runs, as the web version with another scikit-learn)."""
    again = predict_lag(model, pd.DataFrame(info["check"]["inputs"], columns=info["features"]))
    assert len(again) == 40 and np.abs(again - np.asarray(info["check"]["lag"])).max() < 1e-9


def test_the_range_holds_what_the_card_says(predictions, info):
    inside = ((predictions["band_low"] <= predictions["lag"]) & (predictions["lag"] <= predictions["band_high"])).mean()
    assert inside == pytest.approx(info["band"]["all"], abs=2e-3)
    assert 0.75 <= inside <= 0.85  # 8 lags in 10, on runs never seen


@pytest.mark.parametrize("speed", [5, 20, 60])
def test_a_prediction_is_a_lag(model, band, rest, speed):
    frame = from_commands(plan_move(-65, -45, speed, rest))
    lag = predict_lag(model, frame)
    low, high = predict_band(band, lag)
    assert np.isfinite(lag).all() and (lag >= 0).all()
    assert (low >= 0).all() and (low <= lag).all() and (lag <= high).all()


def test_the_range_is_made_of_errors(band, info):
    """In every group the model errs both ways (below <= 0 <= above), the saved range is the one the card names, and
    while the shoulder moves it is far narrower than the lag itself (it once read "from 0°" in the middle of a move)."""
    assert len(band["below"]) == len(band["above"]) == len(band["edges"]) + 1
    assert all(b <= 0 <= a for b, a in zip(band["below"], band["above"]))
    assert band["level"] == info["band"]["level"] and min(band["rows"]) >= 200
    assert info["band"]["width_moving"] < 1.0


def test_a_faster_move_lags_more(model, rest):
    peaks = [predict_lag(model, from_commands(plan_move(-65, -45, speed, rest))).max() for speed in (5, 15, 30)]
    assert peaks[0] < peaks[1] < peaks[2]


def test_the_model_learned_gravity(model, rest):
    """Behind upright, a move up (toward upright, against gravity) lags more than the same move down."""
    up = predict_lag(model, from_commands(plan_move(-65, -45, 20, rest))).max()
    down = predict_lag(model, from_commands(plan_move(-45, -65, 20, rest))).max()
    assert up > down


def test_the_analysis_agrees_with_the_model(analysis, info):
    assert analysis["chosen"] == info["chosen"] and analysis["setting"] == info["setting"]
    assert analysis["floor"]["mae_all"] < info["metrics"]["mae_all"]  # nothing beats the floor
    win = {row["other"]: row for row in analysis["win"]}
    assert win["mean"]["high_all"] < 0 and win["line"]["high_all"] < 0  # beats both baselines, for sure
    gravity = analysis["errors"]["gravity"]
    assert gravity["lifting"]["lag"] > gravity["lowering"]["lag"]


def test_the_monitor_is_quiet_in_normal_work(analysis):
    """Graded on show runs that did not set their own threshold: at most a few false alarms in 13 minutes of the show."""
    monitor = analysis["monitor"]
    assert monitor["show_events_held_out"] <= 3 and monitor["show_minutes"] > 12
    assert monitor["alarm_share"] < 0.005  # under half a percent of the time, over all 45 runs
