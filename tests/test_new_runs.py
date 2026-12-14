"""The runs that came after training (scripts/build_new_runs.py, scripts/check_new_runs.py): built like the training
data, never part of it, and the numbers the app shows are what the rows say."""

import json

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from features import JOINTS, add_features, alarm_mask, predict_band, predict_lag, slow_excess


@pytest.fixture(scope="session")
def new_runs() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "dummy_new_runs.parquet")


@pytest.fixture(scope="session")
def after() -> dict:
    return json.loads((ROOT / "models" / "m3_new_runs.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def after_rows() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "m3_new_runs_predictions.parquet")


def test_no_new_run_is_in_the_training_data(clean, new_runs):
    assert not set(new_runs["run_start"]) & set(clean["run_start"])
    assert new_runs["run_start"].min() > clean["run_start"].max()


def test_the_new_rows_are_built_like_the_clean_ones(new_runs):
    """lag = |command - position| and a speed for every row, as in scripts/clean_data.py; time goes forward in a run."""
    for j in JOINTS:
        lag = (new_runs[f"{j}_cmd"] - new_runs[f"{j}_pos"]).abs()
        assert np.allclose(new_runs[f"{j}_lag"], lag, atol=2e-4)  # each column is rounded to 4 decimals
        assert new_runs[f"{j}_speed"].notna().all()
    for _, g in new_runs.groupby("run", observed=True):
        assert (np.diff(g["t"].to_numpy()) > 0).all() and len(g) >= 800


def test_the_predictions_are_the_model_on_those_rows(model, band, new_runs, after_rows):
    pred = predict_lag(model, add_features(new_runs))
    assert (after_rows["run"].astype(str).to_numpy() == new_runs["run"].astype(str).to_numpy()).all()
    assert np.allclose(after_rows["pred"], pred, atol=1e-4)  # saved as float32
    low, high = predict_band(band, pred)
    assert np.allclose(after_rows["band_low"], low, atol=1e-4) and np.allclose(after_rows["band_high"], high, atol=1e-4)


def test_every_number_of_a_run_is_what_its_rows_say(after, after_rows):
    threshold = after["alarm"]["threshold"]
    for r in after["runs"]:
        one = after_rows[after_rows["run"] == r["run"]]
        assert len(one) == r["rows"]
        assert (one["lag"] - one["pred"]).abs().mean() == pytest.approx(r["mae_all"], abs=1e-4)
        assert ((one["band_low"] <= one["lag"]) & (one["lag"] <= one["band_high"])).mean() == pytest.approx(r["in_band"], abs=1e-3)
        assert (alarm_mask((one["lag"] - one["pred"]).to_numpy(), threshold) == one["alarm"].to_numpy()).all()
        assert one["drift"].any() == (r["drift_after_s"] is not None)


def test_slow_excess_is_the_mean_of_the_last_seconds():
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.03, 0.045, 600))  # an uneven clock, like the cart's
    x = rng.normal(size=600)
    got = slow_excess(t, x, window=5.0)
    for i in range(len(t)):
        if t[i] - t[0] < 5.0:
            assert np.isnan(got[i])
        else:
            assert got[i] == pytest.approx(x[(t > t[i] - 5.0) & (t <= t[i])].mean())


def test_the_slow_watch_line_comes_from_normal_work_only(predictions, info, after):
    """The line is the largest 10-second mean of the 10 show runs of training, rounded up: no new run had a say."""
    chosen = info["chosen"]
    worst = max(float(np.nanmax(np.abs(slow_excess(g["t"].to_numpy(), (g["lag"] - g[f"pred_{chosen}"]).to_numpy()))))
                for _, g in predictions[predictions["source"] == "show"].groupby("run"))
    assert after["watch"]["line"] == pytest.approx(np.ceil(worst / 0.05) * 0.05)


def test_the_slow_watch_sees_the_cart_where_the_alarm_does_not(after):
    runs = pd.DataFrame(after["runs"])
    cart = runs[runs["group"] == "cart"]
    assert len(cart) == 4 and cart["drift_after_s"].notna().all() and (cart["alarm_events"] == 0).all()
    shows = runs[runs["group"].isin(["later", "right"])]
    assert shows["drift_after_s"].notna().sum() <= 1  # one show in 15 at most (R055, which HANDS stopped 3 times)


def test_from_below_the_shoulder_stops_short_from_above_it_does_not(after):
    """The cart's finding: standing at the tall pose, the shoulder stopped short only when its command came from below."""
    for row in after["stand"]["by_group"]:
        if row["side"] == "down":
            assert row["short_max"] < 0.3, row
        else:
            assert row["short_median"] > 1.0, row
    assert {(r["group"], r["side"]) for r in after["stand"]["by_group"] if r["group"] == "cart"} == {("cart", "up")}


def test_the_fix_was_tested_on_what_it_never_learned(after):
    retrain = after["retrain"]
    assert retrain["train_run"] == "8.12" and set(retrain["tests"]) == {"cart", "desk", "teleop"}
    rows = {r["key"]: r for r in retrain["rows"]}
    assert rows["frozen"]["cart_all"] > 1.0  # the M3 model fails on the cart...
    assert rows["side_cart"]["cart_all"] < rows["frozen"]["cart_all"] / 5  # ...the 20th input and one cart run fix it
    assert rows["side_cart"]["desk_all"] < rows["frozen"]["desk_all"] + 0.03  # and the desk stays close
