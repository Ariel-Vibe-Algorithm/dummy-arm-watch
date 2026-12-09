"""The inputs of the model (features.py): no leakage, the very inputs of training in the app, and the shared rules."""

import numpy as np
import pandas as pd
import pytest

from features import (
    CYCLE, FEATURES, JOINT, JOINTS, UPRIGHT, add_features, alarm_mask, from_commands, lifting, plan_move, predict_band,
)

# Measured in the same cycle as the lag, or caused by it, or names of the run: never an input (m2_eda.ipynb).
FORBIDDEN = ("_pos", "_lag", "_load", "_current", "run", "test", "step", "held", "source", "label")


def test_the_inputs_are_commands_only():
    assert len(FEATURES) == len(set(FEATURES)) == 19
    for feature in FEATURES:
        assert not any(word in feature for word in FORBIDDEN), feature
        assert feature.endswith(("_cmd", "_speed", "_abs")) or "_move" in feature, feature


def test_the_arm_runs_30_cycles_a_second(clean):
    """The clock of the data is rounded to the millisecond: every gap reads 0.033 s or 0.034 s, except the two pauses
    of keys-pause, and on average they are exactly CYCLE (1/30 s). So a planned move is laid out one cycle per CYCLE."""
    gaps = clean.groupby("run", observed=True)["t"].diff().dropna()
    normal = gaps[gaps < 0.1]
    assert len(gaps) - len(normal) == 2
    assert set(normal.round(4).unique()) == {0.033, 0.034}
    assert normal.mean() == pytest.approx(CYCLE, abs=1e-6)


@pytest.mark.parametrize("run", ["edge-8", "show-3", "edge-30"])
def test_the_app_builds_the_inputs_of_training(clean, run):
    """from_commands (what the app does for a planned move) gives the very inputs that training got from the same
    commands at the same times. Up to 0.0001: scripts/clean_data.py rounds every number to 4 places. The first row
    is left out: in the clean data its speed comes from a cycle before the run's clean start, which a plan has not."""
    one = clean[clean["run"] == run].reset_index(drop=True)
    trained = add_features(one)[FEATURES].iloc[1:]
    planned = from_commands(one[[f"{j}_cmd" for j in JOINTS]].to_numpy(), one["t"].to_numpy())[FEATURES].iloc[1:]
    pd.testing.assert_frame_equal(trained, planned, check_dtype=False, rtol=0, atol=1.01e-4)


def test_a_move_does_not_reach_across_a_pause():
    """keys-pause has two pauses of 3 s: after a pause the moves count from its first command, not across it."""
    frame = pd.DataFrame({"run": "r", "t": [0.0, CYCLE, 2 * CYCLE, 3 + 2 * CYCLE, 3 + 3 * CYCLE]})
    for j in JOINTS:
        frame[f"{j}_cmd"], frame[f"{j}_speed"] = 0.0, 0.0
    frame[f"{JOINT}_cmd"] = [0.0, 1.0, 2.0, 10.0, 11.0]
    assert add_features(frame)[f"{JOINT}_move2"].tolist() == [0.0, 1.0, 2.0, 0.0, 1.0]


def test_a_planned_move_goes_where_and_how_fast_it_was_told(rest):
    move = plan_move(-65, -45, 20, rest)
    shoulder = move[:, JOINTS.index(JOINT)]
    assert shoulder[0] == pytest.approx(-65) and shoulder[-1] == pytest.approx(-45)
    assert np.abs(np.diff(shoulder)).max() / CYCLE == pytest.approx(20, rel=0.05)
    others = np.delete(move, JOINTS.index(JOINT), axis=1)
    assert (others == np.delete(np.asarray(rest, dtype=float), JOINTS.index(JOINT))).all()


def test_an_alarm_needs_five_cycles_in_a_row():
    excess = np.array([0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 0.0])
    assert alarm_mask(excess, 1.0).tolist() == [False] * 6 + [True] * 5 + [False]


def test_lifting_is_toward_upright():
    assert lifting([UPRIGHT - 30], [10]).all()  # behind upright, going up
    assert not lifting([UPRIGHT - 30], [-10]).any()
    assert lifting([UPRIGHT + 20], [-10]).all()  # in front of upright, coming back
    assert not lifting([UPRIGHT + 20], [10]).any()


def test_the_range_reads_its_table():
    """Two groups of predictions, split at 1°: each prediction gets the errors of its own group, and never below 0."""
    band = {"edges": [1.0], "below": [-0.1, -0.5], "above": [0.2, 0.4]}
    low, high = predict_band(band, np.array([0.05, 0.99, 1.0, 2.0]))
    assert low == pytest.approx([0.0, 0.89, 0.5, 1.5])  # 0.05 - 0.1 is below 0: a lag is never negative
    assert high == pytest.approx([0.25, 1.19, 1.4, 2.4])  # 1.0 already falls in the second group
