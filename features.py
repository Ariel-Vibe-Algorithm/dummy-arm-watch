"""The inputs of the M3 model, built from the commands only. Shared by scripts/train_m3.py, scripts/analyze_m3.py
and app.py, so the app builds exactly the inputs the model was trained on, and checks them by the same rules.

y = shoulder_lift_lag: how many degrees the shoulder is behind its command (regression).
Every input is known before the move runs: the commands of the 6 joints and how they change.
Never an input (leakage, m2_eda.ipynb): the measured position, the load and the current, the lags of
the joints, the name of the run or of the test, and the time.
Also here, so the app and the scripts agree on them: the range around a prediction (predict_band), the alarm of
the monitor (alarm_mask), the slow watch for drift (slow_excess), and which moves lift the arm against gravity (lifting).
"""

import numpy as np
import pandas as pd

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
JOINT = "shoulder_lift"  # the joint whose lag the model predicts
Y = f"{JOINT}_lag"
MOVING = 1.0  # deg/s: from this |command speed| on, the shoulder counts as moving (as in baseline.md)
MOVES = (2, 4, 6)  # cycles back: the arm reaches its command about 4 cycles (0.13 s) after it is sent
CYCLE = 1 / 30  # seconds from one control cycle to the next: the arm runs 30 cycles a second. The data's clock is
# rounded to the millisecond, so a gap reads 0.033 s or 0.034 s, and on average exactly 1/30 (tests/test_features.py)
UPRIGHT = -14.0  # degrees: the shoulder's command at which the upper arm points straight up (the SO-101's URDF,
# as in ~/Dummy/tests/soft_arm.py: at 0 the upper arm leans 14 degrees forward of upright)
DRIFT_WINDOW = 10.0  # seconds: the slow watch averages the model's error over the last 10 s of a run (slow_excess)
ALARM_CYCLES = 5  # the monitor: one cycle above the line is noise, five in a row (a sixth of a second) is the arm
FEATURES = (
    [f"{j}_cmd" for j in JOINTS]  # the pose: where each joint is told to be
    + [f"{j}_speed" for j in JOINTS]  # how fast each command moves, deg/s, with its direction
    + [f"{JOINT}_move{n}" for n in MOVES]  # how far the shoulder's command went in the last n cycles
    + [f"{JOINT}_speed_abs"]  # the same speed and moves without their direction: a lag has no direction
    + [f"{JOINT}_move{n}_abs" for n in MOVES]
)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the inputs that are not columns of the clean data: the moves of the shoulder and the values without direction.

    df: one row per cycle, sorted by run and time, with run, t, <joint>_cmd and <joint>_speed.
    A move never reaches across a pause (keys-pause has two pauses of 3 s): the cycles between pauses are a
    stretch, and at the start of a stretch the command before it is taken to be its first command.
    """
    out = df.copy()
    dt = out.groupby("run")["t"].diff()
    stretch = out["run"].astype(str) + "/" + (dt.isna() | (dt > 0.1)).groupby(out["run"]).cumsum().astype(str)
    command = out.groupby(stretch)[f"{JOINT}_cmd"]
    for n in MOVES:
        out[f"{JOINT}_move{n}"] = out[f"{JOINT}_cmd"] - command.shift(n).fillna(command.transform("first"))
        out[f"{JOINT}_move{n}_abs"] = out[f"{JOINT}_move{n}"].abs()
    out[f"{JOINT}_speed_abs"] = out[f"{JOINT}_speed"].abs()
    return out


def from_commands(command: np.ndarray, t: np.ndarray | None = None) -> pd.DataFrame:
    """The inputs for commands that have not run yet, such as a planned move: (cycles x 6 joints), one row a cycle,
    at the times t (seconds; by default one cycle every CYCLE).

    The speed is computed as in scripts/clean_data.py: the change from the cycle before, over the time between them.
    The first cycle has no cycle before it, so its speed is 0 (the move starts from rest).
    """
    frame = pd.DataFrame(command, columns=[f"{j}_cmd" for j in JOINTS])
    frame.insert(0, "run", "plan")
    frame.insert(1, "t", np.arange(len(frame)) * CYCLE if t is None else np.asarray(t, dtype=float))
    for j in JOINTS:
        frame[f"{j}_speed"] = (frame[f"{j}_cmd"].diff() / frame["t"].diff()).fillna(0.0)
    return add_features(frame)


def plan_move(start: float, end: float, speed: float, rest: np.ndarray, hold: float = 1.0, ramp: float = 0.2) -> np.ndarray:
    """The commands of a planned move, one row a cycle, for the 6 joints. Only the shoulder moves.

    Hold for `hold` seconds, go from `start` to `end` at `speed` degrees per second, hold again. The speed rises and
    falls over `ramp` seconds, like in the routines of Dummy that the model learned from. `rest` is the pose of the
    6 joints that the others keep (the app uses the median command of each joint in the data).
    """
    steps = max(1, round(abs(end - start) / speed / CYCLE))
    still = round(hold / CYCLE)
    line = np.concatenate([np.full(still, start), np.linspace(start, end, steps + 1), np.full(still, end)])
    width = round(ramp / CYCLE)  # averaging over 0.2 s turns the sudden start and stop into a rise and a fall of the speed
    smooth = np.convolve(np.pad(line, width, mode="edge"), np.ones(width) / width, mode="same")[width:-width]
    command = np.tile(np.asarray(rest, dtype=float), (len(smooth), 1))
    command[:, JOINTS.index(JOINT)] = smooth
    return command


def predict_lag(model, frame: pd.DataFrame) -> np.ndarray:
    """The model's prediction of the lag, in degrees. A lag is never negative, so a prediction below 0 becomes 0."""
    return np.clip(model.predict(frame[FEATURES]), 0.0, None)


def predict_band(band: dict, lag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The range the lag should fall in (8 times in 10) around the model's prediction of it, as scripts/train_m3.py
    saves it in models/shoulder_lift_m3_band.json. It is made of the model's own errors (measured minus predicted) on
    runs it never saw, apart for each size of prediction: band["edges"] split the predictions into groups, and for
    the group a prediction falls in the range goes from the prediction plus band["below"] (an error below it, so a
    negative number) to the prediction plus band["above"]. Never below 0, because a lag is never negative."""
    lag = np.asarray(lag, dtype=float)
    group = np.searchsorted(band["edges"], lag, side="right")
    return np.clip(lag + np.asarray(band["below"])[group], 0.0, None), lag + np.asarray(band["above"])[group]


def alarm_mask(excess: np.ndarray, threshold: float, cycles: int = ALARM_CYCLES) -> np.ndarray:
    """The monitor's alarm, cycle by cycle, for one run in time order. excess = the measured lag minus the predicted
    one. On where the excess stays above threshold degrees for at least `cycles` cycles in a row."""
    above = np.asarray(excess) > threshold
    edges = np.diff(np.r_[0, above.astype(np.int8), 0])
    on = np.zeros(len(above), dtype=bool)
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if end - start >= cycles:
            on[start:end] = True
    return on


def slow_excess(t: np.ndarray, excess: np.ndarray, window: float = DRIFT_WINDOW) -> np.ndarray:
    """The slow watch, for one run in time order: the mean of the excess (measured lag minus predicted) over the last
    `window` seconds, cycle by cycle (the cycles of (t - window, t]). NaN until the run has gone `window` seconds.

    The alarm (alarm_mask) catches a short event: the arm stuck for a sixth of a second. This catches what the alarm
    cannot: a small error that never goes away, such as an arm that stands 1.5 degrees short of its command for
    minutes. That is drift: the arm, or the way it is used, is no longer what the model learned from."""
    t, excess = np.asarray(t, dtype=float), np.asarray(excess, dtype=float)
    total = np.r_[0.0, np.cumsum(excess)]
    first = np.searchsorted(t, t - window, side="right")  # the first cycle inside the window
    mean = (total[1:] - total[first]) / (np.arange(1, len(t) + 1) - first)
    mean[t - t[0] < window] = np.nan
    return mean


def lifting(command: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """Where the shoulder's command moves the upper arm toward upright, against gravity: up from behind (a command
    below UPRIGHT and a positive speed), or back from the front (a command at or above UPRIGHT, a negative speed)."""
    command, speed = np.asarray(command), np.asarray(speed)
    return ((command < UPRIGHT) & (speed > 0)) | ((command >= UPRIGHT) & (speed < 0))
