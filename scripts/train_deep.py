"""M3, deep model: predict how far shoulder_lift lags behind its command, from a window of commands.

At a cycle t a model here may see:
  - the commands (action.*) of the 6 joints in the last PAST cycles and at t;
  - the commands planned for the next FUTURE cycles (a routine is planned before it runs);
  - variant B only: the measured position (state.*) up to and including cycle t-1.
It predicts the lag |action - state| of shoulder_lift at t, t+1, ... t+FUTURE (one output per horizon).

  Variant A, "planning": commands only. The move has not run yet.
  Variant B, "live":     commands + the measured position up to t-1.

Never an input: state at t or later, load.*, current.*, target.*, the names of the test and the step,
the run, the time t. build_windows() reads only the columns in NEEDED, and check_no_leak() damages the
measured position from t on and stops the script if any input moves.

Same data, same rows and same two tests as scripts/train_shoulder.py, so the numbers compare:
load() and the two splits come from there. A window never crosses a stretch (a pause) or a run.

Run:  .venv/bin/python scripts/train_deep.py      (about 7 minutes on the Mac's GPU; needs requirements-dl.txt)
Saves the two nets trained on all 45 runs to models/shoulder_lift_deep_A.pt and _B.pt (not in git).
Saves data/shoulder_lift_predictions.parquet for the app: what each model predicted for every cycle in test 1.
Saves models/shoulder_lift_net_A.npz for the app (in git): net A as plain numpy arrays, to predict a planned move.

With --pretrain (about 13 minutes) the tables get two more rows: the same nets, but each starts from a net
that was first trained on the public real SO-101 file (data/so101_pickplace.parquet) instead of from random weights.
"""

import json
import sys
import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch
from torch import nn

from train_shoulder import FEATURES, JOINT, JOINTS, MOVING, ROOT, baseline_fit, folds_by_run, load, new_model, unseen_routine

PAST = 30  # cycles before t that a model sees (1 second)
FUTURE = 15  # planned cycles after t that a model sees, and how far ahead it predicts (0.5 second)
OFFSETS = np.arange(-PAST, FUTURE + 1)  # the window around t: -30 ... 0 ... +15
SHOWN = (0, 1, 5, 15)  # the horizons in the printed tables, in cycles ahead of t
SEEDS = (0, 1, 2)  # every net is trained 3 times: the data is small, so one training proves little
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
PRETRAIN = "--pretrain" in sys.argv
SHOULDER = JOINTS.index(JOINT)
GAP_AT = 2 * len(JOINTS) + 1  # make_inputs: 6 commands, 6 speeds, 1 flag, and then the 6 gaps of variant B
NEEDED = [f"{kind}.{j}" for kind in ("action", "speed", "state") for j in JOINTS] + ["stretch", "lag", "moving"]


@dataclass
class Windows:
    """What the models work from. One entry per row of load(), in the same order."""

    command: np.ndarray  # (rows, 6)  action.*
    speed: np.ndarray  # (rows, 6)  commanded speed, deg/s
    gap: np.ndarray  # (rows, 6)  action - state, with its sign. The only array that holds the measured position
    where: np.ndarray  # (rows, window)  the row of each cycle of the window, kept inside the stretch
    inside: np.ndarray  # (rows, window)  False where the window sticks out of the stretch
    lag: np.ndarray  # (rows, FUTURE+1)  the target: the lag at t, t+1, ...  NaN after the end of the stretch
    moving: np.ndarray  # (rows, FUTURE+1)  is the shoulder moving at t, t+1, ...


@dataclass
class Scale:
    """Means and spreads for normalization. Always fitted on train rows only."""

    command_mean: np.ndarray
    command_std: np.ndarray
    speed_std: np.ndarray
    gap_std: np.ndarray


def build_windows(df: pd.DataFrame) -> Windows:
    df = df[NEEDED]  # nothing else can reach a model: no load, current, target, names, run or time
    # load() sorts the rows by run and time, so each stretch is one block of rows.
    stretch = pd.factorize(df["stretch"])[0]
    assert (np.diff(stretch) >= 0).all(), "the rows of a stretch must be next to each other"
    row = pd.Series(np.arange(len(df)))
    first = row.groupby(stretch).transform("min").to_numpy()[:, None]
    last = row.groupby(stretch).transform("max").to_numpy()[:, None]
    wanted = row.to_numpy()[:, None] + OFFSETS
    inside = (wanted >= first) & (wanted <= last)
    where = np.clip(wanted, first, last)  # out of the stretch: repeat its first or its last row

    command = df[[f"action.{j}" for j in JOINTS]].to_numpy()
    ahead, ahead_ok = where[:, PAST:], inside[:, PAST:]  # the rows of t, t+1, ... t+FUTURE
    return Windows(
        command=command,
        speed=df[[f"speed.{j}" for j in JOINTS]].to_numpy(),
        gap=command - df[[f"state.{j}" for j in JOINTS]].to_numpy(),
        where=where,
        inside=inside,
        lag=np.where(ahead_ok, df["lag"].to_numpy()[ahead], np.nan),
        moving=df["moving"].to_numpy()[ahead] & ahead_ok,
    )


def load_public() -> pd.DataFrame:
    """The public real SO-101 file (lerobot/svla_so101_pickplace), in the shape of load(). Only for --pretrain.

    Its joints are in the same order as Dummy's (checked here). Its units are probably NOT degrees: the values
    stop at exactly -100 and +100, which is LeRobot's default scale, percent of each joint's range.
    One episode = one run = one stretch (30 rows per second, no pauses).
    """
    info = json.loads((ROOT / "data" / "so101_pickplace_info.json").read_text())["features"]
    assert info["action"]["names"] == info["observation.state"]["names"] == [f"{j}.pos" for j in JOINTS], "the joints are in another order"
    raw = pd.read_parquet(ROOT / "data" / "so101_pickplace.parquet").sort_values(["episode_index", "frame_index"])
    commands, states = [f"action.{j}" for j in JOINTS], [f"state.{j}" for j in JOINTS]
    df = pd.DataFrame(np.stack(raw["action"].to_numpy()), columns=commands).join(pd.DataFrame(np.stack(raw["observation.state"].to_numpy()), columns=states))
    df["group"] = df["stretch"] = "public-" + raw["episode_index"].astype(str).to_numpy()
    df[[f"speed.{j}" for j in JOINTS]] = (df.groupby("group")[commands].diff() * 30).to_numpy()
    df = df.dropna().reset_index(drop=True)  # the first row of an episode has no speed
    df["lag"] = (df[f"action.{JOINT}"] - df[f"state.{JOINT}"]).abs()
    df["moving"] = df[f"speed.{JOINT}"].abs() > MOVING
    return df


def fit_scale(w: Windows, train: np.ndarray) -> Scale:
    tiny = 1e-6  # a joint that never moves in the train rows must not divide by zero
    return Scale(w.command[train].mean(0), w.command[train].std(0) + tiny, w.speed[train].std(0) + tiny, w.gap[train].std(0) + tiny)


def make_inputs(w: Windows, rows: np.ndarray, live: bool, scale: Scale) -> np.ndarray:
    """The input of a model for the given rows: (rows, window, channels).

    Channels: 6 commands, 6 commanded speeds, 1 flag "this cycle is inside the stretch".
    With live=True also: 6 gaps (command - measured position) and 1 flag "the position is known here".
    Out of the stretch the command repeats the edge of the stretch, and the speed and the gap are 0.
    """
    where, inside = w.where[rows], w.inside[rows][:, :, None]
    parts = [(w.command[where] - scale.command_mean) / scale.command_std, w.speed[where] / scale.speed_std * inside, inside]
    if live:
        known = inside & (OFFSETS < 0)[None, :, None]  # the measured position: only up to cycle t-1
        parts += [w.gap[where] / scale.gap_std * known, known]
    return np.concatenate(parts, axis=2).astype(np.float32)


def check_no_leak(df: pd.DataFrame, w: Windows, cycles: int = 300) -> None:
    """Damage the measured position and rebuild the inputs. Stops the script if a model could see too much.

    For each of `cycles` random cycles t:
      - damage state at t and later: no input may change, in A or in B;
      - damage state before t: A must not change (it never sees the position), and B must change
        (otherwise this check could never fail).
    """
    rng = np.random.default_rng(0)
    scale = fit_scale(w, np.arange(len(df)))
    state = df[[f"state.{j}" for j in JOINTS]].to_numpy()
    damage = rng.normal(0, 50, state.shape)  # degrees: far more than any real lag
    for t in rng.choice(len(df), cycles, replace=False):
        later, before = state.copy(), state.copy()
        later[t:] += damage[t:]
        before[:t] += damage[:t]
        w_later, w_before = replace(w, gap=w.command - later), replace(w, gap=w.command - before)
        for live in (False, True):
            clean = make_inputs(w, [t], live, scale)
            assert np.array_equal(clean, make_inputs(w_later, [t], live, scale)), f"leak: an input holds state at cycle t or later (row {t})"
            if not live:
                assert np.array_equal(clean, make_inputs(w_before, [t], live, scale)), f"leak: variant A holds the measured position (row {t})"
            elif w.inside[t, PAST - 1]:  # there is a cycle t-1 in this stretch
                assert not np.array_equal(clean, make_inputs(w_before, [t], live, scale)), f"variant B does not hold the past position (row {t})"


def baselines(df: pd.DataFrame, w: Windows, train: np.ndarray, test: np.ndarray) -> dict[str, np.ndarray]:
    """The simple models, fitted on the train rows. name -> (test rows, FUTURE+1): the lag at t, t+1, ...

    The first four see commands only, like variant A. The command at t+h is planned, so their prediction
    for t+h is simply their prediction at that row. The last one sees the measured position up to t-1,
    like variant B, and says the same number for every horizon.
    """
    fit = df.iloc[train]
    k, mean = baseline_fit(fit), fit["lag"].mean()
    trees = new_model().fit(fit[FEATURES], fit["lag"])
    by_row = {name: np.full(len(df), np.nan) for name in ("always the average", "k x speed", "move over 4 cycles", "trees (train_shoulder.py)")}
    by_row["always the average"][test] = mean
    by_row["k x speed"][test] = k * np.abs(w.speed[test, SHOULDER])
    by_row["move over 4 cycles"][test] = df[f"move4.{JOINT}"].abs().to_numpy()[test]
    by_row["trees (train_shoulder.py)"][test] = trees.predict(df[FEATURES].iloc[test])
    ahead = w.where[test][:, PAST:]  # rows of t, t+1, ... They stay in the stretch, so in the test runs
    out = {name: pred[ahead] for name, pred in by_row.items()}

    lag_now = w.lag[:, 0]
    last_seen = np.where(w.inside[test, PAST - 1], lag_now[w.where[test, PAST - 1]], mean)  # no t-1: the average
    out["last measured lag (live)"] = np.repeat(last_seen[:, None], FUTURE + 1, axis=1)
    return out


class Net(nn.Module):
    """A small 1D CNN over the window: 4 layers that each look at 5 cycles, spread wider and wider (1, 2, 4, 8).

    Together they reach 30 cycles to each side, so the output for a cycle can use the full second before it.
    The same layers slide along the window and give one number per cycle; the outputs are those of t ... t+FUTURE.

    Variant A: those numbers are the predicted lags.
    Variant B (gap_degrees is given): the net starts from the last gap that was measured, at t-1, with its sign.
    It adds its own number to it, and the predicted lag is the size of the sum. `keep` says how much of that gap
    still counts at each horizon: it starts at 1 for t and fades for later cycles, and training adjusts it.
    """

    def __init__(self, channels: int, gap_degrees: float | None = None, width: int = 48):
        super().__init__()
        layers: list[nn.Module] = []
        for i, spread in enumerate((1, 2, 4, 8)):
            layers += [nn.Conv1d(channels if i == 0 else width, width, 5, padding=2 * spread, dilation=spread), nn.ReLU()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv1d(width, 1, 1)
        self.live = gap_degrees is not None
        if self.live:
            self.register_buffer("gap_degrees", torch.tensor(float(gap_degrees)))  # turns the scaled gap back into degrees
            self.keep = nn.Parameter(torch.exp(-torch.arange(FUTURE + 1) / 4.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (rows, window, channels)
        out = self.head(self.body(x.transpose(1, 2)))[:, 0, PAST:]  # one number for each of t, t+1, ... t+FUTURE
        if self.live:
            last_gap = x[:, PAST - 1, GAP_AT + SHOULDER] * self.gap_degrees  # degrees. 0 when the stretch has no cycle t-1
            out = (out + self.keep * last_gap[:, None]).abs()
        return out


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean absolute error in degrees, over the targets that exist (NaN = past the end of the stretch)."""
    known = ~torch.isnan(target)
    return (pred - torch.nan_to_num(target)).abs()[known].mean()


@torch.no_grad()
def predict(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    net.eval()
    return torch.cat([net(x[i : i + 4096]).clamp(min=0) for i in range(0, len(x), 4096)])  # a lag is never negative


def pick_validation(runs: np.ndarray, seed: int, share: float = 0.2) -> np.ndarray:
    """Which train rows are held out for early stopping: whole runs (a fifth of them), picked by the seed."""
    names = np.unique(runs)
    held = np.random.default_rng(seed).permutation(names)[: max(1, round(share * len(names)))]
    return np.isin(runs, held)


def train_net(x: torch.Tensor, y: torch.Tensor, held: np.ndarray, seed: int, gap_degrees: float | None = None, start: dict | None = None, steps: int = 1200, check: int = 50, patience: int = 6, batch: int = 512, lr: float = 2e-3) -> Net:
    """Train one net on the train rows (x, y). `held` marks the validation rows: whole train runs, never test runs.

    One step = `batch` random windows. The learning rate falls smoothly to zero over `steps` steps.
    Every `check` steps the net is scored on the validation rows. The best version is kept, and training
    stops early when `patience` checks in a row did not improve it.
    `start`: weights to start from (pretraining) instead of random ones. Everything else stays the same.
    """
    torch.manual_seed(seed)
    net = Net(x.shape[2], gap_degrees).to(DEVICE)
    if start is not None:  # gap_degrees is the scale of this data, not of the data the start weights come from
        net.load_state_dict({name: value for name, value in start.items() if name != "gap_degrees"}, strict=False)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    fit, val = torch.from_numpy(np.flatnonzero(~held)), torch.from_numpy(np.flatnonzero(held)).to(DEVICE)
    best, best_weights, since_best = float("inf"), None, 0
    for step in range(1, steps + 1):
        net.train()
        rows = fit[torch.randint(len(fit), (batch,))].to(DEVICE)
        loss = mae(net(x[rows]), y[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % check == 0:
            score_now = mae(predict(net, x[val]), y[val]).item()
            if score_now < best:
                best, best_weights, since_best = score_now, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                since_best += 1
                if since_best >= patience:
                    break
    net.load_state_dict(best_weights)
    return net


def on_device(w: Windows, rows: np.ndarray, live: bool, scale: Scale) -> tuple[torch.Tensor, torch.Tensor]:
    """The inputs and the targets of the given rows, as tensors on DEVICE."""
    return torch.from_numpy(make_inputs(w, rows, live, scale)).to(DEVICE), torch.from_numpy(w.lag[rows].astype(np.float32)).to(DEVICE)


def pretrain(live: bool) -> list[dict]:
    """Train the net of one variant on the public SO-101 file only. Returns its weights, one set per seed.

    No row of Dummy is used here, so the same start weights serve every split of both tests.
    """
    df = load_public()
    w = build_windows(df)
    rows, runs = np.arange(len(df)), df["group"].to_numpy()
    scale = fit_scale(w, rows)
    x, y = on_device(w, rows, live, scale)
    gap = float(scale.gap_std[SHOULDER]) if live else None
    return [{name: value.clone() for name, value in train_net(x, y, pick_validation(runs, seed), seed, gap).state_dict().items()} for seed in SEEDS]


def nets(w: Windows, runs: np.ndarray, train: np.ndarray, test: np.ndarray, live: bool, starts: list[dict] | None = None) -> list[np.ndarray]:
    """Train the net of one variant on the train rows, once per seed, and predict the test rows. One array per seed.

    The scale comes from the train rows only. The seed sets the first weights, the order of the windows,
    and which train runs are held out for early stopping. `starts`: pretrained weights to start from, one set per seed.
    """
    scale = fit_scale(w, train)
    (x, y), (x_test, _) = on_device(w, train, live, scale), on_device(w, test, live, scale)
    gap_degrees = float(scale.gap_std[SHOULDER]) if live else None
    out = []
    for i, seed in enumerate(SEEDS):
        net = train_net(x, y, pick_validation(runs[train], seed), seed, gap_degrees, starts[i] if starts else None)
        out.append(predict(net, x_test).cpu().numpy())
    return out


def export_for_app(net: Net, scale: Scale, df: pd.DataFrame, path) -> None:
    """Save net A as plain numpy arrays, so the app can compute it without torch (its web version cannot install it).

    Each layer becomes one matrix: the 5 cycles the layer looks at are laid side by side (5 x channels numbers)
    and multiplied by it. Also saved: the scale, the window, and what the net saw in training, for the app's
    defaults and warnings: the usual pose of the joints, and the range and the top speed of the shoulder's command.
    """
    layers = [layer for layer in net.body if isinstance(layer, nn.Conv1d)]
    arrays = {"spread": [layer.dilation[0] for layer in layers], "past": PAST, "future": FUTURE}
    for i, layer in enumerate(layers):
        arrays[f"w{i}"] = layer.weight.detach().cpu().permute(2, 1, 0).reshape(-1, layer.out_channels).numpy()  # (5 x in, out)
        arrays[f"b{i}"] = layer.bias.detach().cpu().numpy()
    arrays["w_head"] = net.head.weight.detach().cpu().numpy()[0, :, 0]
    arrays["b_head"] = net.head.bias.detach().cpu().numpy()
    for name in ("command_mean", "command_std", "speed_std"):
        arrays[name] = getattr(scale, name).astype(np.float32)
    commands = df[[f"action.{j}" for j in JOINTS]]
    arrays["rest_pose"] = commands.median().to_numpy(np.float32)  # where each joint is most of the time
    arrays["shoulder_range"] = np.array([commands[f"action.{JOINT}"].min(), commands[f"action.{JOINT}"].max()], np.float32)
    arrays["shoulder_top_speed"] = np.float32(df[f"speed.{JOINT}"].abs().max())
    np.savez(path, **arrays)
    print(f"saved {path.relative_to(ROOT)} ({path.stat().st_size / 1e3:.0f} KB)")


def save_final(df: pd.DataFrame, w: Windows) -> None:
    """Train each variant once more, on all the runs, and save it with its scale for later use.

    Seed 0. A fifth of the runs is still held out, only to decide when to stop.
    """
    rows, runs = np.arange(len(df)), df["group"].to_numpy()
    scale = fit_scale(w, rows)
    for live, letter in ((False, "A"), (True, "B")):
        x, y = on_device(w, rows, live, scale)
        net = train_net(x, y, pick_validation(runs, SEEDS[0]), SEEDS[0], float(scale.gap_std[SHOULDER]) if live else None)
        out = ROOT / "models" / f"{JOINT}_deep_{letter}.pt"
        out.parent.mkdir(exist_ok=True)
        torch.save(
            {
                "weights": {name: value.cpu() for name, value in net.state_dict().items()},
                "scale": {name: torch.from_numpy(value) for name, value in vars(scale).items()},
                "live": live,
                "past": PAST,
                "future": FUTURE,
                "joint": JOINT,
                "joints": JOINTS,
            },
            out,
        )
        print(f"saved {out.relative_to(ROOT)}")
        if not live:
            export_for_app(net, scale, df, out.with_name(f"{JOINT}_net_A.npz"))


NAMES = (
    "always the average",
    "k x speed",
    "move over 4 cycles",
    "trees (train_shoulder.py)",
    "net A: planning",
    "net A, started from the public arm",
    "last measured lag (live)",
    "net B: live",
    "net B, started from the public arm",
)


def run_test(df: pd.DataFrame, w: Windows, splits: list[tuple[np.ndarray, np.ndarray]], starts: dict[bool, list[dict]] | None = None) -> dict[str, list[np.ndarray]]:
    """Every model's predictions on the test rows of every split.

    name -> a list of (rows, FUTURE+1) arrays, NaN where not tested: one array for a simple model, one per seed for a net.
    `starts`: the pretrained weights of variant A (False) and variant B (True), for --pretrain.
    """
    runs = df["group"].to_numpy()
    out = {name: [np.full(w.lag.shape, np.nan) for _ in (SEEDS if name.startswith("net") else (0,))] for name in NAMES if starts or "public" not in name}
    for number, (train, test) in enumerate(splits, 1):
        assert not set(runs[train]) & set(runs[test]), "a run is in both train and test"
        started = time.time()
        found = {name: [pred] for name, pred in baselines(df, w, train, test).items()}
        found["net A: planning"] = nets(w, runs, train, test, live=False)
        found["net B: live"] = nets(w, runs, train, test, live=True)
        if starts:
            found["net A, started from the public arm"] = nets(w, runs, train, test, False, starts[False])
            found["net B, started from the public arm"] = nets(w, runs, train, test, True, starts[True])
        for name, preds in found.items():
            for full, pred in zip(out[name], preds):
                full[test] = pred
        print(f"  split {number} of {len(splits)} done in {time.time() - started:.0f} s", flush=True)
    return out


def save_predictions(df: pd.DataFrame, results: dict[str, list[np.ndarray]]) -> None:
    """Save what the models of test 1 predicted for every cycle, next to the lag that was measured. For the app.

    The app cannot run the net (its web version has no torch), so it reads these numbers instead.
    Every run here was predicted by models that never saw it (the five folds). The net is net A, which sees
    commands only, at the horizon "now", averaged over its seeds.
    """

    def now(name: str) -> np.ndarray:
        return np.mean([pred[:, 0] for pred in results[name]], axis=0)

    numbers = pd.DataFrame(
        {
            "t": df["t"].to_numpy(),
            "command": df[f"action.{JOINT}"].to_numpy(),
            "position": df[f"state.{JOINT}"].to_numpy(),
            "lag": df["lag"].to_numpy(),
            "predicted_baseline": now("k x speed"),
            "predicted_trees": now("trees (train_shoulder.py)"),
            "predicted_net": now("net A: planning"),
        }
    )
    assert not numbers.isna().any().any(), "a row of test 1 has no prediction"
    out = pd.DataFrame({"run": df["group"].to_numpy(), "test": df["test"].to_numpy(), "moving": df["moving"].to_numpy()})
    out = out.join(numbers.round(3).astype("float32"))  # a thousandth of a degree is far below what the arm can measure
    path = ROOT / "data" / f"{JOINT}_predictions.parquet"
    out.to_parquet(path, index=False)
    print(f"saved {path.relative_to(ROOT)} ({len(out):,} rows, {path.stat().st_size / 1e6:.1f} MB)")


def score(w: Windows, pred: np.ndarray, horizon: int) -> tuple[float, float]:
    """MAE in degrees at one horizon: on all the tested rows, and on those where the shoulder moves."""
    err = np.abs(w.lag[:, horizon] - pred[:, horizon])
    tested = ~np.isnan(err)  # NaN: a row that was not in the test, or a horizon past the end of the stretch
    return err[tested].mean(), err[tested & w.moving[:, horizon]].mean()


def show(title: str, w: Windows, results: dict[str, list[np.ndarray]]) -> None:
    """Print the two tables of one test. A net shows the mean of its seeds, and ± the standard deviation between them."""
    print(f"\n{title}")
    heads = "".join(f"{'now' if h == 0 else f'+{h}':>14}" for h in SHOWN)
    for part, what in enumerate(("MAE on all rows, degrees", "MAE on the rows where the shoulder moves, degrees")):
        print(f"  {what:50}{heads}")
        for name, preds in results.items():
            cells = []
            for h in SHOWN:
                values = [score(w, pred, h)[part] for pred in preds]
                cells.append(f"{np.mean(values):.3f}" + (f" ±{np.std(values):.3f}" if len(values) > 1 else " " * 7))
            print(f"    {name:48}" + "".join(f"{cell:>14}" for cell in cells))


def main() -> None:
    started = time.time()
    df = load()
    w = build_windows(df)
    print(f"{len(df):,} rows, {df['group'].nunique()} runs, {df['stretch'].nunique()} stretches")
    print(f"window: {PAST} cycles back, {FUTURE} planned cycles ahead. Columns: now, and 1, 5, 15 cycles ahead (15 = 0.5 s)")
    check_no_leak(df, w)
    print("leak check passed: no input holds the measured position at cycle t or later")

    print(f"nets: trained on {DEVICE}, {len(SEEDS)} seeds each. ± is the standard deviation between the seeds")

    starts = None
    if PRETRAIN:
        public = load_public()
        print(f"--pretrain: first training on the public SO-101 file ({len(public):,} rows, {public['group'].nunique()} episodes, its own units) ...", flush=True)
        starts = {live: pretrain(live) for live in (False, True)}

    print("\nrunning test 1 ...")
    test1 = run_test(df, w, folds_by_run(df), starts)
    show("Test 1: five folds by run (45 runs)", w, test1)
    train, test = unseen_routine(df)
    print("\nrunning test 2 ...")
    title = f"Test 2: train on {df['group'].iloc[train].nunique()} edge tests, test on the {df['group'].iloc[test].nunique()} show runs"
    show(title, w, run_test(df, w, [(train, test)], starts))

    print()
    save_predictions(df, test1)
    save_final(df, w)
    print(f"total time: {(time.time() - started) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
