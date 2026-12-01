"""Estimate BLDC winding temperature from chronologically ordered telemetry."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import solve_banded
from scipy.optimize import least_squares
from torch import nn

INPUTS = ["motor_1_pwm", "motor_1_rpm", "current_a"]
TARGET = "ntc_temperature_c"
MODELS = ("thermal", "lstm")


@dataclass
class Run:
    name: str
    elapsed: np.ndarray
    inputs: np.ndarray
    target: np.ndarray
    invalid_ntc_rows: int


def read_run(path: Path, mixed_current: bool = False) -> Run:
    if path.suffix.lower() == ".xlsx":
        frame = pd.read_excel(path, dtype=object)
    else:
        if mixed_current:
            raise ValueError("Mixed Excel current encoding is supported only for .xlsx.")
        frame = pd.read_csv(path)
    if len(frame) < 2:
        raise ValueError(f"{path.name}: recording must contain at least two rows.")

    signals = frame[INPUTS].apply(pd.to_numeric, errors="coerce")
    if mixed_current:
        # This workbook stores decimal-text A and numeric values scaled by 1000.
        numeric = frame["current_a"].map(lambda value: isinstance(value, (int, float)))
        signals.loc[numeric, "current_a"] /= 1000

    if "timestamp" in frame:
        timestamp = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
        if timestamp.isna().any():
            raise ValueError(f"{path.name}: timestamp contains invalid values.")
        elapsed = (timestamp - timestamp.iloc[0]).dt.total_seconds().to_numpy()
    else:
        elapsed = pd.to_numeric(frame["elapsed_s"], errors="coerce").to_numpy(dtype=float)
        elapsed -= elapsed[0]

    if not np.isfinite(signals).all().all() or not np.isfinite(elapsed).all():
        raise ValueError(f"{path.name}: invalid telemetry or time values.")
    if (np.diff(elapsed) <= 0).any():
        raise ValueError(f"{path.name}: recording must have strictly increasing times.")
    if (np.diff(elapsed) > 2).any():
        raise ValueError(f"{path.name}: gaps exceed 2 s. Split the recording into runs.")

    target = pd.to_numeric(frame.get(TARGET, pd.Series(np.nan, index=frame.index)), errors="coerce")
    target = target.where(np.isfinite(target))
    invalid_ntc_rows = int(target.isna().sum())
    # Seconds represent completed intervals (t-1, t]. A row at time 0 is retained.
    bins = pd.Index(np.ceil(elapsed).astype(int))
    seconds = np.arange(int(elapsed[-1]) + 1)
    # Power depends on mean(I²), which differs from mean(I)² under changing load.
    signals["current_squared"] = signals["current_a"] ** 2
    sampled = signals.groupby(bins).mean().reindex(seconds).ffill()
    # Preserve a missing NTC reading at the end of a bin. Never impute labels.
    sampled_target = target.groupby(bins).agg(lambda values: values.iloc[-1]).reindex(seconds)
    inputs = sampled.to_numpy(dtype=float)
    inputs[:, 0] = (inputs[:, 0] - 1000) / 1000
    inputs[:, 1] /= 11000
    inputs[:, 2] /= 30
    inputs[:, 3] /= 900
    return Run(path.name, seconds, inputs, sampled_target.to_numpy(dtype=float), invalid_ntc_rows)


def accumulate(decay, drive):
    """Solve x[t] = decay[t] * x[t-1] + drive[t] with x[0] = 0."""
    bands = np.stack((np.ones(len(drive)), np.r_[-decay[1:], 0.0]))
    return solve_banded((1, 0), bands, np.r_[0.0, drive[1:]], check_finite=False)


def thermal_predict(inputs, params):
    ambient, fast_time, slow_time, fan, fast_heat, slow_heat, other_heat = params
    pwm, rpm, current, power = inputs.T
    heat = power + other_heat * current * (pwm + rpm) / 2
    fast_decay = np.exp(-1 / fast_time) * np.ones(len(heat))
    cooling = 1 + fan * rpm
    slow_decay = np.exp(-cooling / slow_time)
    slow_drive = -np.expm1(-cooling / slow_time) / cooling * slow_heat * heat
    return (
        ambient
        + accumulate(fast_decay, (1 - fast_decay) * fast_heat * heat)
        + accumulate(slow_decay, slow_drive)
    )


def train_thermal(runs):
    def residuals(params):
        parts = []
        for run in runs:
            valid = np.isfinite(run.target)
            error = thermal_predict(run.inputs, params)[valid] - run.target[valid]
            parts.append(error * np.sqrt(1000 / valid.sum()))
        return np.concatenate(parts)

    result = least_squares(
        residuals,
        x0=[25, 12, 500, 5, 32, 110, 0.25],
        bounds=([0, 1, 60, 0, 0, 0, 0], [60, 60, 4000, 50, 200, 2000, 5]),
        x_scale="jac",
        loss="soft_l1",
        f_scale=3,
        max_nfev=250,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def history_features(inputs):
    features = [inputs]
    for time_constant in (10, 60, 300, 1000):
        alpha = -np.expm1(-1 / time_constant)
        decay = np.full(len(inputs), 1 - alpha)
        features.append(np.column_stack([
            accumulate(decay, alpha * channel) for channel in inputs.T
        ]))
    return torch.as_tensor(np.concatenate(features, axis=1), dtype=torch.float32)


class TemperatureLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(20, 20, batch_first=True)
        self.output = nn.Linear(20, 1)

    def forward(self, inputs, state=None):
        hidden, state = self.lstm(inputs, state)
        return self.output(hidden).squeeze(-1), state


def train_lstm(runs, epochs):
    torch.manual_seed(42)
    model = TemperatureLSTM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    pad = nn.utils.rnn.pad_sequence
    features = pad([history_features(run.inputs) for run in runs], batch_first=True)
    targets = pad(
        [torch.tensor((run.target - 25) / 30, dtype=torch.float32) for run in runs],
        batch_first=True,
        padding_value=float("nan"),
    )
    valid = targets.isfinite()
    targets = targets.nan_to_num()
    run_weights = 1 / valid.sum(dim=1, keepdim=True)
    for _ in range(epochs):
        state = None
        optimizer.zero_grad()
        for start in range(0, features.shape[1], 120):
            segment = slice(start, start + 120)
            predicted, state = model(features[:, segment], state)
            state = tuple(value.detach() for value in state)
            losses = nn.functional.smooth_l1_loss(
                predicted, targets[:, segment], beta=0.1, reduction="none"
            )
            (losses * valid[:, segment] * run_weights).sum().backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model.eval()


@torch.inference_mode()
def lstm_predict(inputs, model):
    return model(history_features(inputs)[None])[0][0].numpy() * 30 + 25


def metrics(run, predicted):
    valid = np.isfinite(run.target)
    running = valid & (run.inputs[:, 1] > 0)
    errors = predicted - run.target
    return {
        "n": int(valid.sum()),
        "mae_c": float(np.abs(errors[valid]).mean()),
        "rmse_c": float(np.sqrt(np.square(errors[valid]).mean())),
        "max_abs_error_c": float(np.abs(errors[valid]).max()),
        "mae_running_c": float(np.abs(errors[running]).mean()) if running.any() else None,
    }


def plot_validation(traces, output):
    from matplotlib import pyplot as plt

    groups = list(traces.groupby("file", sort=False))
    figure, axes = plt.subplots(
        len(groups), 1, figsize=(10, 2.25 * len(groups) + 0.6), squeeze=False
    )
    for axis, (file, trace) in zip(axes[:, 0], groups):
        minutes = trace["elapsed_s"] / 60
        axis.plot(minutes, trace["ntc_c"], color="#111827", label="NTC", linewidth=1.45)
        axis.plot(minutes, trace["thermal"], color="#05767b", label="Termal model")
        axis.plot(minutes, trace["lstm"], color="#c35116", label="LSTM", linestyle="--")
        axis.set_title(file, loc="left", fontsize=10, fontweight="bold")
        axis.set_ylabel("°C")
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel("Süre (dakika)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output, dpi=150)
    plt.close(figure)


def train(files, mixed, output, epochs):
    if len({path.name for path in files}) != len(files):
        raise ValueError("Training filenames must be distinct.")
    runs = [read_run(path, path.name in mixed) for path in files]
    if any(not np.isfinite(run.target).any() for run in runs):
        raise ValueError("Every training run must contain valid temperature labels.")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    traces = []
    for index, test in enumerate(runs):
        training = runs[:index] + runs[index + 1:]
        predictions = {
            "thermal": thermal_predict(test.inputs, train_thermal(training)),
            "lstm": lstm_predict(test.inputs, train_lstm(training, epochs)),
        }
        for name, predicted in predictions.items():
            rows.append({"file": test.name, "model": name, **metrics(test, predicted)})
        traces.append(pd.DataFrame({
            "file": test.name, "elapsed_s": test.elapsed, "ntc_c": test.target, **predictions,
        }))
        print(test.name, *(f"{name} MAE {metrics(test, pred)['mae_c']:.2f} °C"
                          for name, pred in predictions.items()), flush=True)

    scores = pd.DataFrame(rows)
    scores.to_csv(output / "validation_metrics.csv", index=False)
    traces = pd.concat(traces, ignore_index=True)
    traces.to_csv(output / "validation_predictions.csv", index=False)
    plot_validation(traces, output / "validation.png")
    avg = scores.groupby("model")[["mae_c", "rmse_c", "mae_running_c"]].mean()
    print("Mean across runs (°C)\n", avg.to_string(), flush=True)
    best = str(avg["mae_c"].idxmin())
    (output / "thermal.json").write_text(json.dumps(train_thermal(runs).tolist()))
    torch.save(train_lstm(runs, epochs).state_dict(), output / "lstm.pt")
    (output / "summary.json").write_text(json.dumps({
        "best_cv_mae_model": best,
        "fold_mean_metrics": avg.to_dict(orient="index"),
        "invalid_ntc_rows": {run.name: run.invalid_ntc_rows for run in runs},
        "lstm_epochs": epochs,
    }, indent=2) + "\n")


def predict(file, mixed_current, model_dir, kind, output):
    run = read_run(file, mixed_current)
    if kind is None:
        kind = json.loads((model_dir / "summary.json").read_text())["best_cv_mae_model"]
    if kind == "thermal":
        params = json.loads((model_dir / "thermal.json").read_text())
        predicted = thermal_predict(run.inputs, params)
    else:
        model = TemperatureLSTM()
        model.load_state_dict(torch.load(model_dir / "lstm.pt", map_location="cpu", weights_only=True))
        predicted = lstm_predict(run.inputs, model.eval())
    pd.DataFrame({"elapsed_s": run.elapsed, "predicted_temperature_c": predicted}).to_csv(
        output, index=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Validate whole runs, then fit both models.")
    fit.add_argument("files", type=Path, nargs="+")
    fit.add_argument("--mixed-current", metavar="FILENAME", action="append", default=[])
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=120)
    infer = commands.add_parser("predict", help="Predict temperatures from telemetry.")
    infer.add_argument("file", type=Path)
    infer.add_argument("--mixed-current", action="store_true")
    infer.add_argument("--model-dir", type=Path, required=True)
    infer.add_argument("--model", choices=MODELS)
    infer.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "train":
        if len(args.files) < 2 or args.epochs < 1:
            parser.error("train requires at least two runs and one epoch.")
        if set(args.mixed_current) - {file.name for file in args.files}:
            parser.error("--mixed-current must name an input file.")
        train(args.files, args.mixed_current, args.output, args.epochs)
    else:
        predict(args.file, args.mixed_current, args.model_dir, args.model, args.output)


if __name__ == "__main__":
    main()
