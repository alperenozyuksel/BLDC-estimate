"""Train and compare causal regressors with nested leave-one-experiment-out CV."""

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from estimate import Run, accumulate, metrics, read_run


@dataclass(frozen=True)
class Candidate:
    features: str
    params: dict


CANDIDATES = {
    "linear": [Candidate(features, {}) for features in ("thermal", "history", "extended")],
    "elasticnet": [
        Candidate(features, {"alpha": alpha, "l1_ratio": ratio})
        for features, alpha, ratio in product(
            ("thermal", "extended"), (0.025, 0.2, 0.8), (0.15, 0.75)
        )
    ],
    "svr": [
        Candidate(features, {"C": c, "gamma": gamma, "epsilon": epsilon})
        for features in ("thermal", "history")
        for c, gamma, epsilon in (
            (10, 0.03, 0.75), (40, 0.015, 0.5), (40, 0.06, 1.0), (120, 0.03, 1.5)
        )
    ],
    "random_forest": [
        Candidate(features, {"max_depth": depth, "min_samples_leaf": leaf, "max_features": fraction})
        for features in ("history", "extended")
        for depth, leaf, fraction in ((7, 10, 0.8), (12, 5, 0.7), (16, 3, 1.0), (10, 16, 1.0))
    ],
    "mlp": [
        Candidate(features, {"hidden_layer_sizes": widths, "alpha": alpha, "activation": activation})
        for features in ("thermal", "extended")
        for widths, alpha, activation in (
            ((24,), 0.005, "tanh"), ((32, 16), 0.02, "relu"), ((32, 16), 0.08, "tanh")
        )
    ],
}
LABELS = {
    "linear": "Linear Regression", "elasticnet": "ElasticNet", "svr": "SVR",
    "random_forest": "Random Forest", "mlp": "MLP", "lstm": "LSTM", "thermal": "Termal",
}


def features_for_run(inputs):
    """Every feature at t depends on telemetry through t in this experiment."""
    pwm, rpm, current, power = inputs.T
    speed = np.abs(rpm)
    heat = power + 0.15 * np.abs(current) * (np.maximum(pwm, 0) + speed)
    thermal = [inputs]
    for tau, fan in ((5, 0), (20, 2), (75, 4), (250, 6), (800, 8), (1600, 4)):
        cooling = 1 + fan * speed
        update = -np.expm1(-cooling / tau)
        thermal.append(accumulate(1 - update, update * heat / cooling))

    history = [*thermal]
    for tau in (10, 60, 300, 1000):
        update = -np.expm1(-1 / tau)
        decay = np.full(len(inputs), 1 - update)
        history.extend(accumulate(decay, update * channel) for channel in inputs.T)

    extended = [*history]
    times = np.arange(len(inputs))
    active = (speed > 0.005) | (np.abs(current) > 0.025)
    last_active = np.maximum.accumulate(np.where(active, times, -1))
    extended.append(np.log1p(np.where(last_active >= 0, times - last_active, 0)))
    for lag in (5, 20, 60):
        extended.append(inputs[np.maximum(0, times - lag), 1:])
    return {
        "thermal": np.column_stack(thermal),
        "history": np.column_stack(history),
        "extended": np.column_stack(extended),
    }


@dataclass
class Prepared:
    run: Run
    features: dict
    valid: np.ndarray


def make_estimator(name, params):
    if name == "linear":
        return LinearRegression()
    if name == "elasticnet":
        return ElasticNet(max_iter=20000, tol=0.001, **params)
    if name == "svr":
        return SVR(cache_size=256, **params)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=72, random_state=42, n_jobs=4, **params)
    if name == "mlp":
        return MLPRegressor(
            random_state=42, max_iter=220, n_iter_no_change=18, tol=0.0003,
            learning_rate_init=0.003, batch_size=128, **params,
        )
    raise ValueError(f"Unknown model {name}")


def fit(name, candidate, training):
    arrays, targets, weights = [], [], []
    for record in training:
        valid = record.valid
        # Thin only the SVR training set, evenly in time within each experiment.
        if name == "svr" and len(valid) > 550:
            valid = valid[np.linspace(0, len(valid) - 1, 550, dtype=int)]
        arrays.append(record.features[candidate.features][valid])
        targets.append(record.run.target[valid])
        weights.append(np.full(len(valid), 1 / len(valid)))
    X, y, weight = np.concatenate(arrays), np.concatenate(targets), np.concatenate(weights)
    weight /= weight.mean()
    model = make_estimator(name, candidate.params)
    if name == "random_forest":
        return model.fit(X, y, sample_weight=weight)
    pipeline = Pipeline([("scale", StandardScaler()), ("model", model)])
    if name == "mlp":
        pipeline = TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())
    return pipeline.fit(X, y, scale__sample_weight=weight, model__sample_weight=weight)


def tune(name, training):
    scores = []
    for candidate in CANDIDATES[name]:
        errors = []
        for index, validation in enumerate(training):
            subset = training[:index] + training[index + 1:]
            model = fit(name, candidate, subset)
            valid = validation.valid
            predicted = model.predict(validation.features[candidate.features][valid])
            errors.append(np.abs(predicted - validation.run.target[valid]).mean())
        scores.append(float(np.mean(errors)))
    index = int(np.argmin(scores))
    return CANDIDATES[name][index], scores[index]


def load_reference(path, runs):
    traces = pd.read_csv(path)
    names = {run.name for run in runs}
    if set(traces["file"]) != names:
        raise ValueError("Reference predictions use a different set of recordings.")
    reference = {}
    for run in runs:
        trace = traces.loc[traces["file"] == run.name]
        np.testing.assert_array_equal(trace["elapsed_s"], run.elapsed)
        np.testing.assert_allclose(trace["ntc_c"], run.target, equal_nan=True)
        reference[run.name] = {name: trace[name].to_numpy() for name in ("lstm", "thermal")}
        if not all(np.isfinite(values).all() for values in reference[run.name].values()):
            raise ValueError("Reference predictions contain invalid values.")
    return reference


def evaluate(run, predictions):
    rows = []
    for name, predicted in predictions.items():
        hot = np.isfinite(run.target) & (run.target >= 60)
        rows.append({
            "file": run.name, "model": name, **metrics(run, predicted),
            "n_hot": int(hot.sum()),
            "mae_hot_c": float(np.abs(predicted[hot] - run.target[hot]).mean()) if hot.any() else None,
        })
    return rows


def plot_results(scores, summary, traces, output):
    from matplotlib import pyplot as plt

    names = summary.index.tolist()
    palette = dict(zip(names, plt.cm.tab10.colors))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axes[0]
    bars = ax.barh([LABELS[name] for name in names], summary["mae_c"],
                   color=[palette[name] for name in names])
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.invert_yaxis()
    ax.set_xlim(0, summary.mae_c.max() * 1.18)
    ax.set_xlabel("Ortalama mutlak hata (°C)")
    ax.set_title("Deneylere eşit ağırlık", loc="left")
    per_file = scores.pivot(index="model", columns="file", values="mae_c").loc[names]
    ax = axes[1]
    heatmap = ax.imshow(per_file, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(per_file.columns)), per_file.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(names)), [LABELS[name] for name in names])
    ax.set_title("Deney bazında MAE (°C)", loc="left")
    for i, row in enumerate(per_file.to_numpy()):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if heatmap.norm(value) > 0.62 else "#152238")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)

    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False}):
        from matplotlib.backends.backend_pdf import PdfPages

        with PdfPages(output / "predictions.pdf") as pdf:
            for file, trace in traces.groupby("file", sort=False):
                fig, axes = plt.subplots(4, 2, figsize=(11, 8), sharex=True, sharey=True)
                for ax, name in zip(axes.flat, names):
                    time = trace["elapsed_s"] / 60
                    ax.plot(time, trace["ntc_c"], color="#1f2937", linewidth=1.4, label="NTC")
                    ax.plot(time, trace[name], color=palette[name], linewidth=1.2, label="Tahmin")
                    ax.set_title(LABELS[name], loc="left", fontsize=10)
                    ax.grid(alpha=0.15)
                    ax.set_ylabel("°C")
                    ax.set_xlabel("Dakika")
                    ax.label_outer()
                for ax in list(axes.flat)[len(names):]:
                    ax.axis("off")
                axes[0, 0].legend(loc="best", frameon=False, fontsize=8)
                fig.suptitle(file)
                fig.tight_layout(rect=(0, 0, 1, 0.97))
                pdf.savefig(fig)
                plt.close(fig)


def benchmark(files, mixed, reference_path, output):
    runs = [read_run(path, path.name in mixed) for path in files]
    prepared = [
        Prepared(run, features_for_run(run.inputs), np.flatnonzero(np.isfinite(run.target)))
        for run in runs
    ]
    if any(record.valid.size < 2 for record in prepared):
        raise ValueError("Each experiment requires at least two valid NTC labels.")
    reference = load_reference(reference_path, runs) if reference_path else {}
    output.mkdir(parents=True, exist_ok=True)
    scores, traces, selections = [], [], []
    for index, held_out in enumerate(prepared):
        training = prepared[:index] + prepared[index + 1:]
        run = held_out.run
        predictions = reference.get(run.name, {}).copy()
        for name in CANDIDATES:
            candidate, inner_mae = tune(name, training)
            model = fit(name, candidate, training)
            predictions[name] = model.predict(held_out.features[candidate.features])
            selections.append({
                "held_out": run.name, "model": name, "features": candidate.features,
                "params": candidate.params, "inner_mae_c": inner_mae,
            })
            mae = metrics(run, predictions[name])["mae_c"]
            print(f"{run.name:<12} {name:<14} outer MAE {mae:6.2f} °C", flush=True)
        scores.extend(evaluate(run, predictions))
        traces.append(pd.DataFrame({
            "file": run.name, "elapsed_s": run.elapsed, "ntc_c": run.target, **predictions,
        }))

    scores = pd.DataFrame(scores)
    traces = pd.concat(traces, ignore_index=True)
    summary = scores.groupby("model").agg(
        mae_c=("mae_c", "mean"), rmse_c=("rmse_c", "mean"),
        mae_running_c=("mae_running_c", "mean"), mae_hot_c=("mae_hot_c", "mean"),
        max_abs_error_c=("max_abs_error_c", "max"), worst_run_mae_c=("mae_c", "max"),
    ).sort_values("mae_c")
    scores.to_csv(output / "metrics.csv", index=False)
    traces.to_csv(output / "predictions.csv", index=False)
    summary.to_csv(output / "summary.csv")
    plot_results(scores, summary, traces, output)

    models = {}
    for name in CANDIDATES:
        candidate, inner_mae = tune(name, prepared)
        models[name] = {
            "features": candidate.features, "estimator": fit(name, candidate, prepared),
        }
        selections.append({
            "held_out": None, "model": name, "features": candidate.features,
            "params": candidate.params, "inner_mae_c": inner_mae,
        })
    joblib.dump(models, output / "models.joblib", compress=3)
    (output / "selected_parameters.json").write_text(json.dumps(selections, indent=2) + "\n")
    print(summary.round(2).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("files", type=Path, nargs="+")
    train.add_argument("--mixed-current", action="append", default=[])
    train.add_argument("--reference-predictions", type=Path)
    train.add_argument("--output", required=True, type=Path)
    predict = commands.add_parser("predict")
    predict.add_argument("file", type=Path)
    predict.add_argument("--model", required=True, choices=CANDIDATES)
    predict.add_argument("--models", required=True, type=Path)
    predict.add_argument("--mixed-current", action="store_true")
    predict.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.command == "train":
            names = {path.name for path in args.files}
            if len(names) != len(args.files) or len(names) < 3:
                parser.error("Use at least three distinct recording filenames.")
            if set(args.mixed_current) - names:
                parser.error("--mixed-current must name an input file.")
            benchmark(args.files, args.mixed_current, args.reference_predictions, args.output)
        else:
            run = read_run(args.file, args.mixed_current)
            selected = joblib.load(args.models)[args.model]
            X = features_for_run(run.inputs)[selected["features"]]
            prediction = selected["estimator"].predict(X)
            pd.DataFrame({
                "elapsed_s": run.elapsed, "predicted_temperature_c": prediction,
            }).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
