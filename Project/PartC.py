from __future__ import annotations

# Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import sys
import os
import importlib
import scipy.io
import sys
import argparse
import csv
from pathlib import Path

sys.path.append(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "TimeSeriesAnalysis-main",
        "TimeSeriesAnalysis-main",
    )
)
# Import and reload to get the latest changes
import tsa_lth.analysis
import tsa_lth.modelling
import tsa_lth.tests
importlib.reload(tsa_lth.analysis)
importlib.reload(tsa_lth.modelling)
importlib.reload(tsa_lth.tests)


from tsa_lth.analysis import plotACFnPACF, normplot, xcorr, pzmap, kovarians, box_cox, tacf
from tsa_lth.modelling import estimateARMA, polydiv, PEM
from tsa_lth.tests import whiteness_test, check_if_normal, test_mean


"""Recursive Box-Jenkins and input forecasts for the Emån project.

Run with the project's Python environment:
    python PartC.py --data /path/to/Project/projectData26.mat

solutionC(p) accepts the same history and horizon as the practice benchmark.
Polynomial subscripts in this file are lags, including lag zero for B.
"""


# PartB-DualBJ_new.py / examplePython/gustafTest.py. The dual BJ fit uses
# flow and temperature in their original units and replaces NBD -1 with 0.
FLOW = {
    "B1": {0: 0.0148591161, 5: -0.0709243839, 62: -0.0341765566},
    "F1": {1: -0.2271336345, 2: -0.7311393502},
    "B2": {0: -0.0110228560, 1: 0.0445451750, 2: 0.0243639534,
           3: 0.0648736394, 4: 0.0893815743},
    "F2": {1: -0.7249178644, 2: -0.2673905452},
    "D": {1: -1.1036630728, 5: 0.1170515236},
    "C": {1: -0.1872793262},
}
# The exported temperature denominator is D(q)*(1-q^-365). Its difference
# is applied separately so the Kalman state preserves the seasonal factor.
TEMPERATURE = {"D": {1: -0.7286393747}, "C": {365: -0.5948083072, 366: 0.0279541438}}
PRECIPITATION = {"D": {1: -1.14946484, 2: 0.15100698}, "C": {1: -0.97443188}}
# Part A is a fixed comparison on the later period. It was fitted to log flow
# with an ordinary difference, with training ending at sample index 1820.
PART_A = {"D": {1: -0.08259876, 2: 0.12355357, 7: -0.08955794}, "C": {5: 0.05613457}}
TEMPERATURE_MEAN = 7.5349459305634605
HORIZONS = (1, 15, 30)
PERIODS = {"Validation": (1757, 1818), "Later period": (1939, 2000)}
NAMES = ("Water flow", "Temperature", "Precipitation")

# One-step innovation variances and diagonal parameter-noise multipliers.
MEASUREMENT_VARIANCES = (4.06850, 6.49057, 10.96785)
DRIFT = (2e-7, 1e-9, 1e-9)
# The one-term model passes the 5% MSE tolerance at both long horizons in
# both periods. Also report the extra MA term removal that performed well
# on the first period and exceeded the tolerance on the later 15-day test.
DROP_TERMS = (("B2", 0),)
TWO_TERM_DROP = DROP_TERMS + (("C", 1),)


class RecursiveBJ:
    """Random-walk parameter Kalman filter for y = sum(B_i/F_i)x_i + C/D e.

    D, C and each F_i are monic. Empty B/F sets give an ARMA model. The
    observation gradient uses recursive prediction-error sensitivities, with
    lagged innovations and transfer states estimated from earlier samples.
    This is an extended Kalman update on the polynomial coefficients.
    """

    def __init__(self, polynomials, capacity, variance, drift, difference=0,
                 initial_uncertainty=1e-4):
        self.lags = {}
        self.columns = {}
        self.labels = []
        coefficients = []
        for name, terms in polynomials.items():
            self.lags[name] = np.array(sorted(terms), dtype=int)
            start = len(coefficients)
            for lag in self.lags[name]:
                self.labels.append(f"{name}[{lag}]")
                coefficients.append(terms[lag])
            self.columns[name] = slice(start, len(coefficients))

        self.theta = np.asarray(coefficients, dtype=float)
        self.initial = self.theta.copy()
        self.variance = variance
        self.identity = np.eye(len(self.theta))
        scale = np.maximum(np.abs(self.theta), 0.1) ** 2
        self.q = np.diag(drift * scale)
        self.p = np.diag(initial_uncertainty * scale)
        self.difference = difference
        self.max_lag = max((max(terms, default=0) for terms in polynomials.values()), default=0)
        self.pad = max(1, self.max_lag, difference)
        self.t = self.pad - 1
        self.n_inputs = sum(name.startswith("B") for name in polynomials)
        shape = capacity + self.pad
        self.observed = np.zeros(shape)
        self.noise = np.zeros(shape)
        self.errors = np.zeros(shape)
        self.inputs = np.zeros((shape, self.n_inputs))
        self.transfer = np.zeros_like(self.inputs)
        self.transfer_gradient = np.zeros((shape, len(self.theta)))
        self.prediction_gradient = np.zeros_like(self.transfer_gradient)

    def _transfer_at(self, t, inputs, transfer):
        direct = np.zeros(len(self.theta))
        for i in range(self.n_inputs):
            b, f = f"B{i + 1}", f"F{i + 1}"
            direct[self.columns[b]] = inputs[t - self.lags[b], i]
            direct[self.columns[f]] = -transfer[t - self.lags[f], i]
            transfer[t, i] = (direct[self.columns[b]] @ self.theta[self.columns[b]]
                              + direct[self.columns[f]] @ self.theta[self.columns[f]])
        return direct

    def update(self, observation, inputs=()):
        self.t += 1
        t = self.t
        self.observed[t] = observation
        self.inputs[t] = inputs
        differenced = observation
        if self.difference:
            differenced -= self.observed[t - self.difference]

        # Compute the one-step residual with pre-update coefficients.
        direct = self._transfer_at(t, self.inputs, self.transfer)
        d, c = self.columns["D"], self.columns["C"]
        d_history, c_history = t - self.lags["D"], t - self.lags["C"]
        self.noise[t] = differenced - self.transfer[t].sum()
        noise_prediction = (-self.noise[d_history] @ self.theta[d]
                            + self.errors[c_history] @ self.theta[c])
        innovation = self.noise[t] - noise_prediction
        self.errors[t] = innovation

        # Differentiate B/F and D/C recursions to obtain d(y_hat)/d(theta).
        self.transfer_gradient[t] = direct
        for i in range(self.n_inputs):
            b, f = f"B{i + 1}", f"F{i + 1}"
            for name in (b, f):
                cols = self.columns[name]
                self.transfer_gradient[t, cols] -= (
                    self.theta[self.columns[f]] @ self.transfer_gradient[t - self.lags[f], cols]
                )
        h = (self.transfer_gradient[t] + self.theta[d] @ self.transfer_gradient[d_history]
             - self.theta[c] @ self.prediction_gradient[c_history])
        h[d] -= self.noise[d_history]
        h[c] += self.errors[c_history]
        self.prediction_gradient[t] = h

        # The filter starts at sample zero. Delay coefficient updates until
        # the lagged regressors have real, rather than zero-padded, histories.
        if t - self.pad >= self.difference + self.max_lag:
            p_prior = self.p + self.q                       # A = I
            gain_num = p_prior @ h
            gain = gain_num / (h @ gain_num + self.variance)
            self.theta += gain * innovation
            correction = self.identity - np.outer(gain, h)
            self.p = (correction @ p_prior @ correction.T
                      + self.variance * np.outer(gain, gain))

    def forecast(self, horizon, future_inputs=None):
        """Return leads 1 through horizon using the current posterior theta."""
        past = slice(self.t - self.pad + 1, self.t + 1)
        empty_future = np.zeros((horizon, self.n_inputs))
        if future_inputs is None:
            if self.n_inputs:
                raise ValueError("An input forecast is required for each future step")
            future_inputs = empty_future
        inputs = np.vstack((self.inputs[past], future_inputs))
        transfer = np.vstack((self.transfer[past], empty_future))
        noise = np.concatenate((self.noise[past], np.zeros(horizon)))
        errors = np.concatenate((self.errors[past], np.zeros(horizon)))
        values = np.concatenate((self.observed[past], np.zeros(horizon)))
        d, c = self.columns["D"], self.columns["C"]
        for t in range(self.pad, self.pad + horizon):
            self._transfer_at(t, inputs, transfer)
            noise[t] = (-noise[t - self.lags["D"]] @ self.theta[d]
                        + errors[t - self.lags["C"]] @ self.theta[c])
            values[t] = transfer[t].sum() + noise[t]
            if self.difference:
                values[t] += values[t - self.difference]
        return values[self.pad:]


def build_models(capacity, drift=DRIFT, fixed=False, drop=()):
    flow = {name: {lag: value for lag, value in terms.items() if (name, lag) not in drop}
            for name, terms in FLOW.items()}
    p0 = 0.0 if fixed else 1e-4
    if fixed:
        drift = (0.0, 0.0, 0.0)
    return (
        RecursiveBJ(flow, capacity, MEASUREMENT_VARIANCES[0], drift[0], initial_uncertainty=p0),
        RecursiveBJ(TEMPERATURE, capacity, MEASUREMENT_VARIANCES[1], drift[1],
                    difference=365, initial_uncertainty=p0),
        RecursiveBJ(PRECIPITATION, capacity, MEASUREMENT_VARIANCES[2], drift[2], initial_uncertainty=p0),
    )


def update_models(models, row):
    """Assimilate a day when all three observations have arrived."""
    flow, temperature, precipitation = models
    flow.update(row[0], row[1:])
    temperature.update(row[1] - TEMPERATURE_MEAN)
    precipitation.update(row[2])


def forecast_models(models, horizon):
    flow, temperature, precipitation = models
    future_inputs = np.column_stack((temperature.forecast(horizon) + TEMPERATURE_MEAN,
                                     precipitation.forecast(horizon)))
    return np.column_stack((flow.forecast(horizon, future_inputs), future_inputs))


def clean_observations(flow, temperature, precipitation):
    data = np.column_stack((np.ravel(flow), np.ravel(temperature), np.ravel(precipitation)))
    data = data.astype(float)
    data[data[:, 2] == -1, 2] = 0.0
    return data


def run_series(data, horizons=HORIZONS, drift=DRIFT, fixed=False, drop=(), origins=None):
    """Run from sample zero and store forecasts indexed by target, not origin."""
    models = build_models(len(data), drift, fixed, drop)
    flow = models[0]
    estimates = np.empty((len(data), len(flow.theta)))
    forecasts = {k: np.full_like(data, np.nan, dtype=float) for k in horizons}
    for origin, row in enumerate(data):
        update_models(models, row)
        estimates[origin] = flow.theta
        if origins is None or origin in origins:
            path = forecast_models(models, max(horizons))
            for k in horizons:
                if origin + k < len(data):
                    forecasts[k][origin + k] = path[k - 1]
    return forecasts, estimates, flow.labels, flow.initial


_benchmark_models = None
_benchmark_history = None


def solutionC(p):
    """Benchmark entry point, reusing filter states on an extending history."""
    global _benchmark_models, _benchmark_history
    data = clean_observations(p["waterflow"], p["temp"], p["nbd"])
    count = len(data)
    if count == 0:
        raise ValueError("solutionC requires observed history for at least one day")
    previous_count = 0 if _benchmark_history is None else len(_benchmark_history)
    if (previous_count == 0 or count > len(_benchmark_models[0].observed) - _benchmark_models[0].pad
            or count < previous_count or not np.array_equal(data[:previous_count], _benchmark_history)):
        _benchmark_models = build_models(max(2000, count * 2), drift=DRIFT)
        previous_count = 0
    for row in data[previous_count:]:
        update_models(_benchmark_models, row)
    _benchmark_history = data
    return forecast_models(_benchmark_models, int(p["k"]))[-1]


def part_a_forecasts(data, origins):
    model = RecursiveBJ(PART_A, len(data), 1.0, 0.0, difference=1, initial_uncertainty=0.0)
    forecasts = {k: np.full_like(data, np.nan, dtype=float) for k in HORIZONS}
    for origin, value in enumerate(data[:, 0]):
        model.update(np.log(value))
        if origin in origins:
            path = np.exp(model.forecast(max(HORIZONS)))
            for k in HORIZONS:
                if 1820 <= origin + k < len(data):
                    forecasts[k][origin + k, 0] = path[k - 1]
    return forecasts


def write_metrics(data, forecasts, output):
    rows = []
    for period, (start, end) in PERIODS.items():
        actual = data[start:end]
        variance = actual.var(axis=0)
        for k in HORIZONS:
            naive_error = actual - data[start - k:end - k]
            naive_mse = np.mean(naive_error**2, axis=0)
            for model, result in forecasts.items():
                predicted = result[k][start:end]
                for i, signal in enumerate(NAMES):
                    if model == "Part A" and (period == "Validation" or i != 0):
                        continue
                    if model in {"Reduced recursive", "Two terms removed"} and i != 0:
                        continue  # Both reductions affect only the water-flow model.
                    if not np.all(np.isfinite(predicted[:, i])):
                        raise ValueError(f"Missing or non-finite forecast for {model}, {signal}, {period}, k={k}")
                    error = actual[:, i] - predicted[:, i]
                    mse = float(np.mean(error**2))
                    rows.append(dict(period=period, horizon=k, signal=signal, model=model,
                                     n=len(error), mse=mse, rmse=np.sqrt(mse),
                                     nmse=mse / variance[i], mse_over_naive=mse / naive_mse[i]))
    with (output / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'Period':<14} {'Signal':<14} {'k':>2} {'Model':<18} {'RMSE':>7} {'NMSE':>7} {'MSE/naive':>10}")
    for row in rows:
        print("{period:<14} {signal:<14} {horizon:>2} {model:<18} {rmse:7.3f} {nmse:7.3f} "
              "{mse_over_naive:10.3f}".format(**row))


def plot_results(data, forecasts, estimates, labels, initial, output):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    dates = np.datetime64("1988-01-01") + np.arange(len(data))
    start, end = PERIODS["Validation"]
    origins = np.arange(start - 15, end - 15)
    nrows = (len(labels) + 4) // 5
    fig, axes = plt.subplots(nrows, 5, figsize=(15, nrows * 2.6), sharex=True, layout="constrained")
    for i, ax in enumerate(axes.flat):
        if i >= len(labels):
            ax.set_visible(False)
            continue
        ax.axhline(initial[i], color="0.5", linestyle="--", linewidth=1)
        ax.plot(dates[origins], estimates[origins, i], color="#17678D", linewidth=1.6)
        ax.set_title(labels[i], loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.22)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.suptitle("Water-flow coefficients used for the 15-day forecasts")
    year = dates[origins[0]].astype("datetime64[Y]")
    fig.supxlabel(f"Forecast origin in {year}  |  Dashed line shows the Part B initial estimate")
    fig.savefig(output / "water_flow_parameters_k15.png", dpi=180)
    plt.close(fig)

    models_to_plot = {"Naive": ("#7C858D", ":"), "Fixed Part B": ("#B26120", "--"),
                      "Recursive": ("#17678D", "-"), "Reduced recursive": ("#008173", "-.")}
    for k in (1, 30):
        fig, axes = plt.subplots(2, 1, figsize=(11, 6), layout="constrained")
        for ax, (period, (start, end)) in zip(axes, PERIODS.items()):
            t = dates[start:end]
            ax.plot(t, data[start:end, 0], label="Observed", color="#1A2026", linewidth=2)
            for name, (color, style) in models_to_plot.items():
                ax.plot(t, forecasts[name][k][start:end, 0], label=name, color=color, linestyle=style)
            ax.set_title(period, loc="left")
            ax.set_ylabel("Flow (m³/s)")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            ax.grid(axis="y", alpha=0.22)
        axes[0].legend(loc="best", ncol=3, fontsize=9, frameon=False)
        fig.suptitle(f"Water-flow forecasts · {k}-day horizon")
        fig.savefig(output / f"water_flow_k{k}.png", dpi=180)
        plt.close(fig)


def main():
    from scipy.io import loadmat

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("projectData26.mat"))
    parser.add_argument("--output", type=Path, default=Path("partc_results"))
    args = parser.parse_args()
    mat = loadmat(args.data)
    data = clean_observations(mat["waterflowData"], mat["tempData"], mat["nbdData"])
    if len(data) < max(end for _, end in PERIODS.values()):
        parser.error("The dataset is too short for the configured validation periods")
    args.output.mkdir(parents=True, exist_ok=True)
    origins = {target - k for start, end in PERIODS.values() for k in HORIZONS
               for target in range(start, end)}
    fixed, *_ = run_series(data, fixed=True, origins=origins)
    recursive, estimates, labels, initial = run_series(data, origins=origins)
    reduced, *_ = run_series(data, drop=DROP_TERMS, origins=origins)
    two_terms, *_ = run_series(data, drop=TWO_TERM_DROP, origins=origins)
    naive = {k: np.vstack((np.full((k, data.shape[1]), np.nan), data[:-k])) for k in HORIZONS}
    forecasts = {"Naive": naive, "Fixed Part B": fixed, "Recursive": recursive,
                 "Reduced recursive": reduced, "Two terms removed": two_terms,
                 "Part A": part_a_forecasts(data, origins)}
    write_metrics(data, forecasts, args.output)
    plot_results(data, forecasts, estimates, labels, initial, args.output)


if __name__ == "__main__":
    main()
