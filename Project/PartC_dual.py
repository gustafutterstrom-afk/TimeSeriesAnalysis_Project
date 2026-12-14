"""Causal rolling evaluation of the Part C dual-input Box–Jenkins model."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import lfilter

model_start = 0
model_end = 1757
val1_start =1757
val1_end = val1_start+61
val2_start = val1_start+181
val2_end = val2_start+61
# Exclusive row indices from the Part B scripts that produced the archives.
BJ_TRAIN_END = 1757
INPUT_TRAIN_END = 1757
WINDOWS = {"Validation 1": (val1_start, val1_end), "Validation 2": (val2_start, val2_end)}
HORIZONS = (1, 15, 30)
SIGNALS = ("Water flow", "Temperature", "Precipitation")


def load_models(project_dir):
    """Load the archived Part B coefficients and their training data."""
    data = loadmat(project_dir / "projectData26.mat")
    y = data["waterflowData"].ravel().astype(float)
    x1 = data["tempData"].ravel().astype(float)
    x2 = data["nbdData"].ravel().astype(float)
    x2[x2 == -1] = 0

    with np.load(project_dir / "temperature_model.npz") as fitted:
        temp_A, temp_C = fitted["A_star"], fitted["C"]
        temp_mean = fitted["mean"].item()
    with np.load(project_dir / "nbd_model.npz") as fitted:
        rain_A, rain_C = fitted["A"], fitted["C"]
        rain_mean = fitted["mean"].item()
    with np.load(project_dir / "BJ_model_dual_input.npz") as fitted:
        B1, B2, F1, F2, C, D = (fitted[key] for key in ("B1", "B2", "F1", "F2", "C", "D"))

    # These are the centering and transform used to fit the saved BJ model.
    log_y = np.log(y)
    flow_mean = log_y[:BJ_TRAIN_END].mean()
    bj_temp_mean = x1[:BJ_TRAIN_END].mean()
    bj_rain_mean = 0.0
    flow = log_y - flow_mean
    bj_temp = x1 - bj_temp_mean
    bj_rain = x2 - bj_rain_mean
    temp = x1 - temp_mean
    rain = x2 - rain_mean

    # Estimate Rw from one-step innovations in the corresponding fit window.
    temp_errors = lfilter(temp_A, temp_C, temp[:INPUT_TRAIN_END])
    rain_errors = lfilter(rain_A, rain_C, rain[:INPUT_TRAIN_END])
    fit = slice(0, BJ_TRAIN_END)
    flow_errors = lfilter(
        D, C,
        flow[fit] - lfilter(B1, F1, bj_temp[fit]) - lfilter(B2, F2, bj_rain[fit]),
    )
    flow_cut = max(len(D), len(C), len(B1) + len(D) - 1, len(B2) + len(D) - 1) - 1
    variances = (
        float(np.var(flow_errors[flow_cut:])),
        float(np.var(temp_errors[max(len(temp_A), len(temp_C)) - 1:])),
        float(np.var(rain_errors[max(len(rain_A), len(rain_C)) - 1:])),
    )

    KA = np.convolve(np.convolve(D, F1), F2)
    KB = np.convolve(np.convolve(D, B1), F2)
    KC = np.convolve(np.convolve(F1, F2), C)
    KD = np.convolve(np.convolve(D, B2), F1)
    return {
        "observed": (y, x1, x2),
        "flow": flow,
        "bj_inputs": (bj_temp, bj_rain),
        "arma_inputs": ((temp, temp_A, temp_C), (rain, rain_A, rain_C)),
        "polynomials": (KA, KB, KD, KC),
        "means": (flow_mean, temp_mean, rain_mean),
        "input_offsets": (temp_mean - bj_temp_mean, rain_mean - bj_rain_mean),
        "variances": variances,
    }


def kalman_update(theta, Rx_t1, C, observation, Rw, Re):
    """One coefficient update for the identity state transition."""
    PC = Rx_t1 @ C
    Ry = C @ PC + Rw
    Kt = PC / Ry
    h_et = observation - C @ theta
    theta = theta + Kt * h_et
    Rx_t = Rx_t1 - Ry * np.outer(Kt, Kt)
    return theta, Rx_t + Re, h_et


def KalmanARMA(y, A, C, Rw, origins, *, adaptive=True):
    """Advance the input state once per day and forecast at requested origins."""
    lagA = np.flatnonzero(A[1:]) + 1
    lagC = np.flatnonzero(C[1:]) + 1
    startInd = max(lagA.max(initial=0), lagC.max(initial=0)) + 1
    theta = np.r_[A[lagA], C[lagC]]
    identity = np.eye(theta.size)
    Re = (1e-9 if adaptive else 0.0) * identity
    Rx_t1 = (1e-4 if adaptive else 0.0) * identity
    errors = np.zeros(max(origins) + 1)
    paths = {}

    for t in range(startInd, max(origins) + 1):
        Ct = np.concatenate((-y[t - lagA], errors[t - lagC]))
        theta, Rx_t1, errors[t] = kalman_update(theta, Rx_t1, Ct, y[t], Rw, Re)

        k = origins.get(t)
        if k is None:
            continue
        y_work = np.r_[y[:t + 1], np.zeros(k)]
        e_work = np.r_[errors[:t + 1], np.zeros(k)]
        for s in range(t + 1, t + k + 1):
            Ck = np.concatenate((-y_work[s - lagA], e_work[s - lagC]))
            y_work[s] = Ck @ theta
        paths[t] = y_work[t + 1:]
    return paths


def KalmanDualBJ(y, x1, x2, polynomials, origins, future_inputs, *, Rw, drift, initial_variance):
    """Advance one dual-input state using observed flow and inputs through day t."""
    KA, KB, KD, KC = polynomials
    lagA = np.flatnonzero(KA[1:]) + 1
    lagB = np.flatnonzero(KB)
    lagD = np.flatnonzero(KD)
    lagC = np.flatnonzero(KC[1:]) + 1
    lags = (lagA, lagB, lagD, lagC)
    startInd = max(lag.max(initial=0) for lag in lags) + 1
    theta0 = np.r_[KA[lagA], KB[lagB], KD[lagD], KC[lagC]]
    theta = theta0.copy()
    identity = np.eye(theta.size)
    Re = drift * identity
    Re[0,0] = drift * 1000
    Re[1,1] = drift * 1000
    Re[2,2] = drift * 1000
    Re[3,3] = drift * 1000
    Rx_t1 = initial_variance * identity
    h_et = np.zeros(max(origins) + 1)
    paths = {}
    parameters = {}

    for t in range(startInd, max(origins) + 1):
        C = np.concatenate((
            -y[t - lagA], x1[t - lagB], x2[t - lagD], h_et[t - lagC],
        ))
        theta, Rx_t1, h_et[t] = kalman_update(theta, Rx_t1, C, y[t], Rw, Re)

        k = origins.get(t)
        if k is None:
            continue
        x1_future, x2_future = future_inputs[t]
        y_work = np.r_[y[:t + 1], np.zeros(k)]
        x1_work = np.r_[x1[:t + 1], x1_future[:k]]
        x2_work = np.r_[x2[:t + 1], x2_future[:k]]
        e_work = np.r_[h_et[:t + 1], np.zeros(k)]
        for s in range(t + 1, t + k + 1):
            Ck = np.concatenate((
                -y_work[s - lagA], x1_work[s - lagB], x2_work[s - lagD], e_work[s - lagC],
            ))
            y_work[s] = Ck @ theta
        paths[t] = y_work[t + 1:]
        parameters[t] = theta.copy()
    labels = [f"{name}[{lag}]" for name, group in zip(("KA", "KB", "KD", "KC"), lags) for lag in group]
    return paths, parameters, theta0, labels


def maximum_horizons(requests):
    origins = {}
    for t, k in requests:
        origins[t] = max(k, origins.get(t, 0))
    return origins


def input_paths(model, origins, *, adaptive=True):
    observed_end = max(origins) + 1
    return tuple(
        KalmanARMA(y[:observed_end], A, C, Rw, origins, adaptive=adaptive)
        for (y, A, C), Rw in zip(model["arma_inputs"], model["variances"][1:])
    )


def flow_paths(model, origins, inputs, initial_variance, drift):
    # Convert the ARMA-centered forecasts into the corresponding BJ coordinates.
    temp_offset, rain_offset = model["input_offsets"]
    observed_end = max(origins) + 1
    temp, rain = model["bj_inputs"]
    future_inputs = {
        t: (inputs[0][t] + temp_offset, inputs[1][t] + rain_offset) for t in origins
    }
    return KalmanDualBJ(
        model["flow"][:observed_end], temp[:observed_end], rain[:observed_end],
        model["polynomials"], origins, future_inputs,
        Rw=model["variances"][0], initial_variance=initial_variance, drift=drift,
    )


def calibrate_flow(model, requests, inputs):
    """Choose positive covariances using pre-validation targets only."""
    origins = maximum_horizons(requests)
    y = model["observed"][0]
    scores = []
    for initial_variance in (1e-14, 1e-13, 1e-12, 1e-11, 1e-10):
        for drift in (1e-17, 1e-16, 1e-15, 1e-14, 1e-13):
            paths, *_ = flow_paths(model, origins, inputs, initial_variance, drift)
            ratios = []
            with np.errstate(over="ignore", invalid="ignore"):
                for k in HORIZONS:
                    t = np.array([origin for origin, horizon in requests if horizon == k])
                    predicted = np.exp([paths[origin][k - 1] + model["means"][0] for origin in t])
                    model_mse = np.mean((y[t + k] - predicted) ** 2)
                    naive_mse = np.mean((y[t + k] - y[t]) ** 2)
                    ratios.append(model_mse / naive_mse)
            score = np.mean(ratios)
            if np.isfinite(score):
                scores.append((score, initial_variance, drift))
    if not scores:
        raise RuntimeError("The flow calibration produced no finite score.")
    _, initial_variance, drift = min(scores)
    return initial_variance, drift


def rolling_evaluation(model):
    requests = [
        (target - k, k)
        for start, end in WINDOWS.values()
        for target in range(start, end)
        for k in HORIZONS
    ]
    first_origin = min(t for t, _ in requests)
    first_usable_origin = max(BJ_TRAIN_END, INPUT_TRAIN_END) - 1
    calibration = [
        (target - k, k)
        for target in range(first_usable_origin + 1, first_origin)
        for k in HORIZONS
        if target - k >= first_usable_origin
    ]
    if {k for _, k in calibration} != set(HORIZONS):
        raise ValueError("Leave a calibration window between fitting and the first validation origin.")

    # Each input filter walks forward once and reuses a path for all horizons.
    recursive_inputs = input_paths(model, maximum_horizons(calibration + requests))
    initial_variance, drift = calibrate_flow(model, calibration, recursive_inputs)
    origins = maximum_horizons(requests)
    flow, parameters, theta0, labels = flow_paths(
        model, origins, recursive_inputs, initial_variance, drift
    )
    # The fixed-flow baseline uses the same input paths to isolate flow adaptation.
    fixed_flow, *_ = flow_paths(model, origins, recursive_inputs, 0.0, 0.0)
    fixed_inputs = input_paths(model, origins, adaptive=False)
    print(f"Pre-validation calibration with {len(calibration)} forecasts selected "
          f"initial_variance={initial_variance:g}, drift={drift:g}.")
    print("Training innovation variances (flow, temperature, precipitation):",
          np.round(model["variances"], 6))
    return (flow, *recursive_inputs), (fixed_flow, *fixed_inputs), parameters, theta0, labels


def evaluation_values(model, paths, signal, targets, k):
    origins = targets - k
    observations = model["observed"][signal]
    predicted = np.array([paths[signal][t][k - 1] for t in origins]) + model["means"][signal]
    if signal == 0:
        predicted = np.exp(predicted)
    return observations[targets], predicted, observations[origins]


def print_evaluation(model, forecast, fixed):
    from scipy.stats import chi2
    from statsmodels.tsa.stattools import pacf_yw

    dates = np.datetime64("1988-01-01") + np.arange(len(model["observed"][0])).astype("timedelta64[D]")
    print("\nPeriod        Signal          k      MSE     RMSE     NMSE  MSE/naive  Fixed/naive")
    diagnostic = []
    for period, (start, end) in WINDOWS.items():
        targets = np.arange(start, end)
        for k in HORIZONS:
            for i, name in enumerate(SIGNALS):
                actual, predicted, naive = evaluation_values(model, forecast, i, targets, k)
                _, fixed_prediction, _ = evaluation_values(model, fixed, i, targets, k)
                errors = actual - predicted
                mse = np.mean(errors ** 2)
                naive_mse = np.mean((actual - naive) ** 2)
                fixed_mse = np.mean((actual - fixed_prediction) ** 2)
                print(f"{period:<13} {name:<14} {k:2d} {mse:8.3f} {np.sqrt(mse):8.3f}"
                      f" {mse / np.var(actual):8.3f} {mse / naive_mse:10.3f}"
                      f" {fixed_mse / naive_mse:12.3f}")
                if k == 1:
                    lags = np.arange(1, 11)
                    pacf = pacf_yw(errors, nlags=len(lags), method="mle")[1:]
                    n = len(errors)
                    Q = n * (n + 2) * np.sum(pacf ** 2 / (n - lags))
                    limit = chi2.ppf(0.95, len(lags))
                    diagnostic.append((period, name, Q, limit))
        print(f"  Targets {dates[start]} to {dates[end - 1]} ({end - start} days)")

    print("\nMonti whiteness test on the one-step forecast errors (10 lags, alpha=0.05)")
    for period, name, Q, limit in diagnostic:
        verdict = "reject whiteness" if Q >= limit else "whiteness not rejected"
        print(f"{period:<13} {name:<14} Q={Q:6.2f}  threshold={limit:.2f}  {verdict}")
    return dates


def save_plots(output, dates, model, forecast, fixed, parameters, theta0, labels):
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    for i, (period, (start, end)) in enumerate(WINDOWS.items(), start=1):
        targets = np.arange(start, end)
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
        for ax, k in zip(axes, (1, 30)):
            actual, predicted, naive = evaluation_values(model, forecast, 0, targets, k)
            _, fixed_prediction, _ = evaluation_values(model, fixed, 0, targets, k)
            ax.plot(dates[targets], actual, label="Observed")
            ax.plot(dates[targets], predicted, label="Recursive BJ")
            ax.plot(dates[targets], fixed_prediction, label="Fixed BJ")
            ax.plot(dates[targets], naive, ":", label="Last observed")
            ax.set(title=f"{period}, {k}-day water-flow forecast", ylabel="Flow (m³/s)")
            ax.legend()
        fig.savefig(output / f"validation_{i}_flow.png", dpi=150)
        plt.close(fig)

        # A target's plotted estimate is the one available at target - 15.
        deltas = np.array([parameters[t - 15] for t in targets]) - theta0
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
        for ax, name in zip(axes.flat, ("KA", "KB", "KD", "KC")):
            for j, label in enumerate(labels):
                if label.startswith(name):
                    ax.plot(dates[targets], deltas[:, j], label=label)
            ax.set(title=name, ylabel="Change from Part B fit")
            ax.legend(fontsize="x-small", ncols=2)
        fig.suptitle(f"{period}, coefficients used in the 15-day forecasts")
        fig.autofmt_xdate()
        fig.savefig(output / f"validation_{i}_parameters.png", dpi=150)
        plt.close(fig)


def main():
    here = Path(__file__).resolve().parent
    default_project = here if (here / "projectData26.mat").is_file() else Path.home() / "TimeSeriesAnalysis_Project" / "Project"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=default_project)
    parser.add_argument("--plots-dir", type=Path, help="Save the flow and parameter figures here")
    args = parser.parse_args()

    model = load_models(args.project_dir)
    forecast, fixed, parameters, theta0, labels = rolling_evaluation(model)
    dates = print_evaluation(model, forecast, fixed)
    if args.plots_dir is not None:
        save_plots(args.plots_dir, dates, model, forecast, fixed, parameters, theta0, labels)
        print(f"Saved plots in {args.plots_dir}")


if __name__ == "__main__":
    main()
