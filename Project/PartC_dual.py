"""Part C. Run beside projectData26.mat. Reproduces solutionC from submission_file.py."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.io import loadmat
from scipy.signal import lfilter

from examplePython import submission_file as sub

KalmanARMA = sub.KalmanARMA
model = sub.BJmodel.copy()

temp_mean = model["x1_mean"]
nbd_mean = model["x2_mean"]
waterflow_mean = model["y_mean"]

B1, B2, F1, F2, C, D = (
    np.array(model[name], dtype=float)
    for name in ("B1", "B2", "F1", "F2", "C", "D")
)

# Same validation indices as the pasted script (end excluded).
model_end = 1757
val1_start = 1757
val2_start = val1_start + 181
val1_end, val2_end = val1_start + 61, val2_start + 61
horizons = (1, 15, 30)

# Parameter drift per day and initial uncertainty, as in solutionC.
q_input = 1e-9
q_flow = 1e-15
p0_input = 1e-4
p0_flow = 1e-16

# Coefficients and centring constants copied from the submission.
TEMP_A = np.array([1., -.75874529, 0., -.08826566, *np.zeros(361), -.42230147, .2631629])
TEMP_C = np.array([1., 0., 0., -.11223741, *np.zeros(361), -.38573186, 0.])
NBD_A = np.array([1., -1.074509, .124081])
NBD_C = np.array([1., -.912547, 0.])


# Model simplification
codeVersion = 1

if codeVersion == 1:
    pass                    # Full model

elif codeVersion == 2:
    F1[2] = 0
    D[2] = 0

elif codeVersion == 3:
    D[2] = 0

elif codeVersion == 4:
    B1[30] = 0
    D[2] = 0

elif codeVersion == 5:
    B1[38] = 0

model.update(B1=B1, B2=B2, F1=F1, F2=F2, C=C, D=D)

active = np.r_[
    B1[[16, 30, 38]],
    B2[[3, 5]],
    F1[[1, 2]],
    F2[[1, 2]],
    C[2],
    D[[1, 2, 5, 12]]
] != 0

P_B = np.array(model["Rx_t1"], dtype=float)

P_B[~active, :] = 0
P_B[:, ~active] = 0

model["Rx_t1"] = P_B

Rx_initial = sub.initial_covariance(model)

KA = np.convolve(np.convolve(D, F1), F2)
KB = np.convolve(np.convolve(D, B1), F2)
KD = np.convolve(np.convolve(D, B2), F1)
KC = np.convolve(np.convolve(F1, F2), C)



def KalmanARMA(y, A, C, k):
    """Pass centred observations through today. Return the next k input forecasts."""
    N = len(y)
    lagA = np.flatnonzero(A[1:]) + 1
    lagC = np.flatnonzero(C[1:]) + 1
    theta = np.r_[A[lagA], C[lagC]]
    noPar = len(theta)

    # Reproduce the input scaling used in submission_file.py.
    Rw = np.std(y)
    Re = q_input * np.eye(noPar)
    Rx_t1 = p0_input * np.eye(noPar)
    h_et = np.zeros(N)
    startInd = max(lagA.max(), lagC.max()) + 1

    for t in range(startInd, N):
        C = np.concatenate((-y[t-lagA], h_et[t-lagC]))
        h_et[t] = y[t] - C @ theta
        Ry = C @ Rx_t1 @ C.T + Rw
        Kt = Rx_t1 @ C.T / Ry
        theta = theta + Kt * h_et[t]
        Rx_t = Rx_t1 - np.outer(Kt, Kt) * Ry
        Rx_t1 = Rx_t + Re

    y_work = np.r_[y, np.zeros(k)]
    e_work = np.r_[h_et, np.zeros(k)]
    for s in range(N, N+k):
        Ck = np.r_[-y_work[s-lagA], e_work[s-lagC]]
        y_work[s] = Ck @ theta

    return y_work[N:]


def KalmanDualBJ(y, x1, x2, x1_future, x2_future, k):

    N = len(y)

    # Extract nonzero coefficient lags
    lagA = np.flatnonzero(KA[1:]) + 1
    lagB = np.flatnonzero(KB)
    lagD = np.flatnonzero(KD)
    lagC = np.flatnonzero(KC[1:]) + 1

    # Initial parameters from Part B
    theta0 = np.r_[KA[lagA], KB[lagB], KD[lagD], KC[lagC]]
    noPar = len(theta0)

    labels = [f"{name}[{lag}]" for name, lags in
              [("KA", lagA), ("KB", lagB), ("KD", lagD), ("KC", lagC)]
              for lag in lags]
    xt = np.full((noPar, N), np.nan)
    xStd = np.full_like(xt, np.nan)

    # Covariance matrices
    """Rw = 3.04
    Re = q_flow * np.eye(noPar)
    Rx_t1 = p0_flow * np.eye(noPar)"""
    Rw = model["Rw"]

    Rx_t1 = sub.covariance_scale * Rx_initial

    Re = 1e-8 * np.diag(np.diag(Rx_t1))

    # Initialize parameter estimates
    startInd = max(lagA.max(), lagB.max(), lagD.max(), lagC.max())

    xt[:, startInd-1] = theta0

    # Initialize prediction errors
    h_et = np.zeros(N)

    h_et[:startInd] = (
        lfilter(KA, KC, y[:startInd])
        - lfilter(KB, KC, x1[:startInd])
        - lfilter(KD, KC, x2[:startInd])
    )

    # Recursive parameter estimation
    for t in range(startInd, N):

        x_t1 = xt[:, t-1]

        C = np.r_[
            -y[t-lagA],
            x1[t-lagB],
            x2[t-lagD],
            h_et[t-lagC]
        ]

        yhat_t = C @ x_t1

        # Kalman gain
        Ry = C @ Rx_t1 @ C.T + Rw
        Kt = Rx_t1 @ C.T / Ry

        # Prediction error
        h_et[t] = y[t] - yhat_t

        # Parameter update
        xt[:, t] = x_t1 + Kt * h_et[t]

        # Covariance update
        Rx_t = Rx_t1 - np.outer(Kt, Kt) * Ry
        Rx_t1 = Rx_t + Re
        xStd[:, t] = np.sqrt(np.maximum(np.diag(Rx_t), 0))

    # k-step prediction
    y_work = np.r_[y, np.zeros(k)]
    x1_work = np.r_[x1, x1_future]
    x2_work = np.r_[x2, x2_future]
    e_work = np.r_[h_et, np.zeros(k)]

    for k0 in range(1, k+1):

        s = N - 1 + k0

        Ck = np.r_[
            -y_work[s-lagA],
            x1_work[s-lagB],
            x2_work[s-lagD],
            e_work[s-lagC]
        ]

        y_work[s] = Ck @ xt[:, N-1]

    return y_work[N:], xt, xStd, labels

def nmse(actual, predicted):

    return np.mean((actual - predicted)**2) / np.var(actual)


if __name__ == "__main__":
    path = Path(__file__).with_name("projectData26.mat")
    if not path.exists():
        path = Path.home() / "TimeSeriesAnalysis_Project/Project/projectData26.mat"
    data = loadmat(path)
    waterflowData = data["waterflowData"].ravel().astype(float)
    tempData = data["tempData"].ravel().astype(float)
    nbdData = data["nbdData"].ravel().astype(float)
    nbdData[nbdData == -1] = 0
    dates = np.datetime64("1988-01-01") + np.arange(len(waterflowData))

    y = np.log(waterflowData) - waterflow_mean
    x1 = tempData - temp_mean
    x2 = nbdData - nbd_mean
    windows = [(val1_start, val1_end), (val2_start, val2_end)]
    K = max(horizons)
    flow_pred = np.full((len(y), K), np.nan)
    temp_pred = np.full_like(flow_pred, np.nan)
    nbd_pred = np.full_like(flow_pred, np.nan)

    for start, stop in windows:
        # Observations end at t. Store each lead at its target date t + k.
        for t in range(start-K, stop-1):
            n = t + 1
            temp_path = KalmanARMA(x1[:n], TEMP_A, TEMP_C, K)
            nbd_path = KalmanARMA(x2[:n], NBD_A, NBD_C, K)
            flow_path, xt, xStd, labels = KalmanDualBJ(
                    y[:n],
                    x1[:n],
                    x2[:n],
                    temp_path,
                    nbd_path,
                    K
                )
            for k in horizons:
                if start <= t+k < stop:
                    flow_pred[t+k, k-1] = np.exp(flow_path[k-1] + waterflow_mean)
                    temp_pred[t+k, k-1] = temp_path[k-1] + temp_mean
                    nbd_pred[t+k, k-1] = nbd_path[k-1] + nbd_mean

        # NMSE evaluation
    exclude_overlap = False

    signals = [
        ("Flow", waterflowData, flow_pred),
        ("Temperature", tempData, temp_pred),
        ("Precipitation", nbdData, nbd_pred)
    ]

    print("Set  Signal          k   n    Kalman     Naive")

    for v, (start, stop) in enumerate(windows, 1):

        for name, obs, pred in signals:

            for k in horizons:

                first = max(start, model_end - 1 + k) if exclude_overlap else start
                idx = np.arange(first, stop)

                model = nmse(obs[idx], pred[idx, k-1])
                naive = nmse(obs[idx], obs[idx-k])

                print(
                    f"V{v}   {name:<14} {k:2}  {len(idx):2}"
                    f"  {model:8.4f}  {naive:8.4f}"
                )

    # Monti test of one-step errors in original units (Table 9).
    from scipy.stats import chi2
    from statsmodels.tsa.stattools import pacf_yw
    from statsmodels.graphics.tsaplots import plot_acf

    lags = np.arange(1, 25)
    critical = chi2.ppf(0.95, len(lags))
    failed = []
    print(f"\nMonti Q(24), 5% critical value = {critical:.4f}  (* failed)")
    print(f"{'Signal':<15}{'V1 Kalman':>12}{'V1 Naive':>12}{'V2 Kalman':>12}{'V2 Naive':>12}")

    for name, obs, pred in signals:
        print(f"{name:<15}", end="")
        for v, (start, stop) in enumerate(windows, 1):
            idx = np.arange(start, stop)
            for method, forecast in [("Kalman", pred[idx, 0]), ("Naive", obs[idx-1])]:
                error = obs[idx] - forecast
                n = len(error)
                if not np.all(np.isfinite(error)) or np.var(error) == 0:
                    raise ValueError(f"Invalid one-step errors for {name}, V{v}, {method}")
                # The Monti statistic uses partial autocorrelations at lags 1 to 24.
                r = pacf_yw(error, nlags=len(lags), method="mle")[1:]
                Q = n * (n + 2) * np.sum(r**2 / (n - lags))
                print(f"{Q:11.4f}{'*' if Q > critical else ' '}", end="")
                if Q > critical:
                    failed.append((f"V{v}   {name}, {method}   (Q = {Q:.2f})", error))
        print()

    # Plot the ordinary ACF only for rejected cases.
    if failed:
        cols = min(2, len(failed))
        rows = (len(failed) + cols - 1) // cols
        fig_acf, axes_acf = plt.subplots(rows, cols, figsize=(5.5*cols, 2.8*rows),
                                         squeeze=False, layout="constrained")
        for ax, (title, error) in zip(axes_acf.flat, failed):
            plot_acf(error, ax=ax, lags=len(lags), zero=False,
                     bartlett_confint=False, title=title)
            ax.set(xlabel="Lag (days)", ylabel="ACF", xticks=[1, 4, 8, 12, 16, 20, 24])
        for ax in axes_acf.ravel()[len(failed):]:
            ax.set_visible(False)


    # One figure. The naive forecast is the last observed flow at the origin.
    fig, axes = plt.subplots(2, 3, figsize=(14, 6), sharey="row")
    for row, (start, stop) in enumerate(windows):
        idx = np.arange(start, stop)
        for col, k in enumerate(horizons):
            ax = axes[row, col]
            ax.plot(dates[idx], waterflowData[idx], color="#173a64", lw=2, label="Observed")
            ax.plot(dates[idx], flow_pred[idx, k-1], color="#dc5316", label="Kalman")
            ax.plot(dates[idx], waterflowData[idx-k], "--", color="#716481", label="Naive")
            # Early V1 origins precede the end of the fit used by the submission.
            if start-k < model_end-1:
                ax.axvspan(dates[start], dates[model_end-1+k], color="grey", alpha=.13)
            if row == 0:
                ax.set_title(f"{k}-day forecast")
            if col == 0:
                ax.set_ylabel(f"Validation {row+1}\nFlow (m³/s)")
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=15))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            ax.grid(alpha=.2)
            ax.margins(x=0)

    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.text(.5, .015, "Grey shading marks forecasts issued before the model fitting period ended.",
             ha="center", color="0.35")
    fig.tight_layout(rect=(0, .045, 1, .94))

    print(xt.T.shape)
    plt.show()

    # Estimated parameters of the 15-step predictor
k = 15

t = np.arange(val1_start - 30, val2_end)
origin = t - k

for group in ["KA", "KB", "KC", "KD"]:

    indices = [
        i for i, name in enumerate(labels)
        if name.startswith(group)
    ]

    colors = plt.cm.turbo(np.linspace(0, 1, len(indices)))

    plt.figure(figsize=(12, 5))

    for i, color in zip(indices, colors):

        estimate = xt[i, origin]
        std = xStd[i, origin]

        plt.plot(
            t,
            estimate,
            color=color,
            label=labels[i]
        )

        plt.fill_between(
            t,
            estimate - 1.96 * std,
            estimate + 1.96 * std,
            color=color,
            alpha=0.2
        )

    plt.axvline(val1_start, color="red", linestyle=":")
    plt.axvline(val2_start, color="red", linestyle=":")

    plt.axvspan(val1_start, val1_end, color="blue", alpha=0.05)
    plt.axvspan(val2_start, val2_end, color="green", alpha=0.05)

    plt.title(f"Estimated {group} parameters, k = {k}")
    plt.xlabel("Prediction target day")
    plt.ylabel("Parameter estimate")
    plt.legend(ncol=3, fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()

plt.show()

# Estimated parameters and confidence intervals
k = 15

print(f"Number of parameters: {len(labels)}")

for v, (start, stop) in enumerate(windows, 1):

    t = stop - 1 - k

    print(f"\nValidation period {v}")

    print(
        f"{'Parameter':<12}"
        f"{'Estimate':>14}"
        f"{'Std':>14}"
        f"{'Lower 95%':>14}"
        f"{'Upper 95%':>14}"
        f"{'Excl. zero':>14}"
    )

    print("-" * 82)

    for i, name in enumerate(labels):

        estimate = xt[i, t]
        std = xStd[i, t]

        lower = estimate - 1.96 * std
        upper = estimate + 1.96 * std

        significant = "Yes" if lower > 0 or upper < 0 else "No"

        print(
            f"{name:<12}"
            f"{estimate:>14.8f}"
            f"{std:>14.8f}"
            f"{lower:>14.8f}"
            f"{upper:>14.8f}"
            f"{significant:>14}"
        )