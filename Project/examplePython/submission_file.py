from pathlib import Path

import numpy as np
from scipy import signal
from scipy.signal import lfilter
from tsa_lth.modelling import estimateARMA, polydiv, PEM, MultiInputPEM


# Load fitted coefficients once when the benchmark loads this file.
MODEL_PATH = Path(__file__).resolve().with_name("waterflow_model.npz")

with np.load(MODEL_PATH) as fitted:
    A = np.asarray(fitted["A"], dtype=float).ravel()
    C = np.asarray(fitted["C"], dtype=float).ravel()

if not (np.isclose(A[0], 1.0) and np.isclose(C[0], 1.0)):
    raise ValueError("Expected A and C to have leading coefficient 1.")

def load_input_model(filename):
    path = Path(__file__).resolve().with_name(filename)

    with np.load(path) as fitted:
        a = np.asarray(fitted["A"], dtype=float).ravel()
        c = np.asarray(fitted["C"], dtype=float).ravel()
        mean_value = float(fitted["mean"].item())

    if not (np.isclose(a[0], 1.0) and np.isclose(c[0], 1.0)):
        raise ValueError("Expected leading coefficients A[0] = C[0] = 1.")

    return a, c, mean_value

def my_filter(A, C, y):
    e_hat = signal.lfilter(A, C, y)
    na = len(A) - 1
    return e_hat[na:]

def solutionA(p):
    y = np.asarray(p["waterflow"], dtype=float).ravel()
    k = int(p["k"])

    C = np.array([1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.056135])
    A = np.array([1.000000, -1.082599, 0.206152, -0.123554, 0.000000, 0.000000, 0.000000, -0.089558, 0.089558])

    """if k < 1:
        raise ValueError("k must be positive.")
    if not np.all(np.isfinite(y)) or np.any(y <= 0):
        raise ValueError("Log transformation requires finite, positive flow.")"""

    log_y = np.log(y)

    """# Identical to np.diff(log_y).
    v = my_filter([1, -1], [1], log_y)

    ar_order = len(A) - 1
    ma_order = len(C) - 1

    # my_filter will remove ar_order samples from the innovations.
    if len(v) < max(1, ar_order + ma_order):
        raise ValueError("Insufficient history after filtering.")"""

    innovations = my_filter(A, C, log_y)
    F, G = np.polydiv(C, A, k)
    yhatk = signal.lfilter(G, C, log_y)

    """v_history = list(v)
    e_history = list(innovations)
    predicted_differences = []

    for _ in range(k):
        ar_part = -sum(
            A[j] * v_history[-j]
            for j in range(1, len(A))
        )

        ma_part = sum(
            C[j] * e_history[-j]
            for j in range(1, len(C))
        )

        v_next = ar_part + ma_part

        predicted_differences.append(v_next)
        v_history.append(v_next)

        # Expected future innovations are zero.
        e_history.append(0.0)"""

    # Undo differencing, then the log transformation.
    #log_forecast = log_y[-1] + np.sum(predicted_differences)
    return float(np.exp(yhatk))  # log_y[-1] + np.sum(predicted_differences)

TEMP_A, TEMP_C, TEMP_MEAN = load_input_model("temperature_model.npz")
NBD_A, NBD_C, NBD_MEAN = load_input_model("nbd_model.npz")


def forecast_arma(v, a, c, k):
    """Return forecasts for steps 1,...,k of A(z)v = C(z)e."""
    v = np.asarray(v, dtype=float).ravel()
    k = int(k)

    if k < 1:
        raise ValueError("k must be positive.")
    if not np.all(np.isfinite(v)):
        raise ValueError("Input history contains non-finite values.")

    ar_order = len(a) - 1
    ma_order = len(c) - 1

    # my_filter removes ar_order initial innovation estimates.
    if len(v) < max(1, ar_order + ma_order):
        raise ValueError("Insufficient history after filtering.")

    v_history = list(v)
    e_history = list(my_filter(a, c, v))
    forecasts = []

    for _ in range(k):
        ar_part = -sum(
            a[j] * v_history[-j]
            for j in range(1, len(a))
        )
        ma_part = sum(
            c[j] * e_history[-j]
            for j in range(1, len(c))
        )

        prediction = ar_part + ma_part

        forecasts.append(prediction)
        v_history.append(prediction)
        e_history.append(0.0)

    return np.asarray(forecasts)


def forecast_temperature(history, k):
    """Return temperature forecasts for steps 1,...,k."""
    temperature = np.asarray(history, dtype=float).ravel()
    centred = temperature - TEMP_MEAN
    season = 365

    # D(z) = 1 - z^(-365).
    difference = np.zeros(season + 1)
    difference[0] = 1.0
    difference[-1] = -1.0

    v = my_filter(difference, [1.0], centred)
    v_forecasts = forecast_arma(v, TEMP_A, TEMP_C, k)

    # Undo seasonal differencing.
    # Appending forecasts also supports horizons longer than 365 days.
    level_history = list(centred)
    forecasts = []

    for v_next in v_forecasts:
        level_next = v_next + level_history[-season]
        level_history.append(level_next)
        forecasts.append(level_next + TEMP_MEAN)

    return np.asarray(forecasts)


def forecast_nbd(history, k):
    """Return NBD forecasts using the preprocessing in your script."""
    nbd = np.asarray(history, dtype=float).ravel().copy()

    # Reproduce your current treatment of the -1 values.
    nbd[nbd == -1] = 0.0
    centred = nbd - NBD_MEAN

    return forecast_arma(centred, NBD_A, NBD_C, k) + NBD_MEAN


def solutionB(p):
    k = int(p["k"])

    temp_forecasts = forecast_temperature(p["temp"], k)
    nbd_forecasts = forecast_nbd(p["nbd"], k)

    # Temporary baseline until the waterflow BJ model is available.
    waterflow_forecast = solutionA(p)

    return [
        float(waterflow_forecast),
        float(temp_forecasts[-1]),
        float(nbd_forecasts[-1]),
    ]
"""def solutionB(p):
    return [p['waterflow'][-1], p['temp'][-1], p['nbd'][-1]]"""


state = {'days': 0}  # variables kept between days (calls)


def solutionC(p):
    for d in range(state['days'], len(p['waterflow'])):  # only the days that are new since the last call
        state['x'] = [p['waterflow'][d], p['temp'][d], p['nbd'][d]]  # e.g. a Kalman filter update
    state['days'] = len(p['waterflow'])
    return state['x']
