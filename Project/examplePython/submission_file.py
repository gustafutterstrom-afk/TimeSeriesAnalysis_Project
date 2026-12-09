from pathlib import Path

import numpy as np
from scipy import signal


# Load fitted coefficients once when the benchmark loads this file.
MODEL_PATH = Path(__file__).resolve().with_name("waterflow_model.npz")

with np.load(MODEL_PATH) as fitted:
    A = np.asarray(fitted["A"], dtype=float).ravel()
    C = np.asarray(fitted["C"], dtype=float).ravel()

if not (np.isclose(A[0], 1.0) and np.isclose(C[0], 1.0)):
    raise ValueError("Expected A and C to have leading coefficient 1.")


def my_filter(A, C, y):
    e_hat = signal.lfilter(A, C, y)
    na = len(A) - 1
    return e_hat[na:]


def solutionA(p):
    y = np.asarray(p["waterflow"], dtype=float).ravel()
    k = int(p["k"])

    if k < 1:
        raise ValueError("k must be positive.")
    if not np.all(np.isfinite(y)) or np.any(y <= 0):
        raise ValueError("Log transformation requires finite, positive flow.")

    log_y = np.log(y)

    # Identical to np.diff(log_y).
    v = my_filter([1, -1], [1], log_y)

    ar_order = len(A) - 1
    ma_order = len(C) - 1

    # my_filter will remove ar_order samples from the innovations.
    if len(v) < max(1, ar_order + ma_order):
        raise ValueError("Insufficient history after filtering.")

    innovations = my_filter(A, C, v)

    v_history = list(v)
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
        e_history.append(0.0)

    # Undo differencing, then the log transformation.
    log_forecast = log_y[-1] + np.sum(predicted_differences)
    return float(np.exp(log_forecast))


def solutionB(p):
    return [p['waterflow'][-1], p['temp'][-1], p['nbd'][-1]]


state = {'days': 0}  # variables kept between days (calls)


def solutionC(p):
    for d in range(state['days'], len(p['waterflow'])):  # only the days that are new since the last call
        state['x'] = [p['waterflow'][d], p['temp'][d], p['nbd'][d]]  # e.g. a Kalman filter update
    state['days'] = len(p['waterflow'])
    return state['x']
