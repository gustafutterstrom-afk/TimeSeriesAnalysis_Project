import numpy as np
from scipy import signal
from scipy.signal import lfilter
from pathlib import Path



# Load fitted coefficients once when the benchmark loads this file.
#MODEL_PATH = Path(__file__).resolve().with_name("waterflow_model.npz")
def equal_length(*args):
    """
    Transforms a series of iterables to ensure they all have equal lengths by padding shorter iterables with zeros.

    Args:
    *args (iterables): Variable-length iterable arguments. All iterables must be of the same or various lengths.

    Returns:
    tuple: A tuple of lists, where each list corresponds to an input iterable, padded with zeros to ensure all lists are of equal length.
    """
    lengths = [len(arg) for arg in args]
    max_length = max(lengths)
    
    out_args = []
    for arg in args:
        out = [0] * max_length
        out[:len(arg)] = arg
        out_args.append(out)
    
    return tuple(out_args)

def polydiv(C, A, k):
    """
    Computes the polynomial division C(z) = A(z)*F(z) + z^{-k}*G(z).

    Parameters:
    - C (array): Dividend polynomial C(z).
    - A (array): Divisor polynomial A(z).
    - k (int): Degree of the monomial z^{-k} that multiplies G(z).

    Returns:
    - F (array): Quotient polynomial F(z) in the division.
    - G (array): Remainder polynomial G(z) after performing the division.
    """
    C,A = equal_length(C,A)
    v = np.concatenate(([1],np.zeros(k-1)))
    F,G = signal.deconvolve(np.convolve(v,C),A)
    return F,G

def predict_variable(data, k, A, C, log_flag=True):


    # Transform data if log_flag is True
    if log_flag:
        y_model = np.log(data)
    else:
        y_model = data

    Fk, Gk = polydiv(C, A, k)

    y_extended = np.concatenate((y_model, np.zeros(k)))
    yhat_k = signal.lfilter(Gk, C, y_extended)

    # Transform prediction back if necessary
    if log_flag:
        prediction = np.exp(yhat_k[-1])
    else:
        prediction = yhat_k[-1]

    return float(prediction)


def my_filter(A, C, y):
    e_hat = signal.lfilter(A, C, y)
    na = len(A) - 1
    return e_hat[na:]

def solutionA(p):
    y = np.asarray(p["waterflow"], dtype=float).ravel()
    k = int(p["k"])

    C = np.array([1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.056135])
    A = np.array([1.000000, -1.082599, 0.206152, -0.123554, 0.000000, 0.000000, 0.000000, -0.089558, 0.089558])


    pred=predict_variable(y, k, A, C, log_flag=True)
    return pred

def predict_bj(waterflow, temperature, temp_forecasts, model):
    """
    Predict waterflow k steps ahead, given temperature forecasts
    for steps 1,...,k.

    Model:
        y - y_mean = (B/F)(temperature - x_mean) + (C/D)e

    Uses the existing polydiv implementation in your submission.
    """
    y = np.asarray(waterflow, dtype=float).ravel()
    x = np.asarray(temperature, dtype=float).ravel()
    xhat = np.asarray(temp_forecasts, dtype=float).ravel()

    if len(y) != len(x):
        raise ValueError("Input and output histories must be aligned.")
    if len(xhat) == 0:
        raise ValueError("Provide temperature forecasts for steps 1,...,k.")

    k = len(xhat)
    n = len(y)

    B = np.asarray(model["B"], dtype=float)
    F = np.asarray(model["F"], dtype=float)
    C = np.asarray(model["C"], dtype=float)
    D = np.asarray(model["D"], dtype=float)

    # Centre using the means from BJ model fitting.
    y_centred = y - model["y_mean"]
    x_extended = np.concatenate([x, xhat]) - model["x_mean"]

    # Input contribution: historical values followed by forecasts.
    input_contribution = signal.lfilter(B, F, x_extended)

    # Remaining historical disturbance v = (C/D)e.
    v = y_centred - input_contribution[:n]

    # Predict v using exactly your polynomial-division method.
    _, Gk = polydiv(C, D, k)

    # Your polydiv returns Gk with the k-step delay retained.
    # Extend the history to evaluate the forecast at time n+k.
    v_extended = np.concatenate([v, np.zeros(k)])
    vhat = signal.lfilter(Gk, C, v_extended)[-1]

    # Combine the predicted input response and disturbance.
    return float(
        model["y_mean"]
        + input_contribution[-1]
        + vhat
    )

# Fitted BJ numerator: nonzero coefficients at lags 0, 5, 26, 39, 62.
BJ_B = np.zeros(63, dtype=float)
BJ_B[[0, 5, 26, 39, 62]] = [
    -0.022822671342473753,
    -0.07107331203398358,
     0.019119631306325473,
     0.011465757725028435,
    -0.04935394303802994,
]

BJ_MODEL = {
    'B': [-0.032923333509388066, 0.0, 0.0, 0.0, 0.0, -0.07875473553119001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.013382192784183011, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.04029893545994803, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'F': [1.0, -0.22560778019664812, -0.6984264666805073],
    'C': [1.0, 0.0, 0.0, 0.19275026873318438],
    'D': [1.0, -1.0574211222303358, 0.0, 0.07540114682243111],
    'x_mean': 7.592935779816513,
    'y_mean': 20.395871559633026,
}

# Temperature forecasting model.
TEMP_A = np.array([1.0, -0.7286393746528835])
TEMP_C = np.array([
    1.0,
    *np.zeros(364),
    -0.5948083071603908,
    0.02795414378177914,
])
TEMP_MEAN = 7.5349459305634605

D365 = np.array([1.0, *np.zeros(364), -1.0])
TEMP_A_STAR = np.convolve(TEMP_A, D365)

# NBD forecasting model.
NBD_A = np.array([1.0, -1.149465, 0.151007])
NBD_C = np.array([1.0, -0.974432, 0.0])


def solutionB(p):
    waterflow = np.asarray(p["waterflow"], dtype=float).ravel()
    temperature = np.asarray(p["temp"], dtype=float).ravel()
    nbd = np.asarray(p["nbd"], dtype=float).ravel()
    k = int(p["k"])

    if k < 1:
        raise ValueError("k must be positive.")

    # Forecast temperature levels for horizons 1,...,k.
    temperature_centred = temperature - TEMP_MEAN

    temp_forecasts = np.array([
        predict_variable(
            temperature_centred,
            h,
            TEMP_A_STAR,
            TEMP_C,
            log_flag=False,
        ) + TEMP_MEAN
        for h in range(1, k + 1)
    ])

    # predict_bj applies the BJ model's own training means internally.
    pred_waterflow = predict_bj(
        waterflow=waterflow,
        temperature=temperature,
        temp_forecasts=temp_forecasts,
        model=BJ_MODEL,
    )

    pred_nbd = predict_variable(
        nbd,
        k,
        NBD_A,
        NBD_C,
        log_flag=False,
    )

    return [
        float(pred_waterflow),
        float(temp_forecasts[-1]),
        float(pred_nbd),
    ]

state = {'days': 0}  # variables kept between days (calls

def solutionC(p):
    for d in range(state['days'], len(p['waterflow'])):  # only the days that are new since the last call
        state['x'] = [p['waterflow'][d], p['temp'][d], p['nbd'][d]]  # e.g. a Kalman filter update
    state['days'] = len(p['waterflow'])
    return state['x']