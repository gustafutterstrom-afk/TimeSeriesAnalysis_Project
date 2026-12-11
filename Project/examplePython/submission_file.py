import numpy as np
from scipy import signal
from scipy.signal import lfilter
<<<<<<< HEAD
from tsa_lth.modelling import estimateARMA, polydiv, PEM, MultiInputPEM
=======
from pathlib import Path

>>>>>>> origin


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

def polydiv(C, A, h):
    """
    Computes the polynomial division C(z) = A(z)*F(z) + z^{-h}*G(z).

    Parameters:
    - C (array): Dividend polynomial C(z).
    - A (array): Divisor polynomial A(z).
    - h (int): Degree of the monomial z^{-h} that multiplies G(z).

    Returns:
    - F (array): Quotient polynomial F(z) in the division.
    - G (array): Remainder polynomial G(z) after performing the division.
    """
    C,A = equal_length(C,A)
    v = np.concatenate(([1],np.zeros(h-1)))
    F,G = signal.deconvolve(np.convolve(v,C),A)
    return F,G

def predict_variable(data, h, A, C, log_flag=True):


    # Transform data if log_flag is True
    if log_flag:
        y_model = np.log(data)
    else:
        y_model = data

    Fk, Gk = polydiv(C, A, h)

    y_extended = np.concatenate((y_model, np.zeros(h)))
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
<<<<<<< HEAD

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
=======
>>>>>>> origin


    pred=predict_variable(y, k, A, C, log_flag=True)
    return pred

def predict_bj(waterflow, temperature, nbd, inputModel1_A, inputModel1_C, inputModel2_A, inputModel2_C, BJmodel, k):
    """
    Return the h-step waterflow forecast.

    temp_forecasts contains temperature predictions for steps 1,...,h.
    Uses your existing polydiv function, whose remainder retains
    the leading h-step delay.
    """

    if k < 1:
        raise ValueError("Provide temperature forecasts for steps 1,...,h.")

    if len(waterflow) != len(temperature):
        raise ValueError("Waterflow and temperature must cover the same dates.")

    # Read the fitted BJ polynomials.
    output_B1 = np.asarray(BJmodel["B1"], dtype=float)
    output_B2 = np.asarray(BJmodel["B2"], dtype=float)
    output_F1 = np.asarray(BJmodel["F1"], dtype=float)
    output_F2 = np.asarray(BJmodel["F2"], dtype=float)
    output_C = np.asarray(BJmodel["C"], dtype=float)
    output_D = np.asarray(BJmodel["D"], dtype=float)

    x_multi = np.column_stack([temperature, nbd])

    # Form the BJ prediction polynomials.
    KA = np.convolve(np.convolve(output_D, output_F1), output_F2)
    KB = np.convolve(np.convolve(output_D, output_B1), output_F2)
    KC = np.convolve(np.convolve(output_F1, output_F2), output_C)
    KD = np.convolve(np.convolve(output_D, output_B2), output_F1)

    Fy, Gy = polydiv(KC, KA, k)
    Fh1, Gh1 = polydiv(np.convolve(Fy, KB), KC, k)
    Fh2, Gh2 = polydiv(np.convolve(Fy, KD), KC, k)

    pred_yk = waterflow.copy()
    # This is the predicted xt vector; it is known up to the start of the prediction.
    pred_xk_temp = temperature.copy()
    pred_xk_nbd = nbd.copy()

    # Extend the arrays to hold future predictions
    pred_yk = np.concatenate([pred_yk, np.zeros(k)])
    pred_xk_temp = np.concatenate([pred_xk_temp, np.zeros(k)])
    pred_xk_nbd = np.concatenate([pred_xk_nbd, np.zeros(k)])

    temperature = np.concatenate([temperature, np.zeros(k)])
    waterflow = np.concatenate([waterflow, np.zeros(k)])
    nbd = np.concatenate([nbd, np.zeros(k)])

    # Predict the input signals.
    Fx1, Gx1 = polydiv(inputModel1_C, inputModel1_A, k)
    xhatk1 = signal.lfilter(Gx1, inputModel1_C, pred_xk_temp)

    Fx2, Gx2 = polydiv(inputModel2_C, inputModel2_A, k)
    xhatk2 = signal.lfilter(Gx2, inputModel2_C, pred_xk_nbd)

        # Form the predicted output signal using the predicted input signals.
    yhatk = (signal.lfilter(Fh1, 1, xhatk1) + signal.lfilter(Gh1, KC, temperature) +
            signal.lfilter(Fh2, 1, xhatk2) + signal.lfilter(Gh2, KC, nbd) +
            signal.lfilter(Gy, KC, waterflow))
    #print(yhatk[-15:], len(yhatk), waterflow[-15:], len(waterflow))

    return float(yhatk[-1])


BJ_MODEL = {
    'B1': [0.07244075903476276, 0.0, 0.0, 0.0, 0.0, -0.10546528162356693, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.06387997118841433],
    'B2': [1.0, 0.5659759239452902, -0.09483054361343225, 0.02357766839051273, 0.07697673137942661],
    'F1': [1.0, -0.2683601675013356, -0.5458343321257374],
    'F2': [1.0, -0.32570341972275313, -0.6631300518931421],
    'C': [1.0],
    'D': [1.0, -1.000189627428944],
    'y_mean': 20.395871559633026,
    'x1_mean': 7.592935779816513,
    'x2_mean': 1.398348623853211,
}
# Temperature forecasting model.
TEMP_A = np.array([1.0, -0.7286393746528835]) #RÄtt
TEMP_C = np.array([
    1.0,
    *np.zeros(364),
    -0.5948083071603908,
    0.02795414378177914,
]) #RÄtt
TEMP_MEAN = 7.5349459305634605 #RÄtt

D365 = np.array([1.0, *np.zeros(364), -1.0]) #Look for diff length if yearly convolve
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
        raise ValueError("h must be positive.")

    # Forecast temperature levels for horizons 1,...,h.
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
    # predict_bj applies the BJ model's own training means internally.
    pred_waterflow = predict_bj(waterflow, temperature, nbd, inputModel1_A=TEMP_A_STAR, inputModel1_C=TEMP_C, inputModel2_A=NBD_A, inputModel2_C=NBD_C, BJmodel=BJ_MODEL, k=k)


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