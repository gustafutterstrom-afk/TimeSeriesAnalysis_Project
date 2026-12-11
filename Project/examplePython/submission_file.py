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

def predict_variable(data, h, A, C, log_flag=True, seq = False):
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

    if seq:
        prediction = yhat_k

    return prediction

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

"""def predict_bj(waterflow, temperature, nbd, BJmodel, k):

    if k < 1:
        raise ValueError("Provide temperature forecasts for steps 1,...,h.")

    # Read the fitted BJ polynomials.
    output_B1 = np.asarray(BJmodel["B1"], dtype=float)
    output_B2 = np.asarray(BJmodel["B2"], dtype=float)
    output_F1 = np.asarray(BJmodel["F1"], dtype=float)
    output_F2 = np.asarray(BJmodel["F2"], dtype=float)
    output_C = np.asarray(BJmodel["C"], dtype=float)
    output_D = np.asarray(BJmodel["D"], dtype=float)

    # Form the BJ prediction polynomials.
    KA = np.convolve(np.convolve(output_D, output_F1), output_F2)
    KB = np.convolve(np.convolve(output_D, output_B1), output_F2)
    KC = np.convolve(np.convolve(output_F1, output_F2), output_C)
    KD = np.convolve(np.convolve(output_D, output_B2), output_F1)

    Fy, Gy = polydiv(KC, KA, k)
    Fh1, Gh1 = polydiv(np.convolve(Fy, KB), KC, k)
    Fh2, Gh2 = polydiv(np.convolve(Fy, KD), KC, k)
    

    #pred_yk = waterflow.copy()
    # This is the predicted xt vector; it is known up to the start of the prediction.

    # Extend the arrays to hold future predictions
    #pred_yk = np.concatenate([pred_yk, np.zeros(k)])
    #pred_xk_temp = np.concatenate([pred_xk_temp, np.zeros(k)])
    #pred_xk_nbd = np.concatenate([pred_xk_nbd, np.zeros(k)])

    # Predict the input signals.
    temp_extended = np.concatenate([temperature[:-k], np.zeros(k)])
    nbd_extended = np.concatenate([nbd[:-k], np.zeros(k)])
    waterflow_extended = np.concatenate([waterflow, np.zeros(k)])

        # Form the predicted output signal using the predicted input signals.
    yhatk = (signal.lfilter(Fh1, 1, temp_extended) + signal.lfilter(Gh1, KC, temperature) +
            signal.lfilter(Fh2, 1, nbd_extended) + signal.lfilter(Gh2, KC, nbd) +
            signal.lfilter(Gy, KC, waterflow_extended))
    #print(yhatk[-15:], len(yhatk), waterflow[-15:], len(waterflow))

    return float(yhatk[-1]+ BJmodel["y_mean"])
"""

def predict_bj(
    waterflow,
    temperature,
    nbd,
    temp_forecasts,
    nbd_forecasts,
    BJmodel,
    k,
):

    if k < 1:
        raise ValueError("k must be positive.")

    # Observed histories, centred using the BJ training means.
    y = np.asarray(waterflow, dtype=float).ravel() - BJmodel["y_mean"]
    x1 = np.asarray(temperature, dtype=float).ravel() - BJmodel["x1_mean"]
    x2 = np.asarray(nbd, dtype=float).ravel() - BJmodel["x2_mean"]

    future1 = np.asarray(temp_forecasts, dtype=float).ravel() - BJmodel["x1_mean"]
    future2 = np.asarray(nbd_forecasts, dtype=float).ravel() - BJmodel["x2_mean"]

    if not (len(y) == len(x1) == len(x2)):
        raise ValueError("All observed histories must have equal lengths.")

    if len(future1) != k or len(future2) != k:
        raise ValueError("Each input needs forecasts for steps 1,...,k.")

    B1 = np.asarray(BJmodel["B1"], dtype=float)
    B2 = np.asarray(BJmodel["B2"], dtype=float)
    F1 = np.asarray(BJmodel["F1"], dtype=float)
    F2 = np.asarray(BJmodel["F2"], dtype=float)
    C = np.asarray(BJmodel["C"], dtype=float)
    D = np.asarray(BJmodel["D"], dtype=float)

    # Keep your common-denominator polynomial formulation.
    KA = np.convolve(np.convolve(D, F1), F2)
    KB = np.convolve(np.convolve(D, B1), F2)
    KC = np.convolve(np.convolve(F1, F2), C)
    KD = np.convolve(np.convolve(D, B2), F1)

    Fy, Gy = polydiv(KC, KA, k)
    Fh1, Gh1 = polydiv(np.convolve(Fy, KB), KC, k)
    Fh2, Gh2 = polydiv(np.convolve(Fy, KD), KC, k)

    # All five sequences below have length N + k.
    # Preserve the complete observed histories.
    temp_with_forecasts = np.concatenate([x1, future1])
    nbd_with_forecasts = np.concatenate([x2, future2])

    temp_known = np.concatenate([x1, np.zeros(k)])
    nbd_known = np.concatenate([x2, np.zeros(k)])
    waterflow_known = np.concatenate([y, np.zeros(k)])

    # Evaluate each contribution at the final target date.
    prediction = (
        signal.lfilter(Fh1, [1.0], temp_with_forecasts)[-1]
        + signal.lfilter(Gh1, KC, temp_known)[-1]
        + signal.lfilter(Fh2, [1.0], nbd_with_forecasts)[-1]
        + signal.lfilter(Gh2, KC, nbd_known)[-1]
        + signal.lfilter(Gy, KC, waterflow_known)[-1]
    )

    return float(prediction + BJmodel["y_mean"])

"""BJ_MODEL = {
    'B1': [0.07244075903476276, 0.0, 0.0, 0.0, 0.0, -0.10546528162356693, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.06387997118841433],
    'B2': [1.0, 0.5659759239452902, -0.09483054361343225, 0.02357766839051273, 0.07697673137942661],
    'F1': [1.0, -0.2683601675013356, -0.5458343321257374],
    'F2': [1.0, -0.32570341972275313, -0.6631300518931421],
    'C': [1.0],
    'D': [1.0, -1.000189627428944],
    'y_mean': 20.395871559633026,
    'x1_mean': 7.592935779816513,
    'x2_mean': 1.398348623853211,
}"""
BJ_MODEL = {
    'B1': [0.020079152985439736, 0.0, 0.0, 0.0, 0.0, -0.06747202832676907, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.05337430339096692],
    'B2': [-0.016453049454565598, 0.034568817971413944, 0.018690706268393278, 0.060337318070518044, 0.08623279353386096],
    'F1': [1.0, -0.2683601675013356, -0.5458343321257374],
    'F2': [1.0, -0.6946661938821741, -0.2953424666168817],
    'C': [1.0],
    'D': [1.0, -0.9883929536406321],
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


"""def solutionB(p):
    waterflow = np.asarray(p["waterflow"], dtype=float).ravel().copy()
    y_temp = np.asarray(p["temp"], dtype=float).ravel().copy()
    y_nbd = np.asarray(p["nbd"], dtype=float).ravel().copy()
    k = int(p["k"])

    C_temp = np.array([1.0, *np.zeros(364), -0.5948083071603908, 0.02795414378177914])
    A_temp = np.array([1.0, -0.7286393746528835])
    mean_temp = 7.5349459305634605
    y_temp = y_temp-mean_temp
    D365 = np.array([1.0, *np.zeros(364), -1.0])
    A_star = np.convolve(A_temp, D365)
    pred_temp=predict_variable(data=y_temp,h=k,A=A_star,C=C_temp,log_flag=False, seq=True)


    A_nbd = np.array([1.000000, -1.149465, 0.151007])
    C_nbd = np.array([1.000000, -0.974432, 0.000000]) 
    pred_nbd=predict_variable(y_nbd,k,A_nbd,C_nbd,log_flag=False, seq=True)

    print(np.sum(pred_temp!=0), " vs ",len(pred_temp) )

    pred_waterflow = predict_bj(waterflow, pred_temp, pred_nbd, BJmodel=BJ_MODEL, k=k)

    return [pred_waterflow, pred_temp[-1]+mean_temp, pred_nbd[-1]]
"""

def solutionB(p):
    waterflow = np.asarray(p["waterflow"], dtype=float).ravel().copy()
    temperature = np.asarray(p["temp"], dtype=float).ravel().copy()
    nbd = np.asarray(p["nbd"], dtype=float).ravel().copy()
    #nbd[nbd == -1] = 0 #Gives worse scores
    k = int(p["k"])

    if k < 1:
        raise ValueError("k must be positive.")

    # Forecast temperature at each horizon from the SAME history.
    # Add TEMP_MEAN so the forecasts are in original units.
    temp_forecasts = np.array([
        predict_variable(
            temperature - TEMP_MEAN,
            h,
            TEMP_A_STAR,
            TEMP_C,
            log_flag=False,
            seq=False,
        ) + TEMP_MEAN
        for h in range(1, k + 1)
    ])

    # Preserve your existing NBD model and preprocessing.
    nbd_forecasts = np.array([
        predict_variable(
            nbd,
            h,
            NBD_A,
            NBD_C,
            log_flag=False,
            seq=False,
        )
        for h in range(1, k + 1)
    ])

    #print(nbd_forecasts)
    # Pass observed histories AND future forecasts separately.
    pred_waterflow = predict_bj(
        waterflow=waterflow,
        temperature=temperature,
        nbd=nbd,
        temp_forecasts=temp_forecasts,
        nbd_forecasts=nbd_forecasts,
        BJmodel=BJ_MODEL,
        k=k,
    )

    return [
        pred_waterflow,
        float(temp_forecasts[-1]),
        float(nbd_forecasts[-1]),
    ]

state = {'days': 0}  # variables kept between days (calls

def solutionC(p):
    for d in range(state['days'], len(p['waterflow'])):  # only the days that are new since the last call
        state['x'] = [p['waterflow'][d], p['temp'][d], p['nbd'][d]]  # e.g. a Kalman filter update
    state['days'] = len(p['waterflow'])
    return state['x']