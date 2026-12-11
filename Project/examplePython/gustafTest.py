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


"""
def predict_bj(waterflow, temperature, nbd,
               inputModel1_A, inputModel1_C, inputModel2_A, inputModel2_C,
               BJmodel, k, L=400):
    k = int(k)
    L = max(L, k + 1)

    y_mean = BJmodel["y_mean"]
    y = np.asarray(waterflow, dtype=float).ravel() - y_mean
    x1 = np.asarray(temperature, dtype=float).ravel() - BJmodel["x1_mean"]
    r = np.asarray(nbd, dtype=float).ravel().copy()
    r[r == -1] = 0.0                                   # missing rain -> 0
    x2 = r - BJmodel["x2_mean"]

    Bs = [np.asarray(BJmodel["B1"], float), np.asarray(BJmodel["B2"], float)]
    Fs = [np.asarray(BJmodel["F1"], float), np.asarray(BJmodel["F2"], float)]
    C = np.asarray(BJmodel["C"], float)
    D = np.asarray(BJmodel["D"], float)
    xs = [x1, x2]
    As = [np.asarray(inputModel1_A, float), np.asarray(inputModel2_A, float)]
    Cs = [np.asarray(inputModel1_C, float), np.asarray(inputModel2_C, float)]

    # pad with k zeros: the last output sample is then the forecast for day (today + k)
    pad = np.zeros(k)
    y = np.concatenate([y, pad])
    xs = [np.concatenate([x, pad]) for x in xs]

    # noise part: n = y - sum_j B_j/F_j x_j is ARMA, D n = C e
    n = y.copy()
    for x, B, F in zip(xs, Bs, Fs):
        n = n - lfilter(B, F, x)
    Fn, Gn = polydiv(C, D, k)
    yhat = lfilter(Gn, C, n)

    # input parts: sum_i h_i x(t-i); known x for lags i >= k, predicted x for lags i < k
    impulse = np.concatenate(([1.0], np.zeros(L - 1)))
    for x, B, F, A_x, C_x in zip(xs, Bs, Fs, As, Cs):
        h = lfilter(B, F, impulse)
        h_tail = h.copy()
        h_tail[:k] = 0.0
        q = lfilter(h_tail, [1.0], x)
        for i in range(k):
            Fx, Gx = polydiv(C_x, A_x, k - i)          # (k-i)-step predictor of x
            xhat = lfilter(Gx, C_x, x)                 # xhat[t'] predicts x[t'] from t'-(k-i)
            q[i:] += h[i] * xhat[: len(x) - i]
        yhat = yhat + q

    return float(yhat[-1] + y_mean)"""


def solutionA(p):
    y = np.asarray(p["waterflow"], dtype=float).ravel()
    k = int(p["k"])

    C = np.array([1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.056135])
    A = np.array([1.000000, -1.082599, 0.206152, -0.123554, 0.000000, 0.000000, 0.000000, -0.089558, 0.089558])


    pred=predict_variable(y, k, A, C, log_flag=True)
    return pred



def solutionB(p):
    y_temp = np.asarray(p["temp"], dtype=float).ravel()
    y_nbd = np.asarray(p["nbd"], dtype=float).ravel()
    y_wf = np.asarray(p["waterflow"], dtype=float).ravel()
    y_nbd = y_nbd.copy()
    y_nbd[y_nbd == -1] = 0
    k = int(p["k"])                                 

    C_temp = np.array([1.0, *np.zeros(364), -0.5948083071603908, 0.02795414378177914])
    A_temp = np.array([1.0, -0.7286393746528835])
    mean_temp = 7.5349459305634605
    y_temp = y_temp-mean_temp
    D365 = np.array([1.0, *np.zeros(364), -1.0])
    A_star = np.convolve(A_temp, D365)
    pred_temp=predict_variable(y_temp,k,A_star,C_temp,log_flag=False)


    A_nbd = np.array([1.000000, -1.149465, 0.151007])
    C_nbd = np.array([1.000000, -0.974432, 0.000000]) 
    pred_nbd=predict_variable(y_nbd,k,A_nbd,C_nbd,log_flag=False)

    BJmodel = {
        'B1': [0.014859116114294513, 0.0, 0.0, 0.0, 0.0, -0.0709243838733331, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.03417655657348135],
        'B2': [-0.01102285601557405, 0.04454517500828489, 0.024363953397836827, 0.06487363936781793, 0.08938157426569517],
        'F1': [1.0, -0.2271336345367018, -0.731139350184901],
        'F2': [1.0, -0.7249178644168169, -0.26739054523889577],
        'C': [1.0, -0.18727932624937238],
        'D': [1.0, -1.1036630728396934, 0.0, 0.0, 0.0, 0.11705152359095078],
        'y_mean': 20.395871559633026,
        'x1_mean': 7.592935779816513,
        'x2_mean': 0.0,
    }      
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


    #pred_water = predict_bj(y_wf, temp_raw, y_nbd, A_star, C_temp, A_nbd, C_nbd, BJmodel, k)
    return [pred_temp, pred_temp+mean_temp, pred_nbd]

state = {'days': 0}  # variables kept between days (calls

def solutionC(p):
    for d in range(state['days'], len(p['waterflow'])):  # only the days that are new since the last call
        state['x'] = [p['waterflow'][d], p['temp'][d], p['nbd'][d]]  # e.g. a Kalman filter update
    state['days'] = len(p['waterflow'])
    return state['x']