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



def solutionB(p):


    y_temp = np.asarray(p["temp"], dtype=float).ravel()
    y_nbd = np.asarray(p["nbd"], dtype=float).ravel()
    y_wf = np.asarray(p["waterflow"], dtype=float).ravel()
    y_nbd = y_nbd.copy()
    y_nbd[y_nbd == -1] = 0
    k = int(p["k"])


    BJmodel = {
    'B1': [0.0, 0.0, 0.0, 0.0, 0.0, -0.06505851082156133, 0.010127487702583158],
    'B2': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.018628717161149416, 0.004349147831044483, 0.012068385320555035, 0.04706511688155329, 0.03894722788822565, 0.021790241119385857, 0.0247801548483352, 0.028166100515856298, 0.019442817444304, 0.017846983425573018],
    'F1': [1.0, -0.30100659029891286, -0.6667805248684621],
    'F2': [1.0],
    'C': [1.0, 0.0, 0.0, 0.0, 0.0, 0.1971717889565638],
    'D': [1.0, -0.9839480053611134],
    'y_mean': 20.395871559633026,
    'x1_mean': 7.592935779816513,
    'x2_mean': 0.0,
    }
    

                               

    C_temp = np.array([1.0, *np.zeros(364), -0.5948083071603908, 0.02795414378177914])
    A_temp = np.array([1.0, -0.7286393746528835])
    mean_temp = 7.5349459305634605
    y_temp = y_temp-mean_temp
    D365 = np.array([1.0, *np.zeros(364), -1.0])
    A_star = np.convolve(A_temp, D365)
    A_star= np.array([1.0,-0.75874529,0, -0.08826566, *np.zeros(361), -0.42230147, 0.2631629])
    C_temp = np.array([1.0,0,0,-0.11223741, *np.zeros(361), -0.38573186, 0.0])
    pred_temp=predict_variable(y_temp,k,A_star,C_temp,log_flag=False)


    A_nbd = np.array([1.000000, -1.149465, 0.151007])
    C_nbd = np.array([1.000000, -0.974432, 0.000000]) 
    pred_nbd=predict_variable(y_nbd,k,A_nbd,C_nbd,log_flag=False)


    y_wf = y_wf-BJmodel["y_mean"]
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
    pad = np.zeros(k)
    y_wf, y_temp, y_nbd = [np.concatenate([s, pad]) for s in (y_wf, y_temp, y_nbd)]
    # Predict the input signals.
    Fx1, Gx1 = polydiv(C_temp, A_star, k)
    xhatk1 = signal.lfilter(Gx1, C_temp, y_temp)
    #xhatk1 = xhatk1 + temp_mean

    Fx2, Gx2 = polydiv(C_nbd, A_nbd, k)
    xhatk2 = signal.lfilter(Gx2, C_nbd, y_nbd)


        # Form the predicted output signal using the predicted input signals.
    yhatk = (signal.lfilter(Fh1, 1, xhatk1) + signal.lfilter(Gh1, KC, y_temp) +
            signal.lfilter(Fh2, 1, xhatk2) + signal.lfilter(Gh2, KC, y_nbd) +
            signal.lfilter(Gy, KC, y_wf))


    return [yhatk[-1]+BJmodel["y_mean"], pred_temp+mean_temp, pred_nbd]


    k = int(p["k"])
    y_wf  = np.asarray(p["waterflow"], float).ravel()
    y_tmp = np.asarray(p["temp"], float).ravel()
    y_nbd = np.asarray(p["nbd"], float).ravel().copy()
    y_nbd[y_nbd == -1] = 0

    Y_MEAN, X1_MEAN, X2_MEAN = 20.395871559633026, 7.592935779816513, 0.0
    wf_c, tmp_c, nbd_c = y_wf - Y_MEAN, y_tmp - X1_MEAN, y_nbd - X2_MEAN

    # ---- input models (unchanged, but with the consistent mean) ----
    C_temp = np.array([1.0, *np.zeros(364), -0.5948083071603908, 0.02795414378177914])
    A_temp = np.array([1.0, -0.7286393746528835])
    A_star = np.convolve(A_temp, np.array([1.0, *np.zeros(364), -1.0]))
    A_nbd = np.array([1.000000, -1.149465, 0.151007])
    C_nbd = np.array([1.000000, -0.974432, 0.000000])

    pred_temp = predict_variable(tmp_c, k, A_star, C_temp, log_flag=False)  # pads internally
    pred_nbd  = predict_variable(nbd_c, k, A_nbd, C_nbd, log_flag=False)

    # ---- BJ model (your BJmodel dict, unchanged) ----
    # output_B1, output_B2, output_F1, output_F2, output_C, output_D as before

    BJmodel = {
        'B1': [-0.0312755314528197, 0.0, 0.0, 0.0, 0.0, -0.08280794730214759, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.03458619862606395],
        'B2': [-0.012366607391928339, 0.02947788263592196, 0.0028323925909850525, 0.06717257025212428],
        'F1': [1.0, -0.20192131526063092, -0.7332737409153771],
        'F2': [1.0, -1.405801013154026, 0.43019361371526615],
        'C': [1.0, -0.12432189766764386],
        'D': [1.0, -1.0988526928601845, 0.0, 0.0, 0.0, 0.11296309577440859],
        'y_mean': 20.395871559633026,
        'x1_mean': 7.592935779816513,
        'x2_mean': 0.0,
    } 

    output_B1 = np.asarray(BJmodel["B1"], dtype=float)
    output_B2 = np.asarray(BJmodel["B2"], dtype=float)
    output_F1 = np.asarray(BJmodel["F1"], dtype=float)
    output_F2 = np.asarray(BJmodel["F2"], dtype=float)
    output_C = np.asarray(BJmodel["C"], dtype=float)
    output_D = np.asarray(BJmodel["D"], dtype=float)
    KA = np.convolve(np.convolve(output_D, output_F1), output_F2)
    KB = np.convolve(np.convolve(output_D, output_B1), output_F2)
    KC = np.convolve(np.convolve(output_F1, output_F2), output_C)
    KD = np.convolve(np.convolve(output_D, output_B2), output_F1)

    Fy, Gy   = polydiv(KC, KA, k)
    Fh1, Gh1 = polydiv(np.convolve(Fy, KB), KC, k)
    Fh2, Gh2 = polydiv(np.convolve(Fy, KD), KC, k)
    Fx1, Gx1 = polydiv(C_temp, A_star, k)
    Fx2, Gx2 = polydiv(C_nbd, A_nbd, k)

    # ---- pad with k zeros so the LAST sample is the forecast for day t ----
    pad = np.zeros(k)
    wf_p, tmp_p, nbd_p = [np.concatenate([s, pad]) for s in (wf_c, tmp_c, nbd_c)]

    xhat1 = signal.lfilter(Gx1, C_temp, tmp_p)
    xhat2 = signal.lfilter(Gx2, C_nbd, nbd_p)

    yhatk = (signal.lfilter(Fh1, 1, xhat1) + signal.lfilter(Gh1, KC, tmp_p) +
             signal.lfilter(Fh2, 1, xhat2) + signal.lfilter(Gh2, KC, nbd_p) +
             signal.lfilter(Gy,  KC, wf_p))

    return [yhatk[-1] + Y_MEAN, pred_temp + X1_MEAN, pred_nbd + X2_MEAN]

state = {'days': 0}  # variables kept between days (calls

def solutionC(p):
    for d in range(state['days'], len(p['waterflow'])):  # only the days that are new since the last call
        state['x'] = [p['waterflow'][d], p['temp'][d], p['nbd'][d]]  # e.g. a Kalman filter update
    state['days'] = len(p['waterflow'])
    return state['x']