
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

def _resume(cache, history, theta0, P0):
    n = len(history[0])
    done = cache.get("done", 0)

    # A shorter or different history starts a fresh filter.
    if done and any(
        not np.array_equal(now[:done], old)
        for now, old in zip(history, cache["history"])
    ):
        cache.clear()
        done = 0

    errors = np.zeros(n)
    if done:
        errors[:done] = cache["errors"]

    theta = cache.get("theta", theta0).copy()
    P = cache.get("P", P0).copy()
    return done, theta, P, errors


def _save(cache, history, theta, P, errors):
    cache.update(
        done=len(history[0]),
        history=tuple(np.array(series, copy=True) for series in history),
        theta=theta,
        P=P,
        errors=errors,
    )


def KalmanARMA(y, A, C, k, *, Rw, cache):
    n = len(y)
    lagA = np.flatnonzero(A[1:]) + 1
    lagC = np.flatnonzero(C[1:]) + 1
    theta0 = np.r_[A[lagA], C[lagC]]
    identity = np.eye(len(theta0))
    Re = 1e-9 * identity
    start = 1 + max(lagA.max(initial=0), lagC.max(initial=0))

    history = (y,)
    done, theta, P, h_et = _resume(cache, history, theta0, 1e-4 * identity)

    for t in range(max(done, start), n):
        Ct = np.concatenate((-y[t - lagA], h_et[t - lagC]))
        h_et[t] = y[t] - Ct @ theta
        PC = P @ Ct
        Ry = Ct @ PC + Rw
        Kt = PC / Ry
        theta += Kt * h_et[t]
        P = P - Ry * np.outer(Kt, Kt) + Re

    _save(cache, history, theta, P, h_et)

    pad = start - 1
    y_work = np.r_[np.zeros(pad), y, np.zeros(k)]
    e_work = np.r_[np.zeros(pad), h_et, np.zeros(k)]
    for s in range(pad + n, pad + n + k):
        Ck = np.concatenate((-y_work[s - lagA], e_work[s - lagC]))
        y_work[s] = Ck @ theta

    return y_work[-k:]


def KalmanBJ(
    y, KA, KB, KD, KC, k, *, Rw, inputs, cache,
    drift=1e-6, initial_variance=1e-4,
):
    n = len(y)
    (_, x1, x1_future), (_, x2, x2_future) = inputs
    if any(
        np.shape(history) != (n,) or np.shape(future) != (k,)
        for _, history, future in inputs
    ):
        raise ValueError("Each BJ input needs n observations and k forecasts")

    lagA = np.flatnonzero(KA[1:]) + 1
    lagB = np.flatnonzero(KB)
    lagD = np.flatnonzero(KD)
    lagC = np.flatnonzero(KC[1:]) + 1
    pad = max(lags.max(initial=0) for lags in (lagA, lagB, lagD, lagC))

    theta0 = np.zeros(len(lagA) + len(lagB) + len(lagD) + len(lagC))
    identity = np.eye(len(theta0))
    Re = drift * identity

    history = (y, x1, x2)
    done, theta, P, h_et = _resume(
        cache, history, theta0, initial_variance * identity + Re
    )

    prehistory = np.zeros(pad)
    y_work = np.r_[prehistory, y, np.zeros(k)]
    x1_work = np.r_[prehistory, x1, x1_future]
    x2_work = np.r_[prehistory, x2, x2_future]
    e_work = np.r_[prehistory, h_et, np.zeros(k)]

    def row(s):
        return np.concatenate((
            -y_work[s - lagA], x1_work[s - lagB],
            x2_work[s - lagD], e_work[s - lagC],
        ))

    for t in range(done, n):
        s = pad + t
        Ct = row(s)
        e_work[s] = y_work[s] - Ct @ theta
        if t >= pad:
            PC = P @ Ct
            Ry = Ct @ PC + Rw
            Kt = PC / Ry
            theta += Kt * e_work[s]
            P = P - Ry * np.outer(Kt, Kt) + Re

    _save(cache, history, theta, P, e_work[pad:pad + n].copy())

    for s in range(pad + n, pad + n + k):
        y_work[s] = row(s) @ theta

    return y_work[-k:]


def solutionA(p):
    y = np.asarray(p["waterflow"], dtype=float).ravel()
    k = int(p["k"])

    C = np.array([1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.056135])
    A = np.array([1.000000, -1.082599, 0.206152, -0.123554, 0.000000, 0.000000, 0.000000, -0.089558, 0.089558])


    pred=predict_variable(y, k, A, C, log_flag=True)
    return pred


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

def solutionB(p):


    y_temp = np.asarray(p["temp"], dtype=float).ravel()
    y_nbd = np.asarray(p["nbd"], dtype=float).ravel()
    y_wf = np.asarray(p["waterflow"], dtype=float).ravel()
    y_nbd = y_nbd.copy()
    y_nbd[y_nbd == -1] = 0
    k = int(p["k"])
                             

    #C_temp = np.array([1.0, *np.zeros(364), -0.5948083071603908, 0.02795414378177914])
    #A_temp = np.array([1.0, -0.7286393746528835])
    mean_temp = 7.5349459305634605
    y_temp = y_temp-mean_temp
    #D365 = np.array([1.0, *np.zeros(364), -1.0])
    #A_star = np.convolve(A_temp, D365)
    A_star= np.array([1.0,-0.75874529,0, -0.08826566, *np.zeros(361), -0.42230147, 0.2631629])
    C_temp = np.array([1.0,0,0,-0.11223741, *np.zeros(361), -0.38573186, 0.0])
    #pred_temp=predict_variable(y_temp,k,A_star,C_temp,log_flag=False)


    A_nbd = np.array([1.000000, -1.149465, 0.151007])
    C_nbd = np.array([1.000000, -0.974432, 0.000000]) 
    #pred_nbd=predict_variable(y_nbd,k,A_nbd,C_nbd,log_flag=False)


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

    return [yhatk[-1]+BJmodel["y_mean"], xhatk1[-1]+mean_temp, xhatk2[-1]]

state = {"temp": {}, "nbd": {}, "flow": {}}  # One cache per signal.

def solutionC(p):

    # Temperature data
    y_temp = np.asarray(p["temp"], dtype=float).ravel()
    y_nbd = np.asarray(p["nbd"], dtype=float).ravel()
    flow = np.asarray(p["waterflow"], dtype=float).ravel()
    y_nbd = y_nbd.copy()
    y_nbd[y_nbd == -1] = 0
    mean_temp = 7.5349459305634605
    y_temp = y_temp - mean_temp
    Rw = np.std(flow)
    Rw_1 = np.std(y_temp)
    Rw_2 = np.std(y_nbd)


    k = int(p["k"])
    A_nbd = np.array([1.000000, -1.149465, 0.151007])
    C_nbd = np.array([1.000000, -0.974432, 0.000000]) 
    A_Temp = np.array([1.0, -0.75874529, 0, -0.08826566, *np.zeros(361), -0.42230147, 0.2631629])
    C_Temp = np.array([1.0, 0, 0, -0.11223741,*np.zeros(361), -0.38573186, 0.0 ])

    # Fixed training innovation variances let the filter resume across calls.
    predicted_temp = KalmanARMA(
        y_temp, A_Temp, C_Temp, k, Rw=Rw_1, cache=state["temp"]
    ) + mean_temp
    predicted_nbd = KalmanARMA(
        y_nbd, A_nbd, C_nbd, k, Rw=Rw_2, cache=state["nbd"]
    )


    B1, B2, F1, F2, C, D = (
        BJmodel[name] for name in ("B1", "B2", "F1", "F2", "C", "D")
    )

    KA = np.convolve(np.convolve(D, F1), F2)
    KB = np.convolve(np.convolve(D, B1), F2)
    KD = np.convolve(np.convolve(D, B2), F1)
    KC = np.convolve(np.convolve(F1, F2), C)

    mu_y = BJmodel["y_mean"]
    mu_1 = BJmodel["x1_mean"]
    mu_2 = BJmodel["x2_mean"]

    flow_path = KalmanBJ(
        flow - mu_y, KA, KB, KD, KC, k, Rw=3.94, drift=1e-7, cache=state["flow"],
        inputs=(
            (KB, y_temp + mean_temp - mu_1, predicted_temp - mu_1),
            (KD, y_nbd - mu_2, predicted_nbd - mu_2),
        ),
    )
    return [float(flow_path[-1] + mu_y), float(predicted_temp[-1]), float(predicted_nbd[-1])]
