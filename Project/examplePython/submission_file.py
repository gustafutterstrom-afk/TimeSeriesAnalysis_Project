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

def predict_A(data, k, A, C):

    y_model = np.log(data)
    y_model = y_model - 2.810683746044696

    Fk, Gk = polydiv(C, A, k)

    y_extended = np.concatenate((y_model, np.zeros(k)))

    yhat_k = signal.lfilter(Gk, C, y_extended)

    # Transform prediction back if necessary
    prediction = np.exp(yhat_k[-1]+ 2.810683746044696)


    return float(prediction)

def my_filter(A, C, y):
    e_hat = signal.lfilter(A, C, y)
    na = len(A) - 1
    return e_hat[na:]

def KalmanARMA(y, A, C, k):

    N = len(y)

    KA = A
    KC = C

    eP = y

    lagA = np.flatnonzero(KA[1:] != 0) + 1
    lagC = np.flatnonzero(KC[1:] != 0) + 1

    noPar = len(lagA) + len(lagC)
    theta0 = np.r_[KA[lagA], KC[lagC]]

    xt = np.zeros((noPar, N))

    A = np.eye(noPar)
    Rw = np.std(eP)
    Re = 1e-9 * np.eye(noPar)
    Rx_t1 = 1e-4 * np.eye(noPar)

    h_et = np.zeros(N)
    yhat = np.zeros(N)

    startInd = max(lagA.max(initial=0),
                   lagC.max(initial=0)) + 1
    xt[:, :startInd] = theta0[:,None]

    for t in range(startInd, N):

        x_t1 = xt[:, t-1]

        C = np.concatenate((-y[t - lagA], h_et[t - lagC]))

        yhat[t] = C @ x_t1

        Ry = C @ Rx_t1 @ C.T + Rw
        Kt = Rx_t1 @ C.T / Ry

        h_et[t] = y[t] - yhat[t]

        xt[:, t] = x_t1 + Kt * h_et[t]

        Rx_t = Rx_t1 - np.outer(Kt, Kt) * Ry
        Rx_t1 = Rx_t + Re

    #########################

    y_work = np.r_[y, np.zeros(k)]
    e_work = np.r_[h_et, np.zeros(k)]

    for k0 in range(1, k + 1):

        s = N - 1 + k0

        Ck = np.r_[
            -y_work[s-lagA],
            e_work[s-lagC]
        ]

        y_work[s] = Ck @ xt[:, N-1]

    yhatk = y_work[N + k - 1]

    #return yhatk
    return y_work[N:N + k]

def KalmanBJ(
    y, KA, KB, KD, KC, k, *,
    Rw, inputs, drift=1e-6, initial_variance=1e-4, cache=None,
):
    """Update the dual-input BJ model and forecast the next k days."""
    (_, x1, x1_future), (_, x2, x2_future) = inputs
    y, x1, x2 = map(np.asarray, (y, x1, x2))
    x1_future, x2_future = map(np.asarray, (x1_future, x2_future))
    N = y.size
    history = (y, x1, x2)

    if any(series.shape != (N,) for series in history) or any(
        future.shape != (k,) for future in (x1_future, x2_future)
    ):
        raise ValueError("Both inputs need N observations and k forecasts")

    # Use the same lags and coefficient order as PartC_dual.py.
    KA, KB, KD, KC = map(np.asarray, (KA, KB, KD, KC))
    lagA = np.flatnonzero(KA[1:] != 0) + 1
    lagB = np.flatnonzero(KB != 0)
    lagC = np.flatnonzero(KC[1:] != 0) + 1
    lagD = np.flatnonzero(KD != 0)

    max_lag = max(lags.max(initial=0) for lags in (lagA, lagB, lagC, lagD))
    startInd = max_lag + 1
    theta0 = np.r_[KA[lagA], KB[lagB], KD[lagD], KC[lagC]]
    theta = theta0.copy()
    A = np.eye(len(theta0))
    Re = drift * A
    Rx_t1 = initial_variance * A
    h_et = np.zeros(N)

    # Resume when the settings and the previously processed data match.
    settings = (
        Rw, drift, initial_variance, startInd,
        tuple(KA), tuple(KB), tuple(KD), tuple(KC),
    )
    done = 0 if cache is None else cache.get("done", 0)

    if (
        0 < done <= N
        and cache.get("settings") == settings
        and all(
            np.array_equal(series[:done], previous)
            for series, previous in zip(history, cache["history"])
        )
    ):
        theta = cache["theta"].copy()
        Rx_t1 = cache["Rx_t1"].copy()
        h_et[:done] = cache["errors"]
    else:
        done = 0

    # Process newly observed days with the PartC_dual.py update.
    for t in range(max(startInd, done), N):
        x_t1 = A @ theta
        C = np.r_[
            -y[t - lagA],
            x1[t - lagB],
            x2[t - lagD],
            h_et[t - lagC],
        ]

        yhat_t = C @ x_t1
        Ry = C @ Rx_t1 @ C.T + Rw
        Kt = Rx_t1 @ C.T / Ry
        h_et[t] = y[t] - yhat_t
        theta = x_t1 + Kt * h_et[t]

        Rx_t = Rx_t1 - np.outer(Kt, Kt) * Ry
        Rx_t1 = A @ Rx_t @ A.T + Re

    if cache is not None:
        cache.update(
            done=N,
            settings=settings,
            history=tuple(series.copy() for series in history),
            theta=theta,
            Rx_t1=Rx_t1,
            errors=h_et,
        )

    # Pad the prehistory only when the observed history is short.
    prehistory = np.zeros(max(0, max_lag - N))
    future_zeros = np.zeros(k)
    y_work = np.r_[prehistory, y, future_zeros]
    x1_work = np.r_[prehistory, x1, x1_future]
    x2_work = np.r_[prehistory, x2, x2_future]
    e_work = np.r_[prehistory, h_et, future_zeros]
    t = len(prehistory) + N - 1

    for k0 in range(1, k + 1):
        s = t + k0
        Ck = np.r_[
            -y_work[s - lagA],
            x1_work[s - lagB],
            x2_work[s - lagD],
            e_work[s - lagC],
        ]
        y_work[s] = Ck @ theta

    return y_work[t + 1:]


def solutionA(p):
    y = np.asarray(p["waterflow"], dtype=float).ravel()
    k = int(p["k"])

    C = np.array([1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.056135])
    A = np.array([1.000000, -1.082599, 0.206152, -0.123554, 0.000000, 0.000000, 0.000000, -0.089558, 0.089558])


    pred=predict_variable(y, k, A, C, log_flag=True)
    return pred


BJmodel = {
    'B1': [0.0, 0.0, 0.0, 0.0, 0.0, -0.0006922632512534465, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.001481437889044187, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0012329922112706685],
    'B2': [0.0, 0.0, 0.0, 0.0, 0.0048169375539231845, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.36422039122947e-05],
    'F1': [1.0, -0.9614206300228911],
    'F2': [1.0, -0.9755585355652513],
    'C': [1.0, 0.0, -0.13811290232249784],
    'D': [1.0, -0.9905275108251059, -0.00010807591855806072],
    'y_mean': 2.9047501919883376,
    'x1_mean': 7.327560137457044,
    'x2_mean': 0.0,
}

def solutionB(p):
    y_temp = np.asarray(p["temp"], dtype=float).ravel()
    y_nbd = np.asarray(p["nbd"], dtype=float).ravel()
    y_wf = np.asarray(p["waterflow"], dtype=float).ravel()
    y_wf = np.log(y_wf)
    y_nbd = y_nbd.copy()
    y_nbd[y_nbd == -1] = 0
    k = int(p["k"])
                             

    #C_temp = np.array([1.0, *np.zeros(364), -0.5948083071603908, 0.02795414378177914])
    #A_temp = np.array([1.0, -0.7286393746528835])
    mean_temp = BJmodel['x1_mean']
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

    return [np.exp(yhatk[-1]+BJmodel["y_mean"]), xhatk1[-1]+mean_temp, xhatk2[-1]]

state = {"flow": {}}  # Keep the water-flow Kalman state between calls.

def solutionC(p):

    # Temperature data
    y_temp = np.asarray(p["temp"], dtype=float).ravel()
    y_nbd = np.asarray(p["nbd"], dtype=float).ravel()
    flow = np.asarray(p["waterflow"], dtype=float).ravel()
    flow = np.log(flow)
    mean_waterflow = BJmodel['y_mean']
    y_nbd = y_nbd.copy()
    y_nbd[y_nbd == -1] = 0
    mean_temp = 7.327560137457044 #BJmodel['x1_mean']
    y_temp = y_temp - mean_temp
    flow = flow - mean_waterflow

    k = int(p["k"])
    A_nbd = np.array([1.000000, -1.149465, 0.151007])
    C_nbd = np.array([1.000000, -0.974432, 0.000000]) 
    A_Temp = np.array([1.0, -0.75874529, 0, -0.08826566, *np.zeros(361), -0.42230147, 0.2631629])
    C_Temp = np.array([1.0, 0, 0, -0.11223741,*np.zeros(361), -0.38573186, 0.0 ])

    # Kalman ARMA temperature prediction
    predicted_temp = KalmanARMA( y_temp, A_Temp, C_Temp, k )
    predicted_nbd = KalmanARMA( y_nbd, A_nbd, C_nbd, k )

    B1, B2, F1, F2, C, D = (
        BJmodel[name] for name in ("B1", "B2", "F1", "F2", "C", "D")
    )

    KA = np.convolve(np.convolve(D, F1), F2)
    KB = np.convolve(np.convolve(D, B1), F2)
    KD = np.convolve(np.convolve(D, B2), F1)
    KC = np.convolve(np.convolve(F1, F2), C)

    mu_1 = BJmodel["x1_mean"]
    mu_2 = BJmodel["x2_mean"]

    flow_path = KalmanBJ(
    flow, KA, KB, KD, KC, k,
    Rw=0.00957,
    initial_variance=1e-12,
    drift=1e-16,
    inputs=(
        (KB, y_temp, predicted_temp),
        (KD, y_nbd - mu_2, predicted_nbd - mu_2),
    ),
    cache=state["flow"],
    )
    #return [float(flow_path[-1] + mu_y),predicted_temp,predicted_nbd]
    return [np.exp(float(flow_path[-1] + mean_waterflow)), float(predicted_temp[-1]+ mu_1), float(predicted_nbd[-1])]