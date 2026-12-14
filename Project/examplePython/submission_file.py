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
    y_model = y_model

    Fk, Gk = polydiv(C, A, k)

    y_extended = np.concatenate((y_model, np.zeros(k)))

    yhat_k = signal.lfilter(Gk, C, y_extended)

    # Transform prediction back if necessary
    prediction = np.exp(yhat_k[-1])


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

def KalmanBJ(y, x1, x2, KA, KB, KD, KC, k,
             x1_future, x2_future,
             Rw=0.00957,
             drift=1e-16,
             initial_variance=1e-12):

    N = len(y)

    # Extract nonzero coefficient lags
    lagA = np.flatnonzero(KA[1:]) + 1
    lagB = np.flatnonzero(KB)
    lagD = np.flatnonzero(KD)
    lagC = np.flatnonzero(KC[1:]) + 1

    # Initialise parameters using Part B
    theta0 = np.r_[
        KA[lagA],
        KB[lagB],
        KD[lagD],
        KC[lagC]
    ]

    theta = theta0.copy()
    noPar = len(theta)

    # Covariance matrices
    Re = drift * np.eye(noPar)
    Rx_t1 = initial_variance * np.eye(noPar)

    # Estimated innovations
    h_et = np.zeros(N)

    max_lag = max(
        lagA.max(initial=0),
        lagB.max(initial=0),
        lagD.max(initial=0),
        lagC.max(initial=0)
    )

    startInd = max_lag + 1

    # ==================================
    # Recursive parameter estimation
    # ==================================

    for t in range(startInd, N):

        C = np.r_[
            -y[t - lagA],
            x1[t - lagB],
            x2[t - lagD],
            h_et[t - lagC]
        ]

        # One-step prediction
        yhat_t = C @ theta

        # Prediction error
        h_et[t] = y[t] - yhat_t

        # Kalman gain
        Ry = C @ Rx_t1 @ C.T + Rw
        Kt = Rx_t1 @ C.T / Ry

        # Parameter update
        theta = theta + Kt * h_et[t]

        # Covariance update
        Rx_t = Rx_t1 - np.outer(Kt, Kt) * Ry
        Rx_t1 = Rx_t + Re

    # ==================================
    # k-step prediction
    # ==================================

    pad = np.zeros(max(0, max_lag - N))

    y_work = np.r_[pad, y, np.zeros(k)]
    x1_work = np.r_[pad, x1, x1_future]
    x2_work = np.r_[pad, x2, x2_future]
    e_work = np.r_[pad, h_et, np.zeros(k)]

    start = len(pad) + N

    for s in range(start, start + k):

        Ck = np.r_[
            -y_work[s - lagA],
            x1_work[s - lagB],
            x2_work[s - lagD],
            e_work[s - lagC]
        ]

        y_work[s] = Ck @ theta

    return y_work[start:]


def solutionA(p):
    y = np.asarray(p["waterflow"], dtype=float).ravel()
    k = int(p["k"])

    C = np.array([1,0,-0.11374535]+362*[0]+[0,-0.07272156,0])
    A = np.array([ 1,         -1.0302707,   0.0302707,   0,          0,                       -0.09197507, 0.09197507,  0,          0,        ])


    pred=predict_A(y, k, A, C)
    return pred


BJmodel = {
    'B1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0020407398908427435, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.000339223962924924, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.00103814028605071],
    'B2': [-0.002892179971644637, -0.0009821316364585408],
    'F1': [1.0, -0.9622312638760911],
    'F2': [1.0],
    'C': [1.0, 0.0, -0.12467984147800257],
    'D': [1.0, -0.9768255142053327, 0.0, 0.0, 0.0, -0.04777237704551678, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.03857205867525414],
    'y_mean': 2.810166319736311,
    'x1_mean': 7.5349459305634605,
    'x2_mean': 0.0,
    'Rx_t1': [[4.095103384895285e-07, -7.511959120072526e-08, -5.5519404678747736e-08, 8.613062136311833e-10, -1.930915046756987e-09, -2.2596118636930333e-06, -3.292248612331615e-07, -4.1186822309708736e-08, -1.0036802110218681e-07, -9.71426150269299e-08], [-7.51195912007252e-08, 4.990238663730161e-07, 9.766928744270878e-08, 7.440741917882834e-09, 3.1894333936650444e-09, -6.1966419845174125e-06, 1.8737694471107376e-07, -3.550114373699314e-07, 1.0145856654860162e-07, 1.33646401246611e-07], [-5.5519404678747696e-08, 9.766928744270871e-08, 5.533811786453385e-07, -1.0703777780411484e-08, -4.986014567465872e-09, -7.447569197048957e-06, 1.9419395801888283e-07, -7.29230743476931e-07, 4.536379398184873e-07, 1.7632114193165492e-07], [8.613062136311813e-10, 7.44074191788283e-09, -1.0703777780411491e-08, 4.5052621760678866e-07, 2.271994897948429e-07, -9.046266439418765e-09, -4.539525049525023e-07, -4.839105903224863e-07, 2.834405352044784e-07, 1.7274461440777628e-07], [-1.930915046756988e-09, 3.1894333936650365e-09, -4.9860145674658744e-09, 2.2719948979484282e-07, 4.544917813931167e-07, 5.999250596722461e-09, 8.918087847648733e-07, -1.954704417112348e-07, 6.993866798514815e-08, 1.1015085561086271e-07], [-2.2596118636930355e-06, -6.1966419845174125e-06, -7.447569197048959e-06, -9.046266439419023e-09, 5.999250596721996e-09, 0.000279188726437336, 5.201891615743283e-07, 1.47472064247192e-05, -5.456709037130878e-06, -1.599729122318931e-05], [-3.292248612331602e-07, 1.8737694471107223e-07, 1.9419395801888378e-07, -4.539525049525015e-07, 8.9180878476487e-07, 5.201891615744504e-07, 0.0008621672680233159, 0.00025154478983799186, -0.0002599327007322105, 2.091620328400758e-05], [-4.118682230970778e-08, -3.550114373699307e-07, -7.29230743476929e-07, -4.839105903224859e-07, -1.9547044171123731e-07, 1.4747206424719133e-05, 0.0002515447898379904, 0.0002274402983197811, -0.00023650408575823963, 2.0582400621275185e-05], [-1.0036802110218379e-07, 1.0145856654859984e-07, 4.5363793981848187e-07, 2.8344053520447766e-07, 6.993866798514772e-08, -5.456709037130753e-06, -0.0002599327007322104, -0.00023650408575823952, 0.00033232392816455843, -0.00010122556773871006], [-9.714261502693097e-08, 1.3364640124661126e-07, 1.7632114193165693e-07, 1.727446144077767e-07, 1.1015085561086332e-07, -1.599729122318933e-05, 2.0916203284007636e-05, 2.0582400621275033e-05, -0.00010122556773870992, 8.862673228039347e-05]],
    'Rw': 0.010510439012977631,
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
    flow,
    y_temp,
    y_nbd - mu_2,
    KA, KB, KD, KC,
    k,
    predicted_temp,
    predicted_nbd - mu_2
    )
    #return [float(flow_path[-1] + mu_y),predicted_temp,predicted_nbd]
    return [np.exp(float(flow_path[-1] + mean_waterflow)), float(predicted_temp[-1]+ mu_1), float(predicted_nbd[-1])]