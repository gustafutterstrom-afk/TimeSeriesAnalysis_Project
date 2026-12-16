##USE THIS FILE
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
             Rw=3.04,
             drift=1e-16):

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
    Rx_t1 = covariance_scale * Rx_initial

    alpha = 1e-10
    Re = alpha * np.diag(np.diag(Rx_t1))
    

    # Estimated innovations
    h_et = np.zeros(N)

    max_lag = max(
        lagA.max(initial=0),
        lagB.max(initial=0),
        lagD.max(initial=0),
        lagC.max(initial=0)
    )

    startInd = max_lag

    h_et[:startInd] = (
    lfilter(KA, KC, y[:startInd])
    - lfilter(KB, KC, x1[:startInd])
    - lfilter(KD, KC, x2[:startInd])
    )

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
    'B1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0021634164892306022, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.000680952665626299, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0012994625648449524],
    'B2': [0.0, 0.0, 0.0, 0.004590280439054292, 0.0, -0.004575421720149772],
    'F1': [1.0, -0.6322685489551269, -0.3327500781539111],
    'F2': [1.0, -1.9945522004144476, 0.9945537931980378],
    'C': [1.0, 0.0, -0.08880056233570661],
    'D': [1.0, -0.9382506753412995, 0.03392993550808618, 0.0, 0.0, -0.10168249507235773, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0345911083589784],
    'y_mean': 2.810166319736311,
    'x1_mean': 7.5349459305634605,
    'x2_mean': 1.4007398975526468,
    'Rx_t1': [[6.380028895118611e-07, -1.214666694203707e-07, -3.110757365345348e-08, 1.4473070036991629e-08, -1.4151660254138222e-08, -0.00017083709284604603, 0.0001676096811425242, -5.647913933804687e-08, 5.6658544702135764e-08, -8.175100272468299e-07, -1.4019577610090788e-07, 2.943984977626365e-07, -9.620611645124142e-08, -3.518154992924813e-07], [-1.214666694203798e-07, 5.411332128805995e-07, 1.3969224073873813e-08, -8.18461970767962e-09, 8.570258845036518e-09, -6.272249912980303e-05, 5.866554667789404e-05, -4.756903632530588e-08, 4.784788264493319e-08, -1.5872584722873885e-07, -1.5636602416897542e-07, -2.372103072880407e-07, 1.323190765828267e-07, 9.876610267827524e-08], [-3.110757365340083e-08, 1.3969224073936486e-08, 6.563555415592019e-07, 9.271207590433275e-09, -9.09697736424925e-09, -9.774397436999754e-05, 9.144861715639119e-05, -2.1929778526418262e-08, 2.1988299543611132e-08, -1.0864809644370194e-07, -8.379629785643438e-07, 2.745222817989254e-07, 2.406238748025144e-07, 1.9719540890166952e-07], [1.4473070035968553e-08, -8.184619707953464e-09, 9.27120758993757e-09, 2.012802681355325e-07, -2.0184792309042713e-07, 1.9451084401948967e-06, -2.677925314373976e-06, 1.1032473629965307e-07, -1.1169057083068225e-07, -6.027140533391252e-07, 6.237597406591947e-07, 1.6694072304718843e-07, -1.8956253232584564e-07, -2.867605555395832e-07], [-1.4151660253159125e-08, 8.570258845643558e-09, -9.096977363910436e-09, -2.0184792309043142e-07, 2.0271047026546272e-07, -1.824136862508141e-06, 2.5587259653933327e-06, -9.186262763373397e-08, 9.33315110657761e-08, 6.056229064122853e-07, -6.196425063806429e-07, -1.6636324349330466e-07, 1.9101815169135262e-07, 2.9076923014300776e-07], [-0.0001708370928464463, -6.272249912996665e-05, -9.774397437020312e-05, 1.945108439481188e-06, -1.8241368617378568e-06, 0.12745742552825362, -0.1246693359945854, -1.7625076636373464e-05, 1.7699648732741576e-05, 0.0004162262202743686, 0.00021269146640413107, -0.00010454313423334397, -7.257737086455428e-05, -0.00010432050591732997], [0.0001676096811429109, 5.866554667805429e-05, 9.144861715659187e-05, -2.6779253136739647e-06, 2.558725964638033e-06, -0.12466933599458382, 0.12202621541609761, 1.7668617389201745e-05, -1.7741927090887503e-05, -0.00040529852104519956, -0.00020427943265541925, 0.0001019412566175732, 7.029464494507222e-05, 0.00010080494591612034], [-5.647913932068717e-08, -4.756903631729098e-08, -2.19297785144081e-08, 1.103247362992944e-07, -9.186262763339564e-08, -1.7625076650312716e-05, 1.7668617402827747e-05, 3.6930880077121536e-06, -3.688173651149608e-06, -3.5782406229861943e-07, 1.61947966416721e-06, 1.0897085853538915e-07, -1.1208365536854744e-07, 4.1403411499815056e-07], [5.665854468230389e-08, 4.7847882635281124e-08, 2.198829953046538e-08, -1.1169057083001165e-07, 9.333151106512912e-08, 1.7699648748758938e-05, -1.7741927106547083e-05, -3.6881736511495987e-06, 3.6833701464745566e-06, 3.626548639487608e-07, -1.6219602962644073e-06, -1.0958444304828653e-07, 1.1356398110797266e-07, -4.1304003912344063e-07], [-8.175100272451122e-07, -1.5872584722823998e-07, -1.0864809644315473e-07, -6.02714053341531e-07, 6.056229064148983e-07, 0.00041622622027234974, -0.0004052985210432033, -3.578240622607246e-07, 3.6265486391091087e-07, 0.0010080918423378297, 3.066020265584031e-05, 0.0003659560155121385, -0.0003532461950959469, -1.2889002951899169e-05], [-1.4019577609697344e-07, -1.5636602416806681e-07, -8.379629785608401e-07, 6.237597406581343e-07, -6.196425063794188e-07, 0.0002126914664005257, -0.00020427943265188716, 1.6194796641988622e-06, -1.621960296296007e-06, 3.066020265583628e-05, 0.0005899105331551379, -0.0005272579310972729, -5.913259088558528e-05, 1.5075946387059376e-05], [2.943984977614273e-07, -2.3721030728838808e-07, 2.7452228179838114e-07, 1.6694072304753947e-07, -1.6636324349376547e-07, -0.00010454313423206611, 0.00010194125661631574, 1.0897085851373416e-07, -1.0958444302668476e-07, 0.00036595601551213933, -0.00052725793109728, 0.0008493887246213667, -0.000285534689266803, -2.3567616387300914e-05], [-9.620611645004368e-08, 1.3231907658314197e-07, 2.4062387480318567e-07, -1.895625323254858e-07, 1.9101815169097813e-07, -7.25773708653626e-05, 7.029464494586195e-05, -1.1208365537064091e-07, 1.1356398111008103e-07, -0.0003532461950959507, -5.9132590885584645e-05, -0.0002855346892668037, 0.0004279527345513773, -9.370633328780535e-05], [-3.518154992878265e-07, 9.876610268000606e-08, 1.9719540890440141e-07, -2.867605555391456e-07, 2.9076923014248784e-07, -0.00010432050592053895, 0.00010080494591925406, 4.140341149840108e-07, -4.1304003910933176e-07, -1.2889002951910092e-05, 1.5075946387049286e-05, -2.356761638729595e-05, -9.370633328780522e-05, 0.00011628770520978009]],
    'Rw': 0.010049009133435035,
}

def initial_covariance(model):

    B1, B2, F1, F2, C, D = [
        np.array(model[key], dtype=float)
        for key in ("B1", "B2", "F1", "F2", "C", "D")
    ]

    Rx_B = np.asarray(model["Rx_t1"], dtype=float)

    def products():
        KA = np.convolve(np.convolve(D, F1), F2)
        KB = np.convolve(np.convolve(D, B1), F2)
        KD = np.convolve(np.convolve(D, B2), F1)
        KC = np.convolve(np.convolve(F1, F2), C)

        return KA[1:], KB, KD, KC[1:]

    # Extract the nonzero coefficients
    base = products()
    mask = np.flatnonzero(np.concatenate(base))
    theta0 = np.concatenate(base)[mask]

    # Original estimated parameters from MultiInputPEM
    free = [
        (B1, [16, 30, 38]),
        (B2, [3, 5]),
        (F1, [1, 2]),
        (F2, [1, 2]),
        (C, [2]),
        (D, [1, 2, 5, 12])
    ]

    # Calculate the Jacobian
    columns = []

    for p, lags in free:
        for lag in lags:

            original = p[lag]
            p[lag] = original + 1.0

            columns.append(
                np.concatenate(products())[mask] - theta0
            )

            p[lag] = original

    G = np.column_stack(columns)

    # Transform the covariance matrix
    Rx_C = G @ Rx_B @ G.T

    return (Rx_C + Rx_C.T) / 2


Rx_initial = initial_covariance(BJmodel)

covariance_scale = 1e-6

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


    A_nbd = np.array([1.000000, -1.074509, 0.124081])
    C_nbd = np.array([1.000000, -0.912547, 0.000000])
    #pred_nbd=predict_variable(y_nbd,k,A_nbd,C_nbd,log_flag=False)
    mean_nbd = BJmodel['x2_mean']
    y_nbd = y_nbd-mean_nbd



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

    return [np.exp(yhatk[-1]+BJmodel["y_mean"]), xhatk1[-1]+mean_temp, xhatk2[-1]+ mean_nbd]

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
    mean_temp = BJmodel["x1_mean"]    
    y_temp = y_temp - mean_temp
    flow = flow - mean_waterflow
    mean_nbd = BJmodel['x2_mean']
    y_nbd = y_nbd-mean_nbd

    k = int(p["k"])
    A_nbd = np.array([1.000000, -1.074509, 0.124081])
    C_nbd = np.array([1.000000, -0.912547, 0.000000])
    A_Temp = np.array([1.0, -0.75874529, 0, -0.08826566, *np.zeros(361), -0.42230147, 0.2631629])
    C_Temp = np.array([1.0, 0, 0, -0.11223741,*np.zeros(361), -0.38573186, 0.0 ])

    # Kalman ARMA temperature prediction
    predicted_temp = KalmanARMA( y_temp, A_Temp, C_Temp, k )
    predicted_nbd = KalmanARMA( y_nbd, A_nbd, C_nbd, k )

    B1, B2, F1, F2, C, D, Rw = (
        BJmodel[name] for name in ("B1", "B2", "F1", "F2", "C", "D", "Rw")
    )

    KA = np.convolve(np.convolve(D, F1), F2)
    KB = np.convolve(np.convolve(D, B1), F2)
    KD = np.convolve(np.convolve(D, B2), F1)
    KC = np.convolve(np.convolve(F1, F2), C)

    flow_path = KalmanBJ(
    flow,
    y_temp,
    y_nbd,
    KA, KB, KD, KC,
    k,
    predicted_temp,
    predicted_nbd,
    Rw=Rw,
    drift=1e-16,
    )
    #return [float(flow_path[-1] + mu_y),predicted_temp,predicted_nbd]
    return [np.exp(float(flow_path[-1] + mean_waterflow)), float(predicted_temp[-1]+ mean_temp), float(predicted_nbd[-1]+mean_nbd)]