# Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import sys
import os
import importlib
import scipy.io
import sys

sys.path.append(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "TimeSeriesAnalysis-main",
        "TimeSeriesAnalysis-main",
    )
)
# Import and reload to get the latest changes
import tsa_lth.analysis
import tsa_lth.modelling
import tsa_lth.tests
importlib.reload(tsa_lth.analysis)
importlib.reload(tsa_lth.modelling)
importlib.reload(tsa_lth.tests)


from tsa_lth.analysis import plotACFnPACF, normplot, xcorr, pzmap, kovarians, box_cox, tacf, plotWithConf
from tsa_lth.modelling import estimateARMA, polydiv, PEM, recursiveAR, recursiveARMA, filter
from tsa_lth.tests import whiteness_test, check_if_normal, test_mean


# Example of Kalman filter
def Kalman_filter(y, A, Re, Rw, p0, q0):
    #write your code for task 2.5.4 (+ 2.5.5: 2- and 3-step predictions)
    #z = ydiff                        # differenced data, initial samples NOT removed
    y=y
    N = len(y)
    p0 = p0                           # free AR coefficients (a1, a2, a3)
    q0 = q0                           # free MA coefficients (c6)
    A  = np.eye(p0 + q0)             # state transition matrix

    # Initial values
    Rx_t1 = 1e-5 * np.eye(p0 + q0)   # current uncertainty in the parameters
    Re    = 1e-5 * np.eye(p0 + q0)   # process noise: how much the parameters may drift
    Rw    = 2

    h_et  = np.zeros(N)              # 1-step prediction error (used as e_{t-6})
    yhat1 = np.zeros(N)              # \hat{y}_{t|t-1}
    yhat2 = np.zeros(N)              # \hat{y}_{t+2|t}, stored at index t+2
    yhat3 = np.zeros(N)              # \hat{y}_{t+3|t}, stored at index t+3
    xt    = np.zeros((p0 + q0, N))   # estimated states
    xStd  = np.zeros((p0 + q0, N))

    # Initialise the first 6 states with the winter model [a1, a2, a3, c6]
    for i in range(6):
        xt[:, i] = np.concatenate([modelW.A[1:], [modelW.C[-1]]])

    for t in range(6, N):
        # Predicted state and regressor
        x_t1 = A @ xt[:, t-1]
        Ct   = np.array([[-z[t-1], -z[t-2], -z[t-3], h_et[t-6]]])

        # 1-step prediction (z-domain, then back to y-domain)
        zhat = (Ct @ x_t1)[0]
        yhat1[t] = zhat + y[t-6]
        h_et[t]  = y[t] - yhat1[t]

        # Kalman update
        Ry = Ct @ Rx_t1 @ Ct.T + Rw
        Kt = Rx_t1 @ Ct.T / Ry
        xt[:, t] = x_t1 + (Kt * h_et[t]).flatten()

        # Covariance update
        Rx_t  = Rx_t1 - Kt @ Ry @ Kt.T
        Rx_t1 = A @ Rx_t @ A.T + Re
        xStd[:, t] = np.sqrt(np.diag(Rx_t))

        # ---- k-step predictions made at time t (data up to t, future noise = 0) ----
        # \hat{z}_{t+1|t}
        Ct1 = np.array([[-z[t], -z[t-1], -z[t-2], h_et[t-5]]])           # C_{t+1|t}
        zh1 = (Ct1 @ xt[:, t])[0]

        # \hat{z}_{t+2|t}: uses the 1-step prediction
        Ct2 = np.array([[-zh1, -z[t], -z[t-1], h_et[t-4]]])              # C_{t+2|t}
        zh2 = (Ct2 @ np.linalg.matrix_power(A, 2) @ xt[:, t])[0]

        # \hat{z}_{t+3|t}: uses the 2- and 1-step predictions
        Ct3 = np.array([[-zh2, -zh1, -z[t], h_et[t-3]]])                 # C_{t+3|t}
        zh3 = (Ct3 @ np.linalg.matrix_power(A, 3) @ xt[:, t])[0]

        # Back to the temperature domain, stored at the target index t+k
        if t + 2 < N:
            yhat2[t+2] = zh2 + y[t+2-6]
        if t + 3 < N:
            yhat3[t+3] = zh3 + y[t+3-6]

    # ---------- Evaluation on the validation data ----------
    v = slice(1789, N)

    print("Kalman filter residual variances:")
    for k, yh in [(1, yhat1), (2, yhat2), (3, yhat3)]:
        print(f"  {k}-step: {np.var(y[v] - yh[v]):.4f}")

    print("Winter (fixed) residual variances:")
    for k in (1, 2, 3):
        yhW, _, _ = predict(y, A_star, modelW.C, k)
        print(f"  {k}-step: {np.var(y[v] - yhW[v]):.4f}")

    var_naive1 = np.var(y[1789:] - y[1788:-1])         # yhat_t = y_{t-1}
    var_naive6 = np.var(y[1789:] - y[1783:-6])         # yhat_t = y_{t-6}
    print(f"Naive y_(t-1): {var_naive1:.4f}   Naive y_(t-6): {var_naive6:.4f}")
    print("Final estimates [a1, a2, a3, c6]:", np.round(xt[:, -1], 4))

    def ctk(y, yhatk, k, C):
    ct = np.zeros(C.shape[0])

    # ---------- Plots ----------
    plt.figure(figsize=(12, 8))
    plt.subplot(211)
    plotWithConf(np.arange(6, N), xt[:, 6:].T, xStd[:, 6:].T)
    plt.axvline(1789, color="k", ls=":")
    plt.title("Kalman estimates of a1, a2, a3, c6 (dotted line = start of validation data)")
    plt.xlabel("Sample")

    ind = np.arange(N-102, N)
    plt.subplot(212)
    plt.plot(T[ind], y[ind], label="y_t")
    plt.plot(T[ind], yhat1[ind], label="1-step")
    plt.plot(T[ind], yhat2[ind], label="2-step")
    plt.plot(T[ind], yhat3[ind], label="3-step")
    plt.legend()
    plt.title("Kalman predictions (last 100 samples)")
    plt.tight_layout()
    plt.show()