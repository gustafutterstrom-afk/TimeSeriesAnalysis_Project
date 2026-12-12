
from __future__ import annotations

# Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import sys
import os
import importlib
import scipy.io
import sys
import argparse
import csv
from pathlib import Path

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

from tsa_lth.analysis import plotACFnPACF, normplot, xcorr, pzmap, kovarians, box_cox, tacf, acf, naive_pred, plotWithConf
from tsa_lth.modelling import estimateARMA, polydiv, PEM, MultiInputPEM, estimateBJ
from tsa_lth.tests import whiteness_test, check_if_normal, test_mean, check_stationarity
from tools import simulate_data, cross_corr_plot, my_filter, compute_ccf, predict, load_data, plot_data, datasplit

##===== Data-split=============
model_start = 365  # 365
model_end = 1820-365
val1_start = 1820-365
val1_end = 1880
val2_start = 1940
val2_end = 2000

# Load data from projectData26.mat
dates, waterflowData, tempData, nbdData = load_data()

# ================ NO CHANGES ABOVE THIS LINE ========================

temp_mean = np.mean(tempData[model_start:model_end])
waterflow_mean = np.mean(waterflowData[model_start:model_end])

waterflow_model = datasplit(waterflowData, start=model_start, end=model_end, mean_value=waterflow_mean)
val_wf1 = datasplit(waterflowData, start=model_start, end=val1_end, mean_value=waterflow_mean)
val_wf2 = datasplit(waterflowData, start=model_start, end=val2_end, mean_value=waterflow_mean)

temp_model = datasplit(tempData, start=model_start, end=model_end, mean_value=temp_mean)
val_temp1 = datasplit(tempData, start=model_start, end=val1_end, mean_value=temp_mean)
val_temp2 = datasplit(tempData, start=model_start, end=val2_end, mean_value=temp_mean)


TEMP_MODEL_PATH = Path(__file__).resolve().with_name("temperature_model.npz")
poly_path_temp_model = Path(__file__).resolve().with_name("tempBJ_model_input1.npz")

with np.load(TEMP_MODEL_PATH) as fitted:
    TEMP_A = np.asarray(fitted["A_star"], dtype=float).ravel()
    TEMP_C = np.asarray(fitted["C"], dtype=float).ravel()

with np.load(poly_path_temp_model) as fitted:
    B11 = np.asarray(fitted["B11"], dtype=float).ravel()
    A21 = np.asarray(fitted["A21"], dtype=float).ravel()
    C11 = np.asarray(fitted["C11"], dtype=float).ravel()
    A11 = np.asarray(fitted["A11"], dtype=float).ravel()
    etilde1 = np.asarray(fitted["errortilde"], dtype=float).ravel()


class KalmanARMA:
    def __init__(self, A, C, Rw, drift=1e-9, initial_variance=1e-4):
        A, C = np.asarray(A, dtype=float), np.asarray(C, dtype=float)
        self.ar_lags = np.flatnonzero(A[1:]) + 1
        self.ma_lags = np.flatnonzero(C[1:]) + 1
        self.theta = np.r_[A[self.ar_lags], C[self.ma_lags]]

        identity = np.eye(len(self.theta))
        self.P = initial_variance * identity
        self.Q = drift * identity
        self.Rw = Rw
        self.values = []
        self.errors = []

    def _row(self, values, errors):
        ar = [-values[-d] if len(values) >= d else 0.0 for d in self.ar_lags]
        ma = [errors[-d] if len(errors) >= d else 0.0 for d in self.ma_lags]
        return np.array(ar + ma)

    def update(self, observed):
        Ct = self._row(self.values, self.errors)
        prediction = Ct @ self.theta
        error = observed - prediction

        P_prior = self.P + self.Q
        variance = Ct @ P_prior @ Ct + self.Rw
        gain = P_prior @ Ct / variance

        self.theta += gain * error
        self.P = P_prior - variance * np.outer(gain, gain)
        self.values.append(observed)
        self.errors.append(error)
        return prediction

    def forecast(self, k):
        values = self.values.copy()
        errors = self.errors.copy()
        path = np.empty(k)

        for h in range(k):
            path[h] = self._row(values, errors) @ self.theta
            values.append(path[h])
            errors.append(0.0)

        return path


def KalmanARMA(y, x, input_A, input_C, foundModel_B, foundModel_A2, foundModel_C, foundModel_A1, k, val_start):

    N = len(y)
    Fx, Gx = polydiv(input_C, input_A, k)
    xhatk = signal.lfilter(Gx, input_C, x)

    KA = np.convolve(foundModel_A1, foundModel_A2)
    KB = np.convolve(foundModel_A1, foundModel_B)
    KC = np.convolve(foundModel_A2, foundModel_C)

    Fy, Gy = polydiv(foundModel_C, foundModel_A1, k)
    Fhh, Ghh = polydiv(np.convolve(Fy, KB), KC, k)
    yhatP = signal.lfilter(Fhh, 1, xhatk) + signal.lfilter(Ghh, KC, x) + signal.lfilter(Gy, KC, y)
    eP = y[val_start:] - yhatP[val_start:]

    lagA = np.flatnonzero(KA[1:] != 0) + 1      # lags of the free a-coefficients
    lagB = np.flatnonzero(KB != 0)              # lags of the free b-coefficients (incl. lag 0)
    lagC = np.flatnonzero(KC[1:] != 0) + 1      # lags of the free c-coefficients

    noPar  = len(lagA) + len(lagB) + len(lagC)
    theta0 = np.r_[KA[lagA], KB[lagB], KC[lagC]]
    trueParams = theta0.copy()

    xt = np.zeros((noPar, N))
    xt[:, 1] = theta0

    A = np.eye(noPar)
    Rw = np.std(eP)
    Re = 1e-6 * np.eye(noPar)
    Rx_t1 = 1e-4 * np.eye(noPar)
    Rx_k = Rx_t1.copy()
    h_et = np.zeros(N)
    yhat_t = np.zeros(N)
    yhat_t1 = np.zeros(N)
    xStd = np.zeros((noPar, N))
    startInd = max(lagA.max(initial=0), lagB.max(initial=0), lagC.max(initial=0)) + 1

    for t in range(startInd, N-k):
        x_t1 = A @ xt[:, t-1]

        C = np.r_[[-y[t-l] for l in lagA],
          [ x[t-l] for l in lagB],
          [h_et[t-l] for l in lagC]]

        yhat_t[t] = C @ x_t1

        Ry = C @ Rx_t1 @ C.T + Rw
        Kt = Rx_t1 @ C.T / Ry
        h_et[t] = y[t] - yhat_t[t]
        xt[:, t] = x_t1 + Kt * h_et[t]

        Rx_t = Rx_t1 - np.outer(Kt, Kt) * Ry
        Rx_t1 = A @ Rx_t @ A.T + Re

        xStd[:, t] = np.sqrt(np.diag(Rx_t))


        #########################

        Rx_k = Rx_t1.copy()

        """for k0 in range(1, k+1):
            y_path = np.zeros(len(lagA))
            x_path = np.zeros(len(lagB))
            for l in lagA: 
                if t+k0-l <= 0:
                    y_path[l-1] = -y[t+k0-l]
                elif t+k0-l > 0:
                    y_path[l-1] = yhat_t[t+k0-l]

            for l in lagB: 
                if t+k0-l <= 0:
                    x_path[l-1] = x[t+k0-l] 
                elif t+k0-l > 0:
                    x_path[l-1] = xt[:, t+k0-l]
            
            
            Ck = np.r_[y_path,     # observed if l >= k, otherwise predicted y
                x_path,     # observed if l >= k, otherwise predicted x
                [h_et[t+k-l] for l in lagC]]   # observed if l >= k, otherwise 0
            Ak = np.linalg.matrix_power(A, k0)
            yk = (Ck @ Ak @ xt[:, t])  # \hat{y}_{t+k|t} = C_{t+k|t} A^k x_{t|t}
            Rx_k = A @ Rx_k @ A.T + Re  # R_{t+k+1|t}^{x,x} = A R_{t+k|t}^{x,x} A^T + Re"""
        # Predict all k input values from the same origin t.

        y_work = np.r_[y[:t + 1], np.zeros(k)]
        x_work = np.r_[x[:t + 1], xhatk]
        e_work = np.r_[h_et[:t + 1], np.zeros(k)]

        for k0 in range(1, k + 1):
            s = t + k0
            Ck = np.r_[
                -y_work[s - lagA],
                x_work[s - lagB],
                e_work[s - lagC],
            ]
            y_work[s] = Ck @ xt[:, t]  # A is the identity in your code.

        yhat_t1[t + k] = y_work[t + k]
        
            

    
    def examine_tested_params():
        KA0 = KA.copy()
        KB0 = KB.copy()
        KC0 = KC.copy()

        plotWithConf(np.arange(N), xt.T, xStd.T, trueParams)
        plt.axvline(x=startInd-1, color='red', linestyle=':', linewidth=1)
        plt.xlim([startInd-1, N-1])
        plt.ylim([-1.5, 1.5])
        plt.title(f'Estimated parameters, with Re = {Re[0,0]:.6f} and Rw = {Rw:.3f}')
        plt.xlabel('Time')
        plt.show()

        print('The final values of the Kalman estimated parameters are:')
        for k0 in range(len(trueParams)):
            print(f'  True value: {trueParams[k0]:5.2f}, estimated value: {xt[k0, -k-1]:5.2f} (+/- {xStd[k0, -1]:5.4f}).')
        print()

    examine_tested_params()
    testDataInd = np.arange(startInd, N)

    plt.figure(figsize=(10, 6))
    plt.plot(y[testDataInd], label='Realisation')
    plt.plot(yhat_t1[testDataInd], label='Kalman estimate (with predicted input)')
    plt.plot(yhatP[testDataInd], label='Polynomial estimate')
    plt.title('One-step prediction of the validation data')
    plt.xlabel('Time')
    plt.legend(loc='lower left')
    plt.show()


KalmanARMA(
    y=waterflow_model,
    x=temp_model,
    input_A=TEMP_A,
    input_C=TEMP_C,
    foundModel_B=B11,
    foundModel_A2=A21,
    foundModel_C=C11,
    foundModel_A1=A11,
    k=1,
    val_start=model_start
)
