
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

model_start =  365
model_end = 1757
val1_start = 1757
val1_end = val1_start+61
val2_start = val1_start+182
val2_end = val2_start+61

# Load data from projectData26.mat
dates, waterflowData, tempData, nbdData = load_data()

# ================ NO CHANGES ABOVE THIS LINE ========================

temp_mean = np.mean(tempData[model_start:model_end])
waterflow_mean = np.mean(waterflowData[model_start:model_end])
nbdData = nbdData.copy()
nbdData[nbdData == -1] = 0
nbd_mean=0

waterflow_model = datasplit(waterflowData, start=model_start, end=model_end, mean_value=waterflow_mean)
val_wf1 = datasplit(waterflowData, start=model_start, end=val1_end, mean_value=waterflow_mean)
val_wf2 = datasplit(waterflowData, start=model_start, end=val2_end, mean_value=waterflow_mean)

temp_model = datasplit(tempData, start=model_start, end=model_end, mean_value=temp_mean)
val_temp1 = datasplit(tempData, start=model_start, end=val1_end, mean_value=temp_mean)
val_temp2 = datasplit(tempData, start=model_start, end=val2_end, mean_value=temp_mean)

nbd_model = datasplit(nbdData,start= model_start, end = model_end, mean_value=nbd_mean)
val_nbd1 = datasplit(nbdData,start= model_start, end = val1_end, mean_value=nbd_mean)
val_nbd2 = datasplit(nbdData,start= model_start, end = val2_end, mean_value=nbd_mean)


NBD_MODEL_PATH = Path(__file__).resolve().with_name("nbd_model.npz")
TEMP_MODEL_PATH = Path(__file__).resolve().with_name("temperature_model.npz")
poly_path_temp_model = Path(__file__).resolve().with_name("tempBJ_model_input1.npz")

with np.load(TEMP_MODEL_PATH) as fitted:
    TEMP_A = np.asarray(fitted["A_star"], dtype=float).ravel()
    TEMP_C = np.asarray(fitted["C"], dtype=float).ravel()

with np.load(NBD_MODEL_PATH) as fitted:
    NBD_A = np.asarray(fitted["A"], dtype=float).ravel()
    NBD_C = np.asarray(fitted["C"], dtype=float).ravel()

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

def KalmanARMA(y, A, C, k):

    N = len(y)

    KA = A
    KC = C

    lagA = np.flatnonzero(KA[1:] != 0) + 1
    lagC = np.flatnonzero(KC[1:] != 0) + 1

    noPar = len(lagA) + len(lagC)
    theta0 = np.r_[KA[lagA], KC[lagC]]
    trueParams = theta0.copy()
    xStd = np.zeros((noPar, N))
    xt = np.zeros((noPar, N))
    xt[:, 0] = theta0

    A = np.eye(noPar)
    Rw = np.var(y) * 1e-4
    Re = 1e-9 * np.eye(noPar)
    Rx_t1 = 1e-4 * np.eye(noPar)

    h_et = np.zeros(N)
    yhat = np.zeros(N)
    yhatk = np.full(N, np.nan)

    startInd = max(lagA.max(initial=0),
                   lagC.max(initial=0)) + 1

    for t in range(startInd, N-k):

        x_t1 = A @ xt[:, t-1]

        C = np.r_[
            -y[t-lagA],
            h_et[t-lagC]
        ]

        yhat[t] = C @ x_t1

        Ry = C @ Rx_t1 @ C.T + Rw
        Kt = Rx_t1 @ C.T / Ry

        h_et[t] = y[t] - yhat[t]

        xt[:, t] = x_t1 + Kt * h_et[t]

        Rx_t = Rx_t1 - np.outer(Kt, Kt) * Ry
        Rx_t1 = A @ Rx_t @ A.T + Re
        xStd[:, t] = np.sqrt(np.diag(Rx_t))

    #########################

    y_work = np.r_[y[:t+1], np.zeros(k)]
    e_work = np.r_[h_et[:t+1], np.zeros(k)]
    theta_t = xt[:, t].copy()
    for k0 in range(1, k+1):
        s = t + k0

        Ck = np.r_[
            -y_work[s-lagA],
            e_work[s-lagC]
        ]

        #y_work[s] = Ck @ xt[:, t]
        y_work[s] = Ck @ theta_t

    yhatk[t+k] = y_work[t+k]

    return yhat, yhatk, xt, startInd, trueParams,xStd

    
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
    plt.plot(yhat[testDataInd], label='Kalman estimate (with predicted input)')
    plt.title('One-step prediction of the validation data')
    plt.xlabel('Time')
    plt.legend(loc='lower left')
    plt.show()

k=15
yhat_temp, yhatk_temp, xt_temp, startInd_temp, trueParams_temp,xStd_temp=KalmanARMA(y=val_temp1,A=TEMP_A,C=TEMP_C, k=k)
yhat_nbd, yhatk_nbd, xt_nbd, startInd_nbd, trueParams_nbd,xStd_nbd=KalmanARMA(y=val_nbd1,A=NBD_A,C=NBD_C, k=k)
yhat_nbd2, yhatk_nbd2, xt_nbd2, startInd_nbd2, trueParams_nbd2,xStd_nbd2=KalmanARMA(y=val_nbd2,A=NBD_A,C=NBD_C, k=k)

def Kalman_plot(valset,valstart,yhat,yhatk, xt, xStd, trueParams, startInd, title=None):

    # Plot estimated parameters with confidence intervals
    plt.figure(figsize=(12, 6))
    N = len(valset)
    print(trueParams)
    plotWithConf(np.arange(N), xt.T, 1.96 * xStd.T, trueParams)
    plt.axvline(x=valstart, color='red', linestyle=':', linewidth=1.5,label='Validation starts')
    plt.title('Estimated ARMA parameters with confidence intervals')
    plt.xlabel('Time')
    plt.ylabel('Parameter value')
    plt.legend()
    plt.show()

    # Plot actual values against predictions
    testDataInd = np.arange(startInd, N)

    plt.figure(figsize=(12, 6))
    plt.plot(testDataInd, valset[testDataInd], label='Actual ', color='green')
    plt.plot(testDataInd, yhat[testDataInd], label=f'ARMA {k}-step prediction')
    plt.plot(testDataInd, yhatk[testDataInd],label=f'ARMA {k}-step prediction', linestyle='--')
    plt.axvline(x=valstart, color='red', linestyle=':', linewidth=1.5,label='Estimation starts')
    plt.title('ARMA predictions vs actual values')
    plt.xlabel('Time')
    plt.ylabel(title)
    plt.legend()
    plt.show()



Kalman_plot(val_temp1,val1_start,yhat_temp,yhatk_temp, xt_temp, xStd_temp, trueParams_temp, startInd_temp,title="Temp")
#Kalman_plot(val_nbd1,val1_start,yhat_nbd,yhatk_nbd, xt_nbd, xStd_nbd, trueParams_nbd, startInd_nbd, title= "nbd")

#Kalman_plot(val_nbd2,val2_start,yhat_nbd2,yhatk_nbd2, xt_nbd2, xStd_nbd2, trueParams_nbd2, startInd_nbd2, title= "nbd2")

print(val2_end)