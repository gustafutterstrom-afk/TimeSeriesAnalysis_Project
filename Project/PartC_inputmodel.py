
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

model_start =  0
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
    

    A = np.eye(noPar)
    Rw = np.std(y) * 1e-2
    Re = 1e-9 * np.eye(noPar)
    Rx_t1 = 1e-4 * np.eye(noPar)

    h_et = np.zeros(N)
    yhat = np.full(N,np.nan)
    yhatk = np.full(N, np.nan)

    startInd = max(lagA.max(initial=0),
                   lagC.max(initial=0)) + 1
    #xt[:, startInd] = theta0[:,None]
    xt[:, :startInd] = theta0[:, None]

    for t in range(startInd, N):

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

        # k-step prediction made at time t, stored at the time it predicts
        if t + k < N:
            y_work = np.r_[y[:t+1], np.zeros(k)]
            e_work = np.r_[h_et[:t+1], np.zeros(k)]
            theta_t = xt[:, t].copy()
            for k0 in range(1, k+1):
                s = t + k0
                Ck = np.r_[-y_work[s-lagA], e_work[s-lagC]]
                y_work[s] = Ck @ theta_t
            yhatk[t+k] = y_work[t+k]

    return yhat, yhatk, xt, startInd, trueParams, xStd,k
 


k=15
yhat_temp, yhatk_temp, xt_temp, startInd_temp, trueParams_temp,xStd_temp,k=KalmanARMA(y=val_temp1,A=TEMP_A,C=TEMP_C, k=k)
yhat_temp2, yhatk_temp2, xt_temp2, startInd_temp2, trueParams_temp2,xStd_temp2,k=KalmanARMA(y=val_temp2,A=TEMP_A,C=TEMP_C, k=k)
yhat_nbd, yhatk_nbd, xt_nbd, startInd_nbd, trueParams_nbd,xStd_nbd,k=KalmanARMA(y=val_nbd1,A=NBD_A,C=NBD_C, k=k)
yhat_nbd2, yhatk_nbd2, xt_nbd2, startInd_nbd2, trueParams_nbd2,xStd_nbd2,k=KalmanARMA(y=val_nbd2,A=NBD_A,C=NBD_C, k=k)



def Kalman_plot(valset, valstart, yhat, yhatk, xt, xStd,
                trueParams, startInd, k, title=None):

    N = len(valset)
    originalInd = np.arange(N)
    # Plot estimated parameters
    plt.figure(figsize=(12, 6))

    plotWithConf(originalInd,xt[:].T,1.96 * xStd[:].T,trueParams)
    plt.axvline(x=valstart,color='red',linestyle=':',linewidth=1.5,label='Validation starts' )

    plt.title('Estimated ARMA parameters with confidence intervals')
    plt.xlabel('Original dataset index')
    plt.ylabel('Parameter value')
    plt.legend()
    plt.show()


    plt.figure(figsize=(12, 6))
    plt.plot(originalInd,valset,label='Actual',color='green')
    plt.plot(originalInd,yhat,label='One-step prediction')
    plt.plot(originalInd,yhatk,label=f'ARMA {k}-step prediction',linestyle='--')
    plt.axvline(x=valstart,color='red',linestyle=':',linewidth=1.5,label='Validation starts')
    plt.title('ARMA predictions vs actual values')
    plt.xlabel('Original dataset index')
    plt.ylabel(title if title is not None else 'Value')
    plt.legend()
    plt.show()

Kalman_plot(
    val_temp1,
    val1_start,
    yhat_temp,
    yhatk_temp,
    xt_temp,
    xStd_temp,
    trueParams_temp,
    startInd_temp,
    k,
    title="Temp"
)#Kalman_plot(val_nbd1,val1_start,yhat_nbd,yhatk_nbd, xt_nbd, xStd_nbd, trueParams_nbd, startInd_nbd, title= "nbd")


Kalman_plot(
    val_temp2,
    val2_start,
    yhat_temp2,
    yhatk_temp2,
    xt_temp2,
    xStd_temp2,
    trueParams_temp2,
    startInd_temp2,
    k,
    title="Temp2"
)#Kalman_plot(val_nbd1,val1_start,yhat_nbd,yhatk_nbd, xt_nbd, xStd_nbd, trueParams_nbd, startInd_nbd, title= "nbd")


Kalman_plot(
    val_nbd1,
    val1_start,
    yhat_nbd,
    yhatk_nbd,
    xt_nbd,
    xStd_nbd,
    trueParams_nbd,
    startInd_nbd,
    k,
    title="NBD"
)


Kalman_plot(
    val_nbd2,
    val2_start,
    yhat_nbd2,
    yhatk_nbd2,
    xt_nbd2,
    xStd_nbd2,
    trueParams_nbd2,
    startInd_nbd2,
    k,
    title="NBD"
)

