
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
model_start = 0  # 365
model_end = 1820-365
val1_start = 1820
val1_end = 1880
val2_start = 1940
val2_end = 2000

# Load data from projectData26.mat
dates, waterflowData, tempData, nbdData = load_data()
#waterflowData = np.log(waterflowData)
nbdData = nbdData.copy()
nbdData[nbdData == -1] = 0

temp_mean = np.mean(tempData[model_start:model_end])
nbd_mean = np.mean(nbdData[model_start:model_end])
waterflow_mean = np.mean(waterflowData[model_start:model_end])

waterflow_model = datasplit(waterflowData, start=model_start, end=model_end, mean_value=waterflow_mean)
val_wf1 = datasplit(waterflowData, start=model_start, end=val1_end, mean_value=waterflow_mean)
val_wf2 = datasplit(waterflowData, start=model_start, end=val2_end, mean_value=waterflow_mean)

temp_model = datasplit(tempData, start=model_start, end=model_end, mean_value=temp_mean)
val_temp1 = datasplit(tempData, start=model_start, end=val1_end, mean_value=temp_mean)
val_temp2 = datasplit(tempData, start=model_start, end=val2_end, mean_value=temp_mean)

nbd_model = datasplit(nbdData, start=model_start, end=model_end, mean_value=nbd_mean)
val_nbd1 = datasplit(nbdData, start=model_start, end=val1_end, mean_value=nbd_mean)
val_nbd2 = datasplit(nbdData, start=model_start, end=val2_end, mean_value=nbd_mean)

TEMP_MODEL_PATH = Path(__file__).resolve().with_name("temperature_model.npz")
NBD_MODEL_PATH = Path(__file__).resolve().with_name("nbd_model.npz")
BJ_MODEL_DUAL_INPUT = Path(__file__).resolve().with_name("BJ_model_dual_input.npz")

with np.load(TEMP_MODEL_PATH) as fitted:
    TEMP_A = np.asarray(fitted["A_star"], dtype=float).ravel()
    TEMP_C = np.asarray(fitted["C"], dtype=float).ravel()
    TEMP_MEAN = np.asarray(fitted["mean"], dtype=float).ravel()

with np.load(NBD_MODEL_PATH) as fitted:
    NBD_A = np.asarray(fitted["A"], dtype=float).ravel()
    NBD_C = np.asarray(fitted["C"], dtype=float).ravel()

with np.load(BJ_MODEL_DUAL_INPUT) as fitted:
    B1 = np.asarray(fitted["B1"], dtype=float).ravel()
    B2 = np.asarray(fitted["B2"], dtype=float).ravel()
    F1 = np.asarray(fitted["F1"], dtype=float).ravel()
    F2 = np.asarray(fitted["F2"], dtype=float).ravel()
    C = np.asarray(fitted["C"], dtype=float).ravel()
    D = np.asarray(fitted["D"], dtype=float).ravel()
    etilde2 = np.asarray(fitted["errortilde"], dtype=float).ravel()

# ================ NO CHANGES ABOVE THIS LINE ========================

def KalmanDualBJ(y, x1, x2, 
               input_1_A, input_1_C, 
               input_2_A, input_2_C,
               foundModel_B1, foundModel_B2, foundModel_F1, foundModel_F2, foundModel_C,foundModel_D,  k, val_start):

    temp_offset = 0 #TEMP_MEAN - temp_mean
    N = len(y)
    #Input pred 1
    Fx1, Gx1 = polydiv(input_1_C, input_1_A, k)
    xhatk_1 = signal.lfilter(Gx1, input_1_C, x1) - temp_offset
    e1 = signal.lfilter(input_1_A, input_1_C, x1 - temp_offset)
    
    #Input pred 2
    Fx1, Gx2 = polydiv(input_2_C, input_2_A, k)
    xhatk_2 = signal.lfilter(Gx2, input_2_C, x2)
    e2 = signal.lfilter(input_2_A, input_2_C, x2)

    KA = np.convolve(np.convolve(foundModel_D, foundModel_F1), foundModel_F2)
    KB = np.convolve(np.convolve(foundModel_D, foundModel_B1), foundModel_F2)
    KC = np.convolve(np.convolve(foundModel_F1, foundModel_F2), foundModel_C)
    KD = np.convolve(np.convolve(foundModel_D, foundModel_B2), foundModel_F1)

    Fy, Gy = polydiv(KC, KA, k)
    Fh1, Gh1 = polydiv(np.convolve(Fy, KB), KC, k)
    Fh2, Gh2 = polydiv(np.convolve(Fy, KD), KC, k)

    yhatP = (signal.lfilter(Fh1, 1, xhatk_1) + signal.lfilter(Gh1, KC, x1) +
         signal.lfilter(Fh2, 1, xhatk_2) + signal.lfilter(Gh2, KC, x2) +
         signal.lfilter(Gy, KC, y))
    eP = y[val_start:] - yhatP[val_start:]

    lagA = np.flatnonzero(KA[1:] != 0) + 1      # lags of the free a-coefficients
    lagB = np.flatnonzero(KB != 0)              # lags of the free b-coefficients (incl. lag 0)
    lagC = np.flatnonzero(KC[1:] != 0) + 1      # lags of the free c-coefficients
    lagD = np.flatnonzero(KD != 0)      # lags of the free d-coefficients

    noPar  = len(lagA) + len(lagB) + len(lagC) + len(lagD)
    theta0 = np.r_[KA[lagA], KB[lagB], KD[lagD], KC[lagC]]
    trueParams = theta0.copy()

    xt = np.zeros((noPar, N))
    #xt[:, 1] = theta0
    

    A = np.eye(noPar)
    Rw = np.std(eP)
    Re = 1e-6 * np.eye(noPar)
    Rx_t1 = 1e-4 * np.eye(noPar)
    Rx_k = Rx_t1.copy()
    h_et = np.zeros(N)
    yhat_t = np.zeros(N)
    yhat_t1 = np.zeros(N)
    xStd = np.zeros((noPar, N))
    startInd = max(lagA.max(initial=0), lagB.max(initial=0), lagC.max(initial=0), lagD.max(initial=0)) + 1

    xt[:, startInd - 1] = theta0
    

    for t in range(startInd, N-k):
        x_t1 = A @ xt[:, t-1]

        C = np.r_[[-y[t-l] for l in lagA],
          [ x1[t-l] for l in lagB],
          [ x2[t-l] for l in lagD],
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
        # Predict all k input values from the same origin t.
        x1_future = signal.lfilter(
            input_1_C, input_1_A, np.r_[e1[:t + 1], np.zeros(k)]
        )[-k:] + temp_offset

        x2_future = signal.lfilter(
            input_2_C, input_2_A, np.r_[e2[:t + 1], np.zeros(k)]
        )[-k:]

        y_work = np.r_[y[:t + 1], np.zeros(k)]
        x1_work = np.r_[x1[:t + 1], x1_future]
        x2_work = np.r_[x2[:t + 1], x2_future]
        e_work = np.r_[h_et[:t + 1], np.zeros(k)]

        for k0 in range(1, k + 1):
            s = t + k0
            Ck = np.r_[
                -y_work[s - lagA],
                x1_work[s - lagB],
                x2_work[s - lagD],
                e_work[s - lagC],
            ]
            y_work[s] = Ck @ xt[:, t]  # A is the identity in your code.

        yhat_t1[t + k] = y_work[t + k]
        
    def examine_tested_params():

        plotWithConf(np.arange(N), xt.T, xStd.T, trueParams)
        plt.xlim([0, N-1])
        plt.ylim([-1.5, 1.5])
        plt.title(f'Estimated parameters, with Re = {Re[0,0]:.6f} and Rw = {Rw:.3f}')
        plt.xlabel('Time')
        plt.show()

        print('The final values of the Kalman estimated parameters are:')
        for k0 in range(len(trueParams)):
            print(f'  True value: {trueParams[k0]:5.2f}, estimated value: {xt[k0, -k-1]:5.2f} (+/- {xStd[k0, -k-1]:5.4f}).')
        print()

    examine_tested_params()
    testDataInd = np.arange(startInd, N)

    plt.figure(figsize=(10, 6))
    plt.axvline(x=val1_start, color='red', linestyle=':', linewidth=1)
    #plt.xlim(200,-1)
    plt.plot(y[testDataInd], label='Realisation')
    plt.plot(yhat_t1[testDataInd], label='Kalman estimate (with predicted input)')
    plt.plot(yhatP[testDataInd], label='Polynomial estimate')
    plt.title('One-step prediction of the validation data')
    plt.xlabel('Time')
    plt.legend(loc='lower left')
    plt.show()

    varY = np.var(y[testDataInd])
    eK = y[testDataInd] - yhat_t[testDataInd]  # One-step prediction with known input
    eK1 = y[testDataInd] - yhat_t1[testDataInd]  # One-step prediction with predicted input

    plotACFnPACF(eP, 40, titleStr='One-step prediction using the polynomial estimate')
    plotACFnPACF(eK1, 40, titleStr='One-step prediction using the Kalman filter with predicted input')
    #plotACFnPACF(ehatN, 40, titleStr='One-step prediction using the naive filter')
    print('Validation data:')
    print(f'  Estimated variance: {np.var(y[startInd:]):7.2f}\n')

    print('The polynomial estimate:')
    print(f'  Estimated variance: {np.var(eP):7.2f}')
    print(f'  Explained variance:   {(1-np.var(eP)/varY)*100:3.2f}%\n')

    print('The Kalman estimate at t (with known input):')
    print(f'  Estimated variance: {np.var(eK):7.2f}')
    print(f'  Explained variance:   {(1-np.var(eK)/varY)*100:3.2f}%\n')

    print('The Kalman estimate at t+1 (predicting the input):')
    print(f'  Estimated variance: {np.var(eK1):7.2f}')
    print(f'  Explained variance:   {(1-np.var(eK1)/varY)*100:3.2f}%\n')

KalmanDualBJ(
    y=val_wf1,
    x1=val_temp1,
    x2=val_nbd1,
    input_1_A=TEMP_A,
    input_1_C=TEMP_C,
    input_2_A=NBD_A,
    input_2_C=NBD_C,
    foundModel_B1=B1,
    foundModel_B2=B2,
    foundModel_F1=F1,
    foundModel_F2=F2,
    foundModel_C=C,
    foundModel_D=D,
    k=1,
    val_start=val1_start
)
