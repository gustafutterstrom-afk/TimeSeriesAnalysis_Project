# Import necessary libraries

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import sys
import os
import importlib
import scipy.io
import sys
import pandas as pd
import matplotlib.dates as mdates
from pathlib import Path

PLOT = True  # True to show plots, False to hide them

import matplotlib

if not PLOT:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

if not PLOT:
    def disabled_show(*args, **kwargs):
        plt.close("all")

    plt.show = disabled_show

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

from tsa_lth.analysis import plotACFnPACF, normplot, xcorr, pzmap, kovarians, box_cox, tacf, acf, naive_pred
from tsa_lth.modelling import estimateARMA, polydiv, PEM, MultiInputPEM, estimateBJ
from tsa_lth.tests import whiteness_test, check_if_normal, test_mean, check_stationarity
from tools import simulate_data, cross_corr_plot, my_filter, compute_ccf, predict, load_data, plot_data, datasplit

##===== Data-split=============
model_start = 0
model_end = 1757
val1_start =1757
val1_end = val1_start+61
val2_start = val1_start+181
val2_end = val2_start+61

TEMP_MODEL_PATH = Path(__file__).resolve().with_name("temperature_model.npz")

with np.load(TEMP_MODEL_PATH) as fitted:
    TEMP_A = np.asarray(fitted["A_star"], dtype=float).ravel()
    TEMP_C = np.asarray(fitted["C"], dtype=float).ravel()

NBD_MODEL_PATH = Path(__file__).resolve().with_name("nbd_model.npz")

with np.load(NBD_MODEL_PATH) as fitted:
    NBD_A = np.asarray(fitted["A"], dtype=float).ravel()
    NBD_C = np.asarray(fitted["C"], dtype=float).ravel()

poly_path_temp_model1 = Path(__file__).resolve().with_name("tempBJ_model_input1.npz")
poly_path_temp_model2 = Path(__file__).resolve().with_name("tempBJ_model_input2.npz")

with np.load(poly_path_temp_model1) as fitted:
    B11 = np.asarray(fitted["B11"], dtype=float).ravel()
    A21 = np.asarray(fitted["A21"], dtype=float).ravel()

with np.load(poly_path_temp_model2) as fitted:
    B12 = np.asarray(fitted["B11"], dtype=float).ravel()
    A22 = np.asarray(fitted["A21"], dtype=float).ravel()
    etilde2 = np.asarray(fitted["errortilde"], dtype=float).ravel()


#Load data from projectData26.mat
dates, waterflowData, tempData, nbdData = load_data()  # Load the data into global variables: waterflowData, tempData, nbdData, dates
nbdData = nbdData.copy()
nbdData[nbdData == -1] = 0
waterflowData = np.log(waterflowData)

# ================ NO CHANGES ABOVE THIS LINE ========================

################## Cross-correlation####################
#cross_corr_plot(tempData, waterflowData, max_lag=100, dataname1="TempData", dataname2="WaterflowData")
#cross_corr_plot(nbdData, waterflowData, max_lag=100, dataname1="NBDData", dataname2="WaterflowData")

temp_mean = np.mean(tempData[model_start:model_end])
waterflow_mean = np.mean(waterflowData[model_start:model_end])
nbd_mean = np.mean(nbdData[model_start:model_end])

waterflow_model = datasplit(waterflowData,start= model_start, end = model_end, mean_value=waterflow_mean)
val_wf1 = datasplit(waterflowData,start= model_start, end = val1_end, mean_value=waterflow_mean)
val_wf2 = datasplit(waterflowData,start = model_start, end = val2_end, mean_value=waterflow_mean)

temp_model = datasplit(tempData,start= model_start, end = model_end, mean_value=temp_mean)
val_temp1 = datasplit(tempData,start= model_start, end = val1_end, mean_value=temp_mean)
val_temp2 = datasplit(tempData,start= model_start, end = val2_end, mean_value=temp_mean)

nbd_model = datasplit(nbdData,start= model_start, end = model_end, mean_value=nbd_mean)
val_nbd1 = datasplit(nbdData,start= model_start, end = val1_end, mean_value=nbd_mean)
val_nbd2 = datasplit(nbdData,start= model_start, end = val2_end, mean_value=nbd_mean)

B = [B11, B12] #
B_free1 = (np.asarray(B11) != 0).tolist()
B_free2 = (np.asarray(B12) != 0).tolist()
A2 = [A21, A22] #
A_free21=(np.asarray(A21) != 0).tolist()
A_free22=(np.asarray(A22) != 0).tolist()
#A1 = [1,1,0,0,0,0,0,0,0,0,0,0,1]#+[0]*353+[1]
#C1 = [1,0,1]
A1 = [1,1,1,0,0,1,0,0,0,0,0,0,1]#+[0]*353+[1]
C1 = [1,0,1]

x_multi = np.column_stack([temp_model, nbd_model])

model = MultiInputPEM(y=waterflow_model, x=x_multi, A=1, B=B, F=A2, C=C1, D=A1, nk=[0, 0])
model.set_free_params(
    B_free=[B_free1,B_free2],
    F_free=[A_free21,A_free22],
    D_free=[False, True, True, False, False,True, False, False,False, False,False, False,True],
    C_free=[False, False, True]
    
)

foundModel = model.fit(method='LS', verbose=0)
foundModel.summary()

# Estimated parameters
theta = foundModel.params

# Parameter standard errors
std_errors = foundModel.std_errors

# Observation noise variance
Rw = np.var(foundModel.resid)

# Full parameter covariance matrix
Rx_t1 = Rw * foundModel.cov_matrix

print("Parameters:", theta)
print("Standard errors:", std_errors)
print("Covariance matrix:\n", Rx_t1)
print("Covariance shape:", Rx_t1.shape)
print("Rw:", Rw)
pzmap(a = foundModel.A, b=foundModel.C,return_val=True)

etilde_final = foundModel.resid #samma som etilde i labben, kollade igår
acf_e, pacf_e=plotACFnPACF(etilde_final,noLags=400, return_val=True, includeZeroLag= False)
print ("acf")
check_if_normal(acf_e[1:], which_test='J')
print("pacf")
check_if_normal(pacf_e[1:], which_test='J')
whiteness_test(etilde_final, alpha=0.05)


k = 1
# Form the BJ prediction polynomials.
KA = np.convolve(np.convolve(foundModel.D, foundModel.F[0]), foundModel.F[1])
KB = np.convolve(np.convolve(foundModel.D, foundModel.B[0]), foundModel.F[1])
KC = np.convolve(np.convolve(foundModel.F[0], foundModel.F[1]), foundModel.C)
KD = np.convolve(np.convolve(foundModel.D, foundModel.B[1]), foundModel.F[0])

Fy, Gy = polydiv(KC, KA, k)
Fh1, Gh1 = polydiv(np.convolve(Fy, KB), KC, k)
Fh2, Gh2 = polydiv(np.convolve(Fy, KD), KC, k)

# Predict the input signals.
Fx1, Gx1 = polydiv(TEMP_C, TEMP_A, k)
xhatk1 = signal.lfilter(Gx1, TEMP_C, val_temp1)
#xhatk1 = xhatk1 + temp_mean

Fx2, Gx2 = polydiv(NBD_C, NBD_A, k)
xhatk2 = signal.lfilter(Gx2, NBD_C, val_nbd1)


    # Form the predicted output signal using the predicted input signals.
yhatk = (signal.lfilter(Fh1, 1, xhatk1) + signal.lfilter(Gh1, KC, val_temp1) +
        signal.lfilter(Fh2, 1, xhatk2) + signal.lfilter(Gh2, KC, val_nbd1) +
        signal.lfilter(Gy, KC, val_wf1))

# Plot the resulting predictions
fig, axes = plt.subplots(2, 1, figsize=(10, 6))

axes[0].plot(val_temp1 + temp_mean, label='x_1(t)')
axes[0].plot(xhatk1+temp_mean, label='Predicted data')
axes[0].axvline(x=val1_start, color='red', linestyle=':', label='Prediction starts')
axes[0].set_xlim([100, val1_end+10])
axes[0].set_title(f'{k}-step predictions of x_1(t)')
axes[0].legend(loc='upper left')

axes[1].plot(val_nbd1+nbd_mean, label='x_2(t)')
axes[1].plot(xhatk2, label='Predicted data')
axes[1].axvline(x=val1_start, color='red', linestyle=':', label='Prediction starts')
axes[0].set_xlim([100, val1_end+10])
axes[1].set_title(f'{k}-step predictions of x_2(t)')
axes[1].legend(loc='upper left')

plt.tight_layout()
plt.show()
plt.figure(figsize=(10, 4))
plt.plot(val_wf1+waterflow_mean, label='y(t)')
plt.plot(yhatk+waterflow_mean, label='Predicted data')
plt.axvline(x=val1_start, color='red', linestyle=':', label='Prediction starts')
#plt.axvline(x=pstart, color='red', linestyle=':', label='Prediction starts')
#plt.xlim([800, N-100])
plt.title(f'{k}-step predictions of y(t)')
plt.legend(loc='upper left')
plt.show()


def evalute (valset_wf,valset_temp,valset_nbd, valset_start, valset_end):
    for k in (1,15,30):
        print(f'Prediction k={k}')

        Fy, Gy = polydiv(KC, KA, k)
        Fh1, Gh1 = polydiv(np.convolve(Fy, KB), KC, k)
        Fh2, Gh2 = polydiv(np.convolve(Fy, KD), KC, k)

        # Predict the input signals.
        Fx1, Gx1 = polydiv(TEMP_C, TEMP_A, k)
        xhatk1 = signal.lfilter(Gx1, TEMP_C, valset_temp)

        Fx2, Gx2 = polydiv(NBD_C, NBD_A, k)
        xhatk2 = signal.lfilter(Gx2, NBD_C, valset_nbd)


            # Form the predicted output signal using the predicted input signals.
        yhatk = (signal.lfilter(Fh1, 1, xhatk1) + signal.lfilter(Gh1, KC, valset_temp) +
        signal.lfilter(Fh2, 1, xhatk2) + signal.lfilter(Gh2, KC, valset_nbd) +
        signal.lfilter(Gy, KC, valset_wf))

        res = (valset_wf-yhatk)

        # CHANGED: split is computed first, and res_val / y_val are cut with it
        cut = len(valset_wf) - len(valset_wf)                  # samples removed by predict()
        split = (valset_start - model_start) - cut     # index in y where validation starts
        N_val = valset_end - valset_start                # 60 samples
        res_val = res[split:split + N_val]
        y_val   = valset_wf[split:split + N_val]
        assert len(res_val) == N_val                 # ADDED: sanity check

        test_ind = np.arange(model_start + cut, model_start + cut + len(valset_wf))
        ynaive, var_naive,  e_naive  = naive_pred(waterflowData, test_ind, k)# Last observed value!

        print(f'  mean of res: {np.mean(res_val):.3f} expected=0')

        # Q2: theoretical vs estimated variance
    
        print(f' residual estimated var: {np.var(res_val):.3f}')
        print(f'  The variance of the validations data is    {np.var(y_val):7.2f}')
        print(f'  The model explains {100*(1-np.var(res_val, ddof=0)/np.var(y_val, ddof=0)):.1f}% of the variance.')

        # Q3: 95% confidence intervals
        c_true = 1.96 * np.sqrt(np.var(res_val))           # from the data
        c_true_low = np.mean(res_val) - c_true
        c_true_high = np.mean(res_val) + c_true
        print(f'  estimated   95% CI: [{c_true_low:.3f}, {c_true_high:.3f}]')


        # Q5: plots
        # ADDED: one date per sample in y (predict() removed the first `cut` samples)
        t = dates[model_start + cut : model_start + cut + len(valset_wf)]

        fig, ax = plt.subplots(2, 1, figsize=(14, 7))
        ax[0].plot(t, valset_wf + waterflow_mean, label='Waterflow')
        ax[0].plot(t, yhatk + waterflow_mean, label=f'{k}-step prediction')
        ax[0].plot(t, ynaive, label=f'{k}-step naive prediction')
        ax[0].axvline(x=t[split], color='red', linestyle=':', label='Prediction starts')
        ax[0].set_ylabel('Waterflow'); ax[0].legend(); ax[0].grid(True)
        ax[1].plot(t, res, label='prediction error')
        ax[1].axvline(x=t[split], color='red', linestyle=':')
        ax[1].set_ylabel('Error'); ax[1].legend(); ax[1].grid(True)
        for a in ax:                                                 # ADDED: year ticks
            a.xaxis.set_major_locator(mdates.YearLocator())
            a.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
            a.xaxis.set_minor_locator(mdates.MonthLocator())
        plt.tight_layout()
        plt.show()

        # ADDED: normality of the validation errors (the CI assumes this)
        print("normala residulaer, tror inte jag ska kolla på detta?: ")
        normplot(res_val, titleStr="Residualer normala?") 
        check_if_normal(res_val, which_test='J')

        if k ==1:
            print("whitness test for resdiduals, bara för K=1")
            acf_est = acf(res_val)
            check_if_normal(acf_est[1:],which_test='J')
            normplot(acf_est[1:], titleStr="acf coeff normala")
            whiteness_test(res_val)

        # CHANGED: res_val instead of res, so training errors are not mixed in
        lags, r = compute_ccf(res_val, res_val, maxlag=k + 10)
        plt.figure(figsize=(14, 3))

        plt.stem(lags, r)
        plt.axvline(k - 1, color='r', ls='--'); plt.axvline(-(k - 1), color='r', ls='--')
        plt.axvline(N_val // 4, color='gray', ls='-.', label=f'N/4 = {N_val//4}')
        plt.axvline(-(N_val // 4), color='gray', ls='-.')

        # ADDED: significance bounds
        plt.axhline(1.96/np.sqrt(len(res_val)), color='g', ls=':')
        plt.axhline(-1.96/np.sqrt(len(res_val)), color='g', ls=':')
        plt.title(f'ACF of prediction error, k={k} (should be ~0 beyond lag {k-1})')
        plt.legend(),
        plt.grid(True); plt.show()  
        plt.close(fig)
        
        if k==1 or k==15: # beacuse we do not have enhgu lags o.w since just 60
            print("Testet nedan är ett komplement till min ccf plot")
            acf_est = acf(res_val, k + 20)            # needs `acf` imported, see below
            check_if_normal(acf_est[k:], which_test='D')
            normplot(acf_est[k:], titleStr='ACF coeff normala')
        
        ### ========Model vs naive, validation window only =========
        v = slice(split, split + N_val)
        y_true    = waterflowData[valset_start:valset_end] + waterflow_mean              # validation data, original domain
        ynaive_v  = ynaive[v]

        # sanity check, should print True
        print(f'  alignment check: {np.allclose(ynaive_v, tempData[valset_start - k : valset_end - k])}')

        e_model  = res_val                   # y - y_hat (the mean cancels)
        e_naive_v  = y_true - ynaive_v

        var_y = np.var(y_val)                # variance of the validation data (same as np.var(y_true))

        # variance of the errors (as in your original prints)
        v_model, v_naive = np.var(e_model), np.var(e_naive_v)
        # MSE, as the project defines it (does not subtract the mean error)
        m_model, m_naive = np.mean(e_model**2), np.mean(e_naive_v**2)

        print(f'  var of errors   model: {v_model:.4f} | naive: {v_naive:.4f}')
        print(f'  NMSE            model: {m_model/var_y:.3f} | naive: {m_naive/var_y:.3f}')
        print(f'  ratio model/naive: {m_model/m_naive:.2f} ')
        print(f'  The model explains          {100*(1 - m_model/var_y):6.1f}% of the variance.')
        print(f'  The naive explains          {100*(1 - m_naive/var_y):6.1f}%')

#evalute(val_wf1, val_temp1,val_nbd1, val1_start, val1_end)
#evalute(val_wf2,val_temp2,val_nbd2, val2_start, val2_end)

np.savez(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "BJ_model_dual_input.npz"),
    errortilde=etilde2,
    B1 = foundModel.B[0],
    B2 = foundModel.B[1],
    F1 = foundModel.F[0],
    F2 = foundModel.F[1],
    C = foundModel.C,
    D = foundModel.D,
)

def print_bj_dictionary(fitted_model, y_mean, x1_mean, x2_mean):
    model = {
        "B1": np.asarray(fitted_model.B[0]).ravel().tolist(),
        "B2": np.asarray(fitted_model.B[1]).ravel().tolist(),
        "F1": np.asarray(fitted_model.F[0]).ravel().tolist(),
        "F2": np.asarray(fitted_model.F[1]).ravel().tolist(),
        "C": np.asarray(fitted_model.C).ravel().tolist(),
        "D": np.asarray(fitted_model.D).ravel().tolist(),
        "y_mean": float(y_mean),
        "x1_mean": float(x1_mean),
        "x2_mean": float(x2_mean),
        "Rx_t1": np.asarray(Rx_t1).tolist(),
        "Rw": float(Rw)
        
    }

    print("BJmodel = {")
    for name, value in model.items():
        print(f"    {name!r}: {value!r},")
    print("}")

print_bj_dictionary(
    foundModel,
    waterflow_mean,
    temp_mean,
    nbd_mean,
)