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

PLOT = False  # True to show plots, False to hide them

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
model_start = 365 # 365
model_end = 1820-365
val1_start = 1820-365
val1_end = 1880
val2_start = 1940
val2_end = 2000

TEMP_MODEL_PATH = Path(__file__).resolve().with_name("temperature_model.npz")

with np.load(TEMP_MODEL_PATH) as fitted:
    TEMP_A = np.asarray(fitted["A"], dtype=float).ravel()
    TEMP_C = np.asarray(fitted["C"], dtype=float).ravel()

NBD_MODEL_PATH = Path(__file__).resolve().with_name("nbd_model.npz")

with np.load(NBD_MODEL_PATH) as fitted:
    NBD_A = np.asarray(fitted["A"], dtype=float).ravel()
    NBD_C = np.asarray(fitted["C"], dtype=float).ravel()

#Load data from projectData26.mat
dates, waterflowData, tempData, nbdData = load_data()  # Load the data into global variables: waterflowData, tempData, nbdData, dates


# ================ NO CHANGES ABOVE THIS LINE ========================
################## Cross-correlation####################
#cross_corr_plot(tempData, waterflowData, max_lag=100, dataname1="TempData", dataname2="WaterflowData")
#cross_corr_plot(nbdData, waterflowData, max_lag=100, dataname1="NBDData", dataname2="WaterflowData")

temp_mean = np.mean(tempData[model_start:model_end])
waterflow_mean = np.mean(waterflowData[model_start:model_end])

waterflow_model = datasplit(waterflowData,start= model_start, end = model_end, mean_value=waterflow_mean)
val_wf1 = datasplit(waterflowData,start= model_start, end = val1_end, mean_value=waterflow_mean)
val_wf2 = datasplit(waterflowData,start = model_start, end = val2_end, mean_value=waterflow_mean)

temp_model = datasplit(tempData,start= model_start, end = model_end, mean_value=temp_mean)
val_temp1 = datasplit(tempData,start= model_start, end = val1_end, mean_value=temp_mean)
val_temp2 = datasplit(tempData,start= model_start, end = val2_end, mean_value=temp_mean)

######## Inkluderat för att undersöka hur differentierad tempdata beter sig?
"""temp_model = my_filter(np.array([1]+364*[0]+[-1]), [1], temp_model) 
waterflow_model = waterflow_model[len(np.array([1]+364*[0]+[-1]))-1:]"""

#print(f"Length of waterflow_model: {len(waterflow_model)}, Length of temp_model: {len(temp_model)}")


############# Data filtration ##############
eps_t = my_filter(TEMP_A, TEMP_C, waterflow_model)
w_t1 = my_filter(TEMP_A, TEMP_C, temp_model)

test_mean1, test_mean = np.mean(eps_t), np.mean(w_t1)
print("means", test_mean1, test_mean)
#eps_t= eps_t-test_mean1
#w_t1= w_t1- test_mean

############ Model order approximation BJ poly ###############
cross_corr_plot(w_t=w_t1, eps_t=eps_t, max_lag=300, dataname1="wt_1", dataname2="eps") ##Should be xt_1 and y_t, also assumes m_x, m_y are 0 to be able to see estimater of modelorder for h(k) in ccf
##Below, we shouldn't reuse epst and wt


B_init = np.array([1]+[0]*62)
A2_init = np.array([1,0,0]) #r=2

#C1_init = np.array([1,1,1]) # testa för att få fram dessa, e_hat should white, inte i detta steg!
#A1_init = np.array([1,1,1,1,1])

C1_init = np.array([1]) # testa för att få fram dessa, e_hat should white, inte i detta steg!
A1_init = np.array([1])


B_free  = np.zeros(63, dtype=bool)
B_free[0] = True
B_free[5] = True
B_free[39] = False
B_free[62] = True


A21_free = np.array([False,True,True])          
#C1_free = np.array([False, True, True])                
#A1_free = np.array([False, True, True, True, True]) # AR(1) based on pacf

C1_free = np.array([False])                
A1_free = np.array([False]) # AR(1) based on pacf

model_ba2= estimateBJ(waterflow_model, temp_model, B=B_init, d=0, A2=A2_init, C1=C1_init, A1=A1_init,B_free=B_free, A2_free=A21_free, C1_free=C1_free, A1_free=A1_free )
#model_ba2.set_free_params(B_free=B_free, F_free=A21_free, C_free=C1_free, D_free=A1_free)
#model_ba2 = model_ba2.fit()

etilde = model_ba2.resid #samma som etilde i labben, kollade igår
#e = my_filter(model_ba2.C,model_ba2.D, etilde)
# Acfnpacf later
"""acf_e, pacf_e=plotACFnPACF(etilde,noLags=30, return_val=True)
print ("acf")
check_if_normal(acf_e[1:], which_test='J')
print("pacf")
check_if_normal(pacf_e[1:], which_test='J')
#print(len(etilde), len(w_t1)) 
whiteness_test(etilde, alpha=0.05)"""


#roots = pzmap(model_ba2.C, model_ba2.D, show=True, return_val=True)
cross_corr_plot(w_t=temp_model[len(model_ba2.B)-1:], eps_t=etilde, max_lag=300, dataname1="x", dataname2="etilde")

np.savez(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "tempBJ_model_input1.npz"),
    errortilde=etilde,
    B11=model_ba2.B,
    A21=model_ba2.F,
    C11=model_ba2.C,
    A11=model_ba2.D
    
)

### Freeze these model coeffs and use this as the input for the next model when making a second PEM with x2 and etilde1


###########################
# Print a configuration that can be pasted into the submission file.
print("\n# Paste into your submission file:")
print("BJ_MODEL = {")

for name in ("B", "F", "C", "D"):
    coefficients = np.asarray(
        getattr(model_ba2, name), dtype=float
    ).ravel().tolist()

    print(f"    {name!r}: {coefficients!r},")

print(f"    'x_mean': {float(temp_mean)!r},")
print(f"    'y_mean': {float(waterflow_mean)!r},")
print("}")

model_ba2.summary()

#e = my_filter(model_ba2.C,model_ba2.D, etilde)
#acf_e, pacf_e=plotACFnPACF(e,noLags=30, return_val=True)
#print(len(etilde), len(w_t1))   
##############################

k =15                                    # How far ahead do we wish to predict.

pred_xk, _,_ = predict(val_temp1,TEMP_A,TEMP_C,k, cut = False)

# Form the BJ prediction polynomials
KA = np.convolve(model_ba2.D, model_ba2.F)
KB = np.convolve(model_ba2.D, model_ba2.B)
KC = np.convolve(model_ba2.F, model_ba2.C)

Fy, Gy = polydiv(KC, KA, k)
Fhh, Ghh = polydiv(np.convolve(Fy, KB), KC, k)
#pzmap(Gy,KC)

yhatk = signal.lfilter(Fhh, [1], pred_xk) + signal.lfilter(Ghh, KC, val_temp1) + signal.lfilter(Gy, KC, val_wf1)

plt.figure(figsize=(12, 6))
plt.plot(val_wf1+waterflow_mean, label='Output signal')
plt.plot(yhatk+waterflow_mean, label='Predicted output')
plt.axvline(x=val1_start, color='red', linestyle=':', linewidth=2, label='Prediction starts')
plt.legend()
plt.title(f'Predicted output signal, y_{{t+{k}|t}}')
plt.grid(True)
plt.show()



def evalute (valset_wf,valset_temp, valset_start, valset_end):
    for k in (1,15,30):
        print(f'Prediction k={k}')
        pred_xk, _,_ = predict(valset_temp,TEMP_A,TEMP_C,k, cut = False)

        Fy, Gy = polydiv(KC, KA, k)
        Fhh, Ghh = polydiv(np.convolve(Fy, KB), KC, k)
        yhatk = signal.lfilter(Fhh, [1], pred_xk) + signal.lfilter(Ghh, KC, valset_temp) + signal.lfilter(Gy, KC, valset_wf)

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
        y_true    = waterflowData[v] + waterflow_mean              # validation data, original domain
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

#evalute(val_wf1, val_temp1, val1_start, val1_end)
evalute(val_wf2,val_temp2, val2_start, val2_end)