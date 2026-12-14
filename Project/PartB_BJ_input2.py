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

NBD_MODEL_PATH = Path(__file__).resolve().with_name("nbd_model.npz")

with np.load(NBD_MODEL_PATH) as fitted:
    NBD_A = np.asarray(fitted["A"], dtype=float).ravel()
    NBD_C = np.asarray(fitted["C"], dtype=float).ravel()

poly_path_temp_model = Path(__file__).resolve().with_name("tempBJ_model_input1.npz")

with np.load(poly_path_temp_model) as fitted:
    B11 = np.asarray(fitted["B11"], dtype=float).ravel()
    A21 = np.asarray(fitted["A21"], dtype=float).ravel()
    C11 = np.asarray(fitted["C11"], dtype=float).ravel()
    A11 = np.asarray(fitted["A11"], dtype=float).ravel()
    etilde1 = np.asarray(fitted["errortilde"], dtype=float).ravel()

from tools import rain_to_snowmelt

dates, waterflowData, tempData, nbdData = load_data()

nbdData = nbdData.copy()
nbdData[nbdData == -1] = 0

liquidData, snowReserve = rain_to_snowmelt(
    tempData,
    nbdData,
    melt_factor=2.0
)
nbd_mean = np.mean(liquidData[model_start:model_end])

liquid_model = datasplit(
    liquidData,
    start=model_start,
    end=model_end,
    mean_value=nbd_mean
)
#Load data from projectData26.mat
#dates, waterflowData, tempData, nbdData = load_data()  # Load the data into global variables: waterflowData, tempData, nbdData, dates
#nbdData = nbdData.copy()
#nbdData[nbdData == -1] = 0
waterflowData = np.log(waterflowData)

# ================ NO CHANGES ABOVE THIS LINE ========================

################## Cross-correlation####################
#cross_corr_plot(tempData, waterflowData, max_lag=100, dataname1="TempData", dataname2="WaterflowData")
#cross_corr_plot(nbdData, waterflowData, max_lag=100, dataname1="NBDData", dataname2="WaterflowData")

temp_mean = np.mean(tempData[model_start:model_end])
waterflow_mean = np.mean(waterflowData[model_start:model_end])
nbd_mean =0 #np.mean(nbdData[model_start:model_end])

waterflow_model = datasplit(waterflowData,start= model_start, end = model_end, mean_value=waterflow_mean)
val_wf1 = datasplit(waterflowData,start= model_start, end = val1_end, mean_value=waterflow_mean)
val_wf2 = datasplit(waterflowData,start = model_start, end = val2_end, mean_value=waterflow_mean)

nbd_model = datasplit(nbdData,start= model_start, end = model_end, mean_value=nbd_mean)
val_nbd1 = datasplit(nbdData,start= model_start, end = val1_end, mean_value=nbd_mean)
val_nbd2 = datasplit(nbdData,start= model_start, end = val2_end, mean_value=nbd_mean)

#w_t21 = my_filter(NBD_A, NBD_C, nbdData)
w_t2 = signal.lfilter(NBD_A, NBD_C, nbd_model) ## Should this be the enitre data or just the model data?? This is white!!
eps_t2 = signal.lfilter(NBD_A, NBD_C, etilde1)
n_drop = len(B11) - 1                  # 62
print(n_drop)
w_t2_al = w_t2[-len(eps_t2):]                # now length 1026, same as eps_t2
"""print(len(w_t2_al))
print(len(eps_t2))"""
whiteness_test(w_t2_al)



cross_corr_plot(w_t=w_t2_al, eps_t=eps_t2, max_lag=400, dataname1="wt_2", dataname2="eps_t2") ##Should be wt and eps_t, also assumes m_x, m_y are 0 to be able to see estimater of modelorder for h(k) in ccf
#cross_corr_plot(w_t=w_t21, eps_t=eps_t2, max_lag=400, dataname1="wt_21", dataname2="eps_t2")

B_init = np.array([0]+[1]) #s = 4 denna skall anvädas ifall vi inte har det stora lagget

#B_init = np.array([0.0001]) #s = 4
A2_init = np.array([1]) #r=1

C1_init = np.array([1]) # testa för att få fram dessa, e_hat should white, inte i detta steg!
A1_init = np.array([1])

B_free  = np.array([True,True])
#B_free  = np.array(4*[False]+[True]*14)
"""B_free[16] = False
B_free[14] = False
B_free[5] = False

B_free[6:12] = False"""
#B_free  = np.array([False])


A2_free = np.array([False])          
C1_free = np.array([False])                
A1_free = np.array([False]) # AR(1) based on pacf

model_ba2= estimateBJ(waterflow_model, nbd_model, B=B_init, d=0, A2=A2_init, C1=C1_init, A1=A1_init,B_free=B_free, A2_free=A2_free, C1_free=C1_free, A1_free=A1_free)
etilde2 = model_ba2.resid #samma som etilde i labben, kollade igår
# Estimated parameters
theta = model_ba2.params

# Standard errors of estimated parameters
std_errors = model_ba2.std_errs

# Initial parameter covariance approximation
Rx_t1 = np.diag(std_errors**2)

# Observation noise variance
Rw = np.var(model_ba2.resid)

print("Parameters:", theta)
print("Standard errors:", std_errors)
print("Rx_t1:\n", Rx_t1)
print("Rw:", Rw)

#roots = pzmap(model_ba2.C, model_ba2.D, show=True, return_val=True)
cross_corr_plot(w_t=nbd_model[len(model_ba2.B)-1:], eps_t=etilde2, max_lag=400, dataname1="x", dataname2="etilde")

np.savez(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "tempBJ_model_input2.npz"),
    errortilde=etilde2,
    B11=model_ba2.B,
    A21=model_ba2.F,
    C11=model_ba2.C,
    A11=model_ba2.D, 
    model = model_ba2,
    Rx_t1 = Rx_t1
    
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

pred_xk, _,_ = predict(val_nbd1,NBD_A,NBD_C,k, cut = False)

# Form the BJ prediction polynomials
KA = np.convolve(model_ba2.D, model_ba2.F)
KB = np.convolve(model_ba2.D, model_ba2.B)
KC = np.convolve(model_ba2.F, model_ba2.C)

Fy, Gy = polydiv(KC, KA, k)
Fhh, Ghh = polydiv(np.convolve(Fy, KB), KC, k)
#pzmap(Gy,KC)

yhatk = signal.lfilter(Fhh, [1], pred_xk) + signal.lfilter(Ghh, KC, val_nbd1) + signal.lfilter(Gy, KC, val_wf1)

plt.figure(figsize=(12, 6))
plt.plot(np.exp(val_wf1+waterflow_mean), label='Output signal')
plt.plot(np.exp(yhatk+waterflow_mean), label='Predicted output')
plt.axvline(x=val1_start, color='red', linestyle=':', linewidth=2, label='Prediction starts')
plt.legend()
plt.title(f'Predicted output signal, y_{{t+{k}|t}}')
plt.grid(True)
plt.show()
