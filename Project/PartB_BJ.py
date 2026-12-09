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
from tsa_lth.modelling import estimateARMA, polydiv, PEM, MultiInputPEM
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

# =====Cross-correlation======
#cross_corr_plot(tempData, waterflowData, max_lag=100, dataname1="TempData", dataname2="WaterflowData")
#cross_corr_plot(nbdData, waterflowData, max_lag=100, dataname1="NBDData", dataname2="WaterflowData")

temp_mean = np.mean(tempData[model_start:model_end])
waterflow_mean = np.mean(waterflowData[model_start:model_end])

waterflow_model = datasplit(waterflowData,start= model_start, end = model_end, mean_value=waterflow_mean)
val_wf1 = datasplit(waterflowData,start= model_start, end = val1_end, mean_value=waterflow_mean)
val_wf2 = datasplit(waterflowData,start = model_start, end = val2_end, mean_value=waterflow_mean)

temp_model = datasplit(tempData,start= model_start, end = model_end, mean_value=temp_mean)

eps_t = my_filter(TEMP_A, TEMP_C, waterflow_model)
w_t1 = my_filter(TEMP_A, TEMP_C, temp_model)

lags, ccf_vals = compute_ccf(temp_model, waterflow_model, maxlag=370)
fig, ax = plt.subplots()
ax.stem(lags, ccf_vals, basefmt=' ')
condInt = 2 / np.sqrt(len(w_t1))
ax.axhline(condInt, color='r', linestyle='--', label='95% confidence')
ax.axhline(-condInt, color='r', linestyle='--')
ax.set_xlabel('Lag')
ax.set_ylabel('CCF')
ax.set_title('Cross-correlation between wt1 and eps_t')
plt.grid(True)

#B_init = np.array([1]+[0]*72) # D=0, S=72 , r=2, 73 degrees for the B polynomial, 1 for the first coefficient and 0 for the rest
#B_init = np.array(18*[0]+[1]+[0]*190)
#B_init = np.array(30*[0]+[1]+[0]*70)
B_init = np.array([1]+[0]*40)
A2_init = np.array([1,0,0])
C1_init = np.array([1]) # testa för att få fram dessa, e_hat should white, inte i detta steg!
A1_init = np.array([1])

#model_ba2 = PEM(eps_t, w_t1, B=B_init, F=A2_init, C=C1_init, D=A1_init)
model_ba2 = PEM(waterflow_model, temp_model, B=B_init, F=A2_init, C=C1_init, D=A1_init)

#B_free  = np.array([False]+[True]*72) # D=0, S=72 , r=2, 73 degrees for the B polynomial, 1 for the first coefficient and 0 for the rest
#B_free  = np.array([True]+360*[False]+7*[True]) # D=0, S=72 , r=2, 73 degrees for the B polynomial, 1 for the first coefficient and 0 for the rest
#B_free  = np.concatenate([np.zeros(30, dtype=bool), np.ones(71, dtype=bool)])
B_free  = np.ones(41, dtype=bool)
"""B_free[0] = True
B_free[175:191] = True"""
#B_free[275:290] = True
#B_free[360:] = True
A21_free = np.array([False, True,True])          
C1_free = np.array([False])                
A1_free = np.array([False])

model_ba2.set_free_params(B_free=B_free, F_free=A21_free, C_free=C1_free, D_free=A1_free)
Mba2 = model_ba2.fit()
etilde = Mba2.resid
Mba2.summary()
plotACFnPACF(etilde,noLags=30)
print(len(etilde), len(w_t1))

lags_tilde, ccf_vals_tilde = compute_ccf(etilde, temp_model, maxlag=400)
fig, ax = plt.subplots()
ax.stem(lags_tilde, ccf_vals_tilde, basefmt=' ')
condInt = 2 / np.sqrt(len(etilde))
ax.axhline(condInt, color='r', linestyle='--', label='95% confidence')
ax.axhline(-condInt, color='r', linestyle='--')
ax.set_xlabel('Lag')
ax.set_ylabel('CCF')
ax.set_title('Cross-correlation between x and etilde')
plt.grid(True)
plt.show()
whiteness_test(etilde, alpha=0.05)
print(np.var(etilde))







xfilt = signal.lfilter(Mba2.B, Mba2.F, temp_model)
y_cut = waterflow_model[len(Mba2.F):]
xfilt_cut = xfilt[len(Mba2.F):]



fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(y_cut, label='Output y', alpha=0.7 )
ax.plot(xfilt_cut, label='Filtered input (B/A2)x', alpha=0.7)
ax.legend()
ax.grid(True)
plt.show()

