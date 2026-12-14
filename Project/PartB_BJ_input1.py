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
"""model_start = 0 # 365
model_end = 1757#1820-365
val1_start =1757#1820-365
val1_end = 1757+61#1880
val2_start = val1_start+181#1940
val2_end = val2_start+61#2000"""

model_start = 0
model_end = 1757
val1_start =1757
val1_end = val1_start+61
val2_start = val1_start+181
val2_end = val2_start+61
N= model_end-model_start


TEMP_MODEL_PATH = Path(__file__).resolve().with_name("temperature_model.npz")

with np.load(TEMP_MODEL_PATH) as fitted:
    TEMP_A = np.asarray(fitted["A_star"], dtype=float).ravel()
    TEMP_C = np.asarray(fitted["C"], dtype=float).ravel()

#Load data from projectData26.mat
dates, waterflowData, tempData, nbdData = load_data()  # Load the data into global variables: waterflowData, tempData, nbdData, dates

waterflowData= np.log(waterflowData)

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
eps_t = signal.lfilter(TEMP_A, TEMP_C, waterflow_model)
w_t1 = signal.lfilter(TEMP_A, TEMP_C, temp_model)
eps_t = eps_t[len(TEMP_A):]                  # Remove some more samples given the ringing (this is much more than needed).
w_t1 = w_t1[len(TEMP_A):]
whiteness_test(w_t1)

test_mean1, test_mean = np.mean(eps_t), np.mean(w_t1)
print("means", test_mean1, test_mean)
#eps_t = eps_t - eps_t.mean(); w_t1 = w_t1 - w_t1.mean()

############ Model order approximation BJ poly ###############
cross_corr_plot(w_t=w_t1, eps_t=eps_t, max_lag=N//4, dataname1="Pre-whitened TempData", dataname2="WaterflowData") ##Should be xt_1 and y_t, also assumes m_x, m_y are 0 to be able to see estimater of modelorder for h(k) in ccf
##Below, we shouldn't reuse epst and wt


B_init = np.array([0]*16+[1]+[0]*22)
#B_init = np.array([0]*16+[1]+[0]*22)
#B_init = np.array([0]*5+[1,1])
A2_init = np.array([1,0]) #r=2

C1_init = np.array([1]) # testa för att få fram dessa, e_hat should white, inte i detta steg!
A1_init = np.array([1])


"""B_free  = np.zeros(63, dtype=bool)
B_free[0] = True
B_free[5] = True
B_free[39] = False
B_free[62] = True"""

B_free = np.array([False]*39)
#B_free = np.array([False]*16+[True]*23)
B_free[16] = True
B_free[30] = True
B_free[38] = True

"""B_free[32:39] = False
B_free[31] = False
B_free[17] = False
B_free[18:25] = False
B_free[37] = True
B_free[22:30] = False
B_free[26] = False"""
A21_free = np.array([False, True])   

#B_free = np.array([False,False,False, False, False, True])
#A21_free = np.array([True])   
#C1_free = np.array([False, True, True])                
#A1_free = np.array([False, True, True, True, True]) # AR(1) based on pacf

C1_free = np.array([False])                
A1_free = np.array([False]) # AR(1) based on pacf

model_ba2= estimateBJ(waterflow_model, temp_model, B=B_init, d=0, A2=A2_init, C1=C1_init, A1=A1_init,B_free=B_free, A2_free=A21_free, C1_free=C1_free, A1_free=A1_free )
#model_ba2.set_free_params(B_free=B_free, F_free=A21_free, C_free=C1_free, D_free=A1_free)
#model_ba2 = model_ba2.fit()
# Estimated parameters
theta = model_ba2.params

# Residual after removing the temperature contribution
etilde_temperature = (
    waterflow_model
    - signal.lfilter(
        model_ba2.B,
        model_ba2.F,
        temp_model
    )
)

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

# ========== Parameter confidence intervals ==========

labels = [
    f"{poly}[{lag}]"
    for poly in "ABCDF"
    for lag in np.flatnonzero(model_ba2.polys_free[poly])
]

ci = np.asarray(model_ba2.conf_ints)

parameter_table = pd.DataFrame({
    "Parameter": labels,
    "Estimate": model_ba2.params,
    "Std. error": model_ba2.std_errs,
    "Lower 95%": ci[:, 0],
    "Upper 95%": ci[:, 1],
    "Significant": (ci[:, 0] > 0) | (ci[:, 1] < 0)
})

print("\nEstimated BJ parameters with 95% confidence intervals")
print(parameter_table.to_string(index=False))

# ========== Residual analysis ==========

etilde = model_ba2.resid

print("\nResidual diagnostics")
print("Residual mean:", np.mean(etilde))
print("Residual variance:", np.var(etilde))
print("Number of residuals:", len(etilde))

# Plot residuals
plt.figure(figsize=(12, 4))
plt.plot(etilde, linewidth=0.8)
plt.axhline(0, color="red", linestyle="--")
plt.title("Box-Jenkins model residuals")
plt.xlabel("Time [days]")
plt.ylabel("Residual")
plt.grid(True)
plt.tight_layout()
plt.show()

# ACF and PACF of residuals
acf_e, pacf_e = plotACFnPACF(
    etilde,
    noLags=60,
    return_val=True,
    includeZeroLag=False,
    titleStr="Box-Jenkins residuals"
)

# Statistical whiteness tests
whiteness_test(etilde, alpha=0.05, K=24)

#roots = pzmap(model_ba2.C, model_ba2.D, show=True, return_val=True)
#cross_corr_plot(w_t=temp_model[len(model_ba2.B)-1:], eps_t=etilde, max_lag=400, dataname1="TempData", dataname2="e_tilde")
# ========== Cross-correlation between input and residuals ==========

# Align temperature and residuals by date
x_aligned = temp_model[-len(etilde):]

# Calculate CCF
max_lag = 60

lags, ccf_values = compute_ccf(
    x_aligned,
    etilde,
    maxlag=max_lag
)

# Approximate 95% confidence limits
confidence_limit = 2 / np.sqrt(len(etilde))

# Identify coefficients outside confidence limits
outside = np.abs(ccf_values) > confidence_limit

print("\nCross-correlation diagnostics")
print("Confidence limit:", confidence_limit)
print("Lags outside limits:", lags[outside])
print("CCF values:", ccf_values[outside])

# Check current and past inputs separately
causal = (lags >= 0) & outside

print("Significant non-negative lags:", lags[causal])

# Plot cross-correlation
cross_corr_plot(
    w_t=x_aligned,
    eps_t=etilde,
    max_lag=max_lag,
    dataname1="Temperature",
    dataname2="BJ residuals"
)

# ========== Prewhitened input vs BJ residuals ==========

n = min(len(w_t1), len(etilde))

w_aligned = w_t1[-n:]
e_aligned = etilde[-n:]

cross_corr_plot(
    w_t=w_aligned,
    eps_t=e_aligned,
    max_lag=60,
    dataname1="Prewhitened temperature",
    dataname2="BJ residuals"
)

np.savez(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "tempBJ_model_input1.npz"),
    errortilde=etilde_temperature,
    B11=model_ba2.B,
    A21=model_ba2.F,
    C11=model_ba2.C,
    A11=model_ba2.D, 
    model = model_ba2
    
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

k =100                                # How far ahead do we wish to predict.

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
plt.plot(np.exp(val_wf1+waterflow_mean), label='Output signal')
plt.plot(np.exp(yhatk+waterflow_mean), label='Predicted output')
plt.axvline(x=val1_start, color='red', linestyle=':', linewidth=2, label='Prediction starts')
plt.legend()
plt.title(f'Predicted output signal, y_{{t+{k}|t}}')
plt.grid(True)
plt.show()