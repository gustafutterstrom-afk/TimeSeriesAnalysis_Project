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
from tsa_lth.tests import whiteness_test, check_if_normal, test_mean, check_stationarity, monti_test
from tools import simulate_data, cross_corr_plot, my_filter, compute_ccf, predict, load_data, plot_data, datasplit
from scipy.signal import lfilter

## ===== Data split =====

model_start = 0

val1_start = 1757
val1_end = val1_start + 61

val2_start = val1_start + 182
val2_end = val2_start + 61

model_end = val1_start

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
    temp_mean = float(fitted["temp_mean"])

from tools import rain_to_snowmelt

dates, waterflowData, tempData, nbdData = load_data()

nbdData = nbdData.copy()
nbdData[nbdData == -1] = 0

# Preserve original flow for validation
flow = waterflowData.copy()
waterflowData = np.log(waterflowData)

# ================ NO CHANGES ABOVE THIS LINE ========================

waterflow_mean = np.mean(waterflowData[model_start:model_end])
nbd_mean = np.mean(nbdData[model_start:model_end])

waterflow_model = datasplit(waterflowData,start= model_start, end = model_end, mean_value=waterflow_mean)
val_wf1 = datasplit(waterflowData,start= model_start, end = val1_end, mean_value=waterflow_mean)
val_wf2 = datasplit(waterflowData,start = model_start, end = val2_end, mean_value=waterflow_mean)

nbd_model = datasplit(nbdData,start= model_start, end = model_end, mean_value=nbd_mean)
val_nbd1 = datasplit(nbdData,start= model_start, end = val1_end, mean_value=nbd_mean)
val_nbd2 = datasplit(nbdData,start= model_start, end = val2_end, mean_value=nbd_mean)

temp_model = datasplit(tempData,start= model_start, end = model_end, mean_value=temp_mean)
val_temp1 = datasplit(tempData,start= model_start, end = val1_end, mean_value=temp_mean)
val_temp2 = datasplit(tempData,start= model_start, end = val2_end, mean_value=temp_mean)

## ===== Second prewhitening =====
w_t2 = my_filter(
    NBD_A, NBD_C, nbd_model
)

whiteness_test(w_t2,alpha=0.05)

eps_t2 = my_filter(
    NBD_A, NBD_C, etilde1
)
test_mean(eps_t2)

def check_input(x, eps_t, dataname1="Input",
                dataname2="Residual", max_lag=100):

    # Align both signals by their ending date
    n = min(len(x), len(eps_t))

    if n < 2:
        raise ValueError("Both signals must contain at least two observations.")

    w = x[-n:]
    e = eps_t[-n:]

    # Plot cross-correlation
    cross_corr_plot(
        w_t=w,
        eps_t=e,
        max_lag=min(max_lag, n - 1),
        dataname1=dataname1,
        dataname2=dataname2
    )

check_input(
    x=w_t2,
    eps_t=eps_t2,
    dataname1="Prewhitened precipitation",
    dataname2="Filtered temperature residual",
    max_lag=400
)
"""
#B_init = np.array([0]+[1]) #s = 4 denna skall anvädas ifall vi inte har det stora lagget

B_init = np.array([0]*3+[1]+[0]*51) #s = 18
A2_init = np.array([1]) #r=1

C1_init = np.array([1]) # testa för att få fram dessa, e_hat should white, inte i detta steg!
A1_init = np.array([1])
A2_free = np.array([False])  

B_free  = np.array([False]*3+[True]+[True]*51)

"""
"""B_free[20] = False
B_free[23:27] = False
B_free[18:19] = False
      
B_free[13:18] = False"""


########Rätt version
B_init = np.array([0]*3+[1]+[0]*2) #d = 3 #s = 2 denna skall anvädas ifall vi inte har det stora lagget
B_free  = np.array([False,False,False, True, False,True])
A2_init = np.array([1,0,0]) #r=1
A2_free = np.array([False, True, True])



C1_init = np.array([1]) # testa för att få fram dessa, e_hat should white, inte i detta steg!
A1_init = np.array([1])

"""B_init = np.array(3*[0]+[True]*51)
B_free  = np.array(3*[False]+[False]*50+ [True])"""




         
C1_free = np.array([False])                
A1_free = np.array([False]) # AR(1) based on pacf

"""B_init = np.array([1, 0.004])
B_free = np.array([False, True])"""


model_ba2= estimateBJ(etilde1, nbd_model, B=B_init, d=0, A2=A2_init, C1=C1_init, A1=A1_init,B_free=B_free, A2_free=A2_free, C1_free=C1_free, A1_free=A1_free)
etilde2 = model_ba2.resid #samma som etilde i labben, kollade igår
# Estimated parameters
theta = model_ba2.params

whiteness_test(etilde2, alpha=0.05)

# Standard errors of estimated parameters
std_errors = model_ba2.std_errs

# Initial parameter covariance approximation
Rx_t1 = np.diag(std_errors**2)

# Observation noise variance
Rw = np.var(model_ba2.resid)

print("Parameters:", theta)
print("Standard errors:", std_errors)
#print("Rx_t1:\n", Rx_t1)
print("Rw:", Rw)

# ========== Parameter confidence intervals ==========

labels = [
    f"{poly}[{lag}]"
    for poly in "ABCDF"
    for lag in np.flatnonzero(model_ba2.polys_free[poly])
]

# Extract estimated parameters and confidence intervals
theta = np.asarray(model_ba2.params)
std_errors = np.asarray(model_ba2.std_errs)
ci = np.asarray(model_ba2.conf_ints)

# Significant if the 95% confidence interval excludes zero
significant = (ci[:, 0] > 0) | (ci[:, 1] < 0)

parameter_table = pd.DataFrame({
    "Parameter": labels,
    "Estimate": theta,
    "Std. Error": std_errors,
    "Lower 95%": ci[:, 0],
    "Upper 95%": ci[:, 1],
    "Significant": np.where(significant, "Yes", "No")
})

print("\nEstimated BJ parameters for precipitation input")
print("95% confidence intervals\n")

print(parameter_table.to_string(
    index=False,
    float_format=lambda x: f"{x:.6f}"
))

#roots = pzmap(model_ba2.C, model_ba2.D, show=True, return_val=True)
#cross_corr_plot(w_t=nbd_model[len(model_ba2.B)-1:], eps_t=etilde2, max_lag=400, dataname1="x", dataname2="etilde")
## ===== Second prewhitening =====


check_input(
    nbd_model,
    etilde2,
    dataname1="NbdData",
    dataname2="Second residual",
    max_lag=400
)

check_input(temp_model, etilde2, "Temperature", "Residual")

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
fig, ax = plt.subplots(figsize=(10, 3.4), layout="constrained")
d = dates[model_start:model_end]
ax.plot(d, etilde1, lw=1, label="After removing temperature")
ax.plot(d, signal.lfilter(model_ba2.B, model_ba2.F, nbd_model),
        lw=1.2, label="Fitted precipitation contribution")
ax.set(ylabel="Centered log flow", title="Step 2, training data only")
ax.legend(ncols=2)
fig.savefig(Path(__file__).with_name("B_step2.png"), dpi=180)
plt.close(fig)


for name in ("B", "F", "C", "D"):
    coefficients = np.asarray(
        getattr(model_ba2, name), dtype=float
    ).ravel().tolist()

    print(f"    {name!r}: {coefficients!r},")

print(f"    'x_mean': {float(temp_mean)!r},")
print(f"    'y_mean': {float(waterflow_mean)!r},")
print("}")

model_ba2.summary()
#acf_e, pacf_e=plotACFnPACF(etilde2,noLags=100, return_val=True, includeZeroLag=False, titleStr="Box-Jenkins Dual Input residuals")
   
##############################

k =1                                # How far ahead do we wish to predict.

pred_xk, _,_ = predict(val_nbd1,NBD_A,NBD_C,k, cut = False)

# Form the BJ prediction polynomials
KA = np.convolve(model_ba2.D, model_ba2.F)
KB = np.convolve(model_ba2.D, model_ba2.B)
KC = np.convolve(model_ba2.F, model_ba2.C)

Fy, Gy = polydiv(KC, KA, k)
Fhh, Ghh = polydiv(np.convolve(Fy, KB), KC, k)
#pzmap(Gy,KC)

## ===== Temperature contribution =====

temp_contribution = signal.lfilter(
    B11,
    A21,
    val_temp1
)

# Remaining flow after removing temperature
etilde1_full = val_wf1 - temp_contribution


## ===== Prediction of etilde1 using precipitation =====

yhatk = (
    signal.lfilter(Fhh, [1], pred_xk)
    + signal.lfilter(Ghh, KC, val_nbd1)
    + signal.lfilter(Gy, KC, etilde1_full)
)


## ===== Plot precipitation model performance =====

cut = max(len(B11), len(model_ba2.B)) - 1
plot_dates = dates[model_start:val1_end][cut:]

plt.figure(figsize=(12, 6))

plt.plot(
    plot_dates,
    etilde1_full[cut:],
    label="Observed residual after removing temperature"
)

plt.plot(
    plot_dates,
    yhatk[cut:],
    label="Predicted residual using precipitation"
)

plt.axvline(
    dates[val1_start],
    color="red",
    linestyle=":",
    label="Validation starts"
)

plt.title(f"Precipitation BJ model, {k}-step prediction")
plt.ylabel("Centered log-flow residual")
plt.xlabel("Date")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


## ===== Combined input contributions =====

temp_contribution = signal.lfilter(
    B11,
    A21,
    val_temp1
)

nbd_contribution = yhatk

combined_output = (
    temp_contribution
    + nbd_contribution
)

plt.figure(figsize=(12, 6))

plt.plot(
    dates[:val1_end],
    np.exp(val_wf1 + waterflow_mean),
    label="Observed water flow"
)

plt.plot(
    dates[:val1_end],
    np.exp(combined_output + waterflow_mean),
    label="Combined input contributions"
)

plt.axvline(
    dates[val1_start],
    color="red",
    linestyle=":",
    label="Validation starts"
)

plt.ylabel("Water flow (m³/s)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()