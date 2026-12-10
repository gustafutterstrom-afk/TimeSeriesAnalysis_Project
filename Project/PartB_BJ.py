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
cross_corr_plot(w_t=w_t1, eps_t=eps_t, max_lag=300, dataname1="wt_1", dataname2="eps") ##Should be wt and eps_t, also assumes m_x, m_y are 0 to be able to see estimater of modelorder for h(k) in ccf

#B_init = np.array([1]+[0]*72) # D=0, S=72 , r=2, 73 degrees for the B polynomial, 1 for the first coefficient and 0 for the rest
#B_init = np.array(18*[0]+[1]+[0]*190)
#B_init = np.array(30*[0]+[1]+[0]*70)
B_init = np.array([1]+[0]*62)
A2_init = np.array([1,0,0]) #r=2
C1_init = np.array([1,0,0,1]) # testa för att få fram dessa, e_hat should white, inte i detta steg!
A1_init = np.array([1,1,0,1])

#model_ba2 = PEM(eps_t, w_t1, B=B_init, F=A2_init, C=C1_init, D=A1_init)
model_ba2 = PEM(waterflow_model, temp_model, B=B_init, F=A2_init, C=C1_init, D=A1_init)

#B_free  = np.array([False]+[True]*72) # D=0, S=72 , r=2, 73 degrees for the B polynomial, 1 for the first coefficient and 0 for the rest
#B_free  = np.array([True]+360*[False]+7*[True]) # D=0, S=72 , r=2, 73 degrees for the B polynomial, 1 for the first coefficient and 0 for the rest
#B_free  = np.concatenate([np.zeros(30, dtype=bool), np.ones(71, dtype=bool)])
B_free  = np.zeros(63, dtype=bool)
B_free[0] = True
B_free[5] = True
#B_free[26] = True
B_free[39] = True
B_free[62] = True
#B_free[100] = True
#B_free[99] = True

A21_free = np.array([False,True,True])          
C1_free = np.array([False,False, False, True])                
A1_free = np.array([False, True, False, True]) # AR(1) based on pacf

model_ba2.set_free_params(B_free=B_free, F_free=A21_free, C_free=C1_free, D_free=A1_free)
Mba2 = model_ba2.fit()

roots = pzmap(Mba2.C, Mba2.D, show=True, return_val=True)



###########################
# Print a configuration that can be pasted into the submission file.
print("\n# Paste into your submission file:")
print("BJ_MODEL = {")

for name in ("B", "F", "C", "D"):
    coefficients = np.asarray(
        getattr(Mba2, name), dtype=float
    ).ravel().tolist()

    print(f"    {name!r}: {coefficients!r},")

print(f"    'x_mean': {float(temp_mean)!r},")
print(f"    'y_mean': {float(waterflow_mean)!r},")
print("}")

etilde = Mba2.resid #samma som etilde i labben, kollade igår
Mba2.summary()
acf_etilde, pacf_etilde=plotACFnPACF(etilde,noLags=30, return_val=True)
#print(len(etilde), len(w_t1))   
##############################

#################### CHECK ccf between x and etilde, should be zero if all output dependency from the data is described in the model ###############
cross_corr_plot(w_t=temp_model[len(Mba2.B)-1:], eps_t=etilde, max_lag=300, dataname1="x", dataname2="etilde")

whiteness_test(etilde, alpha=0.05)
print ("acf")
check_if_normal(acf_etilde[1:], which_test='J')
print("pacf")
check_if_normal(pacf_etilde[1:], which_test='J')


#plt.show()

rng = np.random.default_rng(0)
w = np.sqrt(2.0) * rng.standard_normal(len(waterflow_model[len(Mba2.F)-3:])) # noise 

#Adding the full model back into the fit with the output
xfilt = signal.lfilter(Mba2.B, Mba2.F, temp_model) #+ signal.lfilter(Mba2.C, Mba2.D, w)
y_cut = waterflow_model[len(Mba2.F):]
xfilt_cut = xfilt[len(Mba2.F):]

############# Lägga till mean? isåfall vilket? y_mean eller input_mean?
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(y_cut, label='Output y', alpha=0.7 )
ax.plot(xfilt_cut, label='Filtered input (B/A2)x', alpha=0.7)
ax.legend()
ax.grid(True)
plt.show()

