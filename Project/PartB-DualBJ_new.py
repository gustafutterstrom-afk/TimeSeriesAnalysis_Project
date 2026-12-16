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
A1 = [1]#+[0]*353+[1]
C1 = [1]
A1 = [1,1,1,0,0,1,0,0,0,0,0,0,1]#+[0]*353+[1]
C1 = [1,0,1]#+[0]*363+[1]

x_multi = np.column_stack([temp_model, nbd_model])

model = MultiInputPEM(y=waterflow_model, x=x_multi, A=1, B=B, F=A2, C=C1, D=A1, nk=[0, 0])
model.set_free_params(
    B_free=[B_free1,B_free2],
    F_free=[A_free21,A_free22],
    D_free=[False, True, True, False, False,True, False, False,False, False,False, False,True],
    C_free=[False, False, True]#+[False]*363+[True]
    #D_free=[False],
    #C_free=[False]
    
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

# Match MultiInputPEM._pack_theta. Input 1 is temperature, input 2 precipitation.
polynomials = [
    ("A", model.A_free),
    ("B1", model.B_free[0]), ("B2", model.B_free[1]),
    ("F1", model.F_free[0]), ("F2", model.F_free[1]),
    ("C", model.C_free), ("D", model.D_free),
]
labels = [
    f"{name}[{lag}]"
    for name, free in polynomials
    for lag in np.flatnonzero(free)
]

# The fitter can return zero standard errors when the covariance estimate fails.
valid = np.isfinite(theta) & np.isfinite(std_errors) & (std_errors > 0)
se = np.where(valid, std_errors, np.nan)
lower = theta - 1.96 * se
upper = theta + 1.96 * se
significant = (lower > 0) | (upper < 0)

parameter_table = pd.DataFrame({
    "Parameter": labels,
    "Estimate": theta,
    "Std. error": se,
    "Lower 95%": lower,
    "Upper 95%": upper,
    "Significant": np.where(valid, np.where(significant, "Yes", "No"), "N/A"),
})
print("\nDual-input Box-Jenkins coefficients (1 = temperature, 2 = precipitation)")
print(parameter_table.to_string(index=False, float_format="{:.6f}".format, na_rep="N/A"))
print(f"\n{significant.sum()} of {valid.sum()} testable coefficients have a 95% interval excluding zero.")
print(f"Residual variance (Rw) = {Rw:.6f}    Covariance shape = {Rx_t1.shape}")
pzmap(a = foundModel.A, b=foundModel.C,return_val=True)

etilde_final = foundModel.resid #samma som etilde i labben, kollade igår
acf_e, pacf_e=plotACFnPACF(etilde_final,noLags=400, return_val=True, titleStr="Residuals with fitted polynomials", includeZeroLag= False)
print ("acf")
check_if_normal(acf_e[1:], which_test='J')
print("pacf")
check_if_normal(pacf_e[1:], which_test='J')
print("####################Final res whiteness test ########################")
whiteness_test(etilde_final, alpha=0.05)


# ============================================================
# BJ predictions for k = 1, 15, 30 and both validation sets
# ============================================================

# Form the BJ prediction polynomials
KA = np.convolve(np.convolve(foundModel.D, foundModel.F[0]), foundModel.F[1])
KB = np.convolve(np.convolve(foundModel.D, foundModel.B[0]), foundModel.F[1])
KC = np.convolve(np.convolve(foundModel.F[0], foundModel.F[1]), foundModel.C)
KD = np.convolve(np.convolve(foundModel.D, foundModel.B[1]), foundModel.F[0])

# Use the complete history up to the end of validation set 2
t = dates[model_start:val2_end]

x1 = val_temp2
x2 = val_nbd2
y = val_wf2

# Transform water flow back to the original domain
flow = np.exp(y + waterflow_mean)

# Define validation periods and shading colours
windows = [
    (val1_start, val1_end, "Validation 1", "#77b5ee"),
    (val2_start, val2_end, "Validation 2", "#68c5a1")
]

# Show 14 days before validation 1
view = slice(max(30, val1_start - model_start - 14), None)


def predict_input(x, A, C, k, weights=(1.0,)):
    """Predict weighted input using observations available at t-k."""
    _, G = polydiv(np.convolve(weights, C), A, k)
    return signal.lfilter(G, C, x)


# Create the figure
# ============================================================
# Water flow predictions for k = 1, 15, 30
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 4),
    sharex=True,
    sharey=True
)

idx = np.arange(len(flow))[view]

for ax, k in zip(axes, (1, 15, 30)):

    # Form prediction polynomials
    Fy, Gy = polydiv(KC, KA, k)

    Fh1, Gh1 = polydiv(np.convolve(Fy, KB), KC, k)
    Fh2, Gh2 = polydiv(np.convolve(Fy, KD), KC, k)

    # Predict water flow
    yhatk = (
        predict_input(x1, TEMP_A, TEMP_C, k, Fh1)
        + signal.lfilter(Gh1, KC, x1)
        + predict_input(x2, NBD_A, NBD_C, k, Fh2)
        + signal.lfilter(Gh2, KC, x2)
        + signal.lfilter(Gy, KC, y)
    )

    # Transform back to original domain
    forecast = np.exp(yhatk + waterflow_mean)

    # Shade validation periods
    for a, b, label, color in windows:

        ax.axvspan(
            dates[a],
            dates[b-1] + pd.Timedelta(days=1),
            color=color,
            alpha=0.24,
            lw=0,
            label=label
        )

    # Observed water flow
    ax.plot(
        t[idx],
        flow[idx],
        color="#17365d",
        linewidth=1.5,
        label="Observed"
    )

    # Predicted water flow
    ax.plot(
        t[idx],
        forecast[idx],
        color="#d55417",
        linewidth=1.6,
        label="Forecast"
    )

    # Naive predictor
    ax.plot(
        t[idx],
        flow[idx-k],
        linestyle="--",
        color="#716980",
        linewidth=1.1,
        label="Naive flow",
        zorder=1.5
    )

    # Formatting
    ax.set_title(
        f"{k}-day forecast",
        fontweight="bold"
    )

    ax.grid(axis="y", alpha=0.22)

# Shared axis formatting
axes[0].set_ylabel("Water flow (m³/s)")

axes[0].set_xlim(
    t[idx[0]],
    t[idx[-1]] + pd.Timedelta(days=1)
)

axes[0].set_ylim(bottom=0)

axes[0].xaxis.set_major_locator(
    mdates.MonthLocator(interval=2)
)

axes[0].xaxis.set_major_formatter(
    mdates.DateFormatter("%b %Y")
)

# Common legend
handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=5,
    frameon=False
)

fig.tight_layout(rect=(0, 0, 1, 0.90))

# Save high-resolution figure
# fig.savefig("BJ_waterflow.png", dpi=300, bbox_inches="tight")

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
        
        # ======== Model vs naive, validation window only ========

        test_ind = np.arange(valset_start, valset_end)

        # Actual validation observations in original domain
        y_true = np.exp(waterflowData[test_ind])

        # Model predictions in original domain
        yhat_original = np.exp(waterflowData[test_ind] - res_val)

        # Naive predictions in original domain
        ynaive_original = np.exp(waterflowData[test_ind - k])

        # Check alignment
        assert len(y_true) == len(yhat_original) == len(ynaive_original)

        # Prediction errors in original domain
        e_model = y_true - yhat_original
        e_naive = y_true - ynaive_original

        # Variance of validation observations
        var_y = np.var(y_true, ddof=0)

        # Variance of prediction errors
        var_model = np.var(e_model, ddof=0)
        var_naive = np.var(e_naive, ddof=0)

        # Mean squared errors
        mse_model = np.mean(e_model**2)
        mse_naive = np.mean(e_naive**2)

        # Normalised mean squared errors
        nmse_model = mse_model / var_y
        nmse_naive = mse_naive / var_y

        # Percentage explained according to NMSE
        explained_model = nmse_model
        explained_naive = nmse_naive

        # Improvement compared to naive predictor

        # Print results
        print(f"\n========== Prediction k={k} ==========")

        print(f"Variance of validation data: {var_y:.4f}")

        print(
            f"Variance of errors  model: {var_model:.4f} | "
            f"naive: {var_naive:.4f}"
        )

        print(
            f"MSE                 model: {mse_model:.4f} | "
            f"naive: {mse_naive:.4f}"
        )

        print(
            f"NMSE                model: {nmse_model:.4f} | "
            f"naive: {nmse_naive:.4f}"
        )

        print(f"The model explains {explained_model:.2f}%.")
        print(f"The naive predictor explains {explained_naive:.2f}%.")


evalute(val_wf1, val_temp1,val_nbd1, val1_start, val1_end)
evalute(val_wf2,val_temp2,val_nbd2, val2_start, val2_end)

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
    Rw = Rw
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