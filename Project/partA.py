# Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import sys
import os
import importlib
import scipy.io
import sys
sys.path.append(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "TimeSeriesAnalysis-main",
        "TimeSeriesAnalysis-main",
    )
)
import matplotlib# Import and reload to get the latest changes
import pandas as pd
import matplotlib.dates as mdates
import tsa_lth.analysis
import tsa_lth.modelling
import tsa_lth.tests
importlib.reload(tsa_lth.analysis)
importlib.reload(tsa_lth.modelling)
importlib.reload(tsa_lth.tests)
from tsa_lth.analysis import plotACFnPACF, normplot, xcorr, pzmap, kovarians, box_cox, tacf, acf, naive_pred
from tsa_lth.modelling import estimateARMA, polydiv, PEM
from tsa_lth.tests import whiteness_test, check_if_normal, test_mean, check_stationarity
from tools import simulate_data, cross_corr_plot, plot_data, my_filter,compute_ccf, datasplit, ARMA


PLOT = False  # True to show plots, False to hide them
if not PLOT:
    matplotlib.use("Agg")

if not PLOT:
    def disabled_show(*args, **kwargs):
        plt.close("all")

    plt.show = disabled_show


# =============Load  data==================
data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "projectData26.mat")
mat_data = scipy.io.loadmat(data)
nbdData = mat_data['nbdData'].flatten()
tempData = mat_data['tempData'].flatten()
waterflowData = mat_data['waterflowData'].flatten()

# Daily dates: day 1 = 1 Jan 1988 (same convention as tsa26_benchmark.py)
dates = pd.date_range(start='1988-01-01', periods=len(waterflowData), freq='D')
 

##===== Transform-split============= Only if varance increase or normplot is skew. 
#normplot(waterflowData, titleStr="untransformed data")
#lambda_max, offsetValue = box_cox(waterflowData, plotIt=True, transform=False)
#print(lambda_max)

"""plot_data(waterflowData, title="Waterflow", xlable="years", ylable="m^3/s", t=dates)
plot_data(tempData, title="Temperature", xlable="years", ylable="Celsius", t=dates)
plot_data(nbdData,title="Precipitation", xlable="years", ylable="mm", t=dates)"""

waterflowData= np.log(waterflowData,)
#normplot(waterflowData,titleStr="transformed data")

##===== Data-split=============

model_start =365# 365
model_end = 1757
val1_start = 1757
val1_end = val1_start+61
val2_start = val1_start+182
val2_end = val2_start+61


# ======Remove the mean of the data =======     NOT NEEDED IF DIFFERENTIAING 
# The mean comes from the training part only and is used for ALL sets,  
mean = np.mean(waterflowData[model_start:model_end])
mean = 0
train_trimmed_wf = datasplit(waterflowData,start= model_start, end = model_end, mean_value=mean)
val_wf1 = datasplit(waterflowData,start= model_start, end = val1_end, mean_value=mean)
val_wf2 = datasplit(waterflowData,start = model_start, end = val2_end, mean_value=mean)

# =====TRAINING ====


plotACFnPACF(train_trimmed_wf, noLags=450, titleStr="Transformed Waterflow data") # SLOW DECAY ACF, DIFF, we have a unit root?

d_wf = my_filter(np.array([1,-1]), [1], train_trimmed_wf)   # y(t) - y(t-1)
print(" Mean of the diff.data")
test_mean(d_wf)
check_stationarity(d_wf)
plotACFnPACF(d_wf, noLags=450,includeZeroLag=False)

#A_free = np.array([1,1,1,0,0,0,0,0])        
#C_free = np.array([1,0,1]+364*[0]+[1,1,1]) 

A_free = np.array([1,1,0,0,0,1,0,0])       
C_free = np.array([1,0,1]+362*[0]+[0,1,0])


res, model, acf_est=ARMA(A_free,C_free,d_wf, noLags=450)
check_if_normal(acf_est[1:],which_test='J') # check residuals, so you can trust the whitness test
#normplot(acf_est[1:], titleStr="Är acf koeff normala?") # A complement to the c
whiteness_test(res, alpha=0.05)
model.summary()

print(f'Residual varaince= {np.var(res)}') # Check the varaince
plt.plot(res, label="Estimated residuals", alpha=0.7) # Check so the varaince is even
plt.title(f"ARMA({len(A_free)-1},{len(C_free)-1}): estimated residuals")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.legend()
plt.grid()
plt.show()
#pzmap(model.C, model.A, show=False)


### =======Prediction==================####
A_star = np.convolve(model.A, [1, -1])
print(A_star)
def predict(data,A,C,k, cut = True):
    Fk,Gk = polydiv(C,A,k)
    yhat_k= signal.lfilter(Gk,C,data)
    if cut == True:
        cut = max(len(Gk),len(C)) 
    else: 
        cut = 0
    return yhat_k[cut:],data[cut:], Fk

y_hat, data, Fk = predict(train_trimmed_wf, A_star,model.C,1)
sigma2= np.var(data-y_hat)
print(sigma2)

def evalute (valset, valset_start, valset_end):
    for k in (1,15,30):
        print(f'Prediction k={k}')
        y_hat, y,FK=predict(valset,A_star,model.C,k, cut = True)
        res = (y-y_hat)

        # CHANGED: split is computed first, and res_val / y_val are cut with it
        cut = len(valset) - len(y)                  # samples removed by predict()
        split = (valset_start - model_start) - cut     # index in y where validation starts
        N_val = valset_end - valset_start                # 60 samples
        res_val = res[split:split + N_val]
        y_val   = y[split:split + N_val]
        assert len(res_val) == N_val                 # ADDED: sanity check
        test_ind = np.arange(valset_start-model_start, valset_end - model_start)

        ynaive, var_naive,  e_naive  = naive_pred(valset,test_ind , k)# Last observed

        print(f'  mean of res: {np.mean(res_val):.3f} expected=0')
        # Q2: theoretical vs estimated variance
        theo_var = sigma2 * np.sum(FK**2)
        print(f'  theoretical var: {theo_var:.3f}   residual estimated var: {np.var(res_val):.3f}')
        print(f'  The variance of the validations data is    {np.var(y_val):7.2f}')
        print(f'  The model explains {100*(1-np.var(res_val, ddof=0)/np.var(y_val, ddof=0)):.1f}% of the variance.')
        # Q3: 95% confidence intervals
        c_t = 1.96 * np.sqrt(theo_var)                 # theoretical
        c_true = 1.96 * np.sqrt(np.var(res_val))           # from the data
        c_true_low = np.mean(res_val) - c_true
        c_true_high = np.mean(res_val) + c_true
        print(f'  theoretical 95% CI: [{-c_t:.3f}, {c_t:.3f}]')
        print(f'  estimated   95% CI: [{c_true_low:.3f}, {c_true_high:.3f}]')

        # Q4: percentage outside the theoretical
        outside = (np.sum(res_val > c_t) + np.sum(res_val < -c_t)) / len(res_val) * 100
        print(f'  outside CI: {outside:.1f}%  (expected ~5%)')

        # Q5: plots
        t = np.arange(valset_start, valset_end)
        # Only plot validation data
        y_hat_val = y_hat[split:split + N_val]

        fig, ax = plt.subplots(2, 1, figsize=(14, 7))
        fig.suptitle(f'Waterflow validation predictions (k={k})', fontsize=14)
        ax[0].plot(t, np.exp(y_val + mean), label='Waterflow data')
        ax[0].plot(t, np.exp(ynaive + mean), label=f'{k}-step naive prediction')        
        ax[0].plot(t, np.exp(y_hat_val + mean), label=f'{k}-step prediction')
        ax[0].fill_between(
            t,
            np.exp(y_hat_val + mean - c_t),
            np.exp(y_hat_val + mean + c_t),
            alpha=0.2,
            label='95% prediction interval'
        )
        ax[0].set_ylabel('Flow m^3 /s')
        ax[0].legend()
        ax[0].grid(True)

        """ax[1].plot(t, res_val, label='prediction error (log)')
        ax[1].axhline(c_t, color='r', ls='--')
        ax[1].axhline(-c_t, color='r', ls='--')
        ax[1].set_ylabel('Log error')
        ax[1].legend()
        ax[1].grid(True)"""

        for a in ax:
            a.set_xlabel('Sample index')
        plt.tight_layout()
        plt.show()

        if k ==1:
            print("whitness test for resdiduals, bara för K=1")
            acf_est = acf(res_val)
            check_if_normal(acf_est[1:],which_test='J')
            normplot(acf_est[1:], titleStr="acf coeff normala")
            whiteness_test(res_val)
            plotACFnPACF(res_val, noLags=15,includeZeroLag=False)


        lags, r = compute_ccf(res_val, res_val, maxlag=k + 10)
        plt.figure(figsize=(14, 3))

        plt.stem(lags, r)
        plt.axvline(k - 1, color='r', ls='--'); plt.axvline(-(k - 1), color='r', ls='--')
        # ADDED: significance bounds
        plt.axhline(1.96/np.sqrt(len(res_val)), color='g', ls=':')
        plt.axhline(-1.96/np.sqrt(len(res_val)), color='g', ls=':')
        plt.title(f'ACF of prediction error, k={k} (should be ~0 beyond lag {k-1})')
        plt.grid(True); plt.show()  
        plt.close(fig)
        
        if k==1 or k==15: # beacuse we do not have enhgu lags o.w since just 60
            print("Testet nedan är ett komplement till min ccf plot")
            acf_est = acf(res_val, k + 20)            # needs `acf` imported, see below
            check_if_normal(acf_est[k:], which_test='D')
            normplot(acf_est[k:], titleStr='ACF coeff normala')
        ### ======== Naive comparison (original domain) =========
        ynaive_v = np.exp(ynaive + mean)
        y_true = np.exp(y_val + mean)
        y_model = np.exp(y_hat_val + mean)
        e_model = y_true - y_model
        e_naive_v = y_true - ynaive_v
        var_y = np.var(y_true)

        # Variance of prediction errors
        v_model = np.var(e_model)
        v_naive = np.var(e_naive_v)

        # MSE
        m_model = np.mean(e_model**2)
        m_naive = np.mean(e_naive_v**2)

        print(f'  Error variance model: {v_model:.4f} | naive: {v_naive:.4f}')
        print(f'  MSE model: {m_model:.4f} | naive: {m_naive:.4f}')
        print(f'  NMSE model: {m_model/var_y:.3f} | naive: {m_naive/var_y:.3f}')

evalute(val_wf1, val1_start, val1_end)
evalute(val_wf2, val2_start, val2_end)

# Save beside your modelling script.
model_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "waterflow_model.npz",
)

np.savez(
    model_path,
    A=np.asarray(model.A, dtype=float),
    C=np.asarray(model.C, dtype=float),
)

print("Saved model to:", model_path)

print(mean)


