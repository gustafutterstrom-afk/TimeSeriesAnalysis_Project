# Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import sys
import os
import importlib
import scipy.io
import sys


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



from tsa_lth.analysis import plotACFnPACF, normplot, xcorr, pzmap, kovarians, box_cox, tacf, acf, naive_pred, plotWithConf
from tsa_lth.modelling import estimateARMA, polydiv, PEM
from tsa_lth.tests import whiteness_test, check_if_normal, test_mean

from tools import simulate_data, cross_corr_plot

def compute_ccf(x, y, maxlag):
    Cxy = np.correlate(y - np.mean(y), x - np.mean(x), mode='full')
    Cxy = Cxy / (np.std(y) * np.std(x) * len(y))
    lags = np.arange(-maxlag, maxlag + 1)
    mid = len(Cxy) // 2
    Cxy = Cxy[mid - maxlag:mid + maxlag + 1]
    return lags, Cxy

# =============Load  data==================
data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "projectData26.mat")
mat_data = scipy.io.loadmat(data)
nbdData = mat_data['nbdData'].flatten()
tempData = mat_data['tempData'].flatten()
waterflowData = mat_data['waterflowData'].flatten()

# Daily dates: day 1 = 1 Jan 1988 (same convention as tsa26_benchmark.py)
import pandas as pd
import matplotlib.dates as mdates
dates = pd.date_range(start='1988-01-01', periods=len(waterflowData), freq='D')
 
"""""
print("Keys in .mat file:", mat_data.keys())
print(len(nbdData))
print(len(tempData))
print(len(waterflowData))
print(f"Data shape: {nbdData.shape}")
"""""

# ==========Plot the data=======
def plot_data(data, title="", xlable="", ylable="", t=None):
    """Plot data against dates. Pass t (a slice of `dates`) when plotting a subset."""
    if t is None:
        t = dates[:len(data)]
    plt.figure(figsize=(12, 4))
    plt.plot(t, data)
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    plt.title(title)
    plt.xlabel(xlable)
    plt.ylabel(ylable)
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    plt.close()

def my_filter(A, C, y):
    
    e_hat = signal.lfilter(A, C, y)
    na=len(A)-1
    return e_hat[na:]

##===== Transform-split============= Only if varance increase or normplot is skew. 
#normplot(waterflowData, titleStr="untransformed data")
#plot_data(waterflowData, title="look for variance-välj transform")
#plot_data(tempData, title="look for variance-välj transform")
"""lambda_max, offsetValue = box_cox(waterflowData, plotIt=True, transform=False)
print(lambda_max)
plot_data(waterflowData)"""

#plot_data(waterflowData, title="Waterflow", xlable="years", ylable="m^3/s", t=dates)
#plot_data(tempData, title="Temperature", xlable="years", ylable="Celsius", t=dates)
#plot_data(nbdData,title="Precipitation", xlable="years", ylable="mm", t=dates)
#normplot(waterflowData) Use this in the report to motivate why transform
waterflowData= np.log(waterflowData)
#normplot(waterflowData)


##===== Data-split=============
"""model_start = 365 # 365
model_end = 1820
val1_start = 1820
val1_end = 1880
val2_start = 1940
val2_end = 2000"""

model_start = 180# 365
model_end = 1757
val1_start = 1757
val1_end = val1_start+61
val2_start = val1_start+182
val2_end = val2_start+61

def datasplit(start, end, mean_value):
    """Cut out [start:end] and subtract a given mean (new array, original untouched)."""
    return waterflowData[start:end] - mean_value

"""
plot_data(waterflowData)
tacf(waterflowData,plotIt=True)
plotACFnPACF(waterflowData)
tacf(train_trimmed_wf,plotIt=True)
plotACFnPACF(train_trimmed_wf)
"""
# ======Remove the mean of the data =======     NOT NEEDED IF DIFFERENTIAING 
# The mean comes from the training part only and is used for ALL sets,  
mean = np.mean(waterflowData[model_start:model_end])
mean = 0
train_trimmed_wf = datasplit(start= model_start, end = model_end, mean_value=mean)
val_wf1 = datasplit(start= model_start, end = val1_end, mean_value=mean)
val_wf2 = datasplit(start = model_start, end = val2_end, mean_value=mean)


def ARMA(A_free,C_free,data, noLags=450):

    model_s = estimateARMA(data, A=len(A_free)-1, C=len(C_free)-1,A_free=A_free,C_free=C_free, plot=False)
    e_hat = my_filter(model_s.A, model_s.C, data)
    model_s.summary()
    acf_est,pacf=plotACFnPACF(e_hat, noLags = noLags, return_val=True, titleStr="Residuals")
    return e_hat, model_s, acf_est


# =====TRAINING - ARIMA;SARIMA?=====

"""A_free = np.array([1,1,1]+363*[0]+[1,1,1]) #- funkar likta bra med 363 +[1,1]
C_free = np.array([1,1,1])
res=ARMA(A_free,C_free,train_trimmed_wf, noLags=450)
res_check_white(res)"""

plotACFnPACF(train_trimmed_wf, noLags=450, titleStr="Transformed Waterflow data") # SLOW DECAY ACF, DIFF, we have a unit root?

d_wf = my_filter(np.array([1,-1]), [1], train_trimmed_wf)   # y(t) - y(t-1)
#plot_data(d_wf, title="Differenced training data", t=dates[model_start+1:model_end])
#d_wf=my_filter(np.array([1]+365*[0]+[-1]), [1], d_wf)
print(" Mean of the diff.data")
test_mean(d_wf)
plotACFnPACF(d_wf, noLags=450)
#A_free = np.array([1,1,1,0,0,0,0,0])        # start with AR(1) on the differenced data
#C_free = np.array([1,0,1]+364*[0]+[1,1,1]) # +363*[0]+[1] We can add this term, it is signifcant but does not make all better. 

A_free = np.array([1,1,0,0,0,1,0,0])        # start with AR(1) on the differenced data
C_free = np.array([1,0,1]+362*[0]+[0,1,0])
#C_free = np.array([1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1])
#A_free = np.array([1.000000, 1, 1, 1, 0.000000, 0.000000, 0.000000, 1])
res, model, acf_est=ARMA(A_free,C_free,d_wf, noLags=450)

check_if_normal(acf_est[1:],which_test='J') # check residuals, so you can trust the whitness test
normplot(acf_est[1:], titleStr="Är acf koeff normala?") # A complement to the c
plt.close()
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
#A_star = np.convolve([1]+365*[0]+[-1], [1, -1])
#A_star = np.convolve(model.A, A_star)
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
print(f'ska stämma överen med ovan {sigma2}')


def KalmanARMA(y, A, C, k):

    N = len(y)
    KA = A
    KC = C
    lagA = np.flatnonzero(KA[1:] != 0) + 1
    lagC = np.flatnonzero(KC[1:] != 0) + 1

    noPar = len(lagA) + len(lagC)
    theta0 = np.r_[KA[lagA], KC[lagC]]
    trueParams = theta0.copy()
    xStd = np.zeros((noPar, N))
    xt = np.zeros((noPar, N))
    

    A = np.eye(noPar)
    Rw = np.std(y) * 1e-2
    Re = 1e-9 * np.eye(noPar)
    Rx_t1 = 1e-4 * np.eye(noPar)

    h_et = np.zeros(N)
    yhat = np.full(N,np.nan)
    yhatk = np.full(N, np.nan)

    startInd = max(lagA.max(initial=0),
                   lagC.max(initial=0)) + 1
    #xt[:, startInd] = theta0[:,None]
    xt[:, :startInd] = theta0[:, None]

    for t in range(startInd, N):

        x_t1 = A @ xt[:, t-1]

        C = np.r_[
            -y[t-lagA],
            h_et[t-lagC]
        ]

        yhat[t] = C @ x_t1

        Ry = C @ Rx_t1 @ C.T + Rw
        Kt = Rx_t1 @ C.T / Ry

        h_et[t] = y[t] - yhat[t]

        xt[:, t] = x_t1 + Kt * h_et[t]

        Rx_t = Rx_t1 - np.outer(Kt, Kt) * Ry
        Rx_t1 = A @ Rx_t @ A.T + Re
        xStd[:, t] = np.sqrt(np.diag(Rx_t))

    #########################

        # k-step prediction made at time t, stored at the time it predicts
        if t + k < N:
            y_work = np.r_[y[:t+1], np.zeros(k)]
            e_work = np.r_[h_et[:t+1], np.zeros(k)]
            theta_t = xt[:, t].copy()
            for k0 in range(1, k+1):
                s = t + k0
                Ck = np.r_[-y_work[s-lagA], e_work[s-lagC]]
                y_work[s] = Ck @ theta_t
            yhatk[t+k] = y_work[t+k]

    return yhat, yhatk, xt, startInd, trueParams, xStd,k
 

def Kalman_plot(valset, valstart, yhat, yhatk, xt, xStd,
                trueParams, startInd, k, title=None):

    N = len(valset)
    originalInd = np.arange(N)
    # Plot estimated parameters
    plt.figure(figsize=(12, 6))

    plotWithConf(originalInd,xt[:].T,1.96 * xStd[:].T,trueParams)
    plt.axvline(x=valstart,color='red',linestyle=':',linewidth=1.5,label='Validation starts' )

    plt.title('Estimated ARMA parameters with confidence intervals')
    plt.xlabel('Original dataset index')
    plt.ylabel('Parameter value')
    plt.legend()
    plt.show()


    plt.figure(figsize=(12, 6))
    plt.plot(originalInd,valset,label='Actual',color='green')
    plt.plot(originalInd,yhat,label='One-step prediction')
    plt.plot(originalInd,yhatk,label=f'ARMA {k}-step prediction',linestyle='--')
    plt.axvline(x=valstart,color='red',linestyle=':',linewidth=1.5,label='Validation starts')
    plt.title('ARMA predictions vs actual values')
    plt.xlabel('Original dataset index')
    plt.ylabel(title if title is not None else 'Value')
    plt.legend()
    plt.show()


yhat, yhatk, xt, _, trueParams, xStd, k = KalmanARMA(val_wf1, A_star ,model.C, k=15)

Kalman_plot(val_wf1, val1_start, yhat, yhatk, xt, xStd, trueParams=trueParams, startInd=0, k=k)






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
        # ADDED: one date per sample in y (predict() removed the first `cut` samples)
        t = dates[model_start + cut : model_start + cut + len(y)]

        fig, ax = plt.subplots(2, 1, figsize=(14, 7))
        ax[0].plot(t, np.exp(y + mean), label='Waterflow data')
        ax[0].plot(t, np.exp(y_hat + mean), label=f'{k}-step prediction')
        #ax[0].plot(t[60:], np.exp(sim_y), label='Waterflow data')
        ax[0].fill_between(t, np.exp(y_hat + mean - c_t), np.exp(y_hat + mean + c_t),
                           alpha=0.2, label='95% prediction interval')
        ax[0].axvline(x=t[split], color='red', linestyle=':', label='Prediction starts')
        ax[0].set_ylabel('Flow'); ax[0].legend(); ax[0].grid(True)

        ax[1].plot(t, res, label='prediction error (log)')
        ax[1].axhline(c_t, color='r', ls='--'); ax[1].axhline(-c_t, color='r', ls='--')
        ax[1].axvline(x=t[split], color='red', linestyle=':')
        ax[1].set_ylabel('Log error'); ax[1].legend(); ax[1].grid(True)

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
        ### ========Naive =========

        test_ind = np.arange(valset_start, valset_end)
        _, var_naive,  e_naive  = naive_pred(waterflowData, test_ind, k)
        _, var_season, e_season = naive_pred(waterflowData, test_ind, k, season_k=365)
        print(f'  var model: {np.var(res_val):.4f} | naive: {var_naive:.4f} | seasonal naive: {var_season:.4f}')
        print(f'  ratio model/naive: {np.var(res_val)/var_naive:.2f}   model/seasonal: {np.var(res_val)/var_season:.2f}')
        print(f'  The model explains {100*(1-np.var(res_val, ddof=0)/np.var(y_val, ddof=0)):.1f}% of the variance.')
        print(f'  Amount predicted by the naive is             {(1 - var_naive/np.var(y_val, ddof=0))*100:5.2f}%')

#evalute(val_wf1, val1_start, val1_end)
#evalute(val_wf2, val2_start, val2_end)





