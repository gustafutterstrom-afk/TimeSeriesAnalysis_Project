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
from scipy.stats import skew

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
from tsa_lth.modelling import estimateARMA, polydiv, PEM, MultiInputPEM
from tsa_lth.tests import whiteness_test, check_if_normal, test_mean, check_stationarity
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
dates = pd.date_range(start='1988-01-01', periods=len(nbdData), freq='D')
 
"""print("Keys in .mat file:", mat_data.keys())
print(len(nbdData))
print(len(tempData))
print(len(waterflowData))
print(f"Data shape: {nbdData.shape}")"""

import numpy as np

def rain_to_snowmelt(temp, rain, melt_factor=2.0, initial_snow=0.0):
    """Return daily liquid input and the snow reserve at the end of each day."""
    liquid = np.zeros(len(temp))
    reserve = np.zeros(len(temp))
    snow = initial_snow

    for day, (degrees, amount) in enumerate(zip(temp, rain, strict=True)):
        if degrees < 0:
            snow += amount
        else:
            melt = min(snow, melt_factor * degrees)
            snow -= melt
            liquid[day] = amount + melt

        reserve[day] = snow

    return liquid, reserve

# ==========Plot the data=======
def plot_data(data,data2=None,title="", xlable="", ylable="", t=None):
    """Plot data against dates. Pass t (a slice of `dates`) when plotting a subset."""
    if t is None:
        t = dates[:len(data)]
    plt.figure(figsize=(12, 4))
    plt.plot(t, data, label="Rain")
    if data2 is not None:
        plt.plot(t, data2, label="Liquid")
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    plt.title(title)
    plt.xlabel(xlable)
    plt.ylabel(ylable)
    plt.grid(True)
    plt.tight_layout()
    plt.legend()
    plt.show()
    plt.close()

def my_filter(A, C, y):
    
    e_hat = signal.lfilter(A, C, y)
    na=len(A)-1
    return e_hat[na:]

#========== Only if varance increase or normplot is skew. 

plot_data(nbdData, title=" NbdData")
# Identify missing values (-1)
missing = (nbdData == -1)
zero_nbr = (nbdData == 0)

# Total number of missing values
n_missing = missing.sum()
zeros = zero_nbr.sum()
print(n_missing, "of", len(nbdData))
print(zeros, "of", len(nbdData))
print(zeros+n_missing, "total")
print("% no percip:",(zeros+n_missing)/len(nbdData))
nbdData_wminus = nbdData.copy()
nbdData_wminus[nbdData_wminus == -1] = 0
df = pd.DataFrame({
    "date": dates,
    "precipitation": nbdData_wminus
})
df["date"] = pd.to_datetime(df["date"])
df = df.set_index("date")
total_precipitation = df["precipitation"].sum()
print("Total precipitation:", total_precipitation, "mm")
annual_precipitation = df["precipitation"].resample("YE").sum()
print(annual_precipitation)



plot_data(tempData, title=" TempData")
liquid, _ = rain_to_snowmelt(temp=tempData, rain= nbdData_wminus) 
plot_data(data=nbdData_wminus, data2=liquid, title="Liquid")

"""# Find consecutive runs of missing values
d = np.diff(np.concatenate(([0], missing.astype(int), [0])))

starts = np.where(d == 1)[0]
ends = np.where(d == -1)[0] - 1

run_lengths = ends - starts + 1

print("Number of gaps:", len(run_lengths))
print("Longest gap:", run_lengths.max() if len(run_lengths) else 0)
print("Gap lengths:", run_lengths)

df = pd.DataFrame({'missing': missing, 'month': dates.month}, index=dates)

# 1. % missing per calendar month (all years pooled)
by_month = df.groupby('month')['missing'].mean() * 100
print(by_month.round(1))

# 2. % missing per year-month
by_ym = df['missing'].groupby(df.index.to_period('M')).mean() * 100

# 4. Plots
fig, ax = plt.subplots(3, 1, figsize=(12, 9))

ax[0].plot(dates, missing.astype(int), drawstyle='steps')
ax[0].set_title('Missing days (1 = missing)')

ax[1].bar(by_month.index, by_month.values)
ax[1].set_xticks(range(1, 13))
ax[1].set_xlabel('Month')
ax[1].set_title('% missing per calendar month')

ax[2].bar(range(len(by_ym)), by_ym.values)
ax[2].set_xticks(range(0, len(by_ym), 6))
ax[2].set_xticklabels([str(x) for x in by_ym.index[::6]], rotation=45)
ax[2].set_title('% missing per year-month')

plt.tight_layout()
plt.show()

print(nbdData[:50])          # first 50 values"""

lambda_max, offsetValue = box_cox(nbdData_wminus, plotIt=True, transform=False)
#print(lambda_max)
#normplot(nbdData_wminus) #Use this in the report to motivate why transform

skewness = skew(nbdData_wminus, nan_policy='omit')
print("Skewness:", skewness)
#nbdData_wminus= np.log1p(nbdData_wminus)
skewness = skew(nbdData_wminus, nan_policy='omit')
print("Skewness:", skewness)
#normplot(nbdData_wminus)

check_stationarity(nbdData_wminus)
test_mean(nbdData_wminus)

##===== Data-split=============
"""model_start = 0 # 365
model_end = 1757
val1_start = 1757
val1_end = val1_start+61
val2_start = val1_start+182
val2_end = val2_start+61"""

model_start = 0 # 365
model_end = 1820-365
val1_start = 1820-365
val1_end = 1880
val2_start = 1940
val2_end = 2000

def datasplit(data,start, end, mean_value):
    """Cut out [start:end] and subtract a given mean (new array, original untouched)."""
    return data[start:end] - mean_value

"""
plot_data(waterflowData)
tacf(waterflowData,plotIt=True)
plotACFnPACF(waterflowData)
tacf(train_trimmed_wf,plotIt=True)
plotACFnPACF(train_trimmed_wf)
"""

# ======Remove the mean of the data =======     NOT NEEDED IF DIFFERENTIAING 
# The mean comes from the training part only and is used for ALL sets,  
mean = np.mean(nbdData_wminus[model_start:model_end])
mean = 0
train_trimmed_wf = datasplit(nbdData_wminus,start= model_start, end = model_end, mean_value=mean)
val_wf1 = datasplit(nbdData_wminus,start= model_start, end = val1_end, mean_value=mean)
val_wf2 = datasplit(nbdData_wminus,start = model_start, end = val2_end, mean_value=mean)


def ARMA(A_free,C_free,data, noLags=450):

    model_s = estimateARMA(data, A=len(A_free)-1, C=len(C_free)-1,A_free=A_free,C_free=C_free, plot=False)
    e_hat = my_filter(model_s.A, model_s.C, data)
    model_s.summary()
    acf_est,pacf=plotACFnPACF(e_hat, noLags = noLags, return_val=True, titleStr="Residuals")
    return e_hat, model_s, acf_est

# =====Cross-correlation======
#cross_corr_plot(tempData, waterflowData, max_lag=30)
#cross_corr_plot(nbdData, waterflowData, max_lag=30)

# =====TRAINING - ARIMA;SARIMA?=====


plotACFnPACF(train_trimmed_wf, noLags=450, titleStr="Transformed Waterflow data") # SLOW DECAY ACF, DIFF, we have a unit root?
print(f'N/4={len(train_trimmed_wf)//4}')
#d_wf = my_filter(np.array([1]+364*[0]+[-1]), [1], train_trimmed_wf)   # y(t) - y(t-1) [1]+364*[0]+[-1]

#n_lost = len(train_trimmed_wf) - len(d_wf)          
#plot_data(train_trimmed_wf, title="Differenced training data", t=dates[model_start:model_end])

print(" Mean of the diff.data")
test_mean(train_trimmed_wf)
print(f'N/4={len(train_trimmed_wf)//4}')
#plotACFnPACF(train_trimmed_wf, noLags=450)

### 
A_free = np.zeros(3)
A_free[0] = 1
A_free[1] = 1
A_free[2] = 1
####


### För differentigering med 365
C_free = np.zeros(3)
C_free[0] = 1
C_free[1] = 1


########


res, model, acf_est=ARMA(A_free,C_free,train_trimmed_wf, noLags=50)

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

roots = pzmap(model.C, model.A, show=True, return_val=True)
print(roots)


### =======Prediction==================####

#A_star = np.convolve(model.A,[1]+364*[0]+[-1] )# [#1]+364*[0]+[-1]

def predict(data,A,C,k, cut = True):
    Fk,Gk = polydiv(C,A,k)
    yhat_k= signal.lfilter(Gk,C,data)
    if cut == True:
        cut = max(len(Gk),len(C)) 
    else: 
        cut = 0
    return yhat_k[cut:],data[cut:], Fk


y_hat, data, Fk = predict(train_trimmed_wf, model.A,model.C,1)
sigma2= np.var(data-y_hat)
print(f'ska stämma överen med ovan {sigma2}')

def evalute (valset, valset_start, valset_end):
    for k in (1,15,30):
        print(f'Prediction k={k}')
        y_hat, y,FK=predict(valset,model.A,model.C,k, cut = True)
        res = (y-y_hat)

        # CHANGED: split is computed first, and res_val / y_val are cut with it
        cut = len(valset) - len(y)                  # samples removed by predict()
        split = (valset_start - model_start) - cut     # index in y where validation starts
        N_val = valset_end - valset_start                # 60 samples
        res_val = res[split:split + N_val]
        y_val   = y[split:split + N_val]
        assert len(res_val) == N_val                 # ADDED: sanity check

        test_ind = np.arange(model_start + cut, model_start + cut + len(y))
        rain_orig = nbdData_wminus         # nbdData_wminus is log1p here
        ynaive, var_naive,  e_naive  = naive_pred(rain_orig, test_ind, k)# Last observed value!
        ynaiveS, var_season, e_season = naive_pred(rain_orig, test_ind, k, season_k=365)

        print(f'  mean of res: {np.mean(res_val):.3f} expected=0')

        # Q2: theoretical vs estimated variance
        theo_var = sigma2 * np.sum(FK**2)
        print(f'  theoretical var: {theo_var:.3f}   residual estimated var: {np.var(res_val):.3f}')
        print(f'  The variance of the validations data is    {np.var(y_val):7.2f} (log domain)')
        print(f'  The model explains {100*(1-np.var(res_val, ddof=0)/np.var(y_val, ddof=0)):.1f}% of the variance. (log domain).')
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
        y_o      = y + mean
        yhat_o   = y_hat + mean
        lo_o     = y_hat + mean - c_t       # monotone transform keeps the 95% coverage
        hi_o     = y_hat + mean + c_t


        fig, ax = plt.subplots(2, 1, figsize=(14, 7))
        ax[0].plot(t,y_o, label='Tempdata')
        ax[0].plot(t, yhat_o, label=f'{k}-step prediction')
        ax[0].plot(t, ynaive, label=f'{k}-step naive prediction')
        ax[0].plot(t, ynaiveS, ':',  label='Seasonal naive (365)')
        ax[0].fill_between(t, lo_o, hi_o,
                           alpha=0.2, label='95% prediction interval')
        ax[0].axvline(x=t[split], color='red', linestyle=':', label='Prediction starts')
        ax[0].set_ylabel('Precipitation [mm]'); ax[0].legend(); ax[0].grid(True)

        ax[1].plot(t, res, label='prediction error (log1p domain)')
        ax[1].axhline(c_t, color='r', ls='--'); ax[1].axhline(-c_t, color='r', ls='--')
        ax[1].axvline(x=t[split], color='red', linestyle=':')
        ax[1].set_ylabel('Error (log1p)'); ax[1].legend(); ax[1].grid(True)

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
        y_true   = y[v] + mean          # validation data, original domain
        y_model   = y_hat[v] + mean
        ynaive_v  = ynaive[v]
        ynaiveS_v = ynaiveS[v]

        # sanity check, should print True
        print(np.allclose(ynaive_v, nbdData_wminus[valset_start - k : valset_end - k]))
        e_model  = y_true-y_model                   # y - y_hat (the mean cancels)
        e_naive_v  = y_true - ynaive_v
        e_season_v = y_true - ynaiveS_v

        var_y = np.var(y_true)                # variance of the validation data (same as np.var(y_true))

        # variance of the errors (as in your original prints)
        v_model, v_naive, v_season = np.var(e_model), np.var(e_naive_v), np.var(e_season_v)
        # MSE, as the project defines it (does not subtract the mean error)
        m_model, m_naive, m_season = np.mean(e_model**2), np.mean(e_naive_v**2), np.mean(e_season_v**2)

        print(f'  var of errors   model: {v_model:.4f} | naive: {v_naive:.4f} | seasonal naive: {v_season:.4f}')
        print(f'  NMSE            model: {m_model/var_y:.3f} | naive: {m_naive/var_y:.3f} | seasonal naive: {m_season/var_y:.3f}')
        print(f'  ratio model/naive: {m_model/m_naive:.2f}   model/seasonal: {m_model/m_season:.2f}')
        print(f'  The model explains          {100*(1 - m_model/var_y):6.1f}% of the variance.')
        print(f'  The naive explains          {100*(1 - m_naive/var_y):6.1f}%')
        print(f'  The seasonal naive explains {100*(1 - m_season/var_y):6.1f}%')

evalute(val_wf1, val1_start, val1_end)
#evalute(val_wf2, val2_start, val2_end)

np.savez(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "nbd_model.npz"),
    A=model.A,
    C=model.C,
    mean=float(mean),  # Currently zero in your script
)


def print_np(name, p):
    vals = ", ".join(f"{c:.6f}" for c in np.asarray(p, dtype=float))
    print(f"{name} = np.array([{vals}])")

print_np("A", model.A)
print_np("C", model.C)
print("MEAN", mean)
"""

A_free = np.array([1, 1, 1] + 362*[0] + [1,1])   # a1, a2, a365 free
C_free = np.array([1, 1])
resS = ARMA(A_free, C_free, train_trimmed_wf)
res_check_white(resS)

d_wf = my_filter(np.array([1, -1]), [1], train_trimmed_wf)   # y(t) - y(t-1)
A_free = np.array([1, 1])        # start with AR(1) on the differenced data
C_free = np.array([1, 1])

#A_free = np.array([1,1])
res=ARMA(A_free,C_free,d_wf, noLags=450)

res_check_white(res)

##===== SARIMA======

A_free=np.array([1,1])
C_free=np.array([1,1]+362*[0]+[1,1,1])
C_free1=np.array([1,1])
A365= np.array([1]+364*[0]+[1,1])# Should be -1 to remove
#A = np.array([1,1,1])
#A_star = np.convolve(A365, A)
deseason_wf_train= my_filter(A365,[1],train_trimmed_wf)
resS=ARMA(A_free,C_free,deseason_wf_train)
res_check_white(resS)
#model_s.summary()
"""