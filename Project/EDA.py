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
# Import and reload to get the latest changes
import tsa_lth.analysis
import tsa_lth.modelling
import tsa_lth.tests
importlib.reload(tsa_lth.analysis)
importlib.reload(tsa_lth.modelling)
importlib.reload(tsa_lth.tests)


from tsa_lth.analysis import plotACFnPACF, normplot, xcorr, pzmap, kovarians, box_cox, tacf
from tsa_lth.modelling import estimateARMA, polydiv, PEM
from tsa_lth.tests import whiteness_test, check_if_normal, test_mean

def compute_ccf(x, y, maxlag):
    Cxy = np.correlate(y - np.mean(y), x - np.mean(x), mode='full')
    Cxy = Cxy / (np.std(y) * np.std(x) * len(y))
    lags = np.arange(-maxlag, maxlag + 1)
    mid = len(Cxy) // 2
    Cxy = Cxy[mid - maxlag:mid + maxlag + 1]
    return lags, Cxy

# =============Load  data==================
data = '/Users/gustafutterstrom/Desktop/Utbildning/Progg/ClonedRepos/TimeSeriesAnalysis_Project/Project/projectData26.mat'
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

def my_filter(A, C, y):
    
    e_hat = signal.lfilter(A, C, y)
    na=len(A)-1
    return e_hat[na:]

##===== Transform-split=============

"""lambda_max, offsetValue = box_cox(waterflowData, plotIt=True, transform=False)
print(lambda_max)
plot_data(waterflowData)"""
waterflowData= np.log(waterflowData)

##===== Data-split=============
train_trimmed_wf = waterflowData[365:1820] # excluding the first year (outlier)-the acf and tacf looks similar no need tor educe outliters
val_wf1= waterflowData[1820:1880]
val_wf2= waterflowData[1940:2000]
print(len(train_trimmed_wf))
print(len(val_wf1))
print(len(val_wf2))

"""
plot_data(waterflowData)
tacf(waterflowData,plotIt=True)
plotACFnPACF(waterflowData)
tacf(train_trimmed_wf,plotIt=True)
plotACFnPACF(train_trimmed_wf)
"""

# ======Remove the mean of the data =======

test_mean(train_trimmed_wf)
mean= np.mean(train_trimmed_wf)
train_trimmed_wf-=mean
test_mean(train_trimmed_wf)
val_wf1-=mean


def ARMA(A_free,C_free,data, noLags=450):

    model_s = estimateARMA(data, A=len(A_free)-1, C=len(C_free)-1,A_free=A_free,C_free=C_free, plot=False)
    e_hat = my_filter(model_s.A, model_s.C, data)
    model_s.summary()
    #plotACFnPACF(e_hat, noLags = noLags)
    return e_hat, model_s

def res_check_white(res, noLags=450):
    acf_est,_=plotACFnPACF(res, noLags=noLags, signLvl=0.05,return_val=True)
    normplot(res)
    check_if_normal(acf_est[1:], which_test='J')
    whiteness_test(res, alpha=0.05)

# =====ARIMA=====

"""A_free = np.array([1,1,1]+363*[0]+[1,1,1]) #- funkar likta bra med 363 +[1,1]
C_free = np.array([1,1,1])
res=ARMA(A_free,C_free,train_trimmed_wf, noLags=450)
res_check_white(res)"""

plotACFnPACF(train_trimmed_wf, noLags=450, titleStr="Transformed Waterflow data")

d_wf = my_filter(np.array([1,-1]), [1], train_trimmed_wf)   # y(t) - y(t-1)
plotACFnPACF(d_wf, noLags=450)
A_free = np.array([1,0,1,0,0,0,0,1])        # start with AR(1) on the differenced data
C_free = np.array([1,1,1]) # +363*[0]+[1] We can add this term, it is signifcant but does not make all better. 

res, model=ARMA(A_free,C_free,d_wf, noLags=450)
res_check_white(res)

### =======Prediction========####

A_star = np.convolve(model.A, [1, -1])

def predict(data,A,C,k):
    Fk,Gk = polydiv(C,A,k)
    print(Gk)
    yhat_k= signal.lfilter(Gk,C,data)
    cut = max(len(Gk),len(C))
    return yhat_k[cut+k:],data[cut:-k], Fk


y_hat, data, Fk = predict(train_trimmed_wf, A_star,model.C,1)
sigma2= np.var(data-y_hat)
print(sigma2)

for k in (1,15,30):
    y_hat, y,FK=predict(val_wf1,A_star,model.C,k)
    res = (y-y_hat)
    print(f'  mean of res: {np.mean(res):.3f} expected=0')

    # Q2: theoretical vs estimated variance
    theo_var = sigma2 * np.sum(FK**2)
    print(f'  theoretical var: {theo_var:.3f}   estimated var: {np.var(res):.3f}') # Using the same varaince???

    # Q3: 95% confidence intervals
    c_t = 1.96 * np.sqrt(theo_var)                 # theoretical
    c_true = 1.96 * np.sqrt(np.var(res))           # from the data
    c_true_low = np.mean(res) - c_true
    c_true_high = np.mean(res) + c_true
    print(f'  theoretical 95% CI: [{-c_t:.3f}, {c_t:.3f}]')
    print(f'  estimated   95% CI: [{c_true_low:.3f}, {c_true_high:.3f}]')

    # Q4: percentage outside the theoretical
    outside = (np.sum(res > c_t) + np.sum(res < -c_t)) / len(res) * 100
    print(f'  outside CI: {outside:.1f}%  (expected ~5%)')
    
     # Q5: plots
    fig, ax = plt.subplots(2, 1, figsize=(14, 7))
    ax[0].plot(y, label='svedala')
    ax[0].plot(y_hat, label=f'{k}-step prediction')
    ax[0].legend(); ax[0].grid(True)
    ax[1].plot(res, label='prediction error')
    ax[1].axhline(c_t, color='r', ls='--'); ax[1].axhline(-c_t, color='r', ls='--')
    ax[1].legend(); ax[1].grid(True)
    plt.show()

    lags, r = compute_ccf(res,res, maxlag=k + 10)
    plt.figure(figsize=(14, 3))

    plt.stem(lags, r)
    plt.axvline(k - 1, color='r', ls='--'); plt.axvline(-(k - 1), color='r', ls='--')
    plt.title(f'Covariance of prediction error, k={k} (should be ~0 beyond lag {k-1})')
    plt.grid(True); plt.show()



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


