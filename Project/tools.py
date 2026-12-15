# Import necessary libraries
from matplotlib import dates
import matplotlib.dates as mdates

import numpy as np
import matplotlib.pyplot as plt
import pandas
from scipy import signal
import sys
import os
import importlib
import scipy.io
import pandas as pd

# Add path to tsa_lth library
sys.path.append(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "TimeSeriesAnalysis-main",
        "TimeSeriesAnalysis-main",
    )
)
from tsa_lth.analysis import plotACFnPACF, normplot, pzmap, kovarians, xcorr
from tsa_lth.modelling import estimateARMA, polydiv, estimateBJ, PEM
from tsa_lth.tests import whiteness_test, check_if_normal
from scipy.stats import norm

# Set data directory
DATA_DIR = os.path.join(os.getcwd(), '..', 'data')


def simulate_data(
        
    n, seed=0, A1=None, A2=None, B=None, C=None,
    A3=None, C3=None, var_w=2.0, var_e=1.5,
    clipping=None, bj=False
):
    """
    Simulate n samples after discarding a burn-in period.

    bj=False: ARMA model
        y = (C / A1)e

    bj=True: Box-Jenkins model
        x = (C3 / A3)w
        y = (B / A2)x + (C / A1)e

    Returns
    -------
    x : ndarray or None
        Input signal for BJ; None for ARMA.
    y : ndarray
        Simulated output, containing n samples.
    """
    rng = np.random.default_rng(seed)
    burn_in = 100 if clipping is None else clipping

    if n <= 0 or burn_in < 0:
        raise ValueError("n must be positive and clipping non-negative.")
    if var_e < 0 or var_w < 0:
        raise ValueError("Noise variances must be non-negative.")

    total = n + burn_in

    # Noise-model polynomials: used for both ARMA and BJ
    A1 = np.asarray(A1 if A1 is not None else [1.0, -0.65])
    C = np.asarray(C if C is not None else [1.0])

    # External input: only generated for BJ
    x = None
    if bj:
        A3 = np.asarray(A3 if A3 is not None else [1.0, 0.5])
        C3 = np.asarray(C3 if C3 is not None else [1.0, -0.3, 0.2])
        A2 = np.asarray(A2 if A2 is not None else [1.0, 0.90, 0.78])
        B = np.asarray(B if B is not None else [0, 0, 0, 0, 0.4])

        w = np.sqrt(var_w) * rng.standard_normal(total)
        x = signal.lfilter(C3, A3, w)

    # ARMA noise contribution
    e = np.sqrt(var_e) * rng.standard_normal(total)
    y = signal.lfilter(C, A1, e)

    # Add input contribution for BJ
    if bj:
        y += signal.lfilter(B, A2, x)
        x = x[burn_in:]

    y = y[burn_in:]

    return x, y

# Function to compute cross correlation, xcorr function had the wrong input order of x and y. Also had a lag shift due to filtering but this works. 
def compute_ccf(x, y, maxlag):
    Cxy = np.correlate(y - np.mean(y), x - np.mean(x), mode='full')
    Cxy = Cxy / (np.std(y) * np.std(x) * len(y))
    lags = np.arange(-maxlag, maxlag + 1)
    mid = len(Cxy) // 2
    Cxy = Cxy[mid - maxlag:mid + maxlag + 1]
    return lags, Cxy

def my_filter(A, C, y):
    e_hat = signal.lfilter(A, C, y)
    na=len(A)-1
    return e_hat[na:]

def cross_corr_plot(w_t, eps_t, max_lag, dataname1, dataname2):
    lags, ccf_vals = compute_ccf(w_t, eps_t, maxlag=max_lag)
    _, ax = plt.subplots() 
    ax.stem(lags, ccf_vals, basefmt=' ')
    condInt = 2 / np.sqrt(len(w_t))
    ax.axhline(condInt, color='r', linestyle='--', label='95% confidence')
    ax.axhline(-condInt, color='r', linestyle='--')
    ax.set_xlabel('Lag')
    ax.set_ylabel('CCF')
    ax.set_title(f'Cross-correlation between {dataname1} and {dataname2}')
    plt.grid(True)
    plt.show()

def predict(data,A,C,k, cut = True):
    Fk,Gk = polydiv(C,A,k)
    yhat_k= signal.lfilter(Gk,C,data)
    if cut == True:
        cut = max(len(Gk),len(C)) 
    else: 
        cut = 0
    return yhat_k[cut:],data[cut:], Fk

def load_data():
    data = '/Users/gustafutterstrom/Desktop/Utbildning/Progg/ClonedRepos/TimeSeriesAnalysis_Project/Project/projectData26.mat'
    data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "projectData26.mat")

    mat_data = scipy.io.loadmat(data)
    nbdData = mat_data['nbdData'].flatten()
    tempData = mat_data['tempData'].flatten()
    waterflowData = mat_data['waterflowData'].flatten()

    # Daily dates: day 1 = 1 Jan 1988 (same convention as tsa26_benchmark.py)
    dates = pd.date_range(start='1988-01-01', periods=len(waterflowData), freq='D')

    return dates, waterflowData, tempData, nbdData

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

def datasplit(data,start, end, mean_value):
    """Cut out [start:end] and subtract a given mean (new array, original untouched)."""
    return data[start:end] - mean_value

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

def ARMA(A_free,C_free,data, noLags=450):

    model_s = estimateARMA(data, A=len(A_free)-1, C=len(C_free)-1,A_free=A_free,C_free=C_free, plot=False)
    e_hat = my_filter(model_s.A, model_s.C, data)
    model_s.summary()
    acf_est,pacf=plotACFnPACF(e_hat, noLags = noLags, return_val=True, titleStr="Residuals")
    return e_hat, model_s, acf_est

# Example of Kalman filter
