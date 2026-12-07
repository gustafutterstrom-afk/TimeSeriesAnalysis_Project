import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import sys
import os
import importlib
import scipy.io

sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..', 'TimeSeriesAnalysis-main', 'TimeSeriesAnalysis-main')))

from tsa_lth.analysis import plotACFnPACF, plotWithConf, naive_pred,  normplot, pzmap, kovarians, xcorr
from tsa_lth.tests import whiteness_test, check_if_normal
from tsa_lth.modelling import estimateARMA, polydiv, estimateBJ, PEM, MultiInputPEM

from scipy.stats import norm

# Set data directory
DATA_DIR = os.path.join(os.getcwd(), '..', 'data')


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

def cross_corr_plot(w_t, eps_t, max_lag):
    lags, ccf_vals = compute_ccf(w_t, eps_t, maxlag=max_lag)
    _, ax = plt.subplots() 
    ax.stem(lags, ccf_vals, basefmt=' ')
    condInt = 2 / np.sqrt(len(w_t))
    ax.axhline(condInt, color='r', linestyle='--', label='95% confidence')
    ax.axhline(-condInt, color='r', linestyle='--')
    ax.set_xlabel('Lag')
    ax.set_ylabel('CCF')
    ax.set_title('Cross-correlation between w_t and eps_t')
    plt.grid(True)
    plt.show()



    
