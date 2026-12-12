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
from scipy.signal import lfilter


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


from tsa_lth.analysis import plotACFnPACF, normplot, plotWithConf, xcorr, pzmap, kovarians, box_cox, tacf, acf, naive_pred
from tsa_lth.modelling import estimateARMA, polydiv, PEM, MultiInputPEM
from tsa_lth.tests import whiteness_test, check_if_normal, test_mean, check_stationarity
from tools import simulate_data, cross_corr_plot, KalmanARMA


# Import necessary libraries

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

### Manually added polynomials
BJ_MODEL = {
    'B1': [0.0148591132462216, 0.0, 0.0, 0.0, 0.0, -0.07092438488293153, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.03417655820949081],
    'B2': [-0.011022856086451455, 0.04454517415165015, 0.0243639571399668, 0.06487364028510374, 0.08938157894884464],
    'F1': [1.0, -0.22713360554306533, -0.7311393710678615],
    'F2': [1.0, -0.7249177901952308, -0.2673906186017444],
    'C': [1.0, -0.18727932436794847],
    'D': [1.0, -1.1036630715073938, 0.0, 0.0, 0.0, 0.11705152174914989],
    'y_mean': 20.395871559633026,
    'x1_mean': 7.592935779816513,
    'x2_mean': 0.0,
}





### Pipeline for the ARMA models predicted by Kalman

B1, B2 = BJ_MODEL['B1'], BJ_MODEL['B2']
F1, F2 = BJ_MODEL['F1'], BJ_MODEL['F2']

temp_kf = KalmanARMA(A_temp, C_temp, Rw_temp)
rain_kf = KalmanARMA(A_rain, C_rain, Rw_rain)
noise_kf = KalmanARMA(foundModel.D, foundModel.C, np.var(foundModel.resid))

z = y - lfilter(B1, F1, x1) - lfilter(B2, F2, x2)

k = 15
season = 365
leads = np.arange(1, k + 1)
yhatk = np.full(len(y), np.nan)

for t in range(len(y) - k):
    rain_kf.update(x2[t])
    noise_kf.update(z[t])

    if t < season:
        continue

    temp_kf.update(x1[t] - x1[t - season])

    # Restore temperature levels. For k=15 or 30 these seasonal values are observed.
    temp_path = temp_kf.forecast(k) + x1[t + leads - season]
    rain_path = rain_kf.forecast(k)
    noise_path = noise_kf.forecast(k)

    effect1 = lfilter(B1, F1, np.r_[x1[:t + 1], temp_path])[-k:]
    effect2 = lfilter(B2, F2, np.r_[x2[:t + 1], rain_path])[-k:]

    flow_path = effect1 + effect2 + noise_path
    yhatk[t + k] = flow_path[-1]