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


# Example of Kalman filter

# Simulate N samples of a process to test your code.
y = ?                       # Simulated data          

# Define the state space equations. 
A   = ?
Re  = ?                     # State covariance matrix
Rw  = ?                     # Observation variance

# Set some initial values
Rx_t1 = ? * np.eye(?)       # R_{1|0}^{x,x}
h_et  = np.zeros(?)         # Estimated prediction error.
xt    = np.zeros((?, ?))    # Estimated states. 
yhat1 = np.zeros(?)         # Estimated 1-step prediction.
yhat2 = np.zeros(?)         # Estimated 2-step prediction.

# Where should the loop start and stop?
for t in range(?, ?):

   # Update the predicted state 
    x_t1 = A @ xt[:, t-1]               # x_{t|t-1} 
    Ct = ?                              # C_{t|t-1}
    
    # Update the parameter estimates.
    Ry = ?                              # R_{t|t-1}^{y,y}
    Kt = ?                              # K_t
    yhat = Ct @ x_t1                    # \hat{y}_{t|t-1}.
    h_et[t] = y[t] - yhat               # Prediction error,
    xt[:, t] = x_t1 + Kt * h_et[t]      # x_{t|t}

    # Update the covariance matrix estimates.
    Rx_t  = ?                           # R^{x,x}_{t|t}
    Rx_t1 = ?                           # R^{x,x}_{t+1|t} 

    # Form \hat{y}_{t+1|t}.
    Ct1 = ?                             # C_{t+1|t}
    yhat1[t+1] = Ct1 @ xt[:, t]         # \hat{y}_{t+1|t} 

    # Form \hat{y}_{t+2|t}.
    Ct2 = ?                             # C_{t+2|t}
    yhat2[t+2] = Ct2 @ xt[:, t]         # \hat{y}_{t+2|t}