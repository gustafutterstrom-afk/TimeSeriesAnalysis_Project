from __future__ import annotations

# Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import sys
import os
import importlib
import scipy.io
import sys
import argparse
import csv
from pathlib import Path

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


import numpy as np


class KalmanARMA:
    def __init__(self, A, C, Rw, drift=1e-9, initial_variance=1e-4):
        A, C = np.asarray(A, dtype=float), np.asarray(C, dtype=float)
        self.ar_lags = np.flatnonzero(A[1:]) + 1
        self.ma_lags = np.flatnonzero(C[1:]) + 1
        self.theta = np.r_[A[self.ar_lags], C[self.ma_lags]]

        identity = np.eye(len(self.theta))
        self.P = initial_variance * identity
        self.Q = drift * identity
        self.Rw = Rw
        self.values = []
        self.errors = []

    def _row(self, values, errors):
        ar = [-values[-d] if len(values) >= d else 0.0 for d in self.ar_lags]
        ma = [errors[-d] if len(errors) >= d else 0.0 for d in self.ma_lags]
        return np.array(ar + ma)

    def update(self, observed):
        Ct = self._row(self.values, self.errors)
        prediction = Ct @ self.theta
        error = observed - prediction

        P_prior = self.P + self.Q  # Random walk, so the state transition is I.
        variance = Ct @ P_prior @ Ct + self.Rw
        gain = P_prior @ Ct / variance

        self.theta += gain * error
        self.P = P_prior - variance * np.outer(gain, gain)
        self.values.append(observed)
        self.errors.append(error)
        return prediction

    def forecast(self, k):
        values = self.values.copy()
        errors = self.errors.copy()
        path = np.empty(k)

        for h in range(k):
            path[h] = self._row(values, errors) @ self.theta
            values.append(path[h])
            errors.append(0.0)

        return path