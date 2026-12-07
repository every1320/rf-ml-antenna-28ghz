# -*- coding: utf-8 -*-
"""
surrogate.py - three surrogate models

  1) Linear  : linear regression (baseline)
  2) GP      : Gaussian process trained on CST results only
  3) MF      : multi-fidelity (physics + GP) - scale the formula prediction to CST, then correct the rest with a GP
               y_CST(x) ≈ ρ·y_formula(x) + b + GP_residual(x)
               The formula already knows the main trend (longer L -> lower frequency),
               so the GP only learns a small correction -> strongest when CST runs are few
"""
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

import config as cfg
from lowfi_model import lowfi_s11, patch_quantities

warnings.filterwarnings("ignore", category=ConvergenceWarning)

LO = np.array([cfg.PARAM_BOUNDS[k][0] for k in cfg.PARAM_NAMES])
HI = np.array([cfg.PARAM_BOUNDS[k][1] for k in cfg.PARAM_NAMES])
FREQ = np.linspace(cfg.F_MIN, cfg.F_MAX, cfg.N_FREQ)
_BAND = (FREQ >= cfg.BAND[0]) & (FREQ <= cfg.BAND[1])
# The formula resonance is 2-3 GHz above CST and can exceed 32 GHz, so the resonance and
# minimum S11 are searched on a wide grid (18-40 GHz, 10 MHz step) to avoid clipping at 32 GHz
FREQ_WIDE = np.linspace(18e9, 40e9, 2201)


def to_unit(X):
    return (np.asarray(X, float) - LO) / (HI - LO)


def from_unit(U):
    return LO + np.asarray(U, float) * (HI - LO)


def make_gp(seed=0):
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=[0.5] * len(cfg.PARAM_NAMES), length_scale_bounds=(0.1, 10.0), nu=2.5)
              + WhiteKernel(1e-2, (1e-4, 1e0)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5, random_state=seed)


def random_candidates(n, seed=0):
    """Random candidates in normalized space (only those meeting the feed constraint xf < L/2 - 0.1)"""
    rng = np.random.default_rng(seed)
    U = rng.random((n, len(cfg.PARAM_NAMES)))
    X = from_unit(U)
    iL, ix = cfg.PARAM_NAMES.index("L"), cfg.PARAM_NAMES.index("xf")
    return U[X[:, ix] < X[:, iL] / 2 - 0.1]


# ------------------------------------------------------------------
# Formula-model (low-fidelity) features for many designs at once (vectorized)
# ------------------------------------------------------------------
def lowfi_features(X_mm, chunk=2000):
    """X_mm: (n,3) [L,W,xf] -> dict of arrays: f_res_GHz, s11_min_dB, band_max_dB"""
    X_mm = np.atleast_2d(np.asarray(X_mm, float))
    out = {"f_res_GHz": [], "s11_min_dB": [], "band_max_dB": []}
    for s in range(0, len(X_mm), chunk):
        Xc = X_mm[s:s + chunk]
        rows = []
        for L, W, xf in Xc:
            _, s11 = lowfi_s11({"L": L, "W": W, "xf": xf}, FREQ_WIDE)
            rows.append(np.abs(s11))
        M = 20 * np.log10(np.maximum(np.array(rows), 1e-12))
        i0 = np.argmin(M, axis=1)
        out["f_res_GHz"].append(FREQ_WIDE[i0] / 1e9)
        out["s11_min_dB"].append(M[np.arange(len(M)), i0])
        Mb = M[:, (FREQ_WIDE >= cfg.BAND[0]) & (FREQ_WIDE <= cfg.BAND[1])]
        out["band_max_dB"].append(Mb.max(axis=1))
    return {k: np.concatenate(v) for k, v in out.items()}


class MFModel:
    """
    Multi-fidelity model (simplified Kennedy-O'Hagan autoregressive structure)
        y_CST(x) ≈ ρ · y_formula(x) + b + δ(x)
    ρ, b : straight line that maps the formula values onto CST (least squares)
    δ(x) : remaining difference learned by a GP
    """

    def __init__(self, target, seed=0):
        self.target, self.gp = target, make_gp(seed)

    def fit(self, X_mm, y):
        lf = lowfi_features(X_mm)[self.target]
        y = np.asarray(y, float)
        A = np.column_stack([lf, np.ones_like(lf)])
        self.rho, self.b = np.linalg.lstsq(A, y, rcond=None)[0]
        self.gp.fit(to_unit(X_mm), y - (self.rho * lf + self.b))
        return self

    def predict(self, X_mm, return_std=False):
        base = self.rho * lowfi_features(X_mm)[self.target] + self.b
        if return_std:
            mu, sd = self.gp.predict(to_unit(X_mm), return_std=True)
            return base + mu, sd
        return base + self.gp.predict(to_unit(X_mm))


class GPModel:
    """GP on CST data only (same interface as MFModel)"""

    def __init__(self, target, seed=0):
        self.target, self.gp = target, make_gp(seed)

    def fit(self, X_mm, y):
        self.gp.fit(to_unit(X_mm), np.asarray(y, float))
        return self

    def predict(self, X_mm, return_std=False):
        return self.gp.predict(to_unit(X_mm), return_std=return_std)


def best_model_class(metrics_csv, target):
    """Pick the model (GP or MF) with the lower MAE in the week-5 cross-validation"""
    import pandas as pd
    m = pd.read_csv(metrics_csv).set_index("target")
    mf, gp = m.loc[target, "MF (formula+GP)_MAE"], m.loc[target, "GP_MAE"]
    return (MFModel, "multi-fidelity") if mf <= gp else (GPModel, "GP (CST only)")
