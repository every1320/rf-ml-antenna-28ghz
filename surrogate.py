# -*- coding: utf-8 -*-
"""
surrogate.py - 대리모델 3종

  1) Linear  : 선형회귀 (비교 기준)
  2) GP      : 가우시안 프로세스 - CST 결과만으로 학습
  3) MF      : 다중충실도(physics + GP) - '공식 모델 예측값'을 CST 눈금에 맞추고 남는 차이를 GP로 보정
               y_CST(x) ≈ ρ·y_공식(x) + b + GP_차이(x)
               공식 모델이 큰 흐름(L이 길면 주파수가 내려감)을 이미 알고 있으므로
               GP는 작은 보정만 배우면 됨 -> CST 횟수가 적을 때 특히 유리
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
# 공식 모델의 공진은 CST보다 2~3 GHz 높아 32 GHz를 넘을 수 있으므로,
# 공진주파수·최소 S11은 넓은 주파수 구간(18~40 GHz, 10 MHz 간격)에서 찾는다 (32 GHz에서 잘림 방지)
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
    """정규화 공간의 무작위 후보 (급전 제약 xf < L/2 - 0.1 만족분만)"""
    rng = np.random.default_rng(seed)
    U = rng.random((n, len(cfg.PARAM_NAMES)))
    X = from_unit(U)
    iL, ix = cfg.PARAM_NAMES.index("L"), cfg.PARAM_NAMES.index("xf")
    return U[X[:, ix] < X[:, iL] / 2 - 0.1]


# ------------------------------------------------------------------
# 공식 모델(저충실도) 특징값 - 여러 설계를 한 번에 계산 (벡터화)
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
    다중충실도 모델 (Kennedy-O'Hagan 자기회귀 구조의 단순화 버전)
        y_CST(x) ≈ ρ · y_공식(x) + b + δ(x)
    ρ, b : 공식 모델 값을 CST 눈금에 맞추는 직선 (최소제곱)
    δ(x) : 남는 차이를 GP로 학습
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
    """CST 데이터만 쓰는 GP (MFModel과 같은 사용법)"""

    def __init__(self, target, seed=0):
        self.target, self.gp = target, make_gp(seed)

    def fit(self, X_mm, y):
        self.gp.fit(to_unit(X_mm), np.asarray(y, float))
        return self

    def predict(self, X_mm, return_std=False):
        return self.gp.predict(to_unit(X_mm), return_std=return_std)


def best_model_class(metrics_csv, target):
    """5주차 교차검증에서 MAE가 더 작았던 모델(GP 또는 MF)을 고른다"""
    import pandas as pd
    m = pd.read_csv(metrics_csv).set_index("target")
    mf, gp = m.loc[target, "MF (formula+GP)_MAE"], m.loc[target, "GP_MAE"]
    return (MFModel, "multi-fidelity") if mf <= gp else (GPModel, "GP (CST only)")
