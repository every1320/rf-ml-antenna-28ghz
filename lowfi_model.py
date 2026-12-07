# -*- coding: utf-8 -*-
"""
lowfi_model.py - 저충실도(low-fidelity) 물리 모델: 프로브 급전 사각 패치의 전송선 모델

교과서(Balanis, Antenna Theory 14장) 공식을 그대로 코드로 옮긴 것입니다.
1회 계산 0.001초 -> 수천 번 돌릴 수 있지만, EM(CST)보다 부정확합니다.
이 프로젝트의 핵심 아이디어:
    '정확하지만 비싼 CST 결과 소수' + '부정확하지만 공짜인 공식 모델' + 'ML로 둘의 차이 학습'
    = 다중충실도(multi-fidelity) 대리모델

사용:
    from lowfi_model import lowfi_s11
    f, s11 = lowfi_s11({"L": 2.6, "W": 3.55, "xf": 0.6})
"""
import numpy as np
import config as cfg


def patch_quantities(L, W):
    """유효유전율, 가장자리 연장, 공진주파수[Hz], 가장자리 입력저항[ohm], Q"""
    er, h = cfg.SUB_EPS_R, cfg.SUB_H
    c_mm = cfg.C0 * 1e3                                   # mm/s
    e_eff = (er + 1) / 2 + (er - 1) / 2 * (1 + 12 * h / W) ** -0.5
    dL = 0.412 * h * (e_eff + 0.3) * (W / h + 0.264) / ((e_eff - 0.258) * (W / h + 0.8))
    fr = c_mm / (2 * (L + 2 * dL) * np.sqrt(e_eff))
    lam0 = c_mm / fr
    k0h = 2 * np.pi / lam0 * h
    G1 = W / (120 * lam0) * (1 - k0h ** 2 / 24)             # 방사 슬롯 1개 컨덕턴스 (W < λ0)
    R_edge = 1 / (2 * G1)                                   # 상호 컨덕턴스 G12 무시
    Q_rad = c_mm * np.sqrt(e_eff) / (4 * fr * h)            # 얇은 기판 근사
    Q = 1 / (1 / Q_rad + cfg.SUB_TAN_D)                     # 유전체 손실 포함
    return e_eff, dL, fr, R_edge, Q


def lowfi_zin(params, f=None):
    L, W, xf = float(params["L"]), float(params["W"]), float(params["xf"])
    if f is None:
        f = np.linspace(cfg.F_MIN, cfg.F_MAX, cfg.N_FREQ)
    _, _, fr, R_edge, Q = patch_quantities(L, W)
    y0 = L / 2 - xf                                         # 급전점의 가장자리로부터 거리
    R0 = R_edge * np.cos(np.pi * y0 / L) ** 2               # 급전 위치에 따른 공진 저항
    X_probe = 2 * np.pi * f * 0.2e-9 * (cfg.SUB_H / 0.508)  # 프로브 인덕턴스 (약 0.2 nH)
    zin = R0 / (1 + 1j * Q * (f / fr - fr / f)) + 1j * X_probe
    return f, zin


def lowfi_s11(params, f=None):
    f, zin = lowfi_zin(params, f)
    return f, (zin - 50) / (zin + 50)
