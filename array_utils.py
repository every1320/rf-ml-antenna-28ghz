# -*- coding: utf-8 -*-
"""
array_utils.py - 위상배열 계산 공용 함수 (numpy만 사용, EM 시뮬레이션 불필요)

핵심 식 (선형배열, x축 위 N개 소자, 간격 d):
  AF(θ) = Σ w_n · exp( j·(k·x_n·sinθ + φ_n) ),   φ_n = -k·x_n·sinθ0   (θ0 방향으로 빔 조향)
  전체 패턴 [dB] = 소자 패턴 EP(θ) [dB] + 배열 인자 AF(θ) [dB]
"""
import os
import numpy as np
import config as cfg


def positions(n, d_mm):
    return (np.arange(n) - (n - 1) / 2) * d_mm


def steering_phase(n, d_mm, theta0_deg, bits=None):
    """θ0 조향을 위한 소자별 위상 [rad]. bits가 주어지면 그 비트 수로 양자화(위상변위기 모사)."""
    k = 2 * np.pi / cfg.LAMBDA0_MM
    ph = -k * positions(n, d_mm) * np.sin(np.radians(theta0_deg))
    if bits is not None:
        step = 2 * np.pi / 2 ** bits
        ph = np.round(np.mod(ph, 2 * np.pi) / step) * step
    return ph


def array_factor(w, d_mm, theta_deg, phase):
    """복소 배열 인자 (정규화 안 함). w: 진폭 가중치(길이 N), phase: 소자 위상 [rad]"""
    k = 2 * np.pi / cfg.LAMBDA0_MM
    x = positions(len(w), d_mm)
    th = np.radians(np.atleast_1d(theta_deg))
    return (w * np.exp(1j * phase)) @ np.exp(1j * k * np.outer(x, np.sin(th)))


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def beam_metrics(theta_deg, pattern_db):
    """주빔 방향, 반전력빔폭(HPBW), 최대 부엽(SLL, 주빔 대비 dB)"""
    p = pattern_db - pattern_db.max()
    i0 = int(np.argmax(p))
    # 주빔 양쪽 첫 번째 극소점(null)까지를 주빔으로 간주
    lo = i0
    while lo > 0 and p[lo - 1] < p[lo]:
        lo -= 1
    hi = i0
    while hi < len(p) - 1 and p[hi + 1] < p[hi]:
        hi += 1
    side = np.concatenate([p[:lo], p[hi + 1:]])
    sll = side.max() if len(side) else -np.inf
    above = np.where(p[lo:hi + 1] >= -3.0)[0] + lo
    hpbw = theta_deg[above[-1]] - theta_deg[above[0]]
    return theta_deg[i0], hpbw, sll


def load_element_pattern(theta_deg, plane="phi0"):
    """
    소자 패턴 [dBi]을 θ에 맞춰 반환.
    우선순위: data/eep.npz (10주차 배열 안 소자, CST) > data/final_pattern.npz (8주차 단독 소자, CST)
              > 둘 다 없으면 cos^1.2 모델(최대 7 dBi)
    """
    key = "D_phi0" if plane == "phi0" else "D_phi90"
    for path, label in ((os.path.join(cfg.DATA_DIR, "eep.npz"), "embedded element"),
                        (os.path.join(cfg.DATA_DIR, "final_pattern.npz"), "isolated element")):
        if os.path.exists(path):
            d = np.load(path)
            if key in d.files:
                src = str(d["source"]) if "source" in d.files else "CST"
                if cfg.DEMO_MODE:
                    src = "DEMO"
                return np.interp(theta_deg, d["theta"], d[key]), f"{label} ({src})"
    c = np.clip(np.cos(np.radians(theta_deg)), 1e-4, None)
    return 7.0 + 10 * np.log10(c ** 1.2), "cos^1.2 model (fallback)"
