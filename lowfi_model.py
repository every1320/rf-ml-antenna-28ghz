# -*- coding: utf-8 -*-
"""
lowfi_model.py - low-fidelity physics model: transmission-line model of a probe-fed rectangular patch

Textbook formulas (Balanis, Antenna Theory, ch. 14) written as code.
One evaluation takes ~1 ms, so it can run thousands of times, but it is less accurate than EM (CST).
Core idea of this project:
    'a few accurate but expensive CST runs' + 'an inaccurate but free formula model' + 'ML learns the gap'
    = multi-fidelity surrogate model

Usage:
    from lowfi_model import lowfi_s11
    f, s11 = lowfi_s11({"L": 2.6, "W": 3.55, "xf": 0.6})
"""
import numpy as np
import config as cfg


def patch_quantities(L, W):
    """Effective permittivity, fringing extension, resonant frequency [Hz], edge input resistance [ohm], Q"""
    er, h = cfg.SUB_EPS_R, cfg.SUB_H
    c_mm = cfg.C0 * 1e3                                   # mm/s
    e_eff = (er + 1) / 2 + (er - 1) / 2 * (1 + 12 * h / W) ** -0.5
    dL = 0.412 * h * (e_eff + 0.3) * (W / h + 0.264) / ((e_eff - 0.258) * (W / h + 0.8))
    fr = c_mm / (2 * (L + 2 * dL) * np.sqrt(e_eff))
    lam0 = c_mm / fr
    k0h = 2 * np.pi / lam0 * h
    G1 = W / (120 * lam0) * (1 - k0h ** 2 / 24)             # conductance of one radiating slot (W < λ0)
    R_edge = 1 / (2 * G1)                                   # mutual conductance G12 ignored
    Q_rad = c_mm * np.sqrt(e_eff) / (4 * fr * h)            # thin-substrate approximation
    Q = 1 / (1 / Q_rad + cfg.SUB_TAN_D)                     # includes dielectric loss
    return e_eff, dL, fr, R_edge, Q


def lowfi_zin(params, f=None):
    L, W, xf = float(params["L"]), float(params["W"]), float(params["xf"])
    if f is None:
        f = np.linspace(cfg.F_MIN, cfg.F_MAX, cfg.N_FREQ)
    _, _, fr, R_edge, Q = patch_quantities(L, W)
    y0 = L / 2 - xf                                         # distance of the feed from the radiating edge
    R0 = R_edge * np.cos(np.pi * y0 / L) ** 2               # resonant resistance at the feed position
    X_probe = 2 * np.pi * f * 0.2e-9 * (cfg.SUB_H / 0.508)  # probe inductance (about 0.2 nH)
    zin = R0 / (1 + 1j * Q * (f / fr - fr / f)) + 1j * X_probe
    return f, zin


def lowfi_s11(params, f=None):
    f, zin = lowfi_zin(params, f)
    return f, (zin - 50) / (zin + 50)
