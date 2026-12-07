# -*- coding: utf-8 -*-
"""
array_utils.py - shared phased-array functions (numpy only, no EM simulation needed)

Key equations (linear array, N elements on the x-axis, spacing d):
  AF(θ) = Σ w_n · exp( j·(k·x_n·sinθ + φ_n) ),   φ_n = -k·x_n·sinθ0   (beam steered to θ0)
  Total pattern [dB] = element pattern EP(θ) [dB] + array factor AF(θ) [dB]
"""
import os
import numpy as np
import config as cfg


def positions(n, d_mm):
    return (np.arange(n) - (n - 1) / 2) * d_mm


def steering_phase(n, d_mm, theta0_deg, bits=None):
    """Per-element phase [rad] for steering to θ0. If bits is given, quantize to that many bits (phase shifter)."""
    k = 2 * np.pi / cfg.LAMBDA0_MM
    ph = -k * positions(n, d_mm) * np.sin(np.radians(theta0_deg))
    if bits is not None:
        step = 2 * np.pi / 2 ** bits
        ph = np.round(np.mod(ph, 2 * np.pi) / step) * step
    return ph


def array_factor(w, d_mm, theta_deg, phase):
    """Complex array factor (not normalized). w: amplitude weights (length N), phase: element phases [rad]"""
    k = 2 * np.pi / cfg.LAMBDA0_MM
    x = positions(len(w), d_mm)
    th = np.radians(np.atleast_1d(theta_deg))
    return (w * np.exp(1j * phase)) @ np.exp(1j * k * np.outer(x, np.sin(th)))


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def beam_metrics(theta_deg, pattern_db):
    """Main-beam direction, half-power beamwidth (HPBW), peak sidelobe (SLL, dB relative to the main beam)"""
    p = pattern_db - pattern_db.max()
    i0 = int(np.argmax(p))
    # the main beam extends to the first minimum (null) on each side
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
    Element pattern [dBi] interpolated to θ.
    Priority: data/eep.npz (week 10, element inside the array, CST) > data/final_pattern.npz (week 8, isolated element, CST)
              > cos^1.2 model (7 dBi peak) if neither exists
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
