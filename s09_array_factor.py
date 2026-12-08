# -*- coding: utf-8 -*-
"""
[Week 9] Array factor (AF) and beam steering of an 8x8 array - numpy only, no EM

Run:  python s09_array_factor.py
Output:
  figures/w9_steering.png   (E-plane patterns steered to 0/15/30/45/60 deg)
  figures/w9_uv_map.png     (8x8 2D pattern map steered to 30 deg)
  screen: HPBW and SLL per steering angle
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from array_utils import steering_phase, array_factor, db, beam_metrics

N, d = cfg.ARRAY_N, cfg.ARRAY_D_MM
theta = np.arange(-90, 90.01, 0.1)
w = np.ones(N)

print(f"8x8 array, spacing {d:.2f} mm (= {d / cfg.LAMBDA0_MM:.2f} wavelengths), 28 GHz")
print(f"{'Steer':>6s} {'Beam dir.':>10s} {'HPBW':>8s} {'SLL':>8s}")
fig, ax = plt.subplots(figsize=(8, 4.5))
for t0 in (0, 15, 30, 45, 60):
    af = array_factor(w, d, theta, steering_phase(N, d, t0))
    p = db(af) - db(af).max()
    peak, hpbw, sll = beam_metrics(theta, p)
    print(f"{t0:6d} {peak:10.1f} {hpbw:8.1f} {sll:8.1f}")
    ax.plot(theta, p, lw=1.6, label=f"θ0 = {t0}°")
ax.set(xlabel="Theta (deg), phi = 0 plane", ylabel="Normalized AF (dB)", ylim=(-40, 1),
       title="8-element (x-axis) array factor, uniform weights")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w9_steering.png"), dpi=150)
print("Theory check: the first sidelobe of a uniform array is -13.3 dB for infinite N and -12.8 dB for 8 elements; steering widens the beam by about 1/cos(θ0)")

# 2D map (u = sinθcosφ, v = sinθsinφ). 8x8 = AF along x times AF along y (separable)
u = np.linspace(-1, 1, 401)
U, V = np.meshgrid(u, u)
inside = U ** 2 + V ** 2 <= 1
k = 2 * np.pi / cfg.LAMBDA0_MM
xn = (np.arange(N) - (N - 1) / 2) * d
t0, p0 = 30, 0
u0, v0 = np.sin(np.radians(t0)) * np.cos(np.radians(p0)), np.sin(np.radians(t0)) * np.sin(np.radians(p0))
AFx = np.exp(1j * k * np.multiply.outer(U - u0, xn)).sum(-1)
AFy = np.exp(1j * k * np.multiply.outer(V - v0, xn)).sum(-1)
P = db(AFx * AFy); P -= P[inside].max(); P[~inside] = np.nan
fig, ax = plt.subplots(figsize=(5.6, 5))
im = ax.pcolormesh(U, V, np.clip(P, -40, 0), shading="auto", cmap="viridis")
fig.colorbar(im, label="dB")
ax.set(xlabel="u = sinθ·cosφ", ylabel="v = sinθ·sinφ", title="8x8 pattern, steered to θ=30°, φ=0°", aspect="equal")
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w9_uv_map.png"), dpi=150)
print("Saved: figures/w9_steering.png, figures/w9_uv_map.png")
