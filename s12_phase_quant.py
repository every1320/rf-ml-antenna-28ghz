# -*- coding: utf-8 -*-
"""
[Week 12] Beam performance vs phase-shifter bit count

Question: how much do gain, pointing error and sidelobes degrade with 3/4/5/6-bit phase shifters?
Theory: if the quantization phase error is uniform within ±π/2^B,
      mean gain loss ≈ 20·log10( sin(a)/a ),  a = π/2^B

Run:  python s12_phase_quant.py
Output:
  figures/w12_phase_quant.png
  screen: summary table per bit count
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from array_utils import steering_phase, array_factor, db, beam_metrics

N, d = cfg.ARRAY_N, cfg.ARRAY_D_MM
theta = np.arange(-90, 90.001, 0.05)
steer = np.arange(0, 50.01, 0.5)
w = np.ones(N)
bits_list = [3, 4, 5, 6]

ideal_peak = {}
for t0 in steer:
    ideal_peak[t0] = db(array_factor(w, d, theta, steering_phase(N, d, t0))).max()

rows = {}
for B in bits_list:
    gl, pe, sl = [], [], []
    for t0 in steer:
        p = db(array_factor(w, d, theta, steering_phase(N, d, t0, bits=B)))
        peak, _, sll = beam_metrics(theta, p)
        # gain loss in the intended direction (θ0)
        g_at = p[np.argmin(np.abs(theta - t0))]
        gl.append(g_at - ideal_peak[t0]); pe.append(peak - t0); sl.append(sll)
    rows[B] = (np.array(gl), np.array(pe), np.array(sl))

print(f"{'Bits':>4s}{'Mean gain loss':>15s}{'Theory':>8s}{'Max point. err':>15s}{'Worst SLL':>10s}")
for B in bits_list:
    gl, pe, sl = rows[B]
    a = np.pi / 2 ** B
    print(f"{B:4d}{gl.mean():12.3f}{20*np.log10(np.sin(a)/a):8.3f}{np.abs(pe).max():13.2f}{sl.max():10.1f}")
print("(gain loss dB, pointing error deg, SLL dB relative to the main beam, steering 0-50 deg)")

fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
for B in bits_list:
    gl, pe, sl = rows[B]
    ax[0].plot(steer, gl, lw=1.4, label=f"{B}-bit")
    ax[1].plot(steer, pe, lw=1.4, label=f"{B}-bit")
    ax[2].plot(steer, sl, lw=1.4, label=f"{B}-bit")
ax[0].set(xlabel="Steering angle (deg)", ylabel="Gain loss at θ0 (dB)", title="Gain loss")
ax[1].set(xlabel="Steering angle (deg)", ylabel="Beam pointing error (deg)", title="Pointing error")
ax[2].set(xlabel="Steering angle (deg)", ylabel="Peak sidelobe (dB)", title="Peak SLL (uniform = -12.8 dB)")
for a_ in ax:
    a_.legend(); a_.grid(alpha=0.3)
fig.suptitle("8-element array: phase-shifter quantization")
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w12_phase_quant.png"), dpi=150)
print("Saved: figures/w12_phase_quant.png")
