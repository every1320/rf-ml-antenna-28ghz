# -*- coding: utf-8 -*-
"""
[Week 11] Lower the sidelobes with an amplitude taper (Taylor) + scan loss including the element pattern

Run:  python s11_taper_scan.py
Output:
  figures/w11_taper.png      (uniform vs Taylor -25 dB patterns and weights)
  figures/w11_scan_loss.png  (gain drop vs steering angle, element pattern included)
  screen: SLL / HPBW / taper efficiency table, scan loss per steering angle
"""
import os
import numpy as np
from scipy.signal.windows import taylor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from array_utils import steering_phase, array_factor, db, beam_metrics, load_element_pattern

N, d = cfg.ARRAY_N, cfg.ARRAY_D_MM
theta = np.arange(-90, 90.01, 0.1)
weights = {"Uniform": np.ones(N),
           "Taylor -25 dB (nbar=3)": taylor(N, nbar=3, sll=25, norm=False)}

print(f"{'Weights':26s}{'SLL(dB)':>9s}{'HPBW(°)':>9s}{'Taper eff.(dB)':>16s}")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
for name, w in weights.items():
    w = w / w.max()
    af = array_factor(w, d, theta, steering_phase(N, d, 0))
    p = db(af) - db(af).max()
    _, hpbw, sll = beam_metrics(theta, p)
    eff = 10 * np.log10(np.abs(w.sum()) ** 2 / (N * np.sum(w ** 2)))   # gain loss vs uniform with the same element count
    print(f"{name:26s}{sll:9.1f}{hpbw:9.1f}{eff:16.2f}")
    ax[0].plot(theta, p, lw=1.8, label=name)
    ax[1].plot(np.arange(N) + 1, w, "o-", label=name)
ax[0].set(xlabel="Theta (deg)", ylabel="Normalized AF (dB)", ylim=(-50, 1), title="Broadside, 8 elements")
ax[0].legend(); ax[0].grid(alpha=0.3)
ax[1].set(xlabel="Element index", ylabel="Amplitude (normalized)", title="Amplitude weights", ylim=(0, 1.05))
ax[1].legend(); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w11_taper.png"), dpi=150)
print("Meaning: reducing the edge-element drive (TRM attenuators) lowers the sidelobes but widens the beam and costs a little gain")

# ---- Scan loss: total pattern = element pattern (EP) + AF ----
ep, src = load_element_pattern(theta, "phi0")
print(f"\nElement pattern source: {src}")
steer = np.arange(0, 61, 5)
w = np.ones(N)
gain = []
for t0 in steer:
    total = ep + db(array_factor(w, d, theta, steering_phase(N, d, t0)))
    gain.append(total.max())
gain = np.array(gain)
loss = gain - gain[0]
cos_model = 10 * np.log10(np.cos(np.radians(steer)))
print(f"{'Steer':>6s}{'Scan loss(dB)':>14s}{'cosθ model':>11s}")
for t0, l, c in zip(steer, loss, cos_model):
    print(f"{t0:6d}{l:13.2f}{c:11.2f}")
fig, ax = plt.subplots(figsize=(7, 4.3))
ax.plot(steer, loss, "o-", lw=2, label=f"EP + AF ({src})")
ax.plot(steer, cos_model, "--", color="gray", lw=2, label="Ideal cosθ (projected aperture)")
ax.set(xlabel="Steering angle θ0 (deg)", ylabel="Gain change vs broadside (dB)", title="Scan loss")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w11_scan_loss.png"), dpi=150)
print("Saved: figures/w11_taper.png, figures/w11_scan_loss.png")
