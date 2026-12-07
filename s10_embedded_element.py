# -*- coding: utf-8 -*-
"""
[Week 10] Embedded element pattern (EEP) and mutual coupling from the CST 1x3 array

CST result files needed (only the centre element is fed, the side ports are terminated in 50 ohm):
  eep_phi0.txt   : 28 GHz E-plane (phi=0) cut, theta / directivity dBi
  eep_phi90.txt  : 28 GHz H-plane (phi=90) cut
  eep_s22.txt    : (optional) centre-port reflection S2,2  (export 1D Results > S-Parameters > S2,2 as ASCII)
  eep_s32.txt    : (optional) coupling centre -> right S3,2
If the 1x3 model exceeds the Learning Edition mesh cap, this week can be skipped (week 11 then uses the isolated element pattern).

Run:     python s10_embedded_element.py
Output:  data/eep.npz, figures/w10_eep.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from cst_io import find_file, read_cut, read_s11

cuts = {k: find_file("eep_" + k, exts=(".txt", ".dat")) for k in ("phi0", "phi90")}
if not cuts["phi0"]:
    raise SystemExit("eep_phi0.txt not found. Export the CST 1x3 results first. "
                     "If the Learning Edition cap prevents it, skip to week 11.")
theta = np.arange(-180.0, 180.0, 1.0)
res = {"theta": theta, "source": "CST"}
for k, p in cuts.items():
    if p:
        th, d = read_cut(p)
        res["D_" + k] = np.interp(theta, th, d)
res["Dmax_dBi"] = res["D_phi0"].max()

p22, p32 = find_file("eep_s22"), find_file("eep_s32")
if p22 and p32:
    f, m22 = read_s11(p22)
    _, m32 = read_s11(p32)
    i28 = int(np.argmin(np.abs(f - cfg.F0)))
    res.update(f=f, s_center=m22, s_couple=m32)
    print(f"28 GHz: centre-element reflection S2,2 = {20*np.log10(m22[i28]):.1f} dB, neighbour coupling S3,2 = {20*np.log10(m32[i28]):.1f} dB")
np.savez(os.path.join(cfg.DATA_DIR, "eep.npz"), **res)

iso = os.path.join(cfg.DATA_DIR, "final_pattern.npz")
fig, ax = plt.subplots(figsize=(7, 4.3))
if os.path.exists(iso):
    d = np.load(iso)
    if "D_phi0" in d.files:
        ax.plot(d["theta"], d["D_phi0"], "--", color="gray", lw=2, label="Isolated element (E-plane)")
        for a in (45, 60):
            i = int(np.argmin(np.abs(theta - a)))
            print(f"θ={a}°: EEP {res['D_phi0'][i]:.1f} dBi vs isolated element {np.interp(a, d['theta'], d['D_phi0']):.1f} dBi")
ax.plot(theta, res["D_phi0"], "k", lw=2, label="Embedded element in 1x3 (E-plane)")
ax.set(xlim=(-90, 90), ylim=(-20, 10), xlabel="Theta (deg)", ylabel="Directivity (dBi)", title="Embedded vs isolated element @ 28 GHz")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w10_eep.png"), dpi=150)
print("Saved: data/eep.npz, figures/w10_eep.png")
