# -*- coding: utf-8 -*-
"""
[Week 2] First CST results: (1) mesh convergence  (2) formula model vs CST

CST result files needed (cst_exports folder):
  nominal.s1p (or .txt)            : initial design (L=2.6, W=3.55, xf=0.6)
  mesh_cpw10 / mesh_cpw12 / mesh_cpw15 : the same design at 10/12/15 cells per wavelength
                                         (runs over the Learning Edition cell cap can be skipped)

Run:     python s02_compare_lowfi_cst.py
Output:  figures/w2_lowfi_vs_cst.png, figures/w2_mesh.png, comparison table on screen
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from cst_io import find_file, read_s11, load_run
from lowfi_model import lowfi_s11, patch_quantities
from features import extract_features, s11_db

# ---- (1) Mesh convergence ----
mesh_rows = []
fig, ax = plt.subplots(figsize=(7, 4.2))
for cpw in (10, 12, 15, 20):
    p = find_file(f"mesh_cpw{cpw}")
    if p:
        f, m = read_s11(p)
        ft = extract_features(f, m)
        mesh_rows.append((cpw, ft["f_res_GHz"], ft["s11_min_dB"]))
        ax.plot(f / 1e9, s11_db(m), lw=1.8, label=f"{cpw} cells/λ")
if mesh_rows:
    print("Mesh convergence (cells per wavelength):")
    print(f"{'cells/λ':>8s}{'f_res(GHz)':>12s}{'S11min(dB)':>12s}")
    for r in mesh_rows:
        print(f"{r[0]:8d}{r[1]:12.3f}{r[2]:12.1f}")
    if len(mesh_rows) >= 2:
        d = abs(mesh_rows[-1][1] - mesh_rows[-2][1]) / mesh_rows[-1][1] * 100
        print(f"-> resonance change over the last two steps {d:.2f}%  (<= 0.5% = converged; this mesh is used from here on)")
    ax.axvspan(cfg.BAND[0] / 1e9, cfg.BAND[1] / 1e9, color="tab:green", alpha=0.15)
    ax.set(xlabel="Frequency (GHz)", ylabel="S11 (dB)", ylim=(-40, 0), title="CST mesh convergence (nominal design)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w2_mesh.png"), dpi=150)
else:
    print("No mesh-convergence files (mesh_cpw10 etc.); skipping this step.")

# ---- (2) Formula model vs CST ----
f, m = load_run("nominal")
ft_c = extract_features(f, m)
fl, sl = lowfi_s11(cfg.NOMINAL, f)
ft_l = extract_features(fl, sl)
e_eff, dL, fr, R_edge, Q = patch_quantities(cfg.NOMINAL["L"], cfg.NOMINAL["W"])
print(f"\nFormula model: εeff={e_eff:.3f}, ΔL={dL:.3f} mm, cavity resonance {fr/1e9:.2f} GHz (without probe), edge resistance {R_edge:.0f} Ω, Q={Q:.1f}")
print(f"\n{'Item':16s}{'Formula':>10s}{'CST':>10s}{'Diff':>10s}")
for k, u in (("f_res_GHz", "GHz"), ("s11_min_dB", "dB"), ("bw10_MHz", "MHz"), ("band_max_dB", "dB")):
    print(f"{k:16s}{ft_l[k]:10.2f}{ft_c[k]:10.2f}{ft_c[k]-ft_l[k]:10.2f}  {u}")
print("\nA difference is expected. The week-5 multi-fidelity model learns exactly this gap with ML.")

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(fl / 1e9, s11_db(sl), "--", color="gray", lw=2, label="Low-fidelity (transmission-line model)")
ax.plot(f / 1e9, s11_db(m), "k", lw=2, label="CST Learning Edition")
ax.axvspan(cfg.BAND[0] / 1e9, cfg.BAND[1] / 1e9, color="tab:green", alpha=0.15, label="n261")
ax.axhline(-10, color="r", ls="--", lw=1)
ax.set(xlabel="Frequency (GHz)", ylabel="S11 (dB)", ylim=(-40, 0), title="Nominal design: formula vs CST")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w2_lowfi_vs_cst.png"), dpi=150)
print("Saved: figures/w2_lowfi_vs_cst.png" + (", figures/w2_mesh.png" if mesh_rows else ""))
