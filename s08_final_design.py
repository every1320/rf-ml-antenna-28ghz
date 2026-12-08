# -*- coding: utf-8 -*-
"""
[Week 8] Final design summary: initial vs optimized S11, radiation pattern, summary table for the README

CST result files needed:
  final.s1p (or .txt)    : S11 of the design in best_design.json
  final_phi0.txt         : 28 GHz E-plane (phi=0) cut, column 1 theta, column 2 directivity dBi
  final_phi90.txt        : 28 GHz H-plane (phi=90) cut
  nominal.s1p            : week-2 initial design

Run:     python s08_final_design.py
Output:  figures/w8_before_after.png, data/final_pattern.npz, data/results_summary.md
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from cst_io import load_run, find_file, read_cut
from features import extract_features, s11_db

best = json.load(open(os.path.join(cfg.DATA_DIR, "best_design.json")))
fin_f, fin_m = load_run("final")
nom_f, nom_m = load_run("nominal")
ff, fn = extract_features(fin_f, fin_m), extract_features(nom_f, nom_m)
if abs(ff["band_max_dB"] - best["band_max_dB"]) > 1.0:
    print(f"[WARN] final result ({ff['band_max_dB']:.1f} dB) differs by more than 1 dB from the BO result ({best['band_max_dB']:.1f} dB). "
          "Check that the CST values match best_design.json.")

cuts = {}
for k in ("phi0", "phi90"):
    p = find_file("final_" + k, exts=(".txt", ".dat"))
    if p:
        cuts[k] = read_cut(p)
theta = np.arange(-180.0, 180.0, 1.0)
pat = {"theta": theta, "source": "CST"}
for k, (th, d) in cuts.items():
    pat["D_" + k] = np.interp(theta, th, d)
if cuts:
    pat["Dmax_dBi"] = max(v.max() for k, v in pat.items() if k.startswith("D_"))
    np.savez(os.path.join(cfg.DATA_DIR, "final_pattern.npz"), **pat)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
ax[0].plot(nom_f / 1e9, s11_db(nom_m), "--", color="gray", lw=2, label="Initial (formula-based dims)")
ax[0].plot(fin_f / 1e9, s11_db(fin_m), "k", lw=2, label=("Best design: " + {"doe": "LHS", "bo": "BO", "candidate": "surrogate"}.get(str(best.get("run_id", "")).split("_")[0], "")
                 + f" ({best.get('run_id', '?')})"))
ax[0].axvspan(cfg.BAND[0] / 1e9, cfg.BAND[1] / 1e9, color="tab:green", alpha=0.15, label="n261")
ax[0].axhline(-10, color="r", ls="--", lw=1)
ax[0].set(xlabel="Frequency (GHz)", ylabel="S11 (dB)", ylim=(-40, 0), title="S11: before vs after (CST)")
ax[0].legend(); ax[0].grid(alpha=0.3)
if cuts:
    if "D_phi0" in pat: ax[1].plot(theta, pat["D_phi0"], "k", lw=2, label="E-plane (phi=0)")
    if "D_phi90" in pat: ax[1].plot(theta, pat["D_phi90"], "r--", lw=2, label="H-plane (phi=90)")
    ax[1].set(xlim=(-180, 180), ylim=(-25, 12), xlabel="Theta (deg)", ylabel="Directivity (dBi)", title="Optimized pattern @ 28 GHz")
    ax[1].legend(); ax[1].grid(alpha=0.3)
else:
    ax[1].text(0.5, 0.5, "final_phi0.txt / final_phi90.txt not found", ha="center")
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w8_before_after.png"), dpi=150)

ds = pd.read_csv(os.path.join(cfg.DATA_DIR, "dataset.csv"))
bo = pd.read_csv(os.path.join(cfg.DATA_DIR, "bo_history.csv"))
sm = pd.read_csv(os.path.join(cfg.DATA_DIR, "surrogate_metrics.csv")).set_index("target")
P0 = cfg.NOMINAL
md = f"""| Item | Initial (formula) | Optimized |
|---|---|---|
| L / W / xf (mm) | {P0['L']:.2f} / {P0['W']:.2f} / {P0['xf']:.2f} | {best['params']['L']:.2f} / {best['params']['W']:.2f} / {best['params']['xf']:.2f} |
| Resonant freq. (GHz) | {fn['f_res_GHz']:.2f} | {ff['f_res_GHz']:.2f} |
| Worst S11 in 27.5–28.35 GHz (dB) | {fn['band_max_dB']:.1f} | {ff['band_max_dB']:.1f} |
| -10 dB bandwidth (MHz) | {fn['bw10_MHz']:.0f} | {ff['bw10_MHz']:.0f} |
| Max directivity (dBi) | - | {pat.get('Dmax_dBi', float('nan')):.1f} |

| Resonant-freq. prediction (LOO CV, {len(ds)} CST runs) | MAE (MHz) |
|---|---|
| Formula only | {sm.loc['f_res_GHz','Formula_only_MAE']:.0f} |
| Linear regression | {sm.loc['f_res_GHz','Linear_MAE']:.0f} |
| GP (CST only) | {sm.loc['f_res_GHz','GP_MAE']:.0f} |
| Multi-fidelity (formula + GP) | {sm.loc['f_res_GHz','MF (formula+GP)_MAE']:.0f} |

CST runs: LHS {len(ds)}, Bayesian optimization {len(bo)} (incl. {int((bo.source != 'BO').sum())} reused from LHS).
"""
open(os.path.join(cfg.DATA_DIR, "results_summary.md"), "w", encoding="utf-8").write(md)
print(md)
print("Saved: figures/w8_before_after.png, data/results_summary.md" + (", data/final_pattern.npz" if cuts else ""))
