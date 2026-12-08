# -*- coding: utf-8 -*-
"""
[Week 6] Verify the surrogate-recommended design against CST (candidate.s1p/.txt)

Run:  python s06b_verify_candidate.py
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from cst_io import load_run
from features import extract_features, s11_db

cand = json.load(open(os.path.join(cfg.DATA_DIR, "surrogate_candidate.json")))
print("Values that should have been entered in CST:", cand["params"])
f, m = load_run("candidate")
ft = extract_features(f, m)
print(f"\n{'Item':18s}{'Predicted':>10s}{'CST':>10s}")
print(f"{'band_max (dB)':18s}{cand['pred_band_max_dB']:10.2f}{ft['band_max_dB']:10.2f}")
print(f"{'f_res (GHz)':18s}{cand['pred_f_res_GHz']:10.2f}{ft['f_res_GHz']:10.2f}")
print(f"\nBest of {sum(1 for _ in open(os.path.join(cfg.DATA_DIR, 'dataset.csv'))) - 1} DOE points: "
      f"{cand['best_in_dataset_dB']:.2f} dB  vs  recommended design (1 extra CST run): {ft['band_max_dB']:.2f} dB")

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(f / 1e9, s11_db(m), "k", lw=2, label="Surrogate-recommended design (CST)")
ax.axvspan(cfg.BAND[0] / 1e9, cfg.BAND[1] / 1e9, color="tab:green", alpha=0.15, label="n261")
ax.axhline(-10, color="r", ls="--", lw=1)
ax.set(xlabel="Frequency (GHz)", ylabel="S11 (dB)", ylim=(-40, 0), title="Verification of surrogate prediction")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w6_verify.png"), dpi=150)
print("Saved: figures/w6_verify.png")
