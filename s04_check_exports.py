# -*- coding: utf-8 -*-
"""
[Weeks 3-4] Check the DOE result files exported from CST (how many are done, whether each file reads correctly)

Run it after every few CST runs to catch a bad export right away.
Run:     python s04_check_exports.py
Output:  table on screen, figures/w4_progress.png (S11 curves so far)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from cst_io import find_file, read_s11
from features import extract_features, s11_db
from surrogate import FREQ_WIDE
from lowfi_model import lowfi_s11

doe = pd.read_csv(os.path.join(cfg.DATA_DIR, "doe.csv"))
done, problems = 0, []
fig, ax = plt.subplots(figsize=(8, 4.5))
print(f"{'Save name':10s} {'Status':8s} {'CST f_res':>10s} {'Formula f_res':>13s} {'S11min':>8s}")
rows = []
for r in doe.itertuples():
    p = find_file(r.run_id)
    if p is None:
        print(f"{r.run_id:10s} {'missing':8s}")
        continue
    try:
        f, m = read_s11(p)
        ft = extract_features(f, m)
        # formula resonance on a wide grid so it is not clipped at the CST band edge (32 GHz)
        _, sl = lowfi_s11({"L": r.L, "W": r.W, "xf": r.xf}, FREQ_WIDE)
        fl = extract_features(FREQ_WIDE, sl)["f_res_GHz"]
        rows.append((r.run_id, ft["f_res_GHz"], fl, ft["s11_min_dB"]))
        ax.plot(f / 1e9, s11_db(m), lw=0.9, alpha=0.7)
        done += 1
    except Exception as e:  # noqa
        problems.append(r.run_id)
        print(f"{r.run_id:10s} {'read err':8s} {e}")

# The formula sits a few GHz above CST and the gap grows with frequency, so fit a straight line
# CST = a * formula + b over all runs. A run more than 1 GHz off that line probably has wrong L/W/xf in CST.
fit = np.polyfit([fl for _, _, fl, _ in rows], [fc for _, fc, _, _ in rows], 1) if len(rows) >= 3 else None
for run_id, fc, fl, smin in rows:
    flag = ""
    resid = fc - np.polyval(fit, fl) if fit is not None else 0.0
    if abs(resid) > 1.0:
        flag = f"  <- {resid:+.2f} GHz off the CST-vs-formula trend: check the L/W/xf entered in CST"
        problems.append(run_id)
    print(f"{run_id:10s} {'OK':8s} {fc:10.2f} {fl:13.2f} {smin:8.1f}{flag}")
if fit is not None:
    print(f"\nCST ≈ {fit[0]:.3f} x formula {fit[1]:+.2f} GHz (flag threshold: 1 GHz from this line)")

ax.axvspan(cfg.BAND[0] / 1e9, cfg.BAND[1] / 1e9, color="tab:green", alpha=0.15)
ax.axhline(-10, color="r", ls="--", lw=1)
ax.set(xlabel="Frequency (GHz)", ylabel="S11 (dB)", ylim=(-40, 0), title=f"CST DOE progress: {done}/{len(doe)}")
ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w4_progress.png"), dpi=150)
print(f"\nDone {done}/{len(doe)}" + (f", to check: {problems}" if problems else ""))
