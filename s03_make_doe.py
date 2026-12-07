# -*- coding: utf-8 -*-
"""
[Week 3] Design of experiments (DOE): Latin hypercube sampling (LHS) of the design points to solve in CST

Run:  python s03_make_doe.py          (default config.N_DOE = 20 points)
      python s03_make_doe.py --n 30   (change the number of points)
Output:
  data/doe.csv              (table read by Python)
  data/doe_checklist.txt    (printable checklist to keep next to CST)
"""
import argparse
import os
import numpy as np
import pandas as pd
from scipy.stats import qmc

import config as cfg

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=cfg.N_DOE)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

lo = np.array([cfg.PARAM_BOUNDS[k][0] for k in cfg.PARAM_NAMES])
hi = np.array([cfg.PARAM_BOUNDS[k][1] for k in cfg.PARAM_NAMES])
X = qmc.scale(qmc.LatinHypercube(d=3, seed=args.seed).random(args.n), lo, hi)
df = pd.DataFrame(X, columns=cfg.PARAM_NAMES).round(2)          # two decimals, easy to type into CST
df["xf"] = np.minimum(df["xf"], (df["L"] / 2 - 0.1)).round(2)  # keep the feed point inside the patch
df.insert(0, "run_id", [f"doe_{i:03d}" for i in range(len(df))])
df.to_csv(os.path.join(cfg.DATA_DIR, "doe.csv"), index=False)

lines = ["CST checklist (enter L, W, xf in the Parameter List -> solve -> export under the save name)", "",
         f"{'Done':4s} {'Save name':10s} {'L':>6s} {'W':>6s} {'xf':>6s}   Note (resonance GHz)"]
lines += [f"[ ]  {r.run_id:10s} {r.L:6.2f} {r.W:6.2f} {r.xf:6.2f}   ________" for r in df.itertuples()]
txt = "\n".join(lines)
with open(os.path.join(cfg.DATA_DIR, "doe_checklist.txt"), "w", encoding="utf-8") as fp:
    fp.write(txt + "\n")
print(txt)
print(f"\nSaved: data/doe.csv, data/doe_checklist.txt  ({len(df)} points)")
