# -*- coding: utf-8 -*-
"""
[4주차] CST 결과 + 공식 모델 값을 하나의 표(dataset.csv)로 정리하고 경향 점검

실행:  python s05_build_dataset.py
결과:
  data/dataset.csv            (입력 3개, CST 특징값 4개, 공식 모델 특징값 3개)
  figures/w4_all_s11.png      (모든 CST S11)
  figures/w4_trends.png       (입력 vs 출력 경향)
  figures/w4_lowfi_vs_cst.png (공식 모델 vs CST 공진주파수: 체계적 차이 확인)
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
from surrogate import lowfi_features

doe = pd.read_csv(os.path.join(cfg.DATA_DIR, "doe.csv"))
rows, curves = [], []
for r in doe.itertuples():
    p = find_file(r.run_id)
    if p is None:
        continue
    f, m = read_s11(p)
    rows.append({"run_id": r.run_id, "L": r.L, "W": r.W, "xf": r.xf, **extract_features(f, m)})
    curves.append((f, s11_db(m)))
df = pd.DataFrame(rows)
lf = lowfi_features(df[cfg.PARAM_NAMES].values)
for k, v in lf.items():
    df["lf_" + k] = v
df.to_csv(os.path.join(cfg.DATA_DIR, "dataset.csv"), index=False)
print(f"{len(df)}개 결과 -> data/dataset.csv\n")
print(df[["run_id", *cfg.PARAM_NAMES, "f_res_GHz", "lf_f_res_GHz", "s11_min_dB", "band_max_dB"]].round(2).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4.5))
for f, s in curves:
    ax.plot(f / 1e9, s, lw=0.9, alpha=0.7)
ax.axvspan(cfg.BAND[0] / 1e9, cfg.BAND[1] / 1e9, color="tab:green", alpha=0.15)
ax.axhline(-10, color="r", ls="--", lw=1)
ax.set(xlabel="Frequency (GHz)", ylabel="S11 (dB)", ylim=(-40, 0), title=f"All CST DOE runs (N={len(curves)})")
ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w4_all_s11.png"), dpi=150)

targets = ["f_res_GHz", "s11_min_dB", "bw10_MHz", "band_max_dB"]
fig, axs = plt.subplots(4, 3, figsize=(11, 11))
for i, t in enumerate(targets):
    for j, pn in enumerate(cfg.PARAM_NAMES):
        a = axs[i, j]
        a.scatter(df[pn], df[t], s=16)
        a.set_title(f"r = {np.corrcoef(df[pn], df[t])[0, 1]:+.2f}", fontsize=9)
        if i == 3: a.set_xlabel(pn + " (mm)")
        if j == 0: a.set_ylabel(t)
        a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w4_trends.png"), dpi=150)

fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(df["lf_f_res_GHz"], df["f_res_GHz"], s=20)
lim = [min(df.lf_f_res_GHz.min(), df.f_res_GHz.min()) - 0.3, max(df.lf_f_res_GHz.max(), df.f_res_GHz.max()) + 0.3]
ax.plot(lim, lim, "k--", lw=1)
ax.set(xlabel="Formula model f_res (GHz)", ylabel="CST f_res (GHz)", title="Low-fidelity vs CST", xlim=lim, ylim=lim)
ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w4_lowfi_vs_cst.png"), dpi=150)

r_L = np.corrcoef(df["L"], df["f_res_GHz"])[0, 1]
r_lf = np.corrcoef(df["lf_f_res_GHz"], df["f_res_GHz"])[0, 1]
bias = (df["f_res_GHz"] - df["lf_f_res_GHz"]).mean()
print(f"\n[점검] L ↔ CST 공진주파수 상관계수 = {r_L:+.2f}  (-0.7보다 더 음수면 정상)")
print(f"[점검] 공식 모델 ↔ CST 공진주파수 상관계수 = {r_lf:+.2f}, 평균 차이 {bias:+.2f} GHz "
      "(상관이 높고 차이가 일정하면 다중충실도 모델이 잘 작동할 조건)")
print(f"[점검] 공진이 거의 안 보이는 점(S11min > -3 dB): {int((df.s11_min_dB > -3).sum())}개")
