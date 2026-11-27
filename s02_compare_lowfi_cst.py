# -*- coding: utf-8 -*-
"""
[2주차] CST 첫 결과 확인: (1) 메쉬 수렴 점검  (2) 공식 모델 vs CST 비교

필요한 CST 결과 파일 (cst_exports 폴더):
  nominal.s1p (또는 .txt)          : 초기 설계(L=2.6, W=3.55, xf=0.6)
  mesh_cpw10 / mesh_cpw12 / mesh_cpw15 : 같은 설계를 Cells per wavelength 10/12/15로 계산한 결과
                                         (학습판 셀 제한에 걸리는 것은 생략 가능)

실행:  python s02_compare_lowfi_cst.py
결과:  figures/w2_lowfi_vs_cst.png, figures/w2_mesh.png, 화면 비교표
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

# ---- (1) 메쉬 수렴 ----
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
    print("메쉬 수렴 점검 (Cells per wavelength):")
    print(f"{'cells/λ':>8s}{'f_res(GHz)':>12s}{'S11min(dB)':>12s}")
    for r in mesh_rows:
        print(f"{r[0]:8d}{r[1]:12.3f}{r[2]:12.1f}")
    if len(mesh_rows) >= 2:
        d = abs(mesh_rows[-1][1] - mesh_rows[-2][1]) / mesh_rows[-1][1] * 100
        print(f"-> 마지막 두 단계 공진주파수 차이 {d:.2f}%  (0.5% 이하면 '수렴', 이 메쉬 설정으로 이후 모든 계산 진행)")
    ax.axvspan(cfg.BAND[0] / 1e9, cfg.BAND[1] / 1e9, color="tab:green", alpha=0.15)
    ax.set(xlabel="Frequency (GHz)", ylabel="S11 (dB)", ylim=(-40, 0), title="CST mesh convergence (nominal design)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w2_mesh.png"), dpi=150)
else:
    print("메쉬 수렴 파일(mesh_cpw10 등)이 없어 이 단계는 건너뜁니다.")

# ---- (2) 공식 모델 vs CST ----
f, m = load_run("nominal")
ft_c = extract_features(f, m)
fl, sl = lowfi_s11(cfg.NOMINAL, f)
ft_l = extract_features(fl, sl)
e_eff, dL, fr, R_edge, Q = patch_quantities(cfg.NOMINAL["L"], cfg.NOMINAL["W"])
print(f"\n공식 모델 중간값: εeff={e_eff:.3f}, ΔL={dL:.3f} mm, 공동 공진 {fr/1e9:.2f} GHz(프로브 효과 제외), 가장자리 저항 {R_edge:.0f} Ω, Q={Q:.1f}")
print(f"\n{'항목':16s}{'공식 모델':>10s}{'CST':>10s}{'차이':>10s}")
for k, u in (("f_res_GHz", "GHz"), ("s11_min_dB", "dB"), ("bw10_MHz", "MHz"), ("band_max_dB", "dB")):
    print(f"{k:16s}{ft_l[k]:10.2f}{ft_c[k]:10.2f}{ft_c[k]-ft_l[k]:10.2f}  {u}")
print("\n해석: 차이가 있는 것이 정상입니다. 5주차 다중충실도 모델이 바로 이 차이를 ML로 학습합니다.")

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(fl / 1e9, s11_db(sl), "--", color="gray", lw=2, label="Low-fidelity (transmission-line model)")
ax.plot(f / 1e9, s11_db(m), "k", lw=2, label="CST Learning Edition")
ax.axvspan(cfg.BAND[0] / 1e9, cfg.BAND[1] / 1e9, color="tab:green", alpha=0.15, label="n261")
ax.axhline(-10, color="r", ls="--", lw=1)
ax.set(xlabel="Frequency (GHz)", ylabel="S11 (dB)", ylim=(-40, 0), title="Nominal design: formula vs CST")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w2_lowfi_vs_cst.png"), dpi=150)
print("그래프 저장: figures/w2_lowfi_vs_cst.png" + (", figures/w2_mesh.png" if mesh_rows else ""))
