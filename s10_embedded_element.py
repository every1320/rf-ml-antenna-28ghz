# -*- coding: utf-8 -*-
"""
[10주차] 1x3 배열 CST 결과로 '배열 안 소자 패턴(EEP)'과 상호결합 정리

필요한 CST 결과 파일 (가운데 소자만 급전, 양옆 포트는 50옴 종단 상태):
  eep_phi0.txt   : 28 GHz E면(phi=0) 컷, theta / 지향성 dBi
  eep_phi90.txt  : 28 GHz H면(phi=90) 컷
  eep_s22.txt    : (선택) 가운데 포트 반사 S2,2  (1D Results > S-Parameters > S2,2 를 ASCII로 내보내기)
  eep_s32.txt    : (선택) 가운데 -> 오른쪽 결합 S3,2
학습판 메쉬 제한으로 1x3이 안 되면 이 주차는 건너뛰어도 됩니다 (11주차가 단독 소자 패턴을 자동 사용).

실행:  python s10_embedded_element.py
결과:  data/eep.npz, figures/w10_eep.png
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
    raise SystemExit("eep_phi0.txt가 없습니다. 문서 10주차 순서대로 CST 1x3 결과를 내보내세요. "
                     "학습판 제한으로 불가하면 이 주차를 건너뛰고 11주차로 가세요.")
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
    print(f"28 GHz: 가운데 소자 반사 S2,2 = {20*np.log10(m22[i28]):.1f} dB, 이웃 결합 S3,2 = {20*np.log10(m32[i28]):.1f} dB")
np.savez(os.path.join(cfg.DATA_DIR, "eep.npz"), **res)

iso = os.path.join(cfg.DATA_DIR, "final_pattern.npz")
fig, ax = plt.subplots(figsize=(7, 4.3))
if os.path.exists(iso):
    d = np.load(iso)
    if "D_phi0" in d.files:
        ax.plot(d["theta"], d["D_phi0"], "--", color="gray", lw=2, label="Isolated element (E-plane)")
        for a in (45, 60):
            i = int(np.argmin(np.abs(theta - a)))
            print(f"θ={a}°: EEP {res['D_phi0'][i]:.1f} dBi vs 단독 소자 {np.interp(a, d['theta'], d['D_phi0']):.1f} dBi")
ax.plot(theta, res["D_phi0"], "k", lw=2, label="Embedded element in 1x3 (E-plane)")
ax.set(xlim=(-90, 90), ylim=(-20, 10), xlabel="Theta (deg)", ylabel="Directivity (dBi)", title="Embedded vs isolated element @ 28 GHz")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w10_eep.png"), dpi=150)
print("저장: data/eep.npz, figures/w10_eep.png")
