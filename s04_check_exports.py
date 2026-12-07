# -*- coding: utf-8 -*-
"""
[3~4주차] CST에서 내보낸 DOE 결과 파일 점검 (몇 개 끝났는지, 파일이 제대로 읽히는지)

CST로 몇 개 계산할 때마다 실행하세요. 잘못 내보낸 파일을 바로 찾을 수 있습니다.
실행:  python s04_check_exports.py
결과:  화면 표, figures/w4_progress.png (지금까지의 S11 곡선)
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from cst_io import find_file, read_s11
from features import extract_features, s11_db
from lowfi_model import lowfi_s11

doe = pd.read_csv(os.path.join(cfg.DATA_DIR, "doe.csv"))
done, problems = 0, []
fig, ax = plt.subplots(figsize=(8, 4.5))
print(f"{'저장 이름':10s} {'상태':8s} {'CST f_res':>10s} {'공식 f_res':>10s} {'S11min':>8s}")
for r in doe.itertuples():
    p = find_file(r.run_id)
    if p is None:
        print(f"{r.run_id:10s} {'미완료':8s}")
        continue
    try:
        f, m = read_s11(p)
        ft = extract_features(f, m)
        _, sl = lowfi_s11({"L": r.L, "W": r.W, "xf": r.xf}, f)
        fl = extract_features(f, sl)["f_res_GHz"]
        flag = ""
        # 파라미터를 잘못 넣었을 가능성: CST와 공식 모델 공진이 2 GHz 넘게 차이
        if abs(ft["f_res_GHz"] - fl) > 2.0:
            flag = "  <- 공식 모델과 2 GHz 이상 차이: CST에 L/W/xf를 맞게 입력했는지 확인"
            problems.append(r.run_id)
        print(f"{r.run_id:10s} {'OK':8s} {ft['f_res_GHz']:10.2f} {fl:10.2f} {ft['s11_min_dB']:8.1f}{flag}")
        ax.plot(f / 1e9, s11_db(m), lw=0.9, alpha=0.7)
        done += 1
    except Exception as e:  # noqa
        problems.append(r.run_id)
        print(f"{r.run_id:10s} {'읽기오류':8s} {e}")

ax.axvspan(cfg.BAND[0] / 1e9, cfg.BAND[1] / 1e9, color="tab:green", alpha=0.15)
ax.axhline(-10, color="r", ls="--", lw=1)
ax.set(xlabel="Frequency (GHz)", ylabel="S11 (dB)", ylim=(-40, 0), title=f"CST DOE progress: {done}/{len(doe)}")
ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w4_progress.png"), dpi=150)
print(f"\n완료 {done}/{len(doe)}" + (f", 확인 필요: {problems}" if problems else ""))
