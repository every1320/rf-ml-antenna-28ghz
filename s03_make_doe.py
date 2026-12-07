# -*- coding: utf-8 -*-
"""
[3주차] 실험계획(DOE) - 라틴 하이퍼큐브 샘플링(LHS)으로 CST에서 계산할 설계점 만들기

실행:  python s03_make_doe.py          (기본 config.N_DOE = 20점)
       python s03_make_doe.py --n 30   (점 개수 변경)
결과:
  data/doe.csv              (Python이 읽는 표)
  data/doe_checklist.txt    (인쇄해서 CST 작업할 때 옆에 두는 체크리스트)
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
df = pd.DataFrame(X, columns=cfg.PARAM_NAMES).round(2)          # CST 입력 편의상 소수 둘째 자리
df["xf"] = np.minimum(df["xf"], (df["L"] / 2 - 0.1)).round(2)  # 급전점은 패치 안쪽
df.insert(0, "run_id", [f"doe_{i:03d}" for i in range(len(df))])
df.to_csv(os.path.join(cfg.DATA_DIR, "doe.csv"), index=False)

lines = ["CST 작업 체크리스트 (Parameter List에 L, W, xf 입력 -> 계산 -> 저장 이름으로 내보내기)", "",
         f"{'완료':4s} {'저장 이름':10s} {'L':>6s} {'W':>6s} {'xf':>6s}   메모(공진 GHz)"]
lines += [f"[ ]  {r.run_id:10s} {r.L:6.2f} {r.W:6.2f} {r.xf:6.2f}   ________" for r in df.itertuples()]
txt = "\n".join(lines)
with open(os.path.join(cfg.DATA_DIR, "doe_checklist.txt"), "w", encoding="utf-8") as fp:
    fp.write(txt + "\n")
print(txt)
print(f"\n저장: data/doe.csv, data/doe_checklist.txt  (총 {len(df)}점)")
