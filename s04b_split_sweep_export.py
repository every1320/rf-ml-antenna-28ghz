# -*- coding: utf-8 -*-
"""
[3~4주차] Parameter Sweep 결과를 한 번에 내보낸 파일을 설계점별 파일로 나누기

CST에서 스윕 20회 결과의 S1,1 곡선을 '한 개의 ASCII 파일'로 내보내면,
이 스크립트가 각 곡선의 #Parameters 줄(L, W, xf 값)을 읽어 doe.csv의 설계점과 짝지은 뒤
cst_exports 폴더에 doe_000.txt ~ doe_019.txt로 나눠 저장합니다.

실행:  python s04b_split_sweep_export.py cst_exports\\sweep_all.txt
그 다음: python s04_check_exports.py  로 결과 점검
"""
import os
import re
import sys
import numpy as np
import pandas as pd

import config as cfg

if len(sys.argv) < 2:
    raise SystemExit("사용법: python s04b_split_sweep_export.py <CST에서 내보낸 ASCII 파일 경로>")
src = sys.argv[1]
doe = pd.read_csv(os.path.join(cfg.DATA_DIR, "doe.csv"))

blocks, cur, header_lines = [], None, []
num = re.compile(r"^\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?[\s,;]")
with open(src, "r", encoding="utf-8", errors="ignore") as fp:
    for line in fp:
        s = line.strip()
        if not s:
            continue
        if s.lower().startswith("#parameters") or s.lower().startswith("# parameters"):
            body = s[s.find("{") + 1: s.rfind("}")] if "{" in s else s.split("=", 1)[-1]
            params = {}
            for kv in re.split(r"[;,]", body):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    try:
                        params[k.strip()] = float(v.strip())
                    except ValueError:
                        pass
            cur = {"params": params, "rows": [], "header": []}
            blocks.append(cur)
        elif s.startswith("#") or not num.match(s + " "):
            if cur is not None:
                cur["header"].append(s)
            else:
                header_lines.append(s)
        elif cur is not None:
            vals = [float(v) for v in re.split(r"[\s,;]+", s) if v]
            cur["rows"].append(vals[:3])

if not blocks:
    raise SystemExit("파일에서 '#Parameters = {...}' 줄을 찾지 못했습니다.\n"
                     "-> 곡선이 하나만 들어 있거나 다른 형식입니다. 문서 3주차 '방법 B(하나씩 내보내기)'로 진행하세요.")
print(f"곡선 {len(blocks)}개를 찾았습니다.")

written, unmatched = [], []
for b in blocks:
    p = b["params"]
    if not all(k in p for k in cfg.PARAM_NAMES):
        unmatched.append(p)
        continue
    d = np.sqrt(sum((doe[k] - p[k]) ** 2 for k in cfg.PARAM_NAMES))
    i = int(np.argmin(d))
    if d[i] > 0.006:
        unmatched.append(p)
        continue
    run_id = doe.run_id.iloc[i]
    out = os.path.join(cfg.EXPORT_DIR, run_id + ".txt")
    head = " ".join(b["header"] + header_lines).lower()
    unit = "[Magnitude in dB]" if "db" in head else "[Magnitude]"
    with open(out, "w", encoding="utf-8") as fp:
        fp.write(f"#Frequency / GHz\tS1,1 {unit}\n")
        for r in b["rows"]:
            fp.write("\t".join(f"{v:.6g}" for v in r) + "\n")
    written.append(run_id)

print(f"저장: {len(written)}개 -> {sorted(written)}")
if unmatched:
    print(f"[주의] doe.csv와 짝을 찾지 못한 곡선 {len(unmatched)}개: {unmatched}")
    print("       CST 스윕에 입력한 값이 doe_checklist.txt와 같은지(소수 둘째 자리) 확인하세요.")
missing = sorted(set(doe.run_id) - set(written))
if missing:
    print(f"[참고] 이번 파일에 없던 설계점: {missing}")
print("다음: python s04_check_exports.py")
