# -*- coding: utf-8 -*-
"""
[Weeks 3-4] Split one exported Parameter Sweep file into one file per design point

If the S1,1 curves of all 20 sweep runs are exported from CST as one ASCII file,
this script reads the #Parameters line (L, W, xf) of each curve, matches it to a design point in doe.csv
and saves doe_000.txt ... doe_019.txt in the cst_exports folder.

Run:   python s04b_split_sweep_export.py cst_exports\\sweep_all.txt
Then:  python s04_check_exports.py  to check the results
"""
import os
import re
import sys
import numpy as np
import pandas as pd

import config as cfg

if len(sys.argv) < 2:
    raise SystemExit("Usage: python s04b_split_sweep_export.py <path to the ASCII file exported from CST>")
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
    raise SystemExit("No '#Parameters = {...}' line found in the file.\n"
                     "-> It holds a single curve or a different format. Export each run separately instead (doe_000.txt, ...).")
print(f"Found {len(blocks)} curves.")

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

print(f"Saved: {len(written)} -> {sorted(written)}")
if unmatched:
    print(f"[WARN] {len(unmatched)} curves without a match in doe.csv: {unmatched}")
    print("       Check that the values in the CST sweep match doe_checklist.txt (two decimals).")
missing = sorted(set(doe.run_id) - set(written))
if missing:
    print(f"[INFO] Design points not in this file: {missing}")
print("Next: python s04_check_exports.py")
