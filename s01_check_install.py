# -*- coding: utf-8 -*-
"""
[Week 1] Check the Python installation
Run:  python s01_check_install.py
"""
import importlib
import sys
import config as cfg

print("Python", sys.version.split()[0])
if sys.version_info < (3, 10):
    print("[WARN] Python 3.10 or newer is recommended (developed on 3.12).")

ok = True
for name in ["numpy", "scipy", "matplotlib", "pandas", "sklearn", "skrf", "joblib"]:
    try:
        m = importlib.import_module(name)
        print(f"[OK]   {name:12s} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa
        ok = False
        print(f"[FAIL] {name:12s} -> run pip install -r requirements.txt again ({e})")

print(f"\nFolder for CST result files: {cfg.EXPORT_DIR}")
print(f"Demo mode: {cfg.DEMO_MODE}  (False for real CST data)")
print("\nAll checks passed." if ok else "\nFix the [FAIL] items first.")
