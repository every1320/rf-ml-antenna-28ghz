# -*- coding: utf-8 -*-
"""
[1주차] Python 설치 점검
실행:  python s01_check_install.py
"""
import importlib
import sys
import config as cfg

print("Python", sys.version.split()[0])
if sys.version_info < (3, 10):
    print("[경고] Python 3.10 이상을 권장합니다 (문서는 3.12 기준).")

ok = True
for name in ["numpy", "scipy", "matplotlib", "pandas", "sklearn", "skrf", "joblib"]:
    try:
        m = importlib.import_module(name)
        print(f"[OK]   {name:12s} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa
        ok = False
        print(f"[FAIL] {name:12s} -> pip install -r requirements.txt 다시 실행 ({e})")

print(f"\nCST 결과를 넣을 폴더: {cfg.EXPORT_DIR}")
print(f"데모 모드: {cfg.DEMO_MODE}  (실전은 False)")
print("\n모두 정상입니다." if ok else "\n[FAIL] 항목을 먼저 해결하세요.")
