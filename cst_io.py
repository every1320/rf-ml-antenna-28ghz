# -*- coding: utf-8 -*-
"""
cst_io.py - CST에서 내보낸 파일을 읽는 함수

지원 형식 (둘 중 편한 것으로 내보내면 됨):
  1) Touchstone  : <이름>.s1p        (CST: Post-Processing > Import/Export > Touchstone)
  2) ASCII 표    : <이름>.txt        (CST: 1D 그래프에서 Export Plot Data (ASCII))
     - S11: 1열 주파수[GHz], 2열 |S11|[dB]  (또는 2열 실수부 + 3열 허수부)
     - 방사패턴: 1열 theta[deg], 2열 지향성[dBi]

모든 결과는 F_MIN~F_MAX 사이 N_FREQ 점으로 보간해서 돌려줍니다(파일마다 점 개수가 달라도 됨).
"""
import os
import re
import numpy as np
import config as cfg

_NUM = re.compile(r"^[\s]*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


def find_file(name, exts=(".s1p", ".txt", ".dat")):
    """cst_exports 폴더에서 <name>.s1p / .txt / .dat 중 있는 파일 경로를 반환 (없으면 None)"""
    for e in exts:
        p = os.path.join(cfg.EXPORT_DIR, name + e)
        if os.path.exists(p):
            return p
    return None


def _numeric_rows(path):
    rows, header = [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            s = line.strip().replace(",", " ")
            if not s:
                continue
            if _NUM.match(s):
                try:
                    rows.append([float(v) for v in s.split()])
                except ValueError:
                    header.append(line)
            else:
                header.append(line)
    n = min(len(r) for r in rows)
    return np.array([r[:n] for r in rows]), "".join(header)


def read_s11(path):
    """S11 파일 -> (f[Hz] 균일 격자, |S11| 선형 크기)"""
    f_out = np.linspace(cfg.F_MIN, cfg.F_MAX, cfg.N_FREQ)
    if path.lower().endswith(".s1p"):
        import skrf as rf
        nw = rf.Network(path)
        f, mag = nw.f, np.abs(nw.s[:, 0, 0])
    else:
        A, header = _numeric_rows(path)
        f = A[:, 0]
        # 주파수 단위 추정: 값이 1e6보다 작으면 GHz로 간주
        f = f * 1e9 if f.max() < 1e6 else f
        if A.shape[1] >= 3:                              # 실수/허수
            mag = np.hypot(A[:, 1], A[:, 2])
        else:
            v = A[:, 1]
            is_db = ("db" in header.lower()) or (v.max() <= 0.5 and v.min() < -1.0)
            mag = 10 ** (v / 20) if is_db else np.abs(v)
    order = np.argsort(f)
    f, mag = f[order], mag[order]
    if f.min() > cfg.F_MIN + 1e6 or f.max() < cfg.F_MAX - 1e6:
        raise ValueError(f"{os.path.basename(path)}: 주파수 범위 {f.min()/1e9:.2f}~{f.max()/1e9:.2f} GHz가 "
                         f"설정({cfg.F_MIN/1e9:.0f}~{cfg.F_MAX/1e9:.0f} GHz)을 덮지 못합니다. CST 주파수 범위를 확인하세요.")
    return f_out, np.interp(f_out, f, mag)


def read_cut(path):
    """방사패턴 컷 파일 -> (theta[-180..180], 지향성 dBi). CST의 0~360도 표기는 자동 변환"""
    A, _ = _numeric_rows(path)
    th, val = A[:, 0].copy(), A[:, 1].copy()
    th = np.where(th > 180, th - 360, th)
    order = np.argsort(th)
    th, val = th[order], val[order]
    th, idx = np.unique(th, return_index=True)
    return th, val[idx]


def read_sparams(path):
    """다포트 Touchstone(.s3p 등) -> (f, S 행렬). 10주차 상호결합용"""
    import skrf as rf
    nw = rf.Network(path)
    return nw.f, nw.s


def load_run(name):
    """이름으로 S11 읽기. 파일이 없으면 FileNotFoundError와 함께 무엇을 해야 하는지 안내"""
    p = find_file(name)
    if p is None:
        raise FileNotFoundError(
            f"'{name}.s1p' 또는 '{name}.txt' 파일이 {cfg.EXPORT_DIR} 에 없습니다. "
            f"CST에서 해당 설계를 계산하고 이 이름으로 내보내세요.")
    return read_s11(p)
