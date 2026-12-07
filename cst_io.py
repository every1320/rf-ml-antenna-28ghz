# -*- coding: utf-8 -*-
"""
cst_io.py - readers for files exported from CST

Supported formats (export whichever is convenient):
  1) Touchstone  : <name>.s1p        (CST: Post-Processing > Import/Export > Touchstone)
  2) ASCII table : <name>.txt        (CST: Export Plot Data (ASCII) from a 1D plot)
     - S11: column 1 frequency [GHz], column 2 |S11| [dB]  (or column 2 real + column 3 imaginary)
     - Radiation pattern: column 1 theta [deg], column 2 directivity [dBi]

All results are interpolated to N_FREQ points between F_MIN and F_MAX (files may have different point counts).
"""
import os
import re
import numpy as np
import config as cfg

_NUM = re.compile(r"^[\s]*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


def find_file(name, exts=(".s1p", ".txt", ".dat")):
    """Return the path of <name>.s1p / .txt / .dat in the cst_exports folder (None if missing)"""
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
    """S11 file -> (f [Hz] on a uniform grid, |S11| linear magnitude)"""
    f_out = np.linspace(cfg.F_MIN, cfg.F_MAX, cfg.N_FREQ)
    if path.lower().endswith(".s1p"):
        import skrf as rf
        nw = rf.Network(path)
        f, mag = nw.f, np.abs(nw.s[:, 0, 0])
    else:
        A, header = _numeric_rows(path)
        f = A[:, 0]
        # guess the frequency unit: values below 1e6 are taken as GHz
        f = f * 1e9 if f.max() < 1e6 else f
        if A.shape[1] >= 3:                              # real/imaginary
            mag = np.hypot(A[:, 1], A[:, 2])
        else:
            v = A[:, 1]
            is_db = ("db" in header.lower()) or (v.max() <= 0.5 and v.min() < -1.0)
            mag = 10 ** (v / 20) if is_db else np.abs(v)
    order = np.argsort(f)
    f, mag = f[order], mag[order]
    if f.min() > cfg.F_MIN + 1e6 or f.max() < cfg.F_MAX - 1e6:
        raise ValueError(f"{os.path.basename(path)}: frequency range {f.min()/1e9:.2f}-{f.max()/1e9:.2f} GHz does not "
                         f"cover the configured {cfg.F_MIN/1e9:.0f}-{cfg.F_MAX/1e9:.0f} GHz. Check the CST frequency range.")
    return f_out, np.interp(f_out, f, mag)


def read_cut(path):
    """Radiation-pattern cut file -> (theta [-180..180], directivity dBi).

    Two CST formats are detected automatically.
      (a) Export Plot Data from a 1D/polar plot: column 1 angle, column 2 directivity
      (b) Farfield ASCII export: Theta, Phi, Abs(Dir.) ... several columns
           -> the 'Dir' column ('Gain' if absent) is used; for phi = 180/270 theta is negated to form one cut
    CST's 0-360 degree notation is converted automatically
    """
    A, header = _numeric_rows(path)
    hl = header.lower()
    names = []
    for line in header.splitlines():
        if "theta" in line.lower() and "phi" in line.lower():
            names = re.findall(r"[A-Za-z][^\[\]]*?\s*\[[^\]]*\]", line)
            break
    is_3d = A.shape[1] >= 3 and ("phi" in hl and "theta" in hl) and len(np.unique(A[:, 1])) <= 400
    if is_3d:
        col = 2
        low = [n.lower() for n in names]
        for key in ("dir", "realized gain", "gain", "abs"):
            hit = [i for i, n in enumerate(low) if key in n and "phase" not in n and i >= 2]
            if hit:
                col = hit[0]
                break
        th, ph, val = A[:, 0].copy(), A[:, 1].copy(), A[:, col].copy()
        phis = np.unique(np.round(ph, 3))
        if len(phis) > 2:                       # full 3D export: pick the cut from the file name
            p0 = 90.0 if "phi90" in os.path.basename(path).lower() else 0.0
            keep = np.isclose(ph, p0) | np.isclose(ph, p0 + 180)
            th, ph, val = th[keep], ph[keep], val[keep]
            phis = np.unique(np.round(ph, 3))
        base = phis.min()
        th = np.where(np.isclose(ph, base), th, -th)
    else:
        th, val = A[:, 0].copy(), A[:, 1].copy()
    th = np.where(th > 180, th - 360, th)
    order = np.argsort(th)
    th, val = th[order], val[order]
    th, idx = np.unique(th, return_index=True)
    val = val[idx]
    if val.max() > 30:
        raise ValueError(f"{os.path.basename(path)}: peak directivity {val.max():.1f} dBi is not plausible. "
                         f"An angle column was probably read as directivity. Check the first 5 lines of the file.")
    return th, val


def read_sparams(path):
    """Multi-port Touchstone (.s3p etc.) -> (f, S matrix). Used for the week-10 mutual coupling"""
    import skrf as rf
    nw = rf.Network(path)
    return nw.f, nw.s


def load_run(name):
    """Read S11 by name. If the file is missing, raise FileNotFoundError explaining what to do"""
    p = find_file(name)
    if p is None:
        raise FileNotFoundError(
            f"'{name}.s1p' or '{name}.txt' not found in {cfg.EXPORT_DIR}. "
            f"Solve that design in CST and export it under this name.")
    return read_s11(p)
