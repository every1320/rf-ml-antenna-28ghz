# -*- coding: utf-8 -*-
"""
tools/make_demo_exports.py - [demo only] creates synthetic 'CST result files' without CST

Purpose: rehearse and test the whole Python flow before running CST.
         The numbers are NOT real CST results and are never used in the README.

Usage (always in demo mode):
    set RFML_DEMO=1                       (cmd window; valid only in that window)
    python tools\\make_demo_exports.py    (creates the files needed now in cst_exports_demo)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["RFML_DEMO"] = "1"
import numpy as np
import pandas as pd
import config as cfg
from lowfi_model import patch_quantities

assert cfg.DEMO_MODE


def fake_cst_zin(p, f, mesh_cpw=15):
    """Synthetic high-fidelity model that imitates CST (deliberately different from the formula model)"""
    L, W, xf = p["L"], p["W"], p["xf"]
    _, _, fr, R_edge, Q = patch_quantities(L, W)
    fr = fr * (0.962 + 0.012 * (W - 3.5) - 0.01 * (xf / L)) * (1 + 0.04 / mesh_cpw)
    R0 = 0.8 * R_edge * np.cos(np.pi * (L / 2 - xf) / L) ** 2 * (1 + 0.3 * (xf / L - 0.25))
    Q = Q * 1.15
    rng = np.random.default_rng(int(1000 * (L + 3 * W + 7 * xf)))
    fr *= 1 + 0.002 * rng.standard_normal()
    X = 2 * np.pi * f * 0.26e-9
    return R0 / (1 + 1j * Q * (f / fr - fr / f)) + 1j * X


def write_s11(name, p, as_touchstone, mesh_cpw=15):
    f = np.linspace(24e9, 32e9, 1001)
    s = (fake_cst_zin(p, f, mesh_cpw) - 50) / (fake_cst_zin(p, f, mesh_cpw) + 50)
    if as_touchstone:
        path = os.path.join(cfg.EXPORT_DIR, name + ".s1p")
        with open(path, "w") as fp:
            fp.write("! DEMO file (not a real CST result)\n# GHz S MA R 50\n")
            for fi, si in zip(f, s):
                fp.write(f"{fi/1e9:.6f} {abs(si):.6e} {np.degrees(np.angle(si)):.4f}\n")
    else:
        path = os.path.join(cfg.EXPORT_DIR, name + ".txt")
        with open(path, "w") as fp:
            fp.write("#Frequency / GHz\tS1,1 [Magnitude in dB]\n#----------------------------\n")
            for fi, si in zip(f, s):
                fp.write(f"{fi/1e9:.6f}\t{20*np.log10(abs(si)):.6f}\n")
    print("  created:", os.path.basename(path))


def write_cut(name, width_exp, peak):
    th = np.arange(0, 360, 1.0)
    c = np.clip(np.cos(np.radians(th)), 1e-3, None)
    d = peak + 10 * np.log10(c ** width_exp)
    with open(os.path.join(cfg.EXPORT_DIR, name + ".txt"), "w") as fp:
        fp.write("#Theta [deg.]\tDirectivity [dBi]\n#--------------\n")
        for a, b in zip(th, d):
            fp.write(f"{a:.1f}\t{b:.4f}\n")
    print("  created:", name + ".txt")


def exists(name):
    return any(os.path.exists(os.path.join(cfg.EXPORT_DIR, name + e)) for e in (".s1p", ".txt"))


nom = cfg.NOMINAL
if not exists("nominal"):
    write_s11("nominal", nom, True)
for cpw in (10, 12, 15):
    if not exists(f"mesh_cpw{cpw}"):
        write_s11(f"mesh_cpw{cpw}", nom, False, mesh_cpw=cpw)

doe_path = os.path.join(cfg.DATA_DIR, "doe.csv")
if os.path.exists(doe_path):
    for i, r in pd.read_csv(doe_path).iterrows():
        if not exists(r.run_id):
            write_s11(r.run_id, {k: r[k] for k in cfg.PARAM_NAMES}, as_touchstone=(i % 2 == 0))

for fname, out in (("surrogate_candidate.json", "candidate"), ("best_design.json", "final")):
    p = os.path.join(cfg.DATA_DIR, fname)
    if os.path.exists(p) and not exists(out):
        write_s11(out, json.load(open(p))["params"], True)

p = os.path.join(cfg.DATA_DIR, "bo_next.json")
if os.path.exists(p):
    nx = json.load(open(p))
    if not exists(nx["run_id"]):
        write_s11(nx["run_id"], nx["params"], True)

if os.path.exists(os.path.join(cfg.DATA_DIR, "best_design.json")):
    if not exists("final_phi0"):
        write_cut("final_phi0", 1.3, 7.2); write_cut("final_phi90", 1.0, 7.2)
    if not exists("eep_phi0"):
        write_cut("eep_phi0", 1.7, 6.8); write_cut("eep_phi90", 1.1, 6.8)
        write_s11("eep_s22", json.load(open(os.path.join(cfg.DATA_DIR, "best_design.json")))["params"], False)
        f = np.linspace(24e9, 32e9, 801)
        with open(os.path.join(cfg.EXPORT_DIR, "eep_s32.txt"), "w") as fp:
            fp.write("#Frequency / GHz\tS3,2 [Magnitude in dB]\n")
            for fi in f:
                fp.write(f"{fi/1e9:.4f}\t{-19 - 2*np.cos((fi-28e9)/2e9):.4f}\n")
        print("  created: eep_s22.txt, eep_s32.txt")
print("Done (demo files in:", cfg.EXPORT_DIR, ")")
