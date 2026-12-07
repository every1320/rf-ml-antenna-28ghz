# -*- coding: utf-8 -*-
"""
config.py - shared settings for the whole project (CST Learning Edition setup)

Edit only this file; every script picks up the change.
Units: length mm, frequency Hz (CST shows GHz, Python works in Hz internally)
"""
import os

# ------------------------------------------------------------------
# 1) Folders (computed automatically, no edits needed)
# ------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(PROJECT_DIR, "data")         # CSV, JSON, NPZ
FIG_DIR     = os.path.join(PROJECT_DIR, "figures")      # plots

# Folder for files exported from CST (file names follow the run names, e.g. doe_000.txt)
EXPORT_DIR  = os.path.join(PROJECT_DIR, "cst_exports")

# ------------------------------------------------------------------
# 2) Demo mode
#    True  : run the whole flow without CST on synthetic result files (cst_exports_demo folder)
#            -> run python tools/make_demo_exports.py first
#    False : use the real CST results (cst_exports folder)  <- always False for real results
# ------------------------------------------------------------------
DEMO_MODE = False
if os.environ.get("RFML_DEMO") == "1":
    DEMO_MODE = True
if DEMO_MODE:
    EXPORT_DIR = os.path.join(PROJECT_DIR, "cst_exports_demo")
    DATA_DIR = os.path.join(PROJECT_DIR, "data_demo")
    FIG_DIR = os.path.join(PROJECT_DIR, "figures_demo")

for _d in (DATA_DIR, FIG_DIR, EXPORT_DIR):
    os.makedirs(_d, exist_ok=True)

# ------------------------------------------------------------------
# 3) Substrate (Rogers RO4003C, public datasheet values) - must match the CST model
# ------------------------------------------------------------------
SUB_EPS_R = 3.55        # design permittivity
SUB_TAN_D = 0.0027      # loss tangent
SUB_H     = 0.508       # substrate thickness [mm]
SUB_SIZE  = 10.0        # substrate/ground side length [mm] (small because of the Learning Edition mesh cap)

# ------------------------------------------------------------------
# 4) Frequency
# ------------------------------------------------------------------
F_MIN, F_MAX = 24e9, 32e9      # same as the CST frequency range
F0 = 28e9
N_FREQ = 801                   # points for internal interpolation
BAND = (27.5e9, 28.35e9)       # target band: 5G NR n261

# ------------------------------------------------------------------
# 5) Design variables (same names as the CST Parameter List: L, W, xf)
# ------------------------------------------------------------------
PARAM_NAMES  = ["L", "W", "xf"]
PARAM_BOUNDS = {
    "L":  (2.10, 2.75),   # patch resonant length (x direction)
    "W":  (2.80, 4.20),   # patch width (y direction)
    "xf": (0.20, 1.10),   # feed offset (from the centre toward -x), constraint: xf < L/2 - 0.1
}
NOMINAL = {"L": 2.60, "W": 3.55, "xf": 0.60}   # textbook-formula starting point

# ------------------------------------------------------------------
# 6) Experiment size (kept small because CST runs are set up by hand)
# ------------------------------------------------------------------
N_DOE  = 20     # LHS design points (weeks 3-4)
N_INIT = 6      # Bayesian optimization start points (first DOE points reused)
N_BO   = 10     # additional CST runs for Bayesian optimization

# ------------------------------------------------------------------
# 7) Array (weeks 9-12)
# ------------------------------------------------------------------
C0 = 299792458.0
LAMBDA0_MM = C0 / F0 * 1e3          # 10.71 mm
ARRAY_N = 8
ARRAY_D_MM = LAMBDA0_MM / 2         # 5.35 mm
# ARRAY_D_MM = LAMBDA0_MM * 0.7
