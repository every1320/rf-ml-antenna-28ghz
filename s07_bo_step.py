# -*- coding: utf-8 -*-
"""
[Week 7] Bayesian optimization - repeat 'Python recommends the next design -> a person solves it in CST'

The Learning Edition cannot be driven from Python, so each run advances one step.

Loop (config.N_BO = 10 steps in total):
  1) python s07_bo_step.py              -> prints the L, W, xf to enter in CST and the save name (bo_000 etc.)
  2) enter the values in the CST Parameter List -> solve -> export to cst_exports under that name
  3) back to 1). After 10 steps the final report and plots are created automatically
  (interim report only: python s07_bo_step.py --report)

Model: the more accurate one in week 5 (multi-fidelity or GP), chosen automatically; acquisition: expected improvement (EI)
Output: data/bo_log.json, data/bo_history.csv, data/best_design.json, figures/w7_bo_vs_lhs.png
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from cst_io import find_file, read_s11
from features import extract_features
from surrogate import from_unit, random_candidates, best_model_class

ap = argparse.ArgumentParser()
ap.add_argument("--report", action="store_true")
args = ap.parse_args()
T, GOAL = "band_max_dB", -10.0
log_path = os.path.join(cfg.DATA_DIR, "bo_log.json")
log = json.load(open(log_path)) if os.path.exists(log_path) else []

ds = pd.read_csv(os.path.join(cfg.DATA_DIR, "dataset.csv"))
doe = pd.read_csv(os.path.join(cfg.DATA_DIR, "doe.csv"))
init_ids = [i for i in doe.run_id if i in set(ds.run_id)][:cfg.N_INIT]
hist = ds.set_index("run_id").loc[init_ids].reset_index()[["run_id", *cfg.PARAM_NAMES, T, "f_res_GHz", "bw10_MHz"]]
hist["source"] = "init(DOE)"

pending = None
for e in log:
    p = find_file(e["run_id"])
    if p is None:
        pending = e
        break
    f, m = read_s11(p)
    ft = extract_features(f, m)
    hist = pd.concat([hist, pd.DataFrame([{"run_id": e["run_id"], **e["params"], T: ft[T],
                                          "f_res_GHz": ft["f_res_GHz"], "bw10_MHz": ft["bw10_MHz"], "source": "BO"}])],
                     ignore_index=True)

n_done = int((hist.source == "BO").sum())
print(f"Bayesian optimization: {n_done}/{cfg.N_BO} steps done, current best {hist[T].min():.2f} dB")
for r in hist[hist.source == "BO"].itertuples():
    print(f"  {r.run_id}: L={r.L:.2f} W={r.W:.2f} xf={r.xf:.2f} -> {getattr(r, T):.2f} dB")


def show_todo(e):
    p = e["params"]
    print("\n" + "=" * 58)
    print(f" Enter in CST      ->  L = {p['L']:.2f}   W = {p['W']:.2f}   xf = {p['xf']:.2f}")
    print(f" Save name         ->  {e['run_id']}.s1p  (or {e['run_id']}.txt)")
    print(f" Model prediction: {e['pred_mu']:.1f} ± {e['pred_sd']:.1f} dB")
    print("=" * 58)
    print("After saving, run again: python s07_bo_step.py")


if pending is not None and not args.report:
    print("\n[WAITING] No CST result file for this design yet.")
    show_todo(pending)
    raise SystemExit

if n_done < cfg.N_BO and not args.report:
    X, y = hist[cfg.PARAM_NAMES].values, hist[T].values
    Model, mname = best_model_class(os.path.join(cfg.DATA_DIR, "surrogate_metrics.csv"), T)
    print(f"(Surrogate: {mname} - the more accurate one in the week-5 cross-validation)")
    mf = Model(T, seed=n_done).fit(X, y)
    Xc = from_unit(random_candidates(20000, seed=100 + n_done))
    mu, sd = mf.predict(Xc, return_std=True)
    sd = np.maximum(sd, 1e-6)
    z = (y.min() - mu - 0.01) / sd
    ei = (y.min() - mu - 0.01) * norm.cdf(z) + sd * norm.pdf(z)
    k = int(np.argmax(ei))
    e = {"run_id": f"bo_{len(log):03d}", "params": dict(zip(cfg.PARAM_NAMES, np.round(Xc[k], 2).tolist())),
         "pred_mu": float(mu[k]), "pred_sd": float(sd[k])}
    log.append(e)
    json.dump(log, open(log_path, "w"), indent=2)
    json.dump(e, open(os.path.join(cfg.DATA_DIR, "bo_next.json"), "w"), indent=2)
    show_todo(e)
    raise SystemExit

# ---------------- Final report ----------------
hist.to_csv(os.path.join(cfg.DATA_DIR, "bo_history.csv"), index=False)
# Final design = best of ALL designs solved in CST so far (DOE + week-6 candidate + BO)
pool = pd.concat([ds[["run_id", *cfg.PARAM_NAMES, T, "f_res_GHz", "bw10_MHz"]], hist[hist.source == "BO"]],
                 ignore_index=True)
cj = os.path.join(cfg.DATA_DIR, "surrogate_candidate.json")
if os.path.exists(cj) and find_file("candidate"):
    f, m = read_s11(find_file("candidate"))
    ft = extract_features(f, m)
    pool = pd.concat([pool, pd.DataFrame([{"run_id": "candidate", **json.load(open(cj))["params"], T: ft[T],
                                          "f_res_GHz": ft["f_res_GHz"], "bw10_MHz": ft["bw10_MHz"]}])], ignore_index=True)
b = pool.loc[pool[T].idxmin()]
best = {"run_id": b.run_id, "params": {k: float(b[k]) for k in cfg.PARAM_NAMES},
        T: float(b[T]), "f_res_GHz": float(b.f_res_GHz), "bw10_MHz": float(b.bw10_MHz)}
json.dump(best, open(os.path.join(cfg.DATA_DIR, "best_design.json"), "w"), indent=2)

y_lhs = ds[T].values
rng = np.random.default_rng(0)
curves = np.array([np.minimum.accumulate(rng.permutation(y_lhs)) for _ in range(500)])
bo_curve = np.minimum.accumulate(hist[T].values)


def first_hit(c, thr):
    i = np.where(c <= thr + 1e-9)[0]
    return int(i[0]) + 1 if len(i) else None


def lhs_hit(thr):
    h = [first_hit(c, thr) for c in curves]
    h = [x for x in h if x]
    return float(np.median(h)) if h else None


hA_bo, hA_l = first_hit(bo_curve, GOAL), lhs_hit(GOAL)
hB_bo, hB_l = first_hit(bo_curve, y_lhs.min()), lhs_hit(y_lhs.min())

fig, ax = plt.subplots(figsize=(7.5, 4.5))
nl = np.arange(1, len(y_lhs) + 1)
ax.plot(nl, np.median(curves, 0), lw=2, color="gray", label=f"LHS sweep (median of 500 orders, N={len(y_lhs)})")
ax.fill_between(nl, np.percentile(curves, 25, 0), np.percentile(curves, 75, 0), color="gray", alpha=0.2)
ax.plot(np.arange(1, len(bo_curve) + 1), bo_curve, "o-", lw=2, color="tab:blue", label="Bayesian optimization (surrogate + EI)")
ax.axvline(len(init_ids) + 0.5, color="tab:blue", ls=":", lw=1)
ax.axhline(GOAL, color="r", ls="--", lw=1, label="Goal: S11 ≤ -10 dB over 27.5–28.35 GHz")
ax.set(xlabel="Number of CST simulations", ylabel="Best worst-in-band S11 (dB)", title="How many CST runs to reach the goal?")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w7_bo_vs_lhs.png"), dpi=150)

print("\nFinal design (best of DOE, candidate and BO; source:", best["run_id"], ")\n", json.dumps(best, indent=2))
print(f"(A) CST runs to first reach -10 dB -> BO: {hA_bo}, LHS (median): {hA_l}")
print(f"(B) Runs to reach the best of {len(y_lhs)} LHS runs ({y_lhs.min():.2f} dB) -> BO: {hB_bo}, LHS (median): {hB_l}")
for tag, bo_, l_ in (("A", hA_bo, hA_l), ("B", hB_bo, hB_l)):
    if bo_ and l_:
        r = 100 * (1 - bo_ / l_)
        msg = f"{r:.0f}% fewer CST runs" if r >= 0 else f"BO needed {bo_ - l_:.0f} more runs than LHS (LHS wins on this problem)"
    else:
        msg = "BO did not reach it within the run budget"
    print(f"=> Criterion {tag}: {msg}")
print("Note: results are reported as measured, including unfavourable ones.")
print("Next: re-solve the design in best_design.json in CST (with far field) -> week 8")
