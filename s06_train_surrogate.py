# -*- coding: utf-8 -*-
"""
[Weeks 5-6] Compare three surrogates (linear / GP / multi-fidelity) + learning curve + best-candidate recommendation

With only about 20 data points, leave-one-out cross-validation is used (train on all but one, repeat 20 times).

Run:  python s06_train_surrogate.py
Output:
  data/surrogate_metrics.csv
  figures/w5_parity.png            (prediction vs CST)
  figures/w6_learning_curve.png    (how many CST runs are enough: GP vs multi-fidelity)
  data/surrogate_candidate.json    (design recommended by the more accurate model -> verify in CST, save name 'candidate')
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

import config as cfg
from surrogate import to_unit, from_unit, make_gp, MFModel, random_candidates, best_model_class

df = pd.read_csv(os.path.join(cfg.DATA_DIR, "dataset.csv"))
Xmm = df[cfg.PARAM_NAMES].values
n = len(df)
targets = {"f_res_GHz": (1000, "MHz"), "s11_min_dB": (1, "dB"), "band_max_dB": (1, "dB")}
print(f"{n} CST data points, leave-one-out cross-validation\n")


def loo_predict(kind, t):
    y = df[t].values
    pred = np.zeros(n)
    for i in range(n):
        tr = np.arange(n) != i
        if kind == "Linear":
            pred[i] = LinearRegression().fit(to_unit(Xmm[tr]), y[tr]).predict(to_unit(Xmm[i:i + 1]))[0]
        elif kind == "GP":
            pred[i] = make_gp().fit(to_unit(Xmm[tr]), y[tr]).predict(to_unit(Xmm[i:i + 1]))[0]
        else:
            pred[i] = MFModel(t).fit(Xmm[tr], y[tr]).predict(Xmm[i:i + 1])[0]
    return pred


kinds = ["Linear", "GP", "MF (formula+GP)"]
rows = []
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
for a, (t, (sc, unit)) in zip(axs, targets.items()):
    y = df[t].values
    lf = df["lf_" + t].values
    row = {"target": t, "unit": unit, "Formula_only_MAE": mean_absolute_error(y, lf) * sc}
    for k in kinds:
        p = loo_predict(k, t)
        row[f"{k}_MAE"] = mean_absolute_error(y, p) * sc
        row[f"{k}_R2"] = r2_score(y, p)
        a.scatter(y, p, s=18, alpha=0.8, label=f"{k} (R²={row[f'{k}_R2']:.2f})")
    rows.append(row)
    lim = [y.min(), y.max()]
    a.plot(lim, lim, "k--", lw=1)
    a.set(xlabel=f"CST ({'GHz' if t == 'f_res_GHz' else 'dB'})", ylabel="Prediction (LOO)", title=t)
    a.legend(fontsize=8); a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w5_parity.png"), dpi=150)
mt = pd.DataFrame(rows)
mt.to_csv(os.path.join(cfg.DATA_DIR, "surrogate_metrics.csv"), index=False)
show = mt[["target", "unit", "Formula_only_MAE", "Linear_MAE", "GP_MAE", "MF (formula+GP)_MAE", "GP_R2", "MF (formula+GP)_R2"]]
print("Mean absolute error (MAE), lower is better:")
print(show.round(3).to_string(index=False))

# ---------------- Learning curve (week 6) ----------------
print("\nLearning curve: number of CST runs vs resonance prediction error (median of 20 random splits)")
rng = np.random.default_rng(3)
n_test = max(4, n // 4)
sizes = [s for s in (4, 6, 8, 10, 12, 14, 16, 20, 24) if s <= n - n_test]
y = df["f_res_GHz"].values
res = {"GP": [], "MF": []}
for s in sizes:
    e = {"GP": [], "MF": []}
    for rep in range(20):
        idx = rng.permutation(n)
        te, tr = idx[:n_test], idx[n_test:n_test + s]
        e["GP"].append(mean_absolute_error(y[te], make_gp(rep).fit(to_unit(Xmm[tr]), y[tr]).predict(to_unit(Xmm[te]))) * 1000)
        e["MF"].append(mean_absolute_error(y[te], MFModel("f_res_GHz", rep).fit(Xmm[tr], y[tr]).predict(Xmm[te])) * 1000)
    for k in res:
        res[k].append(np.median(e[k]))
    print(f"  {s:2d} CST runs -> GP {np.median(e['GP']):6.0f} MHz | multi-fidelity {np.median(e['MF']):6.0f} MHz")
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(sizes, res["GP"], "o-", lw=2, label="GP (CST data only)")
ax.plot(sizes, res["MF"], "s-", lw=2, label="Multi-fidelity (formula + GP)")
ax.axhline(mt.loc[mt.target == "f_res_GHz", "Formula_only_MAE"].iloc[0], color="gray", ls="--", label="Formula only")
ax.set(xlabel="Number of CST simulations used for training", ylabel="Resonant-freq. MAE (MHz)",
       title="How many CST runs are enough?", yscale="log")
ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w6_learning_curve.png"), dpi=150)

# ---------------- Best-candidate recommendation ----------------
Model, mname = best_model_class(os.path.join(cfg.DATA_DIR, "surrogate_metrics.csv"), "band_max_dB")
mf = Model("band_max_dB").fit(Xmm, df["band_max_dB"].values)
U = random_candidates(30000, seed=7)
X_c = from_unit(U)
mu, sd = mf.predict(X_c, return_std=True)
i = int(np.argmin(mu))
best = dict(zip(cfg.PARAM_NAMES, np.round(X_c[i], 2).tolist()))
Model_f, _ = best_model_class(os.path.join(cfg.DATA_DIR, "surrogate_metrics.csv"), "f_res_GHz")
mf_f = Model_f("f_res_GHz").fit(Xmm, df["f_res_GHz"].values)
cand = {"params": best, "model": mname, "pred_band_max_dB": float(mu[i]), "pred_std_dB": float(sd[i]),
        "pred_f_res_GHz": float(mf_f.predict(np.array([X_c[i]]))[0]),
        "best_in_dataset_dB": float(df["band_max_dB"].min())}
json.dump(cand, open(os.path.join(cfg.DATA_DIR, "surrogate_candidate.json"), "w"), indent=2)
print(f"\nDesign recommended by the surrogate ({mname}, lower cross-validation error, chosen automatically; no extra CST runs):")
print(f"  L = {best['L']:.2f}, W = {best['W']:.2f}, xf = {best['xf']:.2f} mm")
print(f"  Predicted: worst in-band S11 {mu[i]:.1f} ± {sd[i]:.1f} dB, resonance {cand['pred_f_res_GHz']:.2f} GHz")
print("Next: solve these values in CST -> export as 'candidate' -> python s06b_verify_candidate.py")
