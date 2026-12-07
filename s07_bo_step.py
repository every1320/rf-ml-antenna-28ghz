# -*- coding: utf-8 -*-
"""
[7주차] 베이지안 최적화 - 'Python이 다음 설계를 추천 -> 사람이 CST로 계산' 을 반복

학습판은 CST를 Python으로 자동 제어할 수 없으므로, 한 번 실행할 때마다 한 걸음만 진행합니다.

반복 방법 (총 config.N_BO = 10회):
  1) python s07_bo_step.py              -> 화면에 'CST에 입력할 L, W, xf'와 저장 이름(bo_000 등)이 나옴
  2) CST Parameter List에 그 값 입력 -> 계산 -> 그 이름으로 cst_exports 폴더에 내보내기
  3) 다시 1)로. 10회가 끝나면 자동으로 최종 보고서와 그래프를 만듦
  (중간 보고서만 보고 싶으면: python s07_bo_step.py --report)

모델: 5주차에서 더 정확했던 쪽(다중충실도 또는 GP) 자동 선택, 추천 기준: 기대개선량(EI)
결과:  data/bo_log.json, data/bo_history.csv, data/best_design.json, figures/w7_bo_vs_lhs.png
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
print(f"베이지안 최적화 진행: {n_done}/{cfg.N_BO}회 완료, 현재 최고 {hist[T].min():.2f} dB")
for r in hist[hist.source == "BO"].itertuples():
    print(f"  {r.run_id}: L={r.L:.2f} W={r.W:.2f} xf={r.xf:.2f} -> {getattr(r, T):.2f} dB")


def show_todo(e):
    p = e["params"]
    print("\n" + "=" * 58)
    print(f" CST에 입력할 값  ->  L = {p['L']:.2f}   W = {p['W']:.2f}   xf = {p['xf']:.2f}")
    print(f" 계산 후 저장 이름 ->  {e['run_id']}.s1p  (또는 {e['run_id']}.txt)")
    print(f" 모델 예측: {e['pred_mu']:.1f} ± {e['pred_sd']:.1f} dB")
    print("=" * 58)
    print("저장 후 다시 실행: python s07_bo_step.py")


if pending is not None and not args.report:
    print("\n[대기 중] 아직 이 설계의 CST 결과 파일이 없습니다.")
    show_todo(pending)
    raise SystemExit

if n_done < cfg.N_BO and not args.report:
    X, y = hist[cfg.PARAM_NAMES].values, hist[T].values
    Model, mname = best_model_class(os.path.join(cfg.DATA_DIR, "surrogate_metrics.csv"), T)
    print(f"(대리모델: {mname} - 5주차 교차검증에서 더 정확했던 쪽)")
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

# ---------------- 최종 보고 ----------------
hist.to_csv(os.path.join(cfg.DATA_DIR, "bo_history.csv"), index=False)
# 최종 설계 = 지금까지 CST로 계산한 '모든' 설계(DOE + 6주차 candidate + BO) 중 최고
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

print("\n최종 설계 (DOE·candidate·BO 전체 중 최고, 출처:", best["run_id"], ")\n", json.dumps(best, indent=2))
print(f"(A) 목표 -10 dB 첫 도달 CST 횟수 -> BO: {hA_bo}, LHS(중앙값): {hA_l}")
print(f"(B) LHS {len(y_lhs)}회 최고값({y_lhs.min():.2f} dB) 도달 -> BO: {hB_bo}, LHS(중앙값): {hB_l}")
for tag, bo_, l_ in (("A", hA_bo, hA_l), ("B", hB_bo, hB_l)):
    if bo_ and l_:
        r = 100 * (1 - bo_ / l_)
        msg = f"CST 실행 {r:.0f}% 절감" if r >= 0 else f"BO가 LHS보다 {bo_ - l_:.0f}회 더 필요 (이 문제에서는 LHS가 유리)"
    else:
        msg = "BO가 정해진 횟수 안에 도달하지 못함"
    print(f"=> 기준 {tag}: {msg}")
print("※ 결과가 불리해도 숨기지 말고 그대로 기록하세요.")
print("다음: best_design.json의 설계를 CST로 다시 계산(원거리장 포함) -> 8주차")
