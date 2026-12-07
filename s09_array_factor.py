# -*- coding: utf-8 -*-
"""
[9주차] 8x8 배열의 배열 인자(AF)와 빔 조향 - EM 없이 numpy로 계산

실행:  python s09_array_factor.py
결과:
  figures/w9_steering.png   (0/15/30/45/60도 조향 시 E면 패턴)
  figures/w9_uv_map.png     (30도 조향 시 8x8 2D 패턴 지도)
  화면: 조향각별 HPBW, SLL 표
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from array_utils import steering_phase, array_factor, db, beam_metrics

N, d = cfg.ARRAY_N, cfg.ARRAY_D_MM
theta = np.arange(-90, 90.01, 0.1)
w = np.ones(N)

print(f"8x8 배열, 간격 {d:.2f} mm (= {d / cfg.LAMBDA0_MM:.2f} 파장), 28 GHz")
print(f"{'조향각':>6s} {'실제 빔방향':>10s} {'HPBW':>8s} {'SLL':>8s}")
fig, ax = plt.subplots(figsize=(8, 4.5))
for t0 in (0, 15, 30, 45, 60):
    af = array_factor(w, d, theta, steering_phase(N, d, t0))
    p = db(af) - db(af).max()
    peak, hpbw, sll = beam_metrics(theta, p)
    print(f"{t0:6d} {peak:10.1f} {hpbw:8.1f} {sll:8.1f}")
    ax.plot(theta, p, lw=1.6, label=f"θ0 = {t0}°")
ax.set(xlabel="Theta (deg), phi = 0 plane", ylabel="Normalized AF (dB)", ylim=(-40, 1),
       title="8-element (x-axis) array factor, uniform weights")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w9_steering.png"), dpi=150)
print("이론 확인: 균일 배열 첫 부엽은 소자 수가 무한하면 -13.3 dB, 8소자는 -12.8 dB. 조향하면 빔폭이 약 1/cos(θ0)배 넓어짐")

# 2D 지도 (u = sinθcosφ, v = sinθsinφ). 8x8 = x방향 AF x y방향 AF (분리형)
u = np.linspace(-1, 1, 401)
U, V = np.meshgrid(u, u)
inside = U ** 2 + V ** 2 <= 1
k = 2 * np.pi / cfg.LAMBDA0_MM
xn = (np.arange(N) - (N - 1) / 2) * d
t0, p0 = 30, 0
u0, v0 = np.sin(np.radians(t0)) * np.cos(np.radians(p0)), np.sin(np.radians(t0)) * np.sin(np.radians(p0))
AFx = np.exp(1j * k * np.multiply.outer(U - u0, xn)).sum(-1)
AFy = np.exp(1j * k * np.multiply.outer(V - v0, xn)).sum(-1)
P = db(AFx * AFy); P -= P[inside].max(); P[~inside] = np.nan
fig, ax = plt.subplots(figsize=(5.6, 5))
im = ax.pcolormesh(U, V, np.clip(P, -40, 0), shading="auto", cmap="viridis")
fig.colorbar(im, label="dB")
ax.set(xlabel="u = sinθ·cosφ", ylabel="v = sinθ·sinφ", title="8x8 pattern, steered to θ=30°, φ=0°", aspect="equal")
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w9_uv_map.png"), dpi=150)
print("그래프 저장: figures/w9_steering.png, figures/w9_uv_map.png")
