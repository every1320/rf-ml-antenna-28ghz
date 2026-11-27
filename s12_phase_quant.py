# -*- coding: utf-8 -*-
"""
[12주차] 위상변위기 비트 수에 따른 빔 성능 - TRM 경험과 직접 연결되는 분석

질문: 3/4/5/6비트 위상변위기를 쓰면 이득 손실, 빔 지향 오차, 부엽이 얼마나 나빠지나?
이론: 양자화 위상오차가 ±π/2^B 안에서 고르게 퍼져 있다고 보면
      평균 이득 손실 ≈ 20·log10( sin(a)/a ),  a = π/2^B

실행:  python s12_phase_quant.py
결과:
  figures/w12_phase_quant.png
  화면: 비트 수별 요약표
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from array_utils import steering_phase, array_factor, db, beam_metrics

N, d = cfg.ARRAY_N, cfg.ARRAY_D_MM
theta = np.arange(-90, 90.001, 0.05)
steer = np.arange(0, 50.01, 0.5)
w = np.ones(N)
bits_list = [3, 4, 5, 6]

ideal_peak = {}
for t0 in steer:
    ideal_peak[t0] = db(array_factor(w, d, theta, steering_phase(N, d, t0))).max()

rows = {}
for B in bits_list:
    gl, pe, sl = [], [], []
    for t0 in steer:
        p = db(array_factor(w, d, theta, steering_phase(N, d, t0, bits=B)))
        peak, _, sll = beam_metrics(theta, p)
        # 의도한 방향(θ0)에서의 이득 손실
        g_at = p[np.argmin(np.abs(theta - t0))]
        gl.append(g_at - ideal_peak[t0]); pe.append(peak - t0); sl.append(sll)
    rows[B] = (np.array(gl), np.array(pe), np.array(sl))

print(f"{'비트':>4s}{'평균 이득손실':>12s}{'이론':>8s}{'최대 지향오차':>13s}{'최악 SLL':>10s}")
for B in bits_list:
    gl, pe, sl = rows[B]
    a = np.pi / 2 ** B
    print(f"{B:4d}{gl.mean():12.3f}{20*np.log10(np.sin(a)/a):8.3f}{np.abs(pe).max():13.2f}{sl.max():10.1f}")
print("(이득손실 dB, 지향오차 도, SLL은 주빔 대비 dB, 조향 0~50도 범위)")

fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
for B in bits_list:
    gl, pe, sl = rows[B]
    ax[0].plot(steer, gl, lw=1.4, label=f"{B}-bit")
    ax[1].plot(steer, pe, lw=1.4, label=f"{B}-bit")
    ax[2].plot(steer, sl, lw=1.4, label=f"{B}-bit")
ax[0].set(xlabel="Steering angle (deg)", ylabel="Gain loss at θ0 (dB)", title="Gain loss")
ax[1].set(xlabel="Steering angle (deg)", ylabel="Beam pointing error (deg)", title="Pointing error")
ax[2].set(xlabel="Steering angle (deg)", ylabel="Peak sidelobe (dB)", title="Peak SLL (uniform = -12.8 dB)")
for a_ in ax:
    a_.legend(); a_.grid(alpha=0.3)
fig.suptitle("8-element array: phase-shifter quantization")
fig.tight_layout(); fig.savefig(os.path.join(cfg.FIG_DIR, "w12_phase_quant.png"), dpi=150)
print("저장: figures/w12_phase_quant.png")
