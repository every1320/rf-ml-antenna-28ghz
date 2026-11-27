# -*- coding: utf-8 -*-
"""
features.py - S11 곡선에서 '숫자 몇 개'(특징값)를 뽑아내는 함수 모음

머신러닝 모델은 곡선 전체보다 이런 요약값을 예측하는 편이 훨씬 쉽습니다.
  f_res_GHz   : S11이 가장 낮은 주파수 (공진주파수)
  s11_min_dB  : 그때의 S11 [dB]
  bw10_MHz    : 공진점을 포함하는 S11 < -10 dB 연속 구간 폭 (없으면 0)
  band_max_dB : 목표 대역(27.5~28.35 GHz) 안에서 S11의 최댓값 = '가장 나쁜 값'
                -> 최적화 목표. -10 dB 이하면 대역 전체가 정합된 것
"""
import numpy as np
import config as cfg


def s11_db(s11):
    return 20 * np.log10(np.maximum(np.abs(s11), 1e-12))


def extract_features(f, s11):
    s = s11_db(s11)
    i0 = int(np.argmin(s))
    feats = {
        "f_res_GHz": f[i0] / 1e9,
        "s11_min_dB": s[i0],
    }
    # -10 dB 연속 구간 (공진점에서 좌우로 확장)
    if s[i0] < -10:
        lo = i0
        while lo > 0 and s[lo - 1] < -10:
            lo -= 1
        hi = i0
        while hi < len(s) - 1 and s[hi + 1] < -10:
            hi += 1
        feats["bw10_MHz"] = (f[hi] - f[lo]) / 1e6
    else:
        feats["bw10_MHz"] = 0.0
    band = (f >= cfg.BAND[0]) & (f <= cfg.BAND[1])
    feats["band_max_dB"] = float(np.max(s[band]))
    return feats
