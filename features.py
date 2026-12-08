# -*- coding: utf-8 -*-
"""
features.py - extract a few numbers (features) from an S11 curve

An ML model predicts these summary values far more easily than the whole curve.
  f_res_GHz   : frequency of minimum S11 (resonant frequency)
  s11_min_dB  : S11 at that frequency [dB]
  bw10_MHz    : width of the continuous S11 < -10 dB region containing the resonance (0 if none)
  band_max_dB : maximum S11 inside the target band (27.5-28.35 GHz) = the worst value
                -> optimization target; at or below -10 dB the whole band is matched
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
    # continuous -10 dB region (grow left and right from the resonance)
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
