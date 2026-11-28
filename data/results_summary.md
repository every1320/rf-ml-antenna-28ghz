| Item | Initial (formula) | Optimized |
|---|---|---|
| L / W / xf (mm) | 2.60 / 3.55 / 0.60 | 2.53 / 3.75 / 1.04 |
| Resonant freq. (GHz) | 26.48 | 27.80 |
| Worst S11 in 27.5–28.35 GHz (dB) | -2.4 | -12.3 |
| -10 dB bandwidth (MHz) | 0 | 1470 |
| Max directivity (dBi) | - | 7.3 |

| Resonant-freq. prediction (LOO CV, 20 CST runs) | MAE (MHz) |
|---|---|
| Formula only | 3252 |
| Linear regression | 110 |
| GP (CST only) | 27 |
| Multi-fidelity (formula + GP) | 55 |

CST runs: LHS 20, Bayesian optimization 16 (incl. 6 reused from LHS).
