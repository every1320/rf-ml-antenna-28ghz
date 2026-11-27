# Physics-informed ML for 28 GHz Patch Antenna & Phased-Array Design (CST + Python)

> Few CST full-wave simulations + a textbook transmission-line model + Gaussian-process ML
> (multi-fidelity surrogate, Bayesian optimization), extended to an 8×8 phased-array study.
> Built on a laptop with CST Studio Suite Learning Edition and free Python libraries.

![Learning curve](figures/w6_learning_curve.png)

## Key results
<!-- data/results_summary.md 내용을 아래에 붙여 넣기 -->

- Resonant-frequency prediction MAE (leave-one-out, __ CST runs): formula __ MHz → GP __ MHz → multi-fidelity __ MHz
- Optimized design: worst S11 in 27.5–28.35 GHz improved from __ dB (formula design) to __ dB
- Bayesian optimization vs LHS: __ (report as measured, including cases where LHS was better)
- Phase-shifter quantization (8 elements): 3-bit → __ dB mean gain loss, __° max pointing error

## Why this project
Full-wave EM runs are expensive (and capped in the free CST edition), so every simulation must count.
This repo combines a cheap physics model with a small number of CST runs and lets ML learn the gap.
Every ML recommendation is re-checked in CST.

## Flow
| Step | Tool | Output |
|---|---|---|
| Mesh-convergence check, formula vs CST | CST LE + `s02_compare_lowfi_cst.py` | convergence table |
| 20-point Latin-hypercube DOE | `s03_make_doe.py` → CST | S11 dataset |
| Linear vs GP vs multi-fidelity surrogate | `s06_train_surrogate.py` | LOO MAE, learning curve |
| Bayesian optimization (EI), human-in-the-loop CST | `s07_bo_step.py` | optimized design |
| Embedded element pattern (1×3) | CST LE + `s10_embedded_element.py` | EEP |
| Taper / scan loss / phase quantization | `s11_taper_scan.py`, `s12_phase_quant.py` | array metrics |

## Design
- Substrate RO4003C (εr 3.55, tanδ 0.0027), h = 0.508 mm, probe-fed rectangular patch, discrete 50 Ω port
- Target: S11 ≤ −10 dB over 27.5–28.35 GHz (5G NR n261); variables L, W, feed offset xf

## Limitations
- CST Learning Edition mesh-cell cap → coarse mesh (convergence checked, see table); no scripting, so CST runs were set up by hand.
- Discrete-port probe model; no fabrication/measurement.
- Array analysis = embedded element pattern × array factor (E-plane neighbours only).

## Tools
CST Studio Suite Learning Edition (free), Python: NumPy, SciPy, scikit-learn, scikit-rf, Matplotlib.
