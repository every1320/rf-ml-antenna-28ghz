# Physics-informed ML for 28 GHz Patch Antenna Design (CST + Python)

> A few CST full-wave simulations, a textbook transmission-line model, and Gaussian-process ML
> (multi-fidelity surrogate and Bayesian optimization) for a 28 GHz (5G NR n261) probe-fed patch.
> Built on a laptop with CST Studio Suite Learning Edition and free Python libraries.
> **Part 1 (single element) is complete. Part 2 (8-element phased-array study) is in progress.**

![Before vs after](figures/w8_before_after.png)

## Key results

| Item | Initial (formula-based dims) | Best design (LHS, `doe_015`) |
|---|---|---|
| L / W / xf (mm) | 2.60 / 3.55 / 0.60 | 2.53 / 3.75 / 1.04 |
| Resonant frequency | 26.48 GHz | **27.80 GHz** |
| Worst S11 in 27.5–28.35 GHz | −2.4 dB | **−12.3 dB** |
| −10 dB bandwidth | 0 MHz | **1,470 MHz** |
| Max directivity | – | 7.3 dBi |

- **Surrogate accuracy (resonant frequency, leave-one-out, 20 CST runs):** formula only 3,252 MHz → linear 110 MHz → **GP 27 MHz** (R² 0.999) → multi-fidelity 55 MHz
- **When physics helps:** with ≤ 10 CST runs, the multi-fidelity model (formula + GP) was **2–3× more accurate** than a data-only GP (4 runs: 251 vs 708 MHz; 8 runs: 64 vs 131 MHz). From about 14 runs, the GP alone was as good.
- **Bayesian optimization vs LHS (reported as measured):** BO (6 initial + 10 steps) reached −10 dB after 13 CST runs, vs a median of 7 for a random LHS order. It converged to a second good region (W ≈ 2.8 mm, −11.25 dB) and did not reach the LHS best (−12.26 dB) within 16 runs. With only three variables, space-filling sampling was already strong; BO's advantage is expected to grow with dimension and simulation cost.

![Learning curve](figures/w6_learning_curve.png)

## Why this project
Full-wave EM runs are expensive (and mesh-capped in the free CST edition), so every simulation must count.
This repo combines a cheap physics model with a small number of CST runs and lets ML learn the gap.
Every ML recommendation is re-checked in CST.

## What I learned (engineering decisions)
1. **Calibrate the search space from the first EM run.** CST resonated 5% below the cavity formula (26.48 vs 27.99 GHz). I re-centred the L range (2.30–2.90 → 2.10–2.75 mm) before the DOE, so the 20 designs spread around 28 GHz (25.1–31.9 GHz).
2. **Check the low-fidelity features before trusting them.** The formula's resonance fell outside the 24–32 GHz grid for 7 of 20 designs and was clipped at 32 GHz. Widening the grid (18–40 GHz) raised the formula–CST correlation from 0.89 to **0.99**. The residual error after a linear fit dropped from 0.82 to 0.27 GHz.
3. **A one-shot surrogate recommendation can be over-confident.** The GP predicted the resonance within 90 MHz but over-estimated the in-band match by 2.1 dB at the edge of the data (xf = 1.10 mm). The resonance sat 0.3 GHz above band centre, which is why sequential, uncertainty-aware BO followed.
4. **Sanity-check every exported file.** A multi-column far-field export was first read as 270 dBi (the Phi column). The parser now detects the CST format and rejects values above 30 dBi.

## Flow
| Step | Tool | Output |
|---|---|---|
| Mesh convergence, formula vs CST | CST LE + `s02_compare_lowfi_cst.py` | 0.11% change (10 → 12 cells/λ) |
| 20-point Latin-hypercube DOE | `s03_make_doe.py` → CST parameter sweep → `s04b_split_sweep_export.py` | S11 dataset (`data/dataset.csv`) |
| Linear vs GP vs multi-fidelity surrogate | `s05_build_dataset.py`, `s06_train_surrogate.py` | LOO MAE, learning curve |
| Surrogate recommendation, CST check | `s06b_verify_candidate.py` | prediction vs CST |
| Bayesian optimization (EI), human-in-the-loop CST | `s07_bo_step.py` | BO vs LHS comparison |
| Final design summary | `s08_final_design.py` | `data/results_summary.md` |
| *(Part 2, in progress)* array factor, embedded element, taper/scan loss, phase quantization | `s09`–`s12` | array metrics |

## Design
- Substrate RO4003C (εr 3.55, tanδ 0.0027), h = 0.508 mm, 10 × 10 mm ground, probe-fed rectangular patch, discrete 50 Ω port
- Target: S11 ≤ −10 dB over 27.5–28.35 GHz (5G NR n261); variables L, W, feed offset xf
- CST mesh: 12 cells/λ near model, 6 far (≈ 90k hex cells, ≈ 45 s per run)

## Reproduce
```bash
python -m venv venv && venv\Scripts\activate      # Windows
pip install -r requirements.txt
python s05_build_dataset.py        # uses the CST exports in cst_exports/
python s06_train_surrogate.py
python s08_final_design.py
```
The CST result files (`cst_exports/*.s1p`, `*.txt`) are included, so the Python part runs without CST.

## Limitations
- CST Learning Edition mesh-cell cap (100k) → coarse mesh (convergence checked). No scripting, so CST runs were set up by hand.
- Discrete-port probe model; no fabrication or measurement.
- BO vs LHS compares one BO run against the median of 500 random LHS orders; a single BO run is subject to chance.

## Tools
CST Studio Suite Learning Edition (free); Python: NumPy, SciPy, scikit-learn, scikit-rf, Matplotlib.
