# Physics-informed ML for a 28 GHz Patch Antenna and Phased Array (CST + Python)

> A few CST full-wave simulations, a textbook transmission-line model, and Gaussian-process ML
> (multi-fidelity surrogate and Bayesian optimization) for a 28 GHz (5G NR n261) probe-fed patch,
> extended to an 8-element phased array using a CST embedded element pattern.
> Built on a laptop with CST Studio Suite Learning Edition (100k mesh-cell cap) and free Python libraries.
> **Part 1 (single element, weeks 1–8) and Part 2 (phased array, weeks 9–12) are complete.**

![Before vs after](figures/w8_before_after.png)

## Key results

### Part 1 — Single element (ML-assisted design)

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

### Part 2 — 8-element phased array (CST embedded element + array analysis)

| Item | Result |
|---|---|
| CST 1×3 array model | d = 5.35 mm (λ/2), XZ magnetic symmetry plane, 12 cells/λ, **75,240 cells** (166k without symmetry) |
| Mutual coupling S1,2 / S3,2 @ 28 GHz | **−17.3 dB** (the two curves overlap → symmetry check) |
| Centre-element resonance (S2,2) | ≈ 27.9 GHz (isolated: 27.80 GHz) |
| Embedded element pattern, E-plane | 7.05 dBi at θ = 6°, 3 dB beamwidth 97.1° (H-plane 6.9 dBi, 68.7°) |
| EEP vs isolated element at θ = +45° / +60° | 4.3 vs 2.7 dBi / 1.8 vs 0.4 dBi (**+1.6 / +1.4 dB**) |
| Scan loss at 45° / 60° (EEP + array factor) | **−2.41 / −4.75 dB** (ideal cosθ: −1.51 / −3.01 dB) |
| Taylor −25 dB taper (n̄ = 3) | SLL −12.8 → **−24.4 dB**, HPBW 12.6° → 15.2°, taper loss −0.45 dB |
| Phase-shifter bits (0–50° steering) | 3-bit: −0.23 dB, ±3.9°, SLL −8.9 dB · 4-bit: −0.06 dB, ±1.6°, −10.5 dB · **5-bit: −0.01 dB, ±0.9°, −11.6 dB** · 6-bit: ±0.45°, −12.2 dB |

![Embedded element](figures/w10_eep.png)
![Scan loss](figures/w11_scan_loss.png)
![Phase quantization](figures/w12_phase_quant.png)

## Why this project
Full-wave EM runs are expensive (and mesh-capped in the free CST edition), so every simulation must count.
This repo combines a cheap physics model with a small number of CST runs and lets ML learn the gap.
Every ML recommendation is re-checked in CST. Part 2 then asks what a single good element becomes inside a phased array.

## What I learned (engineering decisions)
1. **Calibrate the search space from the first EM run.** CST resonated 5% below the cavity formula (26.48 vs 27.99 GHz). I re-centred the L range (2.30–2.90 → 2.10–2.75 mm) before the DOE, so the 20 designs spread around 28 GHz (25.1–31.9 GHz).
2. **Check the low-fidelity features before trusting them.** The formula's resonance fell outside the 24–32 GHz grid for 7 of 20 designs and was clipped at 32 GHz. Widening the grid (18–40 GHz) raised the formula–CST correlation from 0.89 to **0.99**. The residual error after a linear fit dropped from 0.82 to 0.27 GHz.
3. **A one-shot surrogate recommendation can be over-confident.** The GP predicted the resonance within 90 MHz but over-estimated the in-band match by 2.1 dB at the edge of the data (xf = 1.10 mm). The resonance sat 0.3 GHz above band centre, which is why sequential, uncertainty-aware BO followed.
4. **Sanity-check every exported file.** A multi-column far-field export was first read as 270 dBi (the Phi column). The parser now detects the CST format and rejects values above 30 dBi.
5. **Use symmetry before coarsening the mesh.** The 1×3 array needed 166k cells (limit 100k). Narrowing the frequency range did nothing because the mesh was set by geometry edges. A magnetic symmetry plane (y = 0) halved the model to 75k cells and kept the same 12 cells/λ as the single element, so the two results stay comparable.
6. **The embedded element did not behave as the textbook suggests.** At +45° to +60° in the array plane the EEP was 1.4–1.6 dB *higher* than the isolated element, while a 1.5–2 dB dip appeared around −20° to −30°. Two effects are mixed: re-radiation from the 50 Ω-terminated neighbours (−17 dB coupling) and a larger ground plane (1.9λ vs 0.9λ). The 6° beam squint comes from the x-offset probe feed.
7. **Scan loss is more than cosθ.** Using the CST EEP, scan loss at 60° was 1.75 dB worse than the projected-aperture model, because the EEP also carries the patch E-plane roll-off and coupling. The small +0.15 dB gain at 5–10° is the EEP peak at 6°, consistent with week 10.
8. **Sidelobes, not gain, set the phase-shifter bit count.** The mean gain loss matched 20·log10(sin a / a), a = π/2^B, to three decimals (3-bit: −0.234 vs −0.224 dB). Quantization lobes and pointing error degrade much faster; for an 8-element array, 5 bits keeps the worst SLL within 1.2 dB of uniform and pointing error at or below 0.9° (7% of the 12.6° beamwidth).

## Flow
| Step | Tool | Output |
|---|---|---|
| Mesh convergence, formula vs CST | CST LE + `s02_compare_lowfi_cst.py` | 0.11% change (10 → 12 cells/λ) |
| 20-point Latin-hypercube DOE | `s03_make_doe.py` → CST parameter sweep → `s04b_split_sweep_export.py` | S11 dataset (`data/dataset.csv`) |
| Linear vs GP vs multi-fidelity surrogate | `s05_build_dataset.py`, `s06_train_surrogate.py` | LOO MAE, learning curve |
| Surrogate recommendation, CST check | `s06b_verify_candidate.py` | prediction vs CST |
| Bayesian optimization (EI), human-in-the-loop CST | `s07_bo_step.py` | BO vs LHS comparison |
| Final design summary | `s08_final_design.py` | `data/results_summary.md` |
| Array factor and beam steering (λ/2 vs 0.7λ) | `s09_array_factor.py` | HPBW, SLL, grating lobes |
| CST 1×3 embedded element pattern | CST LE (symmetry plane) + `s10_embedded_element.py` | `data/eep.npz`, EEP vs isolated |
| Taylor taper, scan loss with EEP | `s11_taper_scan.py` | SLL, taper loss, scan-loss table |
| Phase-shifter quantization (3–6 bits) | `s12_phase_quant.py` | gain loss, pointing error, SLL |

## Design
- Substrate RO4003C (εr 3.55, tanδ 0.0027), h = 0.508 mm, probe-fed rectangular patch, discrete 50 Ω port
- Target: S11 ≤ −10 dB over 27.5–28.35 GHz (5G NR n261); variables L, W, feed offset xf
- Single element: 10 × 10 mm ground; CST mesh 12 cells/λ near model, 6 far (≈ 90k hex cells, ≈ 45 s per run)
- Array element: 1×3 along x, spacing 5.35 mm, ground 20.7 × 10 mm, only the centre port excited (neighbours terminated in 50 Ω)
- Array analysis: 8 elements along x (8×8 for the u–v map), uniform or Taylor weights, ideal or quantized phase

## Reproduce
```bash
git clone https://github.com/every1320/rf-ml-antenna-28ghz.git
cd rf-ml-antenna-28ghz
pip install -r requirements.txt
# Part 1 (uses the CST exports in cst_exports/)
python s05_build_dataset.py
python s06_train_surrogate.py
python s08_final_design.py
# Part 2
python s09_array_factor.py
python s10_embedded_element.py
python s11_taper_scan.py
python s12_phase_quant.py
```
The CST result files (`cst_exports/*.s1p`, `*.s3p`, `*.txt`) are included, so the Python part runs without CST. The week-by-week numbers are in [results_log.md](results_log.md).

## Limitations
- CST Learning Edition mesh-cell cap (100k) → coarse mesh (convergence checked). No scripting, so CST runs were set up by hand.
- Discrete-port probe model; no fabrication or measurement.
- BO vs LHS compares one BO run against the median of 500 random LHS orders; a single BO run is subject to chance.
- The centre-element EEP of a 1×3 model is applied to every element of the 8-element array: edge elements and H-plane neighbours are not modelled. Scan loss was evaluated toward +θ only, where the EEP is favourable; steering toward −θ meets the −20° to −30° dip.
- Phase quantization uses deterministic rounding (no calibration error, no random phase offset), so quantization lobes are worst-case periodic.

## Tools
CST Studio Suite Learning Edition (free); Python: NumPy, SciPy, scikit-learn, scikit-rf, Matplotlib.

## License
Code is released under the [MIT License](LICENSE).
