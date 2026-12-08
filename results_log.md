# Results log (physics-informed ML for a 28 GHz patch antenna)

> Week-by-week record of the numbers behind the README.

## 1. Results by week

| Week | Item | Value |
|---|---|---|
| 1 | CST version | CST Studio Suite 2026 Learning Edition |
| 2 | Mesh setting / cell count / time per run | Near to model 12, far from model 6 (cells per wavelength) / 91,476 cells (84k–91k per design) / about 45 s |
| 2 | Mesh convergence: resonance change over the last two steps | 10 → 12: 26.450 → 26.480 GHz, **0.11%** (criterion 0.5%, passed) |
| 2 | Initial design (L 2.60 / W 3.55 / xf 0.60): CST resonance / formula resonance / worst in-band S11 | 26.48 GHz / 27.99 GHz (cavity), 29.20 GHz (S11 minimum, probe included) / −2.37 dB (S11 minimum −9.12 dB) |
| 2 | Search-range correction | CST resonated below the formula, so the L range moved from 2.30–2.90 to **2.10–2.75 mm** |
| 3 | Total sweep time / failed sequences | 20 runs in about 15 min (about 45 s each) / 0 |
| 3 | Resonance spread | about 25.1–31.9 GHz (28 GHz near the centre) |
| 4 | Valid data points / export method | 20 / one ASCII export of the whole sweep, split by `s04b` (Run ID = DOE number + 2) |
| 4 | Correlation L vs CST resonance / formula vs CST / mean offset | −0.95 / **+0.99** (0.89 before the fix) / −3.25 GHz |
| 4 | Formula-model fix | 7 of 20 formula resonances (35%) fell outside 24–32 GHz and were clipped at 32 GHz → grid widened to 18–40 GHz. Error after a linear fit 0.82 → 0.27 GHz |
| 5 | Resonance MAE (LOO): formula / linear / GP / multi-fidelity | 3,252 / 110 / **27** / 55 MHz (GP R² 0.999) |
| 5 | band_max MAE: GP / multi-fidelity, winner | 0.71 / 0.72 dB, **GP** (R² 0.94) |
| 5 | s11_min MAE: GP / multi-fidelity | 2.10 / 2.43 dB (R² 0.59; match depth is hard to predict) |
| 6 | Learning-curve crossover, GP vs MF error at 4 runs | crossover at about **14 runs** / 4 runs: GP 708 vs **MF 251 MHz** (2.8×), 8 runs: 131 vs 64 MHz |
| 6 | Recommended design (L 2.53 / W 3.34 / xf 1.10): predicted vs CST | band_max −12.77 ± 0.7 vs **−10.68 dB** (2.1 dB over-confident) / resonance 28.34 vs 28.25 GHz (90 MHz error) / CST S11 minimum about −28 dB |
| 6 | Reference: best DOE point | doe_015 (L 2.53 / W 3.75 / xf 1.04): band_max −12.26 dB |
| 7 | (A) Runs to reach −10 dB: BO / LHS | BO 13 / LHS median 7 (LHS better) |
| 7 | (B) Runs to reach the LHS best (−12.26 dB): BO / LHS | BO did not reach it within 16 runs (best −11.25 dB, bo_007: L 2.63 / W 2.81 / xf 1.09) / LHS median 11 |
| 7 | Final design L / W / xf, source (run_id) | 2.53 / 3.75 / 1.04 mm, **doe_015** (LHS) |
| 8 | Final: resonance, worst in-band S11, bandwidth, max directivity | 27.80 GHz / −12.3 dB / 1,470 MHz / 7.3 dBi (front-to-back about 18 dB, 3 dB beamwidth about 80°) |
| 9 | Why the sidelobe rises at 60° (one sentence) | At 0.5λ spacing and 60° steering the grating lobe sits just outside visible space (u = sin60° − 2 = −1.13), so the pattern near −90° rises to −4.5 dB (at 0.7λ a full 0 dB grating lobe appears from 30°) |
| 10 | S3,2 at 28 GHz / EEP vs isolated at 45° and 60° | −17.3 dB (almost equal to S1,2, symmetry check) / 45°: 4.3 vs 2.7 dBi, 60°: 1.8 vs 0.4 dBi (EEP higher toward +θ, a 1.5–2 dB dip around −20° to −30°). 1×3 model: XZ magnetic symmetry plane, 12 cells/λ, 75,240 cells, only port 2 excited, S2,2 resonance about 27.9 GHz |
| 11 | Scan loss at 45° / 60° (element pattern source) | −2.41 / −4.75 dB (CST 1×3 embedded element pattern, φ = 0, toward +θ), cosθ model −1.51 / −3.01 dB. Taylor −25 dB: SLL −12.8 → −24.4 dB, HPBW 12.6° → 15.2°, taper loss −0.45 dB |
| 12 | Bit-count conclusion (one sentence) | Gain loss is small even at 3 bits (mean −0.23 dB, matching the sinc formula); the bit count is set by quantization lobes and pointing error → for 8 elements and 0–50° steering, 5 bits give a worst SLL of −11.6 dB (+1.2 dB vs uniform) and a pointing error of 0.9° or less |

## 2. Decisions and reasons

- **Search-range correction (week 2):** back-calculating from the first CST result (26.48 GHz) put the 28 GHz resonance at L ≈ 2.43 mm, so the L range was moved before the DOE. The 20 resonances then spread evenly around 28 GHz.
- **Low-fidelity feature saturation (week 4):** the formula resonance was clipped at the edge of the grid (32 GHz), which held the correlation at 0.89. Widening the grid raised it to 0.99.
- **GP vs multi-fidelity (weeks 5–6):** with 10 or fewer runs the physics-informed model was 2–3× more accurate; from about 14 runs a data-only GP was enough.
- **Limits of a one-shot surrogate recommendation (week 6):** the resonance was predicted within 90 MHz, but the in-band match was over-estimated by 2.1 dB at the sparse upper edge of xf. The resonance sat 0.3 GHz above the band centre (27.93 GHz), which hurt the lower band edge. This is why uncertainty-aware Bayesian optimization, one point at a time, came next.
- **BO vs LHS (week 7):** BO converged to the first promising region among its 6 start points (W ≈ 2.8, a second optimum) and did not reach the LHS best. With only three variables, space-filling LHS was already strong; BO's advantage should grow with more variables and costlier simulations. A single BO run is also subject to chance.
- **Far-field file check (week 8):** in the Farfield ASCII format (Theta, Phi, Dir columns) the Phi column was first read as directivity, giving 270 dBi. The reader now detects the format and stops with an error above 30 dBi.
- **Mesh-cap workaround (week 10):** the 1×3 array needed 166k cells, over the 100k Learning Edition cap. Instead of lowering the cells per wavelength, an XZ (y = 0) magnetic symmetry plane cut the model to 75k cells and kept the same 12 cells/λ as the single element. Narrowing the frequency range did not help because the mesh was set by geometry edges.
- **Embedded element pattern opposite to expectation (week 10):** at wide angles toward +θ (45°, 60°) the EEP was 1.4–1.6 dB higher than the isolated element, while a 1.5–2 dB dip appeared around −20° to −30°. Candidate causes are re-radiation from the 50 Ω-terminated neighbours (−17 dB coupling), the larger ground plane (1.9λ vs 0.9λ) and the E-plane asymmetry from the offset feed (6° beam squint).
- **Scan loss (week 11):** with the EEP, scan loss at 60° was −4.75 dB, 1.75 dB worse than cosθ (−3.0 dB). The +0.15 dB rise at 5–10° comes from the EEP peak at 6°. Steering was evaluated only toward +θ, where the EEP is favourable; −θ may be worse.
- **Phase-shifter bits (week 12):** the mean gain loss matched 20·log10(sin a / a), a = π/2^B, to three decimals. Quantization lobes and pointing error, not gain, decide the bit count.

## 3. Notes

- CST parameter names: `subs` (substrate size; `sub` is reserved in CST). Python uses only L, W and xf.
- On Windows, running a script while a figure is open in the Photos app gives `OSError: [Errno 22]`; close the viewer and run again.
