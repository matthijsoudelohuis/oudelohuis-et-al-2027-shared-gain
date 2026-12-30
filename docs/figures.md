# SharedGain: figure organization

Per-panel map of the manuscript figures. The manuscript (`manuscript/<date>_ms.docx`) decides which result
goes in which figure. This file mirrors that at panel level and links each panel to its code. When the
manuscript reshuffles figures, update this file first, then move the `plot_xxx(ax, ...)` calls between
`1_scripts/99_figures/fig_*.py` scripts (see CLAUDE.md, "Publication figure pipeline").

Source: manuscript copy of 2026-12-14 (outline-style draft). Panel letters are only fixed where a
`fig_*.py` already composes them. Everything else is ordered as in the ms outline and gets letters once
the layout is fixed.

**Status per panel:** `todo` (no analysis yet) · `explore` (exists in a numbered script) ·
`final` (promoted to `sharedgain/plots/`) · `composed` (placed in `fig_*.py`).
**Current state:** `sharedgain/plots/` is empty, `fig_1.py` composes panel PDFs, `fig_8.py` places two PNGs,
and all other `fig_*.py` / `fig_s*.py` are empty scaffolds.

Plan § = section in [to_do.md](to_do.md). Scripts marked *(?)* are a best guess from their names.

---

## Figure 1: heterogeneous additive and multiplicative modulation by population rate

Claim: population rate beats locomotion/video ME as a gain proxy; coupling separates choristers from
soloists; spontaneous coupling predicts sensory gain; α and β are anticorrelated.

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| a | P trace + deconvolved activity, example session (30 s) | 1.1 | 01a `Poprate_excerpt_30s_*.pdf` | composed (PDF) |
| b | Distribution of P across trials | 1.1 | 01a `Poprate_histogram_*.pdf` | composed (PDF) |
| c | Distribution of popcoupling, one line per session | 4.3 | 01a `Popcoupling_histogram_persession_*.pdf` | composed (PDF) |
| d | P still vs running | 1.1 | 01c `Poprate_hist_still_vs_running_*.pdf` | composed (PDF) |
| e | Running modulation | 1.1 | 01c `RunningModulation_*.pdf` | composed (PDF) |
| f | P tuning during stillness | 1.1 | 01c `PopulationRateTuningStill_*.pdf` | composed (PDF) |
| – | Autocorrelation of P (timescale) | 5.3 | 04g | explore |
| – | Example neurons: additive / multiplicative / unaffected | 3.1 | 05a *(?)* | explore |
| – | Affine-model R² per regressor (radii, area, run, video ME) | 1.1 | 05a / 05b *(?)* | explore |
| – | Tuning curves high vs low P per coupling quantile; 3D chorister/soloist scatter | 4.1 | 05a / 01b *(?)* | explore |
| – | Pref. ori stable; OSI vs coupling; choristers prefer visual flow | 4.3 | 01b | explore |
| – | Spontaneous coupling predicts GR gain | 4.2 | 01d | explore |
| – | α vs β anticorrelation (+ censoring of untuned/uncoupled) | 3.x | 05a / 05e | explore |

**Fig S1:** example neurons; radius dependence (local vs global); comparison of behavioral proxies.

## Figure 2: additive input + nonlinear TF unifies additive and multiplicative modulation

Claim: Model A (additive input before a neuron-specific TF) explains the heterogeneity; modulation type
depends on tuning, coupling and operating point. Three dissociating tests between models A, B and C.

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| – | Schematic: models A, B, C | 2.1 | – (drawn) | todo |
| – | Example TF fits (power law, sigmoid) per neuron | 2.1 | 03c | explore |
| – | Model comparison (affine vs TF families) | 2.1 | 03b | explore |
| – | Test 2: saturation-dependent compression | 2.5 | 03b *(?)* | explore |
| – | Test 3: von Mises fits high vs low P (no sharpening) | 2.2 | ? | todo |
| – | Warped cone prediction | 2.3 / 7.2 | 07e *(?)* | explore |
| – | Overdispersion: FF > 1 only for coupled neurons; model reproduces var vs mean | 5.1–5.2 | 04a, 04b, 04d | explore |

**Fig S2:** pref. ori intact; TF fitting procedure; model comparison; TF exponent vs OSI, baseline rate, depth.
Overdispersion placement: see [fig-01](to_do.md#fig-01).

## Figure 3: heterogeneous gain modulation explains tuning-dependent noise correlations

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| – | Hockey stick: NC vs signal corr, by TF type | 6.1 | 06a, 06b | explore |
| – | Per-stimulus NC predicted by DT × PC | 6.2 | 06c → 06d | explore |
| – | Nonlinear TF beats linear | 6.2 | 06d | explore |
| – | Cross-session NC (no connectivity) | 6.4 / 7.5 | 06e | explore |
| – | Distance controls: ΔRF, anatomical distance | 6.4 | 06f → 06g, 08a → 08b | explore |
| – | Spontaneous like-to-like (local) | 6.4 | 08a → 08b *(?)* | explore |
| – | Information-limiting correlations | 6.5 | 06h → 06i | explore, [06-01](to_do.md#06-01) |

**Fig S3:** example neurons and model situations; stimulus dependence of NC, linear vs nonlinear TF.

## Figure 4: cone geometry predicted by the gain framework

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| – | Cone in PCA space, example session | 7.1 | 07a | explore |
| – | Multiplicative → cone, additive → orthogonal; actual "bullet" shape | 7.2 | 07d, 07e | explore |
| – | Nonlinear slice, exponential vs linear fit | 7.2 | 07c | explore |

**Fig S4a:** cone independent of locomotion; three conditions for a cone (ablations, 07b); PCA variance decomposition.
**Fig S4b:** cone across animals/sessions; cross-session alignment (MultiView CCA, 08f).

## Figure 5: inter-area shared variability is dominated by P and carried by choristers

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| – | P correlated across areas | 9.1 | 08e *(?)* | explore |
| – | Inter-area NC predicted by PC × TF slope | 6.4 / 9 | 08a → 08b | explore |
| – | Cone replicated in V1, PM, AL | 7.5 | 08f *(?)* | explore |
| – | CCA dim 1 V1–PM reflects P | 9.2 | 08d | explore |
| – | Chorister vs soloist CCA | 9.2 | 08e | explore |
| – | Within- vs across-area coupling | 9.1 | 08e *(?)* | explore |
| – | FF vs FB neurons gain modulation | 9.3 | – | todo, see [fig-02](to_do.md#fig-02) |

**Fig S5:** spontaneous like-to-like for aligned RFs across areas (08b, 08c).

## Figure 6: generalization across species

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| – | Primate multi-area cone geometry | 7.5 | 09a | explore |
| – | Mouse–monkey alignment (CCA) | 7.5 | 09c | explore |
| – | Choristers dominate inter-area CCA (primate) | 9.2 | 09b | explore |

## Figure 7: heterogeneous gain modulation shapes sensory coding

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| – | Decoding vs P, by coupling | 8.2 | 10a, 10b | explore |
| – | Predicted ΔI_F from TF slope, tuning derivative, coupling | 8.1 | 10c, 10d | explore |
| – | Negatively coupled neurons: information loss | 8.1 | ? | todo |
| – | Cross-gain decoding (train low, test high) | 8.3 | ? | todo |

**Fig S7:** cross-gain decoding; Fisher information derivation.

## Figure 8: principles generalize to natural images

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| a | KNN decoding of image identity vs P | 10.x | 11g `KNN_decoding_ActBins.png` | composed (PNG), see [fig-03](to_do.md#fig-03) |
| b | KNN decoding vs P × coupling bins | 10.x | 11g `KNN_decoding_ActBins_CouplingBins.png` | composed (PNG) |
| – | Mult./add. modulation for natural images | 10.1 | 11e | explore |
| – | Tuning-dependent NC predicted by TF slope × coupling | 10.2 | 11f | explore |
| – | Cone for natural images | 10.3 | ? | todo |

**Fig S8:** LNP + coupling model (11d); RF properties independent of coupling (11b, 11c); per-image NC.

## Not in the paper (ms "NOT IN")

- Feedforward (V1→PM) vs feedback (PM→V1) projection neurons differ in coupling and gain.
