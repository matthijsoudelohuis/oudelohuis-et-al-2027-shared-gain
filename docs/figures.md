# SharedGain: figure organization

Per-panel map of the manuscript figures. The manuscript (`manuscript/<date>_ms.docx`) decides which result
goes in which figure. This file mirrors that at panel level and links each panel to its code. When the
manuscript reshuffles figures, update this file first, then move the `plot_xxx(ax, ...)` calls between
`1_scripts/99_figures/fig_*.py` scripts (see CLAUDE.md, "Publication figure pipeline").

Source: manuscript copy of 2026-12-14 (outline-style draft), with overdispersion as its own Fig 3, so Figs 3–8
of that draft are Figs 4–9 here. Panel letters are only fixed where a
`fig_*.py` already composes them. Everything else is ordered as in the ms outline and gets letters once
the layout is fixed.

**Status per panel:** `todo` (no analysis yet) · `explore` (exists in a numbered script) ·
`composed` (panel PDF placed by `fig_*.py`).
**Current state:** `fig_1.py`, `fig_3.py`–`fig_8.py` and `fig_s4.py`–`fig_s8.py` compose panel PDFs (all but Fig 1
also write their legend); all other `fig_*.py` / `fig_s*.py` are empty scaffolds.

Plan § = section of the analysis plan as of 2026-12-30 (`git show f4b7943:docs/to_do.md`); open items in
[to_do.md](to_do.md) carry the same *(plan x.y)* tag. Scripts marked *(?)* are a best guess from their names.

## Figure legends (required for every figure)

Every `fig_*.py` writes `3_output/figures/Figure_<n>_legend.md` (`Figure_S<n>_legend.md`) together with the PDF,
in Neuron (Cell Press) / Nature Communications style:

1. **Title:** one bold sentence that states the finding, not the method, e.g. "**Figure 3 | Shared
   population-rate fluctuations make single-neuron variability supra-Poisson; …**".
2. **One entry per panel, in label order** (**a**, **b**, …), in a single paragraph. Each entry says what is
   plotted (axes, units, what one point or line is), the selection (e.g. top 50 % gOSI), the colour code and
   reference lines, the summary statistic and error (median, IQR, mean ± s.e.m.), the test and its result (ρ,
   p value, n), and the key numbers from the panel (e.g. the reduction in the top coupling decile).
3. **A data and statistics paragraph:** species, area, recording method, stimulus (number of conditions, trials),
   n neurons/units from n sessions in n animals, and the tests used ("All tests two-sided").

Conventions: p values as "*p* = 0.012" or "*p* = 2 × 10⁻⁶⁶" (`fmt_p`), "*p* < 10⁻³⁰⁰" when the value underflows;
thousands separators (10,263, `fmt_n`); percentages with one decimal (`fmt_pct`); the same term for the same
quantity across figures (population coupling, P, choristers). All numbers come from the `legend_stats.csv`
files of the numbered scripts (`load_legend_stats`), never typed by hand, so a rerun updates the legend. A
supplementary figure that repeats a main figure for another dataset says so in its title ("Same analyses as
Fig. 3, …") but still describes each panel with its own numbers.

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
| – | Autocorrelation of P (timescale) | 5.3 | 03g | explore |
| – | Example neurons: additive / multiplicative / unaffected | 3.1 | 04a *(?)* | explore |
| – | Affine-model R² per regressor (radii, area, run, video ME) | 1.1 | 04a / 04b *(?)* | explore |
| – | Tuning curves high vs low P per coupling quantile; 3D chorister/soloist scatter | 4.1 | 04a / 01b *(?)* | explore |
| – | Pref. ori stable; OSI vs coupling; choristers prefer visual flow | 4.3 | 01b | explore |
| – | Spontaneous coupling predicts GR gain | 4.2 | 01d | explore |
| – | α vs β anticorrelation (+ censoring of untuned/uncoupled) | 3.x | 04a / 04e | explore |

**Fig S1:** example neurons; radius dependence (local vs global); comparison of behavioral proxies.

## Figure 2: additive input + nonlinear TF unifies additive and multiplicative modulation

Claim: Model A (additive input before a neuron-specific TF) explains the heterogeneity; modulation type
depends on tuning, coupling and operating point. Three dissociating tests between models A, B and C.

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| – | Schematic: models A, B, C | 2.1 | – (drawn) | todo |
| – | Example TF fits (power law, sigmoid) per neuron | 2.1 | 02c | explore |
| – | Model comparison (affine vs TF families) | 2.1 | 02b | explore |
| – | Test 2: saturation-dependent compression | 2.5 | 02b *(?)* | explore |
| – | Test 3: von Mises fits high vs low P (no sharpening) | 2.2 | ? | todo |
| – | Warped cone prediction | 2.3 / 7.2 | 06h (schematic), 06f → 06g (Fig 5g–i) | explore |

**Fig S2:** pref. ori intact; TF fitting procedure; model comparison; TF exponent vs OSI, baseline rate, depth.

## Figure 3: supra-Poisson variability (overdispersion) from shared gain

Claim: if a neuron's mean rate fluctuates across trials with P, its variability exceeds Poisson. So FF > 1
only for coupled neurons, highest for high coupling × high response, and holding the population rate fixed
(conditioning on P) strongly reduces it, more so for choristers. FF does not return to 1 (03-02). Model A (additive input → TF, Poisson spiking) reproduces the variance vs mean scatter. Spiking datasets
(B, D, E) are primary here, because the calcium mean–variance exponent is ≈ 2 (03-01).
Kept as a separate figure for now (one figure per concept). It may later merge with Fig 4, since FF and
noise correlations are the variance and covariance of the same term δr_i ≈ f_i′ γ_i δP.

Fig 3 uses mouse V1 (calcium, A_2) and the CV, because the calcium Fano factor has units. The same panels for macaque V1
spiking data (D), with the Fano factor and the Poisson reference, are in Fig S7a–i (the macaque is introduced in Fig 7;
there is no Fig S3).

| Panel | Content | Plan § | Fig 3: mouse V1 (A_2) | Fig S7: macaque V1 (D) (letter − 1) | Status |
|---|---|---|---|---|---|
| a | Schematic: sigmoid TF, same additive input fluctuation γδP at foot / steep / saturation; FF ≈ 1 + f′²γ²σ_P²/f | 5.1 | 03h `Schematic_sigmoid_TF_variability` | – | composed (PDF) |
| b | Spread vs mean, top 50 % gOSI, 2D density + binned median | 5.1 | 03a `MeanSD_density_A2_V1_welltuned` (s.d.) | 03a `MeanVariance_density_D_welltuned` (variance, Poisson diagonal) | composed (PDF); scatter versions also exist |
| c | Variability vs population coupling, all neurons | 5.1 | 03a `CV_vs_coupling_A2_V1` | 03a `Fano_vs_coupling_D` | composed (PDF) |
| d | Median variability per bin of mean response (log-spaced) × coupling, all neurons, clipped to 1st–99th pct, magma | 5.1 | 03a `CV_mean_x_coupling_A2_V1` | 03a `Fano_mean_x_coupling_D` | composed (PDF) |
| e | Variability over all trials vs within P bins, per neuron | 5.2 | 03d `ConditionalCV_scatter_A2_V1` | 03d `ConditionalFano_scatter_D` | composed (PDF) |
| f | Reduction by conditioning on P vs coupling, shuffled-P control | 5.2 | 03d `CVReduction_vs_coupling_A2_V1` | 03d `FanoReduction_vs_coupling_D` | composed (PDF), 03-02 |
| g | GLM dispersion: stimulus, +P, +drift, +5 shared dims, per coupling tercile | 5.2 | 03d `GLMdispersion_steps_A2_V1` | 03d `GLMdispersion_steps_D` | composed (PDF) |
| h | Example strongly coupled unit: (Var − Var \| P)/Var(P) per stimulus vs mean, predicted (f′γ)² for linear and sigmoid TF | 5.4, 03-03 | 03k `FFpred_example_unit_A2_V1` (least squares) | 03k `FFpred_example_unit_D` (Poisson ML) | composed (PDF); subset of units |
| i | Within-unit ρ across stimuli, predicted vs measured P-driven variance, per TF family | 5.4, 03-03 | 03k `FFpred_withinunit_rho_A2_V1` | 03k `FFpred_withinunit_rho_D` | composed (PDF); subset of units |
| j | Shared + private noise model: FF − 1 split into private (σz) and shared (γP) part per coupling tercile | 5.2 | – | 03m `PrivateShared_excess_by_coupling_D` (S7i only) | composed (PDF) |

Not in Fig 3 / S7 for now: coupling × response heatmaps of the reduction and the multi-dataset versions (03d),
Poisson vs LS TF fits (03e → 03f), gain timescale (03g), dataset B and E versions.

## Figure 4: shared gain through a nonlinear TF explains tuning-dependent noise correlations

Claim: tuning-dependent noise correlations require a nonlinear TF (a linear TF predicts none); per-stimulus covariance
follows coupling × TF slope; shared gain is sufficient without connectivity. The TF explains just over half of the rise
with signal correlation, any TF of P at most about three quarters; the rest is in strongly co-tuned pairs (05-06). Not separated from a multiplicative gain
(05-05). Mouse V1 (A_2). Predictions are two-fold cross-validated (05c fits one half of the trials, 05d tests on the
other). Composed by `fig_4.py` / `fig_s4.py` with generated legends. Runtimes: 05c 10 min (4 workers), 05d ~2 min.

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| a | Schematic: TF slopes and their product, co-tuned vs orthogonal pair | 6.1 | 05k `Schematic_TFslope_product` | composed (PDF) |
| b | NC vs Δ pref. ori., tuned/untuned × coupled/uncoupled | 6.4 | 05a `NC_deltaOri_tuned_coupled_groups_panel` | composed (PDF) |
| c | NC by signal correlation × joint coupling | 6.1 | 05a `NC_map_signalcorr_coupling_V1` | composed (PDF) |
| d | NC vs signal correlation: data, linear and sigmoid TF prediction, ceiling for any TF of P | 6.1 | 05d `Hockeystick_data_vs_TF` | composed (PDF) |
| e | Example pair: covariance per direction and f′f′ | 6.3 | 05d `Example_pair_cov_vs_TFslope` | composed (PDF) |
| f | Held-out per-stimulus covariance: predictors and controls | 6.2 | 05c → 05d `NCperstim_prediction_cv` | composed (PDF), 05-05 |
| g | Within-pair r across stimuli: TF slope, response product, shuffle | 6.3 | 05c → 05d `NCperstim_withinpair_cv` | composed (PDF), 05-05 |
| h | NC vs Δ pref. ori. between sessions, trials matched by P | 6.4 / 7.5 | 05e `NC_deltaOri_crosssession_vs_within` | composed (PDF) |

**Fig S4:** a, c example pairs (05d); b all TF families; d observed vs predicted; e tuning of the per-stimulus covariance in tuned pairs, gOSI vs gOSI(f′f′)
and amplitude vs signal correlation, by coupling (05d `NCprofile_tuning_tunedpairs`); f all predictors × TFs; g by sign of γ (all 05d);
h per session pair (05e); i near − far ΔRF (07b). All composed.

Not in Fig 4 / S4: hockey stick by response and exponent (05d `Hockeystick_by_response_exponent`), like-to-like NC beyond P (05d `Hockeystick_beyond_P`, 05-06), spontaneous / anatomical distance (05g, kept for later), information-limiting correlations (05i, 05-01).

## Figure 5: population rate scales the orientation manifold into a curved cone

Claim (Matthijs, 2026-12-30): P scales the manifold into a cone; its curvature rules out purely affine gain, and a
saturating TF explains part of it. Every model that is linear in P gives a straight line of ring size vs position along
the P axis, so curvature separates the TF from multiplicative gain (cf. 05-05). Not claimed: that the fitted TF predicts
the full shape (06-01). Mouse V1 (A_2); trials sorted by P of one half of the neurons, geometry measured in the other half,
models two-fold cross-validated (fits of 05c). Runtimes: 06f ~2 min (30 s with cached macaque fits), others < 1 min.

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| a | Schematic: linear TF → cylinder, multiplicative → cone, saturating TF → bullet | 7.1 | 06h `Schematic_cone_shapes` | composed (PDF) |
| b | Cone in PCA space, example session, by orientation | 7.1 | 06a `Example_Cone_3D_V1_*` | composed (PDF) |
| c | Top view along the P axis: orientation ring per P bin | 7.1 | 06a `Example_Cone_topview_*` | composed (PDF) |
| d | Ring size vs z-scored P, all sessions, shuffled P | 7.1 | 06f → 06g `RingSize_vs_poprate_A2_V1` | composed (PDF) |
| e | Ring growth per coupling quintile, matched for number and rate | 7.3 | 06f → 06g `RingGrowth_vs_coupling_A2_V1` | composed (PDF) |
| f | One arm of the cone: 200 single trials of one direction, linear vs saturating fit | 7.1 | 06a `Example_Cone_arm_*` | composed (PDF) |
| g | Slice: ring size vs position along the P axis, data and models | 7.1 | 06f → 06g `ConeSlice_example_A2_V1` | composed (PDF) |
| h | Curvature per session, data and models | 7.1 | 06f → 06g `ConeCurvature_models_A2_V1` | composed (PDF), 06-01, 06-02 |
| i | Held-out error of the ring size per model | 7.1 | 06f → 06g `ConeError_models_A2_V1` | composed (PDF), 06-01 |

**Fig S5:** a tuned vs untuned, b coupled vs uncoupled, c high vs low P variance, d stationary trials (06b); e the same
conditions in all sessions (06g); f four other mice (06b). All composed. Macaque: Figs 7e, f and S7j, k.

Not in Fig 5 / S5: 3D cone coloured by P (06a `Example_Cone_3D_PopRate_*`); cross-session alignment (07f) and PCA variance per TF (Matthijs, 2026-12-30); in-sample linear vs
exponential fits of the slice (06c, replaced by 06f/06g); additive vs multiplicative
choristers (06b).

## Figure 6: inter-area shared variability is dominated by P and carried by choristers

Claim (Matthijs, 2026-12-30): choristers carry inter-area covariance because they are strongly coupled to a population rate
that is shared across areas; the slope of each neuron's TF sets how this covariance changes with the stimulus. Not claimed:
that a supralinear regime of the choristers amplifies it (S6d shows no such effect), or that nothing but P is shared (6d, 6j, S6a).
Mouse V1–PM (A_3), stimulus means removed; slopes, CCA weights, coupling and TFs from training trials, evaluated on held-out
trials; the P that is removed comes from other neurons. Runtimes: 05c PM fits ~10 min (once), 07i ~1.5 min, 07j < 1 min.

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| a | P of V1, PM and AL, 100 trials, example session | 9.1 | 07j `Poprate_excerpt_V1PMAL` | composed (PDF) |
| b | Correlation of P between V1 and PM: all, minus stimulus, minus behaviour | 9.1 | 07i → 07j `Poprate_corr_V1PM` | composed (PDF) |
| c | Coupling to own vs other area, example session | 9.1 | 07i → 07j `Coupling_own_vs_other` | composed (PDF) |
| d | V1–PM covariance left after removing P / behaviour | 9.2 | 07i → 07j `Covariance_left_V1PM` | composed (PDF) |
| e | Noise correlation vs Δ preferred orientation (0–90°) per area pair | 9.2 | 07k `NC_deltaOri_tuned_areapairs` (residuals pooled over stimuli) | composed (PDF) |
| f | Cones in V1, PM and AL, example session | 7.5 | 07j `Cones_V1PMAL` | composed (PDF) |
| g | Ring size vs P of the other area | 7.5 | 07i → 07j `RingSize_vs_other_poprate` | composed (PDF) |
| h | Correlation of each canonical dimension with P | 9.2 | 07i → 07j `CCA_dims_corr_P` | composed (PDF) |
| i | Canonical correlations (dimensions 1–5) per coupling quintile; rate-matched control in the legend | 9.2 | 07i → 07j `CCA_dims_vs_coupling` | composed (PDF) |
| j | First canonical correlation per coupling quintile, with P removed | 9.2 | 07i → 07j `CCA1_vs_coupling_noP` | composed (PDF) |

**Fig S6:** a canonical correlations V1–PM with and without P, b per-stimulus covariance predicted by each TF for all area pairs
(05c, 07i), c noise correlation vs Δ preferred orientation for V1 and PM neurons of different sessions, trials matched by P
(07k `NC_deltaOri_crosssession_V1PM`), d convexity at matched coupling, e own vs other coupling in low- and high-correlation
epochs (others 07j). All composed. Macaque: Figs 7g–i and S7l.

Not in Fig 6 / S6: noise correlation map of signal correlation × joint coupling (07b `GR_Signal_Coupling_NC_*`); noise correlation vs ΔRF (Matthijs, 2026-12-30; 07b); FF vs FB neurons (fig-02); MCCA alignment of the areas
(07d); 07e (one stimulus only, n = sessions × stimuli × resamples; replaced by 07i/07j).

## Figure 7: the framework holds in spiking activity of macaque V1 and V2

Decision (Matthijs, 2026-12-30): all macaque data are introduced here and not in Figs 3, 5 and 6 or their supplements; Figs 3 and 5
refer to Fig 7 in one sentence. Panels follow the mouse figures. Datasets D (V1, 3 monkeys) and B (V1–V2, 5 sessions in 3 monkeys); too few for
tests across sessions, so ranges and numbers of sessions are given. Not claimed: that every cone is curved (2 of 3 monkeys), that the TF
is separated from a multiplicative gain (08-01), or that choristers dominate the inter-area CCA (3 of 5 sessions). 08d < 1 min.

| Panel | Content | Follows | Script / source | Status |
|---|---|---|---|---|
| a | P and three example units, 60 trials (B) | Fig 1 | 08d `Poprate_example_units` | composed (PDF) |
| b | Population coupling per session (D, B) | Fig 1 | 08d `Popcoupling_histogram` | composed (PDF) |
| c | Fano factor vs coupling, all trials and P held fixed (D) | Fig 3 | 03c → 03d `Fano_withP_vs_coupling_D` | composed (PDF) |
| d | Held-out per-stimulus covariance: coupling, multiplicative, coupling × f′, free slope, ceiling (D, B) | Fig 4f | 05c → 08d `Covariance_prediction_macaque` | composed (PDF), 08-01 |
| e | Cone in V1, monkey 1 (D) | Fig 5b | 06b `Cone_macaque_monkey1` | composed (PDF) |
| f | Curvature of the cone, data and models (D) | Fig 5h | 06f → 06g `ConeCurvature_models_D` | composed (PDF), 06-02 |
| g | Cones in V1 and V2, one session (B) | Fig 6f | 07j `Cones_V1V2_macaque` | composed (PDF) |
| h | Ring size vs P of the other area (B) | Fig 6g | 07i → 07j `RingSize_vs_other_poprate_macaque` | composed (PDF) |
| i | Canonical correlations V1–V2 with and without P (B) | Fig S6a | 07i → 07j `CCA_dims_macaque` | composed (PDF) |
| j | NC vs Δ preferred orientation, mouse V1 × macaque V1, trials matched by P (A_2, B) | Fig 4h | 08d `NC_deltaOri_mouse_macaque` | composed (PDF) |

**Fig S7:** a–i overdispersion as Fig 3b–i plus the shared + private model (03a, 03d, 03k, 03m; D), j cone slice and k error of the ring
size (06g; D), l V1–V2 correlation of P and covariance left (07j; B). All composed.

## Figure 8: heterogeneous gain modulation shapes sensory coding

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| a | Schematic: Fisher information = squared tuning slope / variance (flank vs peak) | 8.1 | 09f `Schematic_FI_definition` | composed |
| b | Schematic: P moves the neuron to a steeper part of the TF | 8.1 | 09f `Schematic_FI_TFslope` | composed |
| c | Schematic: tuning and information at low/high P, four neuron types | 8.1 | 09f `Schematic_FI_neurontypes` | composed |
| d | Schematic: information per input slope along the TF | 8.1 | 09f `Schematic_FI_operatingpoint` | composed |
| e | Schematic: P direction vs stimulus direction, two neurons | 8.1 | 09f `Schematic_FI_pairgeometry` | composed |
| f | Model: information vs P by coupling | 8.1 | 09f `Schematic_FI_coupling` | composed |
| g | Model: population information vs P, with/without correlations | 8.2 | 09f `Schematic_FI_population` | composed |
| h | Information per neuron vs P, per coupling quintile (mouse V1) | 8.1 | 09g `Info_vs_poprate_coupling_A2_V1` | composed |
| i | Information gain vs coupling, matched for rate | 8.1 | 09g `Info_gain_vs_coupling_A2_V1` | composed |
| j | Squared tuning slope vs variance, high/low P | 8.1 | 09g `Info_slope_vs_noise_A2_V1` | composed |
| k | Negatively coupled neurons: lower information at high P (test over neurons) | 8.1 | 09g `Info_vs_poprate_negative_A2_V1` | composed |
| l | Orientation decoding vs P: data, trials shuffled within P bin, P shuffled | 8.2 | 09h `Decoding_vs_poprate_A2_V1` | composed |
| m | Decoding gain (high − low P) with and without noise correlations | 8.2 | 09h `Decoding_gain_shuffle_A2_V1` | composed |
| n | Decoding gain vs coupling, matched for rate | 8.2 | 09h `Decoding_gain_vs_coupling_A2_V1` | composed |
| – | Predicted ΔI_F from TF slope, tuning derivative, coupling | 8.1 | 09c, 09d | explore |
| – | Cross-gain decoding (train low, test high) | 8.3 | ? | todo |

**Fig S8** (`fig_s8.py`, composed): macaque V1 (D), from 09g: a, information vs P per coupling quintile
(`Info_vs_poprate_coupling_D`); b, gain per unit vs coupling (`Info_gain_units_vs_coupling_D`); c, squared tuning slope vs
variance (`Info_slope_vs_noise_D`); from 09h: d, decoding vs P (`Decoding_vs_poprate_D`); e, decoding gain (`Decoding_gain_shuffle_D`). Still to add: cross-gain decoding; Fisher information derivation.

## Figure 9: principles generalize to natural images

| Panel | Content | Plan § | Script / source | Status |
|---|---|---|---|---|
| – | KNN decoding of image identity vs P | 10.x | 10g `KNN_decoding_ActBins` | explore |
| – | KNN decoding vs P × coupling bins | 10.x | 10g `KNN_decoding_ActBins_CouplingBins` | explore |
| – | Mult./add. modulation for natural images | 10.1 | 10e | explore |
| – | Tuning-dependent NC predicted by TF slope × coupling | 10.2 | 10f | explore |
| – | Cone for natural images | 10.3 | ? | todo |

**Fig S9:** LNP + coupling model (10d); RF properties independent of coupling (10b, 10c); per-image NC.

## Not in the paper (ms "NOT IN")

- Feedforward (V1→PM) vs feedback (PM→V1) projection neurons differ in coupling and gain.
