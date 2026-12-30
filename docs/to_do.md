# SharedGain: to do

What still needs doing, per analysis step (`1_scripts/<NN>_*`), then figures, manuscript and library code. When an
item is done it is deleted here: its result lives in the panels, the `legend_stats.csv` files and the generated
figure legends ([figures.md](figures.md) maps them), and in the commit message. The full analysis plan (motivation,
instructions and results up to 2026-12-30) is in git: `git show f4b7943:docs/to_do.md`; *(plan x.y)* refers to its
sections, as does the Plan § column of figures.md. Model, claims, datasets and glossary: [project.md](project.md).

IDs: `<step>-<nn>` (analysis step), `fig-`, `ms-`, `lib-`; never reused. **Decision needed** = Matthijs decides.
Steps marked *exploring* have scripts that were not yet reviewed against the plan: review them, then record results.

## 00 Datasets
- Dataset E (Allen Neuropixels, `dataset_E_1_exampleses.npz`) is missing on this machine (no E: drive). Build it
  with 00a, then rerun the 03 scripts with E (03a, 03c → 03d; optionally 03j, 03l).

## 01 Population rate and coupling (*exploring*: 01a–01d)
- P vs locomotion as gain proxy *(plan 1.1; 01c, 04a, 04b)*: variance explained by running, by P and by both; gain
  follows P in high-P stationary and low-P running epochs. (ms: R² radius_500 0.29 vs running 0.17, videoME 0.19.)
- Input coupling γ vs output coupling PC_out *(plan 4.1)*: scatter coloured by mean rate and OSI; simulation that
  equal γ at different operating points gives different PC_out; neurons with low PC_out but moderate γ.
- γ vs spontaneous coupling *(plan 4.2; 01d)*: is γ better correlated with spontaneous coupling than PC_out is?
- Coupling across preferred orientation, OSI and rate; uniformity test; stability within a session *(plan 4.3)*.

## 02 Nonlinear transfer function (*exploring*: 02a–02e)
- TF families vs the affine model *(plan 2.1; 02a → 02b, 02c)*: cross-validated R², AIC/BIC, best TF per neuron,
  fit quality for tuned vs untuned neurons.
- Model B, P multiplies the input, r = f(θ(k)(1 + cP) + b) *(plan 2.2; 02e)*: fit and reject against the additive
  model; which model captures sign-reversal neurons.
- Identifiability *(plan 2.3)*: simulate the four tuned/coupled classes, parameter recovery for untuned neurons,
  fraction of the population per class. Paper statement: the literature α–β relation holds only for the tuned and
  coupled subpopulation.
- **02-01** Power-law exponent at its upper bound (4) for most neurons *(02a/02b)*: widen the bound, reparametrize,
  or report as not estimable.
- Lognormal rate distributions in the exponential regime, related to TF curvature *(plan 2.4)*.
- Saturation signatures *(plan 2.5)*: sigmoid-best neurons with the preferred stimulus near saturation; inverted-U
  modulation (high-P minus low-P) vs response; neurons whose preferred response decreases with P; counts and an
  example gallery. A strong argument for the framework if present.

## 03 Overdispersion (Fig 3, S7)
- **03-01** Methods: the calcium mean–variance relation is not Poisson-like (pooled exponent ≈ 2), so absolute FF
  comes from spiking data and calcium is used for relative and coupling effects only.
- **03-03** Finish the TF-based prediction of the P-driven variance (Fig 3h–i, S7g–h use subsets: D 120 units, A 600
  neurons): run all units (D ~1 min; A ~1.5 h, or via 03-05), add B, and check the within-unit test in FF units
  (in a first check the exponential TF came out negative there). Then update the legends' n.
- **03-05** One fit set for the single-neuron and pairwise predictions: let 03k read the cross-validated 05c fits for
  A (all 10,263 neurons, no new fitting: training-half fit vs Var − Var | P on the test half), so Fig 3h–i and Fig 4
  share parameters. The macaque pairwise test (08d, Fig 7d) uses least-squares fits (05c), S7g–h Poisson fits (03j).
- 03e/03f (Poisson vs least-squares TF fits): store missing on this machine and the fits in the figures now come from
  03j. Decide whether 03e/03f stay (Methods: Poisson ML beats LS on held-out data) or are removed.
- 03n (per-neuron mean–variance slopes): optional supplementary example-pair panel, and a Methods sentence ("FF
  varies with the mean within neurons; per-neuron slopes do not depend on coupling").

## 04 Additive vs multiplicative modulation (*exploring*: 04a–04e)
- Modulation Δr(k) = r_highP(k) − r_lowP(k) vs mean response r̄(k) per neuron: additive, multiplicative, population
  average, and per coupling tercile; power-law fit for choristers *(plan 3.1; the key add/mult figure)*.
- Modulation type is not a fixed neuron property *(plan 3.2)*: map of modulation index over (OSI, PC_out, operating
  point) vs single variables; grating-untuned neurons under natural images; split-half and stimulus-subset stability.
- Predict each neuron's affine (α, β) from the fitted model and compare with the empirical fit; the negative α–β
  correlation is restricted to tuned-coupled neurons (links to 02, plan 2.3); compare with Dadarlat & Stryker
  *(plan 3.3)*.
- Dimensionality of the modulation (reduced-rank regression on behaviour and P); are additive and multiplicative
  components orthogonal? *(plan 3.4)*

## 05 Noise correlations (Fig 4)
- **05-01** Left out of Fig 4 (Matthijs, 2026-12-30); decide whether it goes in the coding figure (Fig 8). The information-limiting ε (intercept of 1/FI vs 1/N) is 8.2 ± 0.9 deg², ≈ 0 when
  shuffled or with gain removed (p = 0.002); variance along f′ drops from 2.8× to 1.5× after gain removal, but
  |cos(gain, f′)| median 0.16 and gain's share is 12 %. This contradicts the ms claim "shared gain is not information
  limiting" (Moreno-Bote 2014). Possible confounds: limited-trial FI bias; gain removal also removes a per-stimulus
  rate dimension. Options: (a) control for FI bias (bias-corrected FI, split-half) before deciding; (b) rephrase as
  "gain contributes a small information-limiting component"; (c) drop the claim. *(05h → 05i)*
- **05-05** **Decision needed.** The cross-validated tests (05d; Fig 4f, g) reject additive modulation (linear TF) but do
  not separate the nonlinear TF from a purely multiplicative gain (coupling × mean response). Covariance: sigmoid
  r = 0.38, softplus 0.41, multiplicative 0.41 (above sigmoid in 12/12 sessions), linear 0.19. Correlation: sigmoid 0.22,
  multiplicative 0.16 (sigmoid higher in 12/12). Within pairs, f′f′ and the response product do equally well (median r
  0.20 each; partial r 0.06 vs 0.02). Expected, because f′ grows with the response below saturation. Options: (a) claim
  "nonlinear TF, not additive" and refer to Fig 2 for TF vs multiplicative gain; (b) add a test where they differ
  (saturating neurons, or untuned neurons whose operating point is set by P).
- Main TF of Fig 4: sigmoid was chosen on training R² (best for 92 % of neurons). On held-out trials it is best for
  30 %, linear also 30 %, and softplus predicts the covariance slightly better. Keep sigmoid or switch (`main_tf` in 05d).
- **05-06** Source of the like-to-like noise correlations that P does not explain (05d
  `Hockeystick_beyond_P`, removed from Fig 4). Rise with signal
  correlation: data 0.104, sigmoid 0.059, ceiling for any TF of P 0.076. The mean activity of other co-tuned neurons adds
  only 0.005, and of orthogonally tuned neurons 0.0025, so a shared signal per preferred orientation is not the main
  source (lower bound: these group means are noisy). Pairs > 100 µm apart show the same rise, so it is not duplicate
  or neighbouring cells. Next: finer groups (similar tuning curve, RF position, spontaneous coupling), and the
  spontaneous like-to-like panel (05g).
- **05-07** Tuning of the per-stimulus covariance that the sigmoid TF misses (05d, Fig S4e): pairs with f′f′ untuned
  (orthogonal) still have a tuned covariance profile, the measured amplitude is larger than predicted, and the correlation
  profile is far more tuned than predicted, because the correlation of a neuron with P rises more with its response
  (0.08 → 0.33 over the 16 stimuli) than in the fit (0.16 → 0.20). Compare with an exponential / softplus TF and with a
  private noise term that depends on the response (03l–n).
  The gOSI also falls with coupling (−0.17 at matched gOSI(f′f′); the model predicts no effect). Untested explanation: a
  tuned shared signal that does not come from P, which would weigh most in weakly coupled pairs (see 05-06).
- **05-04** The 05b hockey-stick simulations need an output-noise term. 05b is no longer used in Fig 4 / S4 (05d predicts
  the curve from the fitted parameters instead): keep or remove. The OSI distribution is not skewed (the plan expected
  skewed).
- Example sigmoid pairs whose covariance peaks at intermediate rather than preferred stimuli *(plan 6.3)*.
- Spatial and spontaneous like-to-like panel (05g `LikeToLike_SP_vs_GR_distance_V1`): kept out of Fig 4 for now, for later
  use (Matthijs, 2026-12-30).

## 06 Population geometry (Fig 5, S5)
- **06-01** The fitted TF explains only part of the cone's shape (06g): the sigmoid has the right sign of curvature (11/12
  sessions) but about half the size, overestimates the ring at low P, and its error is larger than that of the affine model
  in 12/12 mouse sessions. Find a TF (or fit) that is better at low P; the claim "directly predicted by the gain framework"
  needs this. Macaque (n = 3): sigmoid and affine errors are similar.
- **06-02** The curvature of the mouse cone comes from the top P decile (without it 7/12 sessions, not significant). Calcium
  saturation is a possible cause: macaque spikes are curved in 2 of 3 monkeys, close to straight in one. Test in more spiking
  data (B, E).
- 06c (in-sample slice fits) is no longer used: keep or remove.
- Gain axis orthogonal to the stimulus axes (≈ 90°, vs shuffles) *(plan 7.2)*.
- s.d. vs mean scaling (Montijn & Heimel 2024) *(plan 7.4, no code yet)*: reproduce in our data; simulate power-law
  TFs with heterogeneous coupling plus a short derivation; does it hold after conditioning on P? (03n: per-neuron
  s.d. slope median 1.02 in A.)
- Alignment across subjects, areas and species with four trial sortings (random, orientation, P, orientation + P),
  Procrustes/hyperalignment/CCA *(plan 7.5; 05e, 07f)*. Out of scope: single-trial manifold learning.

## 07 Inter-area (Fig 6, S6; *exploring*: 07c–07f)
- **07-01** Part of the variability shared by V1 and PM is not P (07j): 20–30% of the covariance is left after removing P,
  23% after also removing behaviour, and with 200 neurons per area the canonical correlations stay high without P
  (dimension 1: 0.90 → 0.75; dimension 2: 0.79 → 0.63) and dimensions 2–5 hardly correlate with P (|r| ≈ 0.1). So P
  dominates the amount of shared variance, but there are several reliable shared dimensions besides it. Find out what it is (stimulus-related input, retinotopy, further behaviour, second population mode) before
  the Discussion calls it communication or not. Choristers also share more than soloists after P is removed (6j).
- **07-02** The coupling × f′ prediction reaches the free slope on P (r = 0.39 for both) but not the reliability ceiling
  (0.63). Separate the two reasons: noise in the fitted slopes (100 trials per stimulus and half; the ceiling only
  corrects for noise in the measured covariance) and covariance that is not a function of P (cf. 05-06, 07-01). Softplus
  predicts slightly better than sigmoid for all area pairs (S6b), as in 05d: decide on the main TF for Figs 4 and 6 together.
- 07e (PCA/CCA vs coupling; one stimulus only, sessions not the unit) is replaced by 07i/07j: keep or remove.
- Global vs local components: γ to each PC of the population activity *(plan 9.2)*.
- Hierarchy: cross-correlation of P between areas with lags; timescales across areas (03g partly) *(plan 9.3)*;
  projection neurons, see fig-02.
- Laminar gradient in Neuropixels: PC_out, γ and TF type by layer; putative interneurons if waveforms allow
  *(plan 9.4)*.
- **lib-03** 07c_quantification_RF takes 51 min: split into run/ana scripts.

## 08 Species (Fig 7, S7)
- **08-01** The macaque pairwise test (08d, Fig 7d) has the same limit as the mouse (05-05): coupling × f′ beats coupling alone in
  8/8 sessions (r 0.56 → 0.73), but a multiplicative gain is nearly as good (0.71; f′ higher in 8/8). Decide together with 05-05.
- Mouse vs monkey, rate vs gain effect *(plan 1.2; 04b)*: mean-rate change with P vs gain change (normalized
  slope vs P quantile) in mouse calcium, Allen Neuropixels and macaque; gain scaling in both species.

## 09 Decoding (Fig 8, S8; *exploring*: 09a–09d; schematics in 09f, information vs P in 09g, decoding vs P in 09h)
- **09-01** The predicted information gain depends on the noise law (09f docstring). With variance ∝ mean, information rises
  with P only below 1/3 of the maximum response (sigmoid) or for a power law with p > 2; with variance ∝ mean² (about what the
  calcium data show, 03-01) and no noise floor a sigmoid never gains. So predict ΔI_F with the variance measured at each P, not
  the mean response as noise (as 09g does for the measured information).
- **09-02** ΔI_F in 09c/09d is wrong: `np.gradient` on the rolled tuning curve is one-sided at index 0, so the slope at the
  preferred stimulus is not ≈ 0 (use a circular derivative), and low and high P are divided by the same mean response, so the
  increase in noise with P is left out. Fix before using any ΔI_F panel.
- Predicted Fisher information change ΔI_F(θ) from the fitted TF, vs PC_out, OSI, TF type and exponent; decode
  small subpopulations of high-ΔI_F neurons vs random ones; predicted vs empirical change *(plan 8.1)*.
- **09-05** **Decision needed.** Shuffling trials within P bins raises decoding by 1.0 ± 0.1 % points in mouse V1 (09h, Fig 8l; 10/10
  sessions, at every shrinkage tested), but the model of Fig 8g predicts a small loss. So noise correlations at fixed P are slightly
  harmful in the data, in line with the small information-limiting part in 05-01. Possible reasons: coupling is not independent of tuning, or
  covariance that is not from P (05-06). Options: (a) keep 8g and say so in the text (now in the legend); (b) use the measured coupling
  and tuning in the simulation of 8g. Larger populations than 50 neurons are not tested and the cost may grow with size.
- Cross-gain decoding (train low P, test high P and reverse), decoder-weight similarity, preferred vs non-preferred
  neurons *(plan 8.3)*.
- Information cost of coupling heterogeneity; dynamic range and spike cost per bit at high vs low P *(plan 8.4)*.

## 10 Natural images (Fig 9; *exploring*: 10a–10h)
- LN model with a population term, r = f(k·s + γP + b), Poisson, cross-validated, on all ~4,100 images: with vs
  without γP; γ from natural images vs gratings; deconvolved vs raw *(plan 10.1)*.
- Repeated images (100 × 10): single-trial covariance products regressed on γ_iγ_j f′_i f′_j; within-pair across
  images; private-noise covariance from all residuals *(plan 10.2)*.
- Cone-like gain geometry under natural images (CCA only for the shared gain structure) *(plan 10.3)*.
- Make the Fig 9 panels as PDFs (`fig_9.py` is an empty scaffold).

## Controls across steps *(plan 11)*
| Alternative | What to run |
|---|---|
| Divisive normalization | P modulates spontaneous activity too (01, 05), where normalization would not apply. |
| Neuromodulatory input | Local-P predicted fluctuations vs pupil and locomotion. |
| Calcium dynamics / indicator nonlinearity | Repeat the key analyses (02 fits, 03 conditioning, 05 per-stimulus NC, 09 decoding) on Neuropixels (E) and macaque (D); Zandvakili et al. data if obtainable. |
| Feature-specific gain (Hénaff 2020) | Do gain fluctuations follow overall P rather than a stimulus-feature variable? |
| Other modulatory signals | Regress on pupil, running, whisking and further latent factors: does anything beyond P improve the model? |

## 99 Figures ([figures.md](figures.md))
- **fig-02** **Decision needed.** FF/FB projection neurons: Fig 6 or not in? The ms Fig 5 outline lists
  "feedforward vs feedback neurons differ in gain modulation", but the ms "NOT IN" section excludes it.
- **fig-03** Fig 1 has no generated legend: 01a/01c need to save `legend_stats.csv`.
- **fig-05** Default panel is now 4.0 x 4.0 cm (was 4.5; four panels per 183 mm row). Only Fig 1 is left to redraw: re-run its
  panel scripts, then put four panels per row (`hgap_mm=1`).
- **fig-04** The ms has two Figure 1 captions ("Population rate outperforms locomotion…" and "Heterogeneous additive
  and multiplicative modulation…"): merge them.
- Compose the remaining figures from panel PDFs with generated legends (status per panel in figures.md).

## Manuscript
- Coding text, data (Fig 8h–k, S8): the information gain grows with coupling in mouse V1 but not in macaque V1, so do not claim it
  across species. Negatively coupled neurons: tested over neurons (Matthijs, 2026-12-30), p = 0.005; over sessions p = 0.77. Their
  information first rises and falls only at high P, so write "lower at high P", not "decreases with P".
- Coding text (Fig 8): "information gain is maximal on the steep part of the TF; saturation reduces gain at the preferred
  stimulus" needs rewording. Fisher information is zero at the preferred stimulus at any P; saturation lowers it on the flanks
  and moves its peak outward, and with Poisson-like noise the optimum is at 1/3 of the maximum response, below the steepest
  point (09f, Fig 8c, d).
- Cone text (Fig 5): claim "P scales the manifold into a cone; its curvature rules out purely affine gain, and a saturating TF
  explains part of it" (Matthijs, 2026-12-30). Non-negative rates explain the apex, not the cone (additive modulation can stay
  positive and gives a cylinder). Write "saturating" instead of "exponential fit". Remove cross-session alignment and PCA variance.
- Inter-area text (Fig 6): title "…dominated by population rate and *carried* by choristers" (not "mediated"). Replace "their
  supralinear regime amplifies shared fluctuations" with "choristers carry inter-area covariance because they are strongly
  coupled to a population rate shared across areas; the slope of each neuron's transfer function sets how this covariance
  changes with the stimulus" (Matthijs, 2026-12-30). At matched coupling, more convex neurons do not share more (S6d). Write
  "P, largely tracking behavioural state" (behaviour alone removes as much covariance as P) and mention the part that P
  does not explain (07-01). Remove the sentence on aligned RFs during spontaneous activity from the S6 outline.
- Macaque text (Matthijs, 2026-12-30): move all macaque results from the sections on overdispersion, cone and areas to the
  generalization section (Fig 7), with one sentence in the Fig 3 and Fig 5 sections that points there: "the main results also hold in
  spiking activity of macaque V1 and V2 (Fig 7)". Add there that V1 neurons of mouse and macaque show tuning-dependent noise
  correlations when their trials are matched by P (7j). Say that the cone is curved in two of three monkeys.
- Rewrite the overdispersion text in the ms (still says FF → 1). New claims: the FF is strongly reduced by holding the
  population rate fixed, more so for choristers; the P-driven variance follows f′² of an expansive/saturating TF
  (03k); the residual FF | P > 1 is private input through the same TF (03l).
- Noise-correlation text: claim "requires a nonlinear TF", not "supralinear regime" (Matthijs, 2026-12-30), and add that
  it explains just over half of the rise with signal correlation; the rest is in strongly co-tuned pairs and exceeds
  what any TF of the population rate can explain (Fig 4d). Claim for
  Fig S4e (Matthijs, 2026-12-30): "The amplitude of tuned shared covariance grows with both population coupling and
  tuning similarity, and its orientation selectivity follows the product of the TF slopes, though the data are more
  tuned than the model predicts." Tuning
  dependence needs only p > 1 (p > 2 makes f′ superlinear in the input), and for a power law f′ ∝ r^((p−1)/p). The
  linear TF predicts no tuning dependence for the covariance, or for correlations of residuals pooled over stimuli; for
  averaged per-stimulus correlations it does not hold, because σ depends on the stimulus.
- **ms-01** Do negative-γ neurons exist in meaningful numbers, and what are they? Needed for "negative NC only from
  negatively coupled neurons" (05) and the predicted information loss (09).
- **ms-02** Is "gain fluctuations shared across areas" novel? Check the literature before claiming it.
- **ms-03** Interneuron subtypes, layers and cell types: open questions; Discussion only unless the data allow.

## Library code
- **lib-01** `nonlin_lib` tfd_sigmoid / tfd_exp do not match the nl functions (05c uses its own derivatives): fix or
  remove them.
- **lib-04** 07b stops at the SP section (line ~410) with KeyError 'tuning_var': `tuned_thr` is used on SP celldata
  before tuning_var is copied from GR. The GR panels (Fig S4i) are saved before that.
- **lib-02** Exponential radial fits partly fail in the library plot function used by 05g.

## Model extensions (lower priority)
- Adaptation / novelty: total population rate as a novelty signal (repeated vs novel images).
- Tuned E/I network with like-to-like connectivity: gain modulation under competing representations.
- Noise-induced slope change: more input noise raises the response but lowers sensitivity at low rates.
- Balanced regime: shared input cancelled unless connectivity is non-random.
- Faster timescales (communication subspaces, Semedo) beyond the slow global signal.
