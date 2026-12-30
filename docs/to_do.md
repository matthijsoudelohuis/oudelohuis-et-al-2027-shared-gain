# SharedGain: to do

Analysis plan and open issues in one file. Each analysis section (§1–12) has a **Motivation**, **Instructions
for Claude Code**, the **Result** so far and its **open issues**. Issues about figures, the manuscript and code
are at the end. Model, claims, datasets and glossary are in [project.md](project.md), and the per-panel figure
map is in [figures.md](figures.md). Check the existing code base first, and reuse or extend what is there
rather than rewriting it.

**Issue IDs:** `<step>-<nn>` for analysis steps (matches `1_scripts/<step>_*`), `fig-<nn>` for figure
organization, `ms-<nn>` for manuscript text/claims, `lib-<nn>` for library code. IDs are never reused.
**Issue status:** `decision needed` (Matthijs decides) · `open` · `in progress` · `done` (keep one line saying
what was decided and why; strike through the row in the table).
**Comments:** add as `- **Name (YYYY-MM-DD):** text` under the issue.

## Open issues

| ID | Title | Status | Section | Figure |
|---|---|---|---|---|
| [05-01](#05-01) | Info-limiting ε contradicts ms claim | decision needed | 6.5 | 4 |
| ~~[03-02](#03-02)~~ | ~~Residual conditional FF ≈ 1.5~~ | done | 5.2 | 3 |
| [fig-02](#fig-02) | FF/FB projection neurons: Fig 6 or NOT IN? | decision needed | figures | 6 |
| [03-01](#03-01) | Calcium mean–var exponent ≈ 2 | open | 5.1 | 3 |
| [03-03](#03-03) | Per-neuron FF predicted from fitted γ and TF | in progress | 5.4 | 3 |
| [03-04](#03-04) | Mean–variance curve per neuron (FF alone not enough) | open | 5.1 | 3 |
| [02-01](#02-01) | Power-law exponent at upper bound | open | 2.3 | 2 |
| [05-04](#05-04) | Output noise in 05b; OSI not skewed | open | 6.1 | 4 |
| [ms-01](#ms-01) | Negative-γ neurons | open | 6.2 | 4, 8 |
| [fig-03](#fig-03) | Fig 1 has no generated legend | open | figures | 1 |
| [fig-04](#fig-04) | Two Fig 1 captions in ms | open | figures | 1 |
| [ms-02](#ms-02) | Novelty of "gain shared across areas" | open | manuscript | 6 |
| [ms-03](#ms-03) | Interneuron subtypes, layers/cell types | open | manuscript | – |
| [lib-01](#lib-01) | tfd_sigmoid / tfd_exp mismatch | open | code | 4 |
| [lib-02](#lib-02) | Exponential radial fits fail (05g) | open | code | 4 |
| [lib-03](#lib-03) | 07c RF quantification takes 51 min | open | code | S6 |

## Status overview

Status: `planned` (no code yet) · `exploring` (script exists, not reviewed against this plan) ·
`done` (script ran, result recorded below; runtimes on an 8-core/16 GB machine) · `in figure` (panel composed into a `fig_*.py`).
Scripts marked *(?)* are a best guess from script names and still need to be checked.

| § | Analysis | Scripts | Status | Key result / issue |
|---|---|---|---|---|
| 1.1 | P vs locomotion as gain proxy | 01c, 04a, 04b *(?)* | exploring | ms: R² radius_500 0.29 vs run 0.17, videoME 0.19 |
| 1.2 | Mouse vs monkey: rate vs gain effect | 04b, 08a *(?)* | exploring | |
| 2.1 | TF fits vs affine model | 02a → 02b, 02c | exploring | |
| 2.2 | P multiplies the input (Model B) | 02e *(?)* | exploring | |
| 2.3–2.5 | Operating regime, exp regime, saturation | 02b, 02d | exploring | [02-01](#02-01) |
| 3.1–3.4 | Additive vs multiplicative | 04a, 04b, 04c, 04e | exploring | |
| 4.1–4.3 | Input vs output coupling | 01a, 01b, 01d, 02e *(?)* | exploring | |
| 5.1 | FF and mean–variance | 03a (39 s), 03b (82 s) | done | median FF 2.0–2.9 spiking; ρ(FF,PC) 0.24–0.50; [03-01](#03-01) |
| 5.2 | Conditioning on P | 03c (160 s) → 03d (8 s); 03i (2 min); 03l (33 min) → 03m (3 s) | in figure (Fig 3e–g, S3e–g) | FF −17 % (D), −40 % top coupling decile; CV −1.5 % (A); claim rephrased, [03-02](#03-02); 03m: shared part of the excess 20 / 37 / 59 % per coupling tercile |
| 5.3 | Gain timescale | 03g (69 s) | done | τ ≈ 8–10 s; PM > V1 (p = 0.0005) |
| 5.4 | Poisson TF fits | 03e (423 s) → 03f (10 s) | done | Poisson ML > LS held-out; Sigmoid/Softplus best |
| 6.1 | Hockey stick | 05a, 05b | done | [05-04](#05-04) |
| 6.2–6.3 | Per-stimulus NC prediction | 05c (long) → 05d (250 s) | done | Sigmoid best TF 92 %; DT×PC beats either alone (p = 0.0005) |
| 6.4 | Tuned NC, spontaneous, spatial | 05a, 05f → 05g, 07a → 07b | done | co-tuned near−far V1-V1 p = 1.5e-5; SP like-to-like ≤ 300–500 µm |
| 6.5 | Information-limiting correlations | 05h (199 s) → 05i (7 s) | done | ε 8.2 ± 0.9 deg², [05-01](#05-01) |
| 7.1–7.3 | Cone geometry | 06a, 06b, 06c, 06d, 06e | exploring | |
| 7.4 | sd vs mean scaling law | – | planned | |
| 7.5 | Alignment across subjects/areas/species | 05e, 07f, 08c | exploring | |
| 8.1–8.4 | Fisher info, decoding | 09a, 09b, 09c, 09d | exploring | |
| 9.1–9.2 | Local vs global coupling, CCA | 07d, 07e | exploring | |
| 9.3–9.4 | Hierarchy, projection neurons, layers | 03g (partly) | planned | |
| 10.1–10.3 | Natural images | 10a–10h | exploring | |
| 11 | Alternative explanations | – | planned | |

---

## 1. Population rate as the gain variable

### 1.1 Population rate vs locomotion as a proxy for gain
**Motivation.** Locomotion is an imperfect proxy for gain, because there are high-gain epochs unrelated to running. Studies that compare sensory responses across behavioral states using locomotion may draw wrong conclusions. Population rate should be the better predictor.

**Instructions for Claude Code.**
1. For sessions with locomotion, split trials by running vs stationary, and separately by P quantile (within running and within stationary).
2. Quantify gain (multiplicative scaling of tuned responses, via the model in 0.1) as a function of each variable. Compare how much single-neuron response variance is explained by (a) running only, (b) P only, (c) both.
3. Explicitly find high-P epochs during stationary periods and low-P epochs during running. Show that gain follows P and not running.
4. Output: variance-explained comparison, plus gain-vs-P curves split by behavioral state.

### 1.2 Mouse vs monkey: firing-rate effect vs gain effect
**Motivation.** In mouse, state increases firing rate. In monkey V1 the rate is slightly decreased. Both still show multiplicative shared gain (Andermann 2011; Goris 2014).

**Instructions for Claude Code.**
1. Run the same P-sorting analysis on mouse calcium, Allen Neuropixels, and macaque pvc-11 MUA.
2. Report the mean-rate change with P, and the gain change (slope of the response vs P-quantile relationship, normalized per neuron).
3. Show that gain scaling is present in both species, even where mean rate shifts differ.

---

## 2. Single neuron: the nonlinear transfer function

### 2.1 Fit TF families and compare with the affine model
**Motivation.** The model should explain more variance than the affine model (Arandia-Romero 2016). It should also explain non-monotonic modulation in saturating neurons, and explain mechanistically how additive-like and multiplicative-like modulation arise across the population.

**Instructions for Claude Code.**
1. For every neuron fit: (a) the affine model `r = α·θ(k) + β` per P-state, (b) the nonlinear model in 0.1 for each TF family.
2. Use cross-validated (held-out trials) variance explained and AIC/BIC. Report the best TF per neuron and the distribution across the population.
3. Note that tuned neurons sample more of the TF and so constrain the fit better. Report fit quality separately for tuned vs untuned neurons.
4. Output: scatter of nonlinear vs affine held-out R², the TF-type distribution, and example neurons.

### 2.2 Alternative model: population rate multiplies the input (slope change)
**Motivation.** Test whether P changes the slope of the input-output curve directly. Evidence favors additive input (sign reversal; Polack 2013: additive in membrane potential, multiplicative in spiking), but the alternative must be fitted and rejected rather than assumed.

**Instructions for Claude Code.**
1. Implement the alternative `r = f(θ(k)·(1 + c·P) + b)` and compare against the additive-input model, using the same cross-validation as 2.1.
2. Include a case where neurons show sign reversal (suppression at high P) and show which model captures it.

### 2.3 Operating regime, saturation and identifiability
**Motivation.** Fitting a nonlinear TF to untuned neurons is under-constrained. Large coupling at a flat operating point can mimic small coupling at a steep one. They differ in mean and minimum rate, and in curvature.

**Instructions for Claude Code.**
1. Implement the α/β identifiability table below as a simulation-based check: simulate neurons in each of the four classes with the fitted TF family, run the affine fit, and confirm which cases are well-estimated.

   | Neuron type | α | β |
   |---|---|---|
   | Tuned + coupled | >1, meaningful | small (exponential regime) or >0 (threshold regime) |
   | Tuned + uncoupled | ≈1, meaningful | ≈0 |
   | Untuned + coupled | ≈1 but unreliably estimated | variable, noisy |
   | Untuned + uncoupled | not estimable | not estimable |

2. Run parameter-recovery tests on the nonlinear fit (simulate with known `γ, b, p`, refit, compare), especially for untuned neurons.
3. Report which fraction of the real population falls in each class.
4. **Paper statement.** The α–β relationship in the literature is conditional on the tuned and coupled subpopulation, since the others are censored by estimator breakdown.

#### 02-01
**Power-law exponent at upper bound (4) for most neurons** · open · Fig 2 · plan 2.3 · `02a/02b`

Either widen the bound, reparametrize, or report it as "not estimable" (plan 2.3).

### 2.4 Exponential regime and lognormal rate distributions
**Motivation.** In an exponential TF, Gaussian input fluctuations give lognormal rate distributions.

**Instructions for Claude Code.**
1. Per neuron, examine the distribution of responses (per stimulus, conditional on P) and test lognormal vs alternatives.
2. Relate the result to the fitted TF curvature.

### 2.5 Signatures of saturation (sigmoid regime)
**Motivation.** Divisive normalization will keep many neurons far from saturation. If saturation signatures exist, they are a strong argument for the framework: more population input then predicts *less* output.

**Instructions for Claude Code.**
1. Identify neurons where the sigmoid TF fits best and the preferred stimulus lies near saturation.
2. For these, plot modulation (high-P minus low-P response) against evoked response. Look for an inverted U (largest at flanks, compressed at the preferred orientation).
3. Test explicitly for neurons whose response at the preferred stimulus decreases with P.
4. Output: counts of saturating neurons and an example gallery.

---

## 3. Single neuron: additive vs multiplicative modulation

### 3.1 Modulation as a function of evoked response
**Motivation.** The modulation by P as a function of the mean evoked response quantifies additive vs multiplicative modulation. Coupled neurons should show modulation. Uncoupled ones should not. Predicted: tuned coupled neurons show multiplicative modulation, and untuned ones are additive.

**Instructions for Claude Code.**
1. For each neuron, compute `Δr(k) = r_highP(k) − r_lowP(k)` against mean evoked response `r̄(k)`.
2. Show the curves for (a) purely additive neurons (typically weak evoked response), (b) multiplicative neurons, (c) the population average, and (d) separately by population-coupling tercile (soloists / middle / choristers).
3. Fit a power law to the modulation curve for choristers (prediction: power-law-like).
4. Output: the key additive-vs-multiplicative figure.

### 3.2 Modulation type is not a fixed neuron property
**Motivation.** Modulation type is determined jointly by (1) population coupling, (2) whether stimuli put the neuron at different TF slopes, and (3) monotonicity. Three specific claims:
- Untuned neurons cannot show multiplicative modulation.
- Saturating neurons show a reduced boost at the preferred stimulus.
- Neurons that are unresponsive to the tested stimuli may be multiplicatively modulated if tested on stimuli that drive them.

**Instructions for Claude Code.**
1. Build a map of modulation index (additive vs multiplicative) as a function of `(OSI, PC_out, mean operating point)`. Test whether the three-way combination predicts it better than any single variable.
2. Test claim 3 where the data allow it. For example, in the natural-image dataset, check whether neurons that look untuned for gratings show multiplicative modulation under natural images.
3. Check stability: split trials in half and compute the classification in each half. Test whether the same neuron changes class if the stimulus subset is changed.

### 3.3 Predicting the additive/multiplicative relationship from tuning, coupling and operating point
**Instructions for Claude Code.**
1. From the fitted model, predict each neuron's `(α, β)` analytically or by simulation. Compare to the empirical affine `(α, β)`.
2. Reproduce the literature α–β negative correlation, then show it is restricted to the tuned-coupled subpopulation (links to 2.3).
3. Compare to Dadarlat & Stryker: relationship between multiplicative modulation and information, and with running correlation.

### 3.4 Dimensional structure of modulation
**Motivation.** Shared modulation gives one dimension that overlaps with behavior, while the additive component is orthogonal. Stringer 2019 found just one multiplicative dimension.

**Instructions for Claude Code.**
1. Estimate the dimensionality of state-related modulation (for example, reduced-rank regression of residuals on behavioral variables and P).
2. Test whether the additive offset and multiplicative components occupy orthogonal dimensions.

---

## 4. Input coupling vs output coupling

### 4.1 Heterogeneous population coupling depends on operating point
**Motivation.** Output coupling PC_out depends on the operating point (baseline and stimulus set). Three neurons with equal `γ` can have very different PC_out: hyperpolarized (little modulation), depolarized (large), saturated (very little).

**Instructions for Claude Code.**
1. Extract `γ_i` from the TF fit and compute PC_out for each neuron. Show their relationship (scatter, colored by mean rate and by OSI).
2. Demonstrate with simulation that equal `γ` with different operating points gives different PC_out.
3. Identify neurons with low PC_out but moderate `γ` (sub-threshold, not probed).

### 4.2 Does `γ` match spontaneous population coupling?
**Instructions for Claude Code.**
1. Compute population coupling from spontaneous (gray-screen) activity. Compare to `γ` from stimulus sessions and to PC_out from stimulus sessions.
2. Test whether `γ` is better correlated with spontaneous coupling than PC_out is.

### 4.3 Distribution and structure of coupling
**Motivation.** If coupling is not homogeneous across the population, rising P can bias the code toward certain preferences. Population coupling is also temporally dependent (Bimbard 2026).

**Instructions for Claude Code.**
1. Plot the distribution of `γ` and PC_out against preferred orientation, OSI and mean rate.
2. Test whether coupling is uniformly distributed across preferred orientations (a chi-square or permutation test).
3. Check stability of coupling across time within a session.

---

## 5. Single-neuron variability: overdispersion

### 5.1 Fano factor and the mean-variance relationship
**Motivation.** An exponential-like TF plus fluctuating P yields supra-Poisson variability (as in the Goris 2014 modulated-Poisson model). Predicted: only choristers (high mean activity and high coupling) show a Fano factor well above 1. The stimulus-independent gain factor in Goris is hypothesized to be the population rate times the coupling factor.

**Instructions for Claude Code.**
1. Check the Goris et al. 2014 procedure (per neuron or per stimulus condition, how the exponent was fitted) and replicate it.
2. Plot variance vs mean, color-coded by PC_out. Fit `var = a · mean^b` and extract the exponent. Plot exponent vs PC_out.
3. Plot Fano factor vs PC_out. Note that calcium imaging may not support absolute Fano factors, so check this on the spiking datasets (Neuropixels, macaque).

**Result (2026-12-15, 03a 39 s, 03b 82 s):** median FF 2.0–2.9 in spiking data; ρ(FF, PC) 0.24–0.50 spiking,
0.27 Ca; highest for high coupling × high response. Model (Poisson simulation, σ_P calibrated to median FF ≈ 2,
private input): ρ(FF, γ) ≈ 0.98 for all TFs; response dependence only for the expansive (Exp) TF.

**Result (2026-12-30, 03a without E):** mean × coupling maps (Fig 3d / S3d). At a matched response level,
variability rises with coupling: ρ(CV, PC) within mean bins median 0.20, positive in 10/10 bins (A); ρ(FF, PC)
median 0.25, 5/6 bins (D). D: FF 1.13 at low mean/low PC → 3.22 at high/high. A: CV peaks at intermediate mean
(≈ 0.05–0.1 a.u.) and is lowest for strongly driven, weakly coupled neurons (0.78), as expected from s.d. ∝ mean^0.91.

#### 03-01
**Calcium mean–variance exponent ≈ 2** · open · Fig 3 · plan 5.1 · `03a`

Calcium FF can't be read as Poisson-like. Use spiking datasets (B, D, E) for absolute FF, and calcium only for
relative/coupling effects. State this in Methods.

#### 03-04
**Show the mean–variance curve per neuron: a single Fano factor is not enough** · open · Fig 3 / S3 · plan 5.1 · `03a`

Charles et al. 2018 (Neural Comput 30:1012) argue that one FF per neuron, or even the pooled mean–variance curve,
does not characterise variability: the TF shape sets how FF changes with the mean (exponential: variance ∝
mean²; rectified square: constant FF; concave: falling FF). 03a pools all neurons. To do: per neuron, the
variance vs mean across the 12–16 stimuli (spiking: D, B; calcium: s.d. vs mean), with example neurons and the
distribution of per-neuron slopes (log variance vs log mean), split by coupling, and compared with the curves the
fitted TF + γP predicts (03b / 03-03).

### 5.2 Conditioning on population rate reduces overdispersion
**Motivation.** The observed mean-variance relationship is largely unconditional and conflates true conditional Poisson variance with variance from rate fluctuations. Holding the population rate fixed (conditioning on P) should strongly reduce the Fano factor, and more so for choristers. (It does not need to bring FF to 1: see 03-02.)

**Instructions for Claude Code.**
1. Compute the Fano factor within P-quantile bins, per stimulus, and compare to the unconditional Fano factor.
2. Alternatively, compute the Fano factor of residuals after subtracting the fitted `f(θ(k) + γP + b)`.
3. Plot the Fano factor vs P quantile, and the reduction in Fano factor vs PC_out. **Falsifiable prediction**: the reduction is largest for choristers.

**Result (2026-12-15, 03c ~230 s → 03d 12 s):** leave-one-out P, deciles; shuffled-P control; FF vs number of
neurons in P; GLM quasi-Poisson dispersion (+P, +drift, +5 shared dims). Conditioning on P: FF −10–17 % spiking,
−4 % Ca; reduction ∝ coupling (ρ 0.6–0.8); ρ(FF, PC) → ≈ 0 (e.g. 0.24 → 0.01).

**Result (2026-12-30, 03i 2 min, test subset: D monkey1 all 106 units; A one session, 300 neurons):** item 2,
residuals around a fitted TF f(θ_k + γP + b), 2-fold cross-validated. Reproduces binning by P: D FF reduction
16 % (bins) vs 20 % (Softplus/Sigmoid, Poisson ML; 30 → 34 % in the top coupling tercile), linear-additive only
11 %, free P slope per stimulus 22 %. A: CV reductions ≤ 4 % (top tercile) for all models. Same conclusion as
binning, so not in the figures and not run on all data.

**Result (2026-12-30, 03l 33 min → 03m 3 s; D, all 306 units):** shared + private noise model
(Charles et al. 2018 with a shared term), r ~ Poisson(f(θ_k + γP + σz)), z private per trial, Gauss–Hermite
marginal likelihood, f = exp or soft-rectified power law. The full model beats shared-only and private-only on
held-out trials for 98–99 % of units. With the power law, the model reproduces the measured FF (median 2.09 vs
2.09, ρ = 0.98) and FF | P (1 + private: 1.65 vs 1.62 binned, ρ = 0.96). The shared fraction of the excess variance
is 41 % (median) and rises with coupling: 20 / 37 / 59 % per coupling tercile. The shared excess tracks coupling
(ρ = 0.77), the private excess barely does (ρ = 0.17). Power law beats exp for 91 % of units; exponent median 1.53
(IQR 0.87–2.31, > 1 for 70 %). So the residual FF | P ≈ 1.6 is private input passed through the same TF. Panels
(03m `PrivateShared_excess_by_coupling_D`, `PrivateShared_FFcondP_model_vs_binned_D`) not in a figure yet; B and E
not run.

#### 03-02
**Residual conditional FF ≈ 1.5 after conditioning on P** · done (2026-12-30) · Fig 3 · plan 5.2 · `03c → 03d`

Conditioning on P lowers FF by 10–17 % (spiking) and 4 % (Ca), and ρ(FF, PC) drops to ≈ 0. The residual FF ≈ 1.5
is not explained by noise in P, drift or 5 shared dimensions. So the ms claim (FF → ≈ 1) is only partly supported.

**Decision (2026-12-30):** drop the claim that FF → 1. New claim: the Fano factor is strongly reduced by holding
the population rate fixed (conditioning on P), and more so for choristers (D: median −17 %, −40 % in the top
coupling decile, −39 % for choristers vs −3 % for weakly coupled, weakly driven units). The residual FF > 1 is
reported as is (03b: private slow input to each neuron reproduces it).

### 5.3 Timescale of gain fluctuations
**Motivation.** The gain fluctuation timescale should match the P timescale. Autocorrelation increases across the hierarchy (consistent with recurrent interactions).

**Instructions for Claude Code.**
1. Compute the autocorrelation of P and of each neuron's residual gain. Compare timescales per area and per neuron.
2. Test whether choristers (high-`γ`) have longer autocorrelation, as predicted for neurons that integrate over larger spatial and temporal scales.
3. Caveat: calcium imaging is slow. State the frame-rate limit.

**Result (2026-12-15, 03g 69 s):** trial-lag ACF of residual P per area: τ ≈ 8–10 s; PM more persistent than V1
(p = 0.0005); no hierarchy trend in Neuropixels; choristers more persistent in mouse only.

### 5.4 Poisson spiking in the model
**Instructions for Claude Code.**
1. Add a Poisson likelihood variant of the TF fit and compute Poisson deviance. Compare to the Gaussian fit. Use it on spiking data.

**Result (2026-12-15, 03e 423 s → 03f 10 s):** Poisson ML beats LS on held-out data (2-fold CV deviance);
Sigmoid/Softplus best; Exp best for 4–13 %; ρ(γ_Exp, PC) 0.64–0.85.

#### 03-03
**Predict each neuron's Fano factor from its fitted γ and TF** · in progress · Fig 3 / S3 · plan 5.4 · `03e → 03f`

Most direct test of the framework: FF_pred = 1 + f′(u)²γ²σ_P²/f(u), per neuron × stimulus from the Poisson TF fit,
against the measured FF and against its reduction when conditioning on P (03c). So far only ρ(FF, PC) is shown.
03e stores only the deviances and γ_Exp: it also needs to save θ_k, γ, b and the shape parameter per family
(also gives the distribution of fitted power-law exponents across neurons, cf. Charles et al. 2018).

**Result (2026-12-30, 03j 69 s → 03k 5 s; D only, 40 random units per session = 120 units):** new scripts
03j/03k instead of 03e (Poisson TF fit on all trials, parameters stored). Sigmoid best by likelihood for 53 % of
units (Softplus 23 %, power law 21 %). (1) Predicted FF (Sigmoid, 1 + Var_t λ/λ) tracks the measured FF across
units (ρ = 0.78) but is lower (median 1.34 vs 2.09): γP accounts for about a third of the excess, the rest is the
residual FF | P ≈ 1.6 (03-02). (2) The predicted P-driven excess matches the part removed by binning on P
(0.34 vs 0.35, ρ = 0.99; expected, both measure variance explained by P). The γ² formula agrees with the exact
prediction (ρ = 0.99). (3) Within a unit, across stimuli, predicted vs measured P-driven variance (Var − Var | P):
median ρ 0.78 for Sigmoid/Softplus/power law (93 % of units positive) vs 0.53 Exp, 0.31 ReLU, 0.23 Linear. So the
stimulus dependence of the shared variability follows f′² of an expansive/saturating TF, not a linear or
exponential one.

**Result (2026-12-30, 03j 6 min 48 s → 03k; + A_2, 50 random neurons per session = 600, least-squares fits, P-driven
variance only):** same ranking in mouse V1: median within-unit ρ 0.51 Sigmoid, 0.50 Softplus, 0.49 power law, 0.24
Exp, 0.17 ReLU, 0.08 Linear (Sigmoid best R² for 93 % of neurons). Example unit + within-unit ρ are now Fig 3h–i
(A) and S3h–i (D); the example plots (Var − Var | P)/Var(P) = (f′γ)², which removes the stimulus-to-stimulus
differences in Var(P). To do: all units (D ~1 min, A ~1.5 h for 10,263 neurons at 600 per 5 min), B; compare in FF units.

---

## 6. Pairwise noise correlations

### 6.1 Signal vs noise correlation: the hockey stick
**Motivation.** The linear additive model predicts no relationship between signal and noise correlation (`Cov = γ_i γ_j Var(P)`). A nonlinear TF predicts the established nonlinear (hockey-stick) relationship. For a power-law TF, `Σ_k f_i'f_j' ∝ Σ_k r̄_i^(p−1) r̄_j^(p−1)`. Linear for p=1, and increasingly superlinear as p grows. Sigmoid saturation predicts a capped or inverted hockey stick for strongly driven, co-tuned pairs.

**Instructions for Claude Code.**
1. For all pairs compute signal correlation (correlation of mean tuning curves across the 16 orientations) and noise correlation.
2. Plot noise vs signal correlation, split by mean response level (high/low at the preferred orientation) and colored by fitted TF exponent or TF type.
3. Compare with simulated data from each fitted TF family (linear, power law, sigmoid) to see which reproduces the shape.
4. Expected: steepest hockey stick for high-p, weakly driven pairs. Flattening for saturating pairs.

#### 05-04
**05b simulations need output noise; OSI distribution is not skewed** · open · plan 6.1, 6.4

The hockey stick only appears with an output-noise term in the 05b simulations. The plan expected a skewed OSI
distribution, but it isn't skewed.

### 6.2 Stimulus-specific noise correlations (the core test)
**Motivation.** Stimulus-averaged Pearson noise correlation hides structure. The framework predicts per-stimulus noise correlation as the product of TF-derivative overlap and coupling: `NC_{ij}(k) ∝ γ_i γ_j f_i'(u_i(k)) f_j'(u_j(k)) / (σ_i(k) σ_j(k))`. Noise correlations are therefore not a static pair property.

**Instructions for Claude Code.**
1. Compute `NC`: an N×N×S array of Pearson correlations over the (about 200) trials of each orientation.
2. Compute `DT`: an N×N×S array of the product of TF derivatives at the inferred tuned input. Compute `PC`: an N×N matrix of coupling products.
3. Predict NC from `DT·PC`, and from `DT` alone and `PC` alone. Do this for each TF family. The linear TF should give no `DT` contribution. The product should clearly outperform each factor alone.
4. Plot predicted vs observed. Expect a saturating (sigmoid-like) relationship bounded by 1, because the correlation is bounded.
5. Compare sigmoid vs power law fits. If sigmoid predicts better, this argues for saturation lowering correlation in strongly driven pairs.
6. **Negative correlations**: since `f'` > 0, negative pairwise correlations should come only from negatively coupled neurons. Test this.
7. Repeat with covariance instead of correlation (z-score responses because dF/F scale differs across neurons), since covariance scales with the variance.

**Result (2026-12-15, 05c long → 05d 250 s):** Sigmoid is the best TF for 92 % of neurons; TF derivative × coupling
beats either alone (p = 0.0005); Sigmoid 0.31 vs power law 0.27.

#### ms-01
**Do negative-γ neurons exist in meaningful numbers, and what are they?** · open · plan 6.2.6, 8.1

Needed for the "negative NC only from negatively coupled neurons" test and the predicted information loss in Fig 8.

### 6.3 Within-pair regression across stimuli (clean TF-slope test)
**Motivation.** Across pairs, `γ_iγ_j` and `f_i'f_j'` are confounded. For a fixed pair, only the derivative term varies with stimulus.

**Instructions for Claude Code.**
1. For each pair regress the per-stimulus noise covariance on `f_i'(u_i(k)) f_j'(u_j(k))` across stimuli. Collect the slopes across pairs and test against zero.
2. Show specific pairs, e.g. sigmoid pairs where noise covariance peaks at intermediate rather than preferred stimuli.

### 6.4 Tuned noise correlations and spontaneous activity
**Motivation.** Tuned noise correlations should exist only between co-tuned *and* co-coupled pairs. In spontaneous data there is no stimulus drive, so tuning-dependent gain modulation should be absent. Any remaining distance dependence would then reflect local anatomy.

**Instructions for Claude Code.**
1. Plot the OSI distribution (expected skewed, few high-OSI neurons).
2. Test whether per-stimulus noise correlation is tuned only for co-tuned, co-coupled pairs.
3. Repeat in spontaneous activity. Check whether the dependence on signal similarity vanishes while dependence on anatomical or receptive-field distance remains. Also test across areas.

**Result (2026-12-15):** ΔRF: co-tuned near−far covariance V1-V1 p = 1.5e-5, PM-PM p = 0.002, V1-PM n.s.
SP like-to-like: significant up to ~300–500 µm in spontaneous activity, at all distances in GR noise correlations.

### 6.5 Information-limiting correlations
**Motivation.** Shared additive modulation creates tuning-dependent noise correlations but does not generate differential (information-limiting) correlations, if the population is approximately translation invariant (Moreno-Bote 2014).

**Instructions for Claude Code.**
1. Estimate the noise covariance structure and its projection onto `f'f'^T` (the differential-correlation direction). Compare to the shared-gain component.
2. Show that removing the P-explained component leaves differential correlations essentially unchanged.
3. Check translation invariance (an even spread of preferred orientations and derivatives).

**Result (2026-12-15, 05h 199 s → 05i 7 s):** see 05-01 below.

#### 05-01
**Info-limiting ε contradicts the ms claim** · decision needed · Fig 4 · plan 6.5 · `05h → 05i`

ε (intercept of 1/FI vs 1/N): original 8.2 ± 0.9 deg², vs ≈ 0 when shuffled or with gain removed (p = 0.002).
Variance along f' drops from 2.8× to 1.5× after gain removal. But |cos(gain, f')| median 0.16, and gain's
share is 12 %. This contradicts the ms claim "shared gain is not information limiting" (Moreno-Bote 2014).
Possible confounds: limited-trial FI bias; gain removal also removes a per-stimulus rate dimension.
Options: (a) control for FI bias (bias-corrected FI, more trials, split-half) before deciding;
(b) rephrase the claim as "gain contributes a small information-limiting component";
(c) drop the claim.

---

## 7. Population geometry

### 7.1 Cone geometry
**Motivation.** Multiplicative gain predicts a cone. Additive effects at threshold could give a bullet-like shape. Population rate sorting should produce the cone. Population response clouds per condition per P quantile should "give interesting blobs".

**Instructions for Claude Code.**
1. Plot PCA of population responses, per stimulus condition and per P quantile.
2. Quantify cone-ness: the angle between the radial axis and stimulus axes, and the scaling of manifold size with P (distance from origin vs spread).
3. Compare data to simulations from the fitted model, and to multiplicative-only and additive-only models.

### 7.2 Gain axis orthogonal to the sensory manifold
**Instructions for Claude Code.**
1. Compute the vector difference between adjacent stimulus conditions (stimulus axis) and the gain vector (difference between P bins, or the coupling vector).
2. Compute the angle between them. Expected: about 90°. Compare to shuffles.

### 7.3 Cone strength depends on coupling
**Instructions for Claude Code.**
1. Run PCA separately for 5 population-coupling quantiles. Expected: no cone for uncoupled populations, extreme cone for strongly coupled ones.
2. Control for neuron count and mean rate across quantiles (subsample to match).

### 7.4 Scaling law: sd vs mean (Montijn & Heimel 2024)
**Motivation.** Their empirical R² = 0.94 for sd-linear-in-mean could be independent validation of the TF model. A population with power-law TFs and heterogeneous coupling should produce sd linear in mean (not Poisson sd² linear in mean).

**Instructions for Claude Code.**
1. Reproduce the sd vs mean scaling across the population in our data.
2. Simulate populations with power-law TFs and heterogeneous coupling and show the scaling emerges. Provide a short analytical derivation as a theory section.
3. Test whether the scaling holds after conditioning on P.

### 7.5 Representational alignment across subjects, areas and species
**Motivation.** Alignment methods typically average trials per stimulus. Here, trials are sorted by population rate within stimulus condition, to test whether trial-to-trial variability generalizes across subjects. Mouse and primate should show similar gain modulation by slow population rate, even if locomotion differs. Sorting is supervised and 1-dimensional (a limitation).

**Instructions for Claude Code.**
1. For pairs of sessions or animals, sort trials in four ways: random, orientation only, population rate only, orientation + population rate.
2. Align subjects using Procrustes, hyperalignment or CCA, and compare alignment quality across the four sortings.
3. Repeat across species (mouse vs macaque) and across areas (V1 vs PM).
4. Show that alignment is best when sorted by orientation + population rate.
5. **Dropped from scope**: single-trial manifold learning (UMAP, gain-normalized rings). The notes conclude that cone scaling is the finding, not a nuisance to normalize away.

---

## 8. Gain and sensory coding

### 8.1 Predicted Fisher information boost from the fitted TF
**Motivation.** The information boost should be computable from the model:

```
I_F(θ) = [f'(u(θ)) · s'(θ)]² / σ²(r(θ))
ΔI_F(θ) = I_F(high P) − I_F(low P)
```

Contributions: tuning slope `s'(θ)²` (zero at peak), change in TF slope `f'²(u_high) − f'²(u_low)`, and noise level `1/σ²`. Predictions by TF shape: supralinear gives gain increase, linear gives no change, sigmoid on the rising slope gives gain, sigmoid near saturation gives information loss at the preferred orientation.

**Instructions for Claude Code.**
1. For each neuron compute `ΔI_F(θ)` from the fitted model, integrate over orientation, and relate to PC_out, OSI, TF type and TF exponent.
2. Identify neurons where `ΔI_F` is predicted to be large. Subsample small populations of these and compare decoding at high vs low P against random subsamples of equal size.
3. Compare predicted `ΔI_F` with empirical (decoding or cross-validated discriminability) change per neuron.
4. Test the predicted relationships: the improvement correlates with TF exponent / slope and is largest for neurons with low baseline response.

### 8.2 Decoding vs population rate; contribution of nonlinear slope vs noise correlations
**Motivation.** Decoding improves with population rate, particularly for positively coupled neurons (mostly weakly active L2/3 neurons pushed into the supralinear regime, improving signal-to-noise). The main benefit is expected from the TF slope change, not from the noise correlation structure.

**Instructions for Claude Code.**
1. Decode orientation at each P quantile (cross-validated, same trial counts per bin).
2. Break down by coupling sign: positively coupled, negatively coupled, uncoupled neurons.
3. **Trial-shuffle control**: shuffle trials within P bin and within stimulus (destroys noise correlations, keeps single-neuron statistics). Plot shuffled and unshuffled decoding in the same graph.
4. **Prediction**: negatively coupled neurons are pushed toward threshold and carry less information. Test it.

### 8.3 Cross-gain decoding
**Motivation.** If feature coding is invariant to gain, a decoder trained at low gain should transfer to high gain, with similar accuracy to within-condition decoding and no change in weights.

**Instructions for Claude Code.**
1. Train on low-P, test on high-P, and the reverse. Compare to within-condition accuracy.
2. Compare decoder weights across P conditions (cosine similarity).
3. Test the effect of heterogeneous gain: decoding from preferred vs non-preferred neurons. The strongest effect is expected for weak inputs and non-preferred orientations.

### 8.4 Is population coupling informationally neutral?
**Instructions for Claude Code.**
1. Compute the information cost carried by heterogeneity: dependence of information on `γ` structure relative to tuning (correlation of `γ` with preferred orientation, with TF asymmetry).
2. Quantify the dynamic-range requirement and spike cost per bit of information at high vs low P.

---

## 9. Multi-area analyses

### 9.1 Within-area vs across-area population coupling
**Motivation.** If areas' mean rates are correlated and neurons' local coupling is stable, a local chorister is also coupled to another area's population rate, without needing direct causal interaction (explains Dorman et al.). Preliminary finding: within-area coupling strongly correlates with across-area coupling.

**Instructions for Claude Code.**
1. Compute PC_out against the local population and against each other area's population (V1↔PM, AL, RSP), per neuron. Correlate them.
2. Identify time excerpts where area-wide rates are uncorrelated across areas. Recompute the relationship there. Expected: it disappears.
3. Control for epoch length and number of neurons.

### 9.2 Global vs local components of population activity
**Motivation.** `P(t)` is multidimensional. Neurons may couple to different dimensions, some local, some global (cross-area arousal-like).

**Instructions for Claude Code.**
1. Decompose population activity into PCs. Compute `γ` of each neuron to each PC.
2. Test whether neurons coupled to the global PC show stronger cross-area noise correlations with all areas, and neurons coupled to local PCs show correlation only within the area.
3. If two areas are modulated by the same global signal, check that the pairwise noise correlation effects of section 6 are present across areas too.

### 9.3 Gain fluctuations across the hierarchy and projection neurons
**Motivation.** Gain-modulated responses of downstream-projecting neurons in the source area arrive in the target area in a similar state. Autocorrelation increases up the hierarchy. (Caution in the notes: the claim "shared across areas" needs care and is flagged "(no)" in the draft as a first-time claim.)

**Instructions for Claude Code.**
1. Compute the cross-correlation of P between areas, including lags.
2. Using the retrograde-labeled projection populations (V1→PM feedforward, PM→V1 feedback), compare `γ`, PC_out and TF parameters to non-projecting neurons.
3. Compare timescales across areas (links to 5.3).

### 9.4 Laminar gradient (Neuropixels)
**Motivation.** L5/L6 are more densely recurrently connected than L4 and L2/3, so population coupling should show a laminar gradient. Predicted: deep layers show stronger sigmoid saturation, while L4 operates more in the supralinear regime.

**Instructions for Claude Code.**
1. Assign Neuropixels units to layers using depth and CSD or the available annotation.
2. Plot PC_out, `γ` and fitted TF type by layer.
3. Cell types (where known) are an open question. Run the same analysis for putative interneurons vs excitatory cells if waveforms permit.

---

## 10. Natural images

### 10.1 LN model with a population term
**Motivation.** Extend the framework to natural stimuli. `r(t) = f(k·s(t) + γ·P(t) + b)`. This decontaminates RF estimates from population-state effects and allows a cross-paradigm check that `γ` from natural images matches `γ` from gratings.

**Instructions for Claude Code.**
1. Phase 1: use all images (about 4100). Fit the RF filter `k` (initialize from STA, correct for natural-image covariance, or use a low-dimensional parametrization such as Gabor or a regularized filter), `γ`, `b` and TF shape per neuron. Poisson likelihood with L-BFGS, cross-validated. Initialize `γ` from regression of the linear-model residuals on `P`.
2. Compare the model with and without the `γP` term (held-out likelihood).
3. Compare `γ` between natural-image and grating sessions for the same neurons.
4. Check the calcium-imaging nonlinearity concern (deconvolution vs raw).

### 10.2 Noise covariance prediction on repeated images
**Motivation.** With 10 trials per repeated image, per-image Pearson correlations are very noisy (SE about 0.35). The unit of analysis should be single-trial covariance products.

**Instructions for Claude Code.**
1. Phase 2: use the 100 repeated images (×10) for validation. Compute residuals using the Phase-1 model. For each pair, compute the single-trial products `δr_i δr_j` and regress them on the per-image prediction `γ_iγ_j f_i'(u_i(k)) f_j'(u_j(k))` (broadcast to trials).
2. Within-pair regression across images (see 6.3). Test sigmoid-saturating pairs for non-monotonic dependence on image contrast.
3. Compute residuals for every trial including unique images (subtract RF-driven and population components) to estimate the private-noise covariance. The difference between raw and private noise covariance is the shared-excitability contribution.

### 10.3 CCA and geometry under natural images
**Instructions for Claude Code.**
1. Show that gain modulation under natural images gives shared gain geometry (cone-like scaling), using CCA only to show shared gain structure, not to characterize nonlinear image-representation transformations between areas.

---

## 11. Alternative explanations and controls

| Alternative | What to run |
|---|---|
| Divisive normalization | Show that spontaneous activity (no stimulus) is also modulated by P (6.4, 4.2). Normalization would not apply. |
| Neuromodulator input | Compare local-P predicted fluctuations with pupil or locomotion. Check whether local inputs predict fluctuations well. |
| Slow calcium dynamics / indicator nonlinearity | Repeat key analyses (2.1, 5.2, 6.2, 8.2) on Neuropixels (Allen) and macaque MUA (pvc-11). Add the spiking dataset from Zandvakili et al. if obtainable. |
| Feature-specific gain as uncertainty (Hénaff 2020) | Test whether gain fluctuations follow overall P rather than a stimulus-feature-specific variable. |
| Other modulatory signals | Sort or regress on pupil, running, whisking, and additional latent factors. Test whether adding signals beyond P improves the model. |

---

## 12. Possible model extensions (lower priority)

- **Adaptation / novelty signal**: total population rate acting as a novelty signal. Compare responses to repeated vs novel images (see PNAS 2108882119 for adaptive subunits).
- **Tuned E/I network model**: like-to-like connectivity with tuned total excitation and inhibition. What does gain modulation do under competition between representations?
- **Noise-induced slope change**: more input noise raises response but reduces sensitivity (at low rates), which changes the slope of the TF.
- **Balanced regime**: input fluctuations are quickly cancelled, so shared input produces little shared output unless connectivity is non-random.
- **Timescale analysis** with faster-sampled data, since CCA and communication-subspace dimensions at faster timescales (Semedo) go beyond the slow global signal analyzed here.

---

## 13. Figure organization issues

Per-panel figure map: [figures.md](figures.md).

#### fig-01
**Where does overdispersion go?** · done (2026-12-30)

The ms has it as a "+" item after the Fig 2 supplement. The old plan had a separate overdispersion figure
(03a–03g results exist). Options: panels in Fig 2; its own main figure; supplement.

**Decision (2026-12-30):** its own main figure (Fig 3) for now, so figures are separated by concept and easier
to reorganize later. Main figures are now 1–9 (figures.md). A merge with the noise-correlation figure (variance
and covariance of the same term) is still possible.

#### fig-02
**FF/FB projection neurons: Fig 6 or NOT IN?** · decision needed

The ms Fig 5 outline (Fig 6 in figures.md) lists "Feedforward vs feedback neurons differ in gain modulation", but the ms "NOT IN" section
excludes it. Plan 9.3.

#### fig-03
**Fig 1 has no generated legend** · open

**Decision (2026-12-30):** figures are composed from the panel PDFs of the numbered scripts with
`compose_pdf_panels`, plus a generated legend (CLAUDE.md, figures.md); `sharedgain/plots/` was removed. `fig_1.py`,
`fig_3.py` and `fig_s3.py` follow this. `fig_9.py` no longer places PNGs from 10g (2026-12-30: reset to an empty
scaffold until its panels are made as PDFs). Still open: `fig_1.py` has no legend yet (01a/01c don't save
`legend_stats.csv`).

#### fig-04
**The ms has two Figure 1 captions** · open

One reads "Population rate outperforms locomotion…", the other "Heterogeneous additive and multiplicative
modulation exists across neurons…". Merge them.

## 14. Manuscript text and claims

The Discussion points (function of the heterogeneity, nuisance vs control signal, downstream readout scenarios,
why a cone, relationship to the Goris 2014 and Rupasinghe 2026 models, neuromodulatory and inhibitory control of
gain) are interpretive and not analyses; 8.3, 9.3 and 7.5 provide their empirical support.

#### ms-02
**Is "gain fluctuations shared across areas" novel?** · open

The source marks this as uncertain. Check the literature before claiming it in the Discussion.

#### ms-03
**Interneuron subtypes and layers/cell types** · open

Listed as open questions. They need annotation that may not exist in every dataset. Discussion only, unless
the data allows.

## 15. Code and library

#### lib-01
**`nonlin_lib` tfd_sigmoid / tfd_exp do not match the nl functions** · open · `sharedgain/utils/nonlin_lib.py`

05c uses numerical derivatives instead. Fix the analytic derivatives, or remove them.

#### lib-02
**Exponential radial fits partly fail in the library plot function used by 05g** · open

#### lib-03
**07c_quantification_RF takes 51 min** · open

Split it into run/ana scripts, following CLAUDE.md (anything over ~3 min).
