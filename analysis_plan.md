# SharedGain: Analysis Plan

Each analysis has a **Motivation** (why it is in the paper) and **Instructions for Claude Code** (what to implement and run on the experimental data). Analyses are grouped by the part of the paper they serve. Check the existing code base first and reuse or extend what is already there (for example `popcoupling_tuning.py`, `fit_nonlinearity.py`, `NL_CONFIGS`) rather than rewriting it.

---

## 0. Framework and shared conventions

### 0.1 Model (one definition used everywhere)

For neuron *i*, stimulus *k*, trial/time *t*:

```
u_i(k,t) = θ_i(k) + γ_i · P_{-i}(t) + b_i          # input: tuned drive + additive shared input + bias
r_i(k,t) = f_i(u_i(k,t)) + ε_i(k,t)                 # f_i: nonlinear transfer function (TF)
```

- `θ_i(k)`: tuned sensory drive (tuning curve at the input level).
- `P_{-i}(t)`: population rate, the mean of z-scored activity of all other neurons (always exclude neuron *i* itself).
- `γ_i` ("input coupling", *g* in the text): how strongly neuron *i*'s excitability co-fluctuates with the population at the **input** level. It is inferred by fitting the TF.
- **PC_out** (population coupling at the output level): the usual measure, e.g. the correlation or regression of the neuron's activity with `P_{-i}`. It depends on the operating point, so it is *not* the same as `γ_i`.
- TF families to implement and compare: linear, power law (`f(u)=[u]_+^p`), exponential, sigmoid/saturating, softplus/threshold-linear.
- Linearization used in many predictions: `δr_i(k) ≈ f_i'(u_i(k)) · γ_i · δP`.

### 0.2 Core conclusions the paper wants to establish
1. Population rate is the key gain variable, and a better proxy than locomotion.
2. Shared input is **additive** at the input level. A nonlinear TF turns it into additive-like or multiplicative-like modulation at the output. Modulation type is not a fixed neuron property. It is set jointly by tuning, coupling and operating point.
3. The same mechanism explains overdispersion, tuning-dependent noise correlations, cone geometry, and the information boost.
4. These effects are shared across areas, states and species.

### 0.3 Shared infrastructure to build once
- **Data loaders** with a common interface. Datasets: mesoscale 2-photon calcium (GCaMP; V1, PM, AL, RSP; mouse); Neuropixels (Allen Visual Coding, Functional Connectivity sessions); macaque V1 MUA (pvc-11, CRCNS); spiking data from Zandvakili et al. (to be obtained); natural-image dataset (about 4000 unique images plus 100 images × 10 repeats).
- **Population-rate module**: compute `P_{-i}(t)`; options for z-scoring, binning, and quantile binning of P (default to 5 quantiles; make it configurable).
- **TF-fitting module** (`fit_nonlinearity`): fits `θ_i(k), γ_i, b_i` and TF shape parameters per neuron. It should use cross-validation, report held-out variance explained, and report parameter uncertainty. Include a flag for "not estimable" (see 2.3).
- **Neuron-classification module**: tuned vs untuned (OSI and a significance test) and coupled vs uncoupled (PC_out). Use consistent thresholds across all analyses, and make the thresholds configurable.
- **Plot defaults**: one style, with colour-coding by population coupling where the text says so.
- **Reproducibility**: fixed seeds, saved intermediate results per session, and a per-analysis config file.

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

### 5.2 Conditioning on population rate removes overdispersion
**Motivation.** The observed mean-variance relationship is largely unconditional and conflates true conditional Poisson variance with variance from rate fluctuations. Removing P-driven variance should bring the Fano factor to about 1.

**Instructions for Claude Code.**
1. Compute the Fano factor within P-quantile bins, per stimulus, and compare to the unconditional Fano factor.
2. Alternatively, compute the Fano factor of residuals after subtracting the fitted `f(θ(k) + γP + b)`.
3. Plot the Fano factor vs P quantile, and the reduction in Fano factor vs PC_out. **Falsifiable prediction**: the reduction is largest for choristers.

### 5.3 Timescale of gain fluctuations
**Motivation.** The gain fluctuation timescale should match the P timescale. Autocorrelation increases across the hierarchy (consistent with recurrent interactions).

**Instructions for Claude Code.**
1. Compute the autocorrelation of P and of each neuron's residual gain. Compare timescales per area and per neuron.
2. Test whether choristers (high-`γ`) have longer autocorrelation, as predicted for neurons that integrate over larger spatial and temporal scales.
3. Caveat: calcium imaging is slow. State the frame-rate limit.

### 5.4 Poisson spiking in the model
**Instructions for Claude Code.**
1. Add a Poisson likelihood variant of the TF fit and compute Poisson deviance. Compare to the Gaussian fit. Use it on spiking data.

---

## 6. Pairwise noise correlations

### 6.1 Signal vs noise correlation: the hockey stick
**Motivation.** The linear additive model predicts no relationship between signal and noise correlation (`Cov = γ_i γ_j Var(P)`). A nonlinear TF predicts the established nonlinear (hockey-stick) relationship. For a power-law TF, `Σ_k f_i'f_j' ∝ Σ_k r̄_i^(p−1) r̄_j^(p−1)`. Linear for p=1, and increasingly superlinear as p grows. Sigmoid saturation predicts a capped or inverted hockey stick for strongly driven, co-tuned pairs.

**Instructions for Claude Code.**
1. For all pairs compute signal correlation (correlation of mean tuning curves across the 16 orientations) and noise correlation.
2. Plot noise vs signal correlation, split by mean response level (high/low at the preferred orientation) and colored by fitted TF exponent or TF type.
3. Compare with simulated data from each fitted TF family (linear, power law, sigmoid) to see which reproduces the shape.
4. Expected: steepest hockey stick for high-p, weakly driven pairs. Flattening for saturating pairs.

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

### 6.5 Information-limiting correlations
**Motivation.** Shared additive modulation creates tuning-dependent noise correlations but does not generate differential (information-limiting) correlations, if the population is approximately translation invariant (Moreno-Bote 2014).

**Instructions for Claude Code.**
1. Estimate the noise covariance structure and its projection onto `f'f'^T` (the differential-correlation direction). Compare to the shared-gain component.
2. Show that removing the P-explained component leaves differential correlations essentially unchanged.
3. Check translation invariance (an even spread of preferred orientations and derivatives).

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

## 13. Figure map

| Fig | Content | Analyses |
|---|---|---|
| Graphical abstract | Nonlinear TF at the center with input | n/a |
| Population rate as gain | P vs locomotion, species comparison | 1.1, 1.2 |
| TF fits and model comparison | Affine vs nonlinear, TF types, saturation | 2.1–2.5 |
| Additive vs multiplicative | Modulation vs evoked response, classification, α/β | 3.1–3.4 |
| Input vs output coupling | `γ` vs PC_out, spontaneous | 4.1–4.3 |
| Overdispersion | FF vs coupling, conditioned FF | 5.1–5.3 |
| Pairwise correlations | Hockey stick, per-stimulus NC prediction | 6.1–6.5 |
| Geometry | Cone, orthogonality, quantile PCA, alignment | 7.1–7.5 |
| Information and decoding | ΔI_F, decoding vs P, cross-gain, shuffle control | 8.1–8.4 |
| Multi-area | Local vs across-area coupling, global PCs, layers | 9.1–9.4 |
| Natural images | LN model with P term, repeated-image validation | 10.1–10.3 |

### Suggested order of implementation
1. Shared infrastructure (0.3), TF fits (2.1), and the model-comparison figure.
2. Additive vs multiplicative (3.1, 3.2). This is the conceptual core.
3. Overdispersion (5.1, 5.2) and noise correlations (6.1, 6.2). These are the most novel, falsifiable predictions.
4. Geometry (7.1–7.3) and decoding (8.1, 8.2).
5. Multi-area (9.1, 9.2), then natural images (10.x), then validation on spiking datasets.

---

## 14. Open items from the notes (not yet analyses)

- Open question flagged in the notes: do *negative* `γ` neurons exist in meaningful numbers, and what are they?
- Whether the discussion claim "gain fluctuations shared across areas" is novel is marked uncertain in the source. Verify against the literature before including.
- The Discussion points (function of the heterogeneity, nuisance vs control signal, downstream readout scenarios, why a cone, relationship to the Goris 2014 and Rupasinghe 2026 models, neuromodulatory and inhibitory control of gain) are interpretive. They are not analyses, but 8.3, 9.3 and 7.5 provide their empirical support.
- Interneuron subtypes and layers/cell types are listed as open questions. They require annotation that may not be available in every dataset.
