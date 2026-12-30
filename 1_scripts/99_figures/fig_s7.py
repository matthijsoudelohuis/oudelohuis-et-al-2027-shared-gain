"""
Supplementary Figure S7, supports Figure 7: overdispersion (as Fig 3), cone geometry (as Fig 5) and shared population rate
between areas (as Fig 6) in macaque spiking data.
Composes the panel PDFs made by 03a_overdispersion_meanvar (a-c), 03d_ana_overdispersion_conditional (d-f),
03k_ana_TF_FF_prediction (g, h), 03m_ana_private_shared_model (i), 06g_ana_cone_geometry (j, k) and 07j_ana_interarea_poprate (l)
at native print size; to update a panel, re-run that script, then this one.
"""

#%%
import os
import re
from sharedgain.figlib import compose_pdf_panels, load_legend_stats, save_legend, fmt_p, fmt_n, fmt_pct
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_03a = pipeline_dir('03a_overdispersion_meanvar', 'out')
dir_03d = pipeline_dir('03d_ana_overdispersion_conditional', 'out')
dir_03k = pipeline_dir('03k_ana_TF_FF_prediction', 'out')
dir_03m = pipeline_dir('03m_ana_private_shared_model', 'out')
dir_06g = pipeline_dir('06g_ana_cone_geometry', 'out')
dir_07j = pipeline_dir('07j_ana_interarea_poprate', 'out')

rows = [
    [('a', os.path.join(dir_03a, 'MeanVariance_density_D_welltuned.pdf')),
     ('b', os.path.join(dir_03a, 'Fano_vs_coupling_D.pdf')),
     ('c', os.path.join(dir_03a, 'Fano_mean_x_coupling_D.pdf')),
     ('d', os.path.join(dir_03d, 'ConditionalFano_scatter_D.pdf'))],
    [('e', os.path.join(dir_03d, 'FanoReduction_vs_coupling_D.pdf')),
     ('f', os.path.join(dir_03d, 'GLMdispersion_steps_D.pdf')),
     ('g', os.path.join(dir_03k, 'FFpred_example_unit_D.pdf')),
     ('h', os.path.join(dir_03k, 'FFpred_withinunit_rho_D.pdf'))],
    [('i', os.path.join(dir_03m, 'PrivateShared_excess_by_coupling_D.pdf')),
     ('j', os.path.join(dir_06g, 'ConeSlice_example_D.pdf')),
     ('k', os.path.join(dir_06g, 'ConeError_models_D.pdf')),
     ('l', os.path.join(dir_07j, 'Poprate_corr_macaque.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S7.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=1, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend, numbers from the legend_stats.csv of the numbered scripts. The tag 'D' is used by several of them:
load = lambda d: load_legend_stats(os.path.join(d, 'legend_stats.csv'))
pct = fmt_pct
st = {**load(dir_03a)['D'], **load(dir_03d)['D']}   #overdispersion
sk, sm = load(dir_03k)['D'], load(dir_03m)['D']     #TF fits (03j/03k, subset of units); shared + private noise model (03l/03m)
sc, sb = load(dir_06g)['D'], load(dir_07j)['B']     #cone geometry; V1-V2
rng = lambda st, key, digits=2: '%.*f (%.*f to %.*f)' % (digits, st[key + '_median'], digits, st[key + '_min'], digits, st[key + '_max'])
legend = f"""
**Figure S7 | Overdispersion, cone geometry and shared population rate in macaque spiking data.** **a**–**h** as in Fig. 3, with the Fano
factor (FF) of spike counts and the Poisson reference (FF = 1).

**a**, Variance versus mean spike count across trials, per unit × stimulus, for well-tuned units (top 50% of gOSI
within each session; n = {fmt_n(st['spread_n_points'])} unit–stimulus pairs from {fmt_n(st['spread_n_neurons'])}
units). Hexagonal bins, log-scaled count. Red, median variance per log-spaced bin of the mean (bins with ≥ 20
pairs); black, variance = mean (Poisson); orange dashed, power-law fit (slope {st['spread_slope']:.2f}). Median
variance/mean {st['spread_median_ratio']:.2f}.
**b**, Fano factor (variance/mean across the trials of a stimulus, averaged over the {st['n_stim']:.0f}
orientations) versus population coupling, all units (n = {fmt_n(st['coupling_n_neurons'])}). Grey, individual
units; red, median per coupling decile; shading, IQR; black, Poisson. Spearman ρ = {st['coupling_rho']:.2f},
{fmt_p(st['coupling_p'])}. Median FF {st['coupling_median_lowdecile']:.2f} in the lowest and
{st['coupling_median_highdecile']:.2f} in the highest coupling decile.
**c**, Median FF per bin of the mean response (log-spaced) and of population coupling (sextiles), per unit ×
stimulus, all units (mean and coupling clipped to their 1st–99th percentile; n = {fmt_n(st['meanxpc_n_points'])}
pairs; empty bins, < 20 pairs). At a matched response level, the FF increases with coupling: Spearman
ρ(FF, coupling) within each bin of the mean, median {st['meanxpc_rho_within_median']:.2f} (range
{st['meanxpc_rho_within_min']:.2f} to {st['meanxpc_rho_within_max']:.2f}; positive in
{st['meanxpc_rho_within_npos']:.0f} of {st['meanxpc_rho_within_nbins']:.0f} bins).
**d**, FF across all trials of a stimulus versus FF within deciles of the population rate P (FF | P), per unit,
coloured by population coupling. P is the mean z-scored activity of all other simultaneously recorded units on each
trial (the unit itself left out). Black, identity; grey dashed, Poisson. Median FF {st['cond_median_all']:.2f} →
{st['cond_median_P']:.2f} ({fmt_p(st['cond_wilcoxon_p'])}, Wilcoxon signed-rank test, n = {fmt_n(st['cond_n_neurons'])});
{pct(st['cond_frac_above1_P'])} of units remain above 1 after conditioning.
**e**, Fractional reduction of the FF by conditioning on P (1 − FF | P / FF) versus population coupling. Red, median
per coupling decile; shading, IQR; grey dashed, P shuffled across trials within each stimulus. The reduction
increases with coupling (Spearman ρ = {st['red_rho']:.2f}, {fmt_p(st['red_p'])}), from
{pct(st['red_median_bottomdecile'])} in the lowest to {pct(st['red_median_topdecile'])} in the highest coupling
decile (median over all units {pct(st['red_median'])}; shuffled P {pct(st['red_median_shuf'])},
{fmt_p(st['red_vs_shuf_p'])}). Choristers (top tercile of both coupling and response level within a session):
{pct(st['red_choristers'])}, versus {pct(st['red_lowlow'])} for weakly coupled, weakly driven units.
**f**, Dispersion of per-unit Poisson generalized linear models (log link) with stimulus identity only, then
successively adding P, slow drift (cubic polynomial of the repeat number) and five further shared dimensions
(top principal components of the stimulus-residual activity of a disjoint random half of the units). Median per
coupling tercile (within session); dotted, Poisson. Adding P lowers the dispersion of high-coupling units from
{st['glm_disp_stim_high']:.2f} to {st['glm_disp_P_high']:.2f}, and of low-coupling units from
{st['glm_disp_stim_low']:.2f} to {st['glm_disp_P_low']:.2f}; with all regressors,
{pct(st['glm_frac_above1_full'])} of units remain overdispersed (dispersion > 1).
**g**, Shared (P-driven) variability follows the slope of the fitted transfer function. Example strongly coupled
unit (population coupling {sk['example_pc']:.2f}): squared slope of the response to P per stimulus, measured as
(Var − Var | P) / Var(P) across the trials of each of the {sk['example_nstim']:.0f} orientations (black), versus the
prediction (f′(u_k)γ)² of the fitted model r = f(θ_k + γP + b) (Poisson maximum-likelihood fit to the spike counts, one γ per unit) for a linear
(grey; constant) and a sigmoid transfer function (orange).
**h**, Per unit, Spearman correlation across stimuli between the predicted (Var_t of the fitted rate) and the measured
P-driven variance (Var − Var | P), for each transfer-function family (n = {fmt_n(sk['n_units'])} randomly selected
units from {sk['n_sessions']:.0f} sessions). Box, median and IQR; whiskers, 1.5 × IQR. Median ρ: linear
{sk['within_rho_Linear']:.2f}, exponential {sk['within_rho_Exp']:.2f}, power law {sk['within_rho_Powerlaw']:.2f}, softplus
{sk['within_rho_Softplus']:.2f}, sigmoid {sk['within_rho_Sigmoid']:.2f} (positive for {pct(sk['within_fracpos_Sigmoid'])} of
units, {fmt_p(sk['within_p_Sigmoid'])}, Wilcoxon signed-rank test against 0). The stimulus dependence of the shared
variability is set by the transfer function alone, and is captured by expansive or saturating functions but not
by a linear (additive) or an exponential (multiplicative) one.
**i**, Shared and private parts of the overdispersion. Per unit, a model with both a shared and a private input
fluctuation, r ~ Poisson(f(θ_k + γP + σz)) with z ~ N(0, 1) independent across units and trials and f a
soft-rectified power law (f(u) = c·log(1 + e^u)^p), fitted by maximum likelihood (marginal over z), splits the excess
variance into a shared part (Var_t of the rate across P, / mean) and a private part (mean over trials of Var_z, /
mean): FF = 1 + private + shared. Median per coupling tercile (within session), all n = {fmt_n(sm['n_units'])} units.
The full model beats a shared-only (σ = 0) and a private-only (γ = 0) model on held-out trials (2-fold cross-validation)
for {pct(sm['pow_full_vs_shared_frac'])} and {pct(sm['pow_full_vs_private_frac'])} of units, and reproduces the measured
FF (median {sm['pow_ffmodel_median']:.2f} vs {sm['ff_median']:.2f}; Spearman ρ = {sm['pow_ffmodel_rho']:.2f}) and FF | P
(1 + private part, {sm['pow_ffPmodel_median']:.2f} vs {sm['ffP_median']:.2f} measured in P-decile bins; ρ =
{sm['pow_ffPmodel_rho']:.2f}). The shared part of the excess rises with coupling ({pct(sm['pow_sharedfrac_low'])},
{pct(sm['pow_sharedfrac_mid'])} and {pct(sm['pow_sharedfrac_high'])} in the low, mid and high tercile; ρ with coupling
{sm['pow_shared_rho_pc']:.2f}), the private part much less (ρ = {sm['pow_private_rho_pc']:.2f}). Fitted exponents:
median p = {sm['p_median']:.2f} (IQR {sm['p_q25']:.2f}–{sm['p_q75']:.2f}); the power law fits better than an exponential
f for {pct(sm['pow_better_frac'])} of units.
**j**, Slice through the cone of the monkey in Fig. 7e, as in Fig. 5g: size of the orientation ring versus position along the
population-rate axis, for the data and for cross-validated model predictions.
**k**, Held-out error of the predicted ring size per monkey, as in Fig. 5i. Linear TF {rng(sc, 'err_Linear', 3)}, affine
{rng(sc, 'err_Affine', 3)}, sigmoid TF {rng(sc, 'err_Sigmoid', 3)}.
**l**, V1–V2: correlation of P between the areas with stimulus means removed ({rng(sb, 'P_corr')}), and noise covariance left after
regressing out P ({rng(sb, 'left_P')}) or shuffled P ({rng(sb, 'left_ShuffledP')}), as in Fig. 6d. Dots, sessions; bars, medians.

Data: anaesthetized macaque. **a**–**k**, V1, spike counts 0–1 s after stimulus onset (Smith & Kohn, 2008; CRCNS pvc-11), {st['n_stim']:.0f}
drifting-grating directions, {fmt_n(st['n_trials_min'])} trials per session; n = {fmt_n(st['n_neurons'])} units from
{st['n_sessions']:.0f} sessions in {st['n_animals']:.0f} monkeys. **l**, V1 and V2 (Zandvakili & Kohn, 2015), {sb['n_stim']:.0f} orientations,
{fmt_n(sb['n_trials_min'])} trials per session; n = {fmt_n(sb['n1'])} V1 and {fmt_n(sb['n2'])} V2 units from {sb['n_sessions']:.0f} sessions
in {sb['n_animals']:.0f} monkeys.
**j**–**l**, median (range), not tested statistically because of the number of monkeys and sessions. All tests two-sided.
"""
legend = re.sub(r'(?<=[ (\n])-(?=\d)', '−', legend)   #typographic minus signs
save_legend(legend, os.path.join(FIGDIR, 'Figure_S7_legend.md'))
