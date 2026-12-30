"""
Supplementary Figure S3, supports Figure 3: the same overdispersion panels in macaque V1 spiking data
(dataset D, Smith & Kohn), with the Fano factor and the Poisson reference.
Composes the panel PDFs made by 03h_schematic_TF_variability (a), 03a_overdispersion_meanvar (b-d) and
03d_ana_overdispersion_conditional (e-g) and
03k_ana_TF_FF_prediction (h, i) and 03m_ana_private_shared_model (j) at native print size; to update a panel, re-run that script, then this
one. Same panels as Fig 3 (mouse V1, dataset A_2).
"""

#%%
import os
from sharedgain.figlib import compose_pdf_panels, load_legend_stats, save_legend, fmt_p, fmt_n, fmt_pct
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_03h = pipeline_dir('03h_schematic_TF_variability', 'out')
dir_03a = pipeline_dir('03a_overdispersion_meanvar', 'out')
dir_03d = pipeline_dir('03d_ana_overdispersion_conditional', 'out')
dir_03k = pipeline_dir('03k_ana_TF_FF_prediction', 'out')
dir_03m = pipeline_dir('03m_ana_private_shared_model', 'out')

rows = [
    [('a', os.path.join(dir_03h, 'Schematic_sigmoid_TF_variability.pdf')),
     ('b', os.path.join(dir_03a, 'MeanVariance_density_D_welltuned.pdf')),
     ('c', os.path.join(dir_03a, 'Fano_vs_coupling_D.pdf'))],
    [('d', os.path.join(dir_03a, 'Fano_mean_x_coupling_D.pdf')),
     ('e', os.path.join(dir_03d, 'ConditionalFano_scatter_D.pdf')),
     ('f', os.path.join(dir_03d, 'FanoReduction_vs_coupling_D.pdf'))],
    [('g', os.path.join(dir_03d, 'GLMdispersion_steps_D.pdf')),
     ('h', os.path.join(dir_03k, 'FFpred_example_unit_D.pdf')),
     ('i', os.path.join(dir_03k, 'FFpred_withinunit_rho_D.pdf'))],
    [('j', os.path.join(dir_03m, 'PrivateShared_excess_by_coupling_D.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S3.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend (Neuron / Nature Communications style), numbers from the legend_stats.csv of 03a and 03d:
st  = load_legend_stats(os.path.join(dir_03a, 'legend_stats.csv'), os.path.join(dir_03d, 'legend_stats.csv'))['D']
pct = fmt_pct
sk  = load_legend_stats(os.path.join(dir_03k, 'legend_stats.csv'))['D']   #TF fits (03j/03k), subset of units
sm  = load_legend_stats(os.path.join(dir_03m, 'legend_stats.csv'))['D']   #shared + private noise model (03l/03m)
legend = f"""
**Supplementary Figure 3 | Overdispersion and its reduction by holding the population rate fixed in macaque V1
spiking data.** Same analyses as Fig. 3, with the Fano factor (FF) of spike counts and the Poisson reference
(FF = 1).

**a**, Model schematic, as in Fig. 3a.
**b**, Variance versus mean spike count across trials, per unit × stimulus, for well-tuned units (top 50% of gOSI
within each session; n = {fmt_n(st['spread_n_points'])} unit–stimulus pairs from {fmt_n(st['spread_n_neurons'])}
units). Hexagonal bins, log-scaled count. Red, median variance per log-spaced bin of the mean (bins with ≥ 20
pairs); black, variance = mean (Poisson); orange dashed, power-law fit (slope {st['spread_slope']:.2f}). Median
variance/mean {st['spread_median_ratio']:.2f}.
**c**, Fano factor (variance/mean across the trials of a stimulus, averaged over the {st['n_stim']:.0f}
orientations) versus population coupling, all units (n = {fmt_n(st['coupling_n_neurons'])}). Grey, individual
units; red, median per coupling decile; shading, IQR; black, Poisson. Spearman ρ = {st['coupling_rho']:.2f},
{fmt_p(st['coupling_p'])}. Median FF {st['coupling_median_lowdecile']:.2f} in the lowest and
{st['coupling_median_highdecile']:.2f} in the highest coupling decile.
**d**, Median FF per bin of the mean response (log-spaced) and of population coupling (sextiles), per unit ×
stimulus, all units (mean and coupling clipped to their 1st–99th percentile; n = {fmt_n(st['meanxpc_n_points'])}
pairs; empty bins, < 20 pairs). At a matched response level, the FF increases with coupling: Spearman
ρ(FF, coupling) within each bin of the mean, median {st['meanxpc_rho_within_median']:.2f} (range
{st['meanxpc_rho_within_min']:.2f} to {st['meanxpc_rho_within_max']:.2f}; positive in
{st['meanxpc_rho_within_npos']:.0f} of {st['meanxpc_rho_within_nbins']:.0f} bins).
**e**, FF across all trials of a stimulus versus FF within deciles of the population rate P (FF | P), per unit,
coloured by population coupling. P is the mean z-scored activity of all other simultaneously recorded units on each
trial (the unit itself left out). Black, identity; grey dashed, Poisson. Median FF {st['cond_median_all']:.2f} →
{st['cond_median_P']:.2f} ({fmt_p(st['cond_wilcoxon_p'])}, Wilcoxon signed-rank test, n = {fmt_n(st['cond_n_neurons'])});
{pct(st['cond_frac_above1_P'])} of units remain above 1 after conditioning.
**f**, Fractional reduction of the FF by conditioning on P (1 − FF | P / FF) versus population coupling. Red, median
per coupling decile; shading, IQR; grey dashed, P shuffled across trials within each stimulus. The reduction
increases with coupling (Spearman ρ = {st['red_rho']:.2f}, {fmt_p(st['red_p'])}), from
{pct(st['red_median_bottomdecile'])} in the lowest to {pct(st['red_median_topdecile'])} in the highest coupling
decile (median over all units {pct(st['red_median'])}; shuffled P {pct(st['red_median_shuf'])},
{fmt_p(st['red_vs_shuf_p'])}). Choristers (top tercile of both coupling and response level within a session):
{pct(st['red_choristers'])}, versus {pct(st['red_lowlow'])} for weakly coupled, weakly driven units.
**g**, Dispersion of per-unit Poisson generalized linear models (log link) with stimulus identity only, then
successively adding P, slow drift (cubic polynomial of time in the session) and five further shared dimensions
(top principal components of the stimulus-residual activity of a disjoint random half of the units). Median per
coupling tercile (within session); dotted, Poisson. Adding P lowers the dispersion of high-coupling units from
{st['glm_disp_stim_high']:.2f} to {st['glm_disp_P_high']:.2f}, and of low-coupling units from
{st['glm_disp_stim_low']:.2f} to {st['glm_disp_P_low']:.2f}; with all regressors,
{pct(st['glm_frac_above1_full'])} of units remain overdispersed (dispersion > 1).
**h**, Shared (P-driven) variability follows the slope of the fitted transfer function. Example strongly coupled
unit (population coupling {sk['example_pc']:.2f}): squared slope of the response to P per stimulus, measured as
(Var − Var | P) / Var(P) across the trials of each of the {sk['example_nstim']:.0f} orientations (black), versus the
prediction (f′(u_k)γ)² of the fitted model r = f(θ_k + γP + b) (Poisson maximum-likelihood fit to the spike counts, one γ per unit) for a linear
(grey; constant) and a sigmoid transfer function (orange).
**i**, Per unit, Spearman correlation across stimuli between the predicted (Var_t of the fitted rate) and the measured
P-driven variance (Var − Var | P), for each transfer-function family (n = {fmt_n(sk['n_units'])} randomly selected
units from {sk['n_sessions']:.0f} sessions). Box, median and IQR; whiskers, 1.5 × IQR. Median ρ: linear
{sk['within_rho_Linear']:.2f}, exponential {sk['within_rho_Exp']:.2f}, power law {sk['within_rho_Powerlaw']:.2f}, softplus
{sk['within_rho_Softplus']:.2f}, sigmoid {sk['within_rho_Sigmoid']:.2f} (positive for {pct(sk['within_fracpos_Sigmoid'])} of
units, {fmt_p(sk['within_p_Sigmoid'])}, Wilcoxon signed-rank test against 0). The stimulus dependence of the shared
variability is set by the transfer function alone, and is captured by expansive or saturating functions but not
by a linear (additive) or an exponential (multiplicative) one.
**j**, Shared and private parts of the overdispersion. Per unit, a model with both a shared and a private input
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

Data: anaesthetized macaque V1, Utah array recordings (Smith & Kohn, 2008; CRCNS pvc-11), spike counts 0–1 s after
stimulus onset, {st['n_stim']:.0f} drifting-grating orientations, {fmt_n(st['n_trials_min'])} trials per session;
n = {fmt_n(st['n_neurons'])} units from {st['n_sessions']:.0f} sessions in {st['n_animals']:.0f} monkeys. All tests
two-sided.
"""
save_legend(legend, os.path.join(FIGDIR, 'Figure_S3_legend.md'))
