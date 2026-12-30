"""
Publication Figure 3: supra-Poisson variability (overdispersion) follows from additive population input to a
nonlinear transfer function, in mouse V1 (calcium, dataset A_2).
Composes the panel PDFs made by 03h_schematic_TF_variability (a), 03a_overdispersion_meanvar (b-d) and
03d_ana_overdispersion_conditional (e-g) and
03k_ana_TF_FF_prediction (h, i) at native print size; to update a panel, re-run that script, then this
one. Mouse V1 uses the CV (s.d./mean), because the calcium Fano factor has units.
The same panels for macaque V1 spiking data (dataset D) are in Fig S7.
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

rows = [
    [('a', os.path.join(dir_03h, 'Schematic_sigmoid_TF_variability.pdf')),
     ('b', os.path.join(dir_03a, 'MeanSD_density_A2_V1_welltuned.pdf')),
     ('c', os.path.join(dir_03a, 'CV_vs_coupling_A2_V1.pdf'))],
    [('d', os.path.join(dir_03a, 'CV_mean_x_coupling_A2_V1.pdf')),
     ('e', os.path.join(dir_03d, 'ConditionalCV_scatter_A2_V1.pdf')),
     ('f', os.path.join(dir_03d, 'CVReduction_vs_coupling_A2_V1.pdf'))],
    [('g', os.path.join(dir_03d, 'GLMdispersion_steps_A2_V1.pdf')),
     ('h', os.path.join(dir_03k, 'FFpred_example_unit_A2_V1.pdf')),
     ('i', os.path.join(dir_03k, 'FFpred_withinunit_rho_A2_V1.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_3.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend (Neuron / Nature Communications style), numbers from the legend_stats.csv of 03a and 03d:
st  = load_legend_stats(os.path.join(dir_03a, 'legend_stats.csv'), os.path.join(dir_03d, 'legend_stats.csv'))['A2_V1']
pct = fmt_pct
sk  = load_legend_stats(os.path.join(dir_03k, 'legend_stats.csv'))['A2_V1']   #TF fits (03j/03k), subset of neurons
legend = f"""
**Figure 3 | Shared population-rate fluctuations make single-neuron variability supra-Poisson; holding the
population rate fixed strongly reduces it, most of all in choristers (mouse V1).**

**a**, Model schematic. The same additive input fluctuation γ·δP (bottom) at three operating points of a sigmoid
transfer function f (foot, steep part, saturation) produces rate fluctuations proportional to the local slope
f′(u) (left). With Poisson spiking, the Fano factor is FF ≈ 1 + f′(u)²γ²σ_P²/f(u): above 1 for coupled neurons and
largest where f is steep relative to the rate.
**b**, Standard deviation (s.d.) versus mean of the response across trials, per neuron × stimulus, for well-tuned
neurons (top 50% of gOSI within each session; n = {fmt_n(st['spread_n_points'])} neuron–stimulus pairs from
{fmt_n(st['spread_n_neurons'])} neurons). Hexagonal bins, log-scaled count. Red, median s.d. per log-spaced bin of
the mean (bins with ≥ 20 pairs); black, s.d. = mean (CV = 1); orange dashed, power-law fit (slope
{st['spread_slope']:.2f}). Deconvolved calcium responses are in arbitrary units, so only the slope is interpretable.
**c**, Coefficient of variation (CV; s.d./mean across the trials of a stimulus, averaged over the
{st['n_stim']:.0f} orientations) versus population coupling, all neurons (n = {fmt_n(st['coupling_n_neurons'])}).
Grey, individual neurons; red, median per coupling decile; shading, interquartile range (IQR). Spearman
ρ = {st['coupling_rho']:.2f}, {fmt_p(st['coupling_p'])}; per session ρ = {st['coupling_rho_session_mean']:.2f} ±
{st['coupling_rho_session_sem']:.2f} (mean ± s.e.m., n = {st['n_sessions']:.0f} sessions,
{fmt_p(st['coupling_rho_session_p'])}, Wilcoxon signed-rank test against 0). Median CV
{st['coupling_median_lowdecile']:.2f} in the lowest and {st['coupling_median_highdecile']:.2f} in the highest
coupling decile.
**d**, Median CV per bin of the mean response (log-spaced) and of population coupling (deciles), per neuron ×
stimulus, all neurons (mean and coupling clipped to their 1st–99th percentile; n = {fmt_n(st['meanxpc_n_points'])}
pairs; empty bins, < 20 pairs). At a matched response level, the CV increases with coupling: Spearman
ρ(CV, coupling) within each bin of the mean, median {st['meanxpc_rho_within_median']:.2f} (range
{st['meanxpc_rho_within_min']:.2f} to {st['meanxpc_rho_within_max']:.2f}; positive in
{st['meanxpc_rho_within_npos']:.0f} of {st['meanxpc_rho_within_nbins']:.0f} bins).
**e**, CV across all trials of a stimulus versus CV within deciles of the population rate P (CV | P), per neuron,
coloured by population coupling. P is the mean z-scored activity of all other simultaneously recorded neurons on
each trial (the neuron itself left out). Black, identity. Median CV {st['cond_median_all']:.2f} →
{st['cond_median_P']:.2f} ({fmt_p(st['cond_wilcoxon_p'])}, Wilcoxon signed-rank test, n = {fmt_n(st['cond_n_neurons'])}).
**f**, Fractional reduction of the CV by conditioning on P (1 − CV | P / CV) versus population coupling. Red,
median per coupling decile; shading, IQR; grey dashed, P shuffled across trials within each stimulus. The
reduction increases with coupling (Spearman ρ = {st['red_rho']:.2f}, {fmt_p(st['red_p'])}; per session
ρ = {st['red_rho_session_mean']:.2f} ± {st['red_rho_session_sem']:.2f}, n = {st['red_n_sessions']:.0f} sessions,
{fmt_p(st['red_rho_session_p'])}), from {pct(st['red_median_bottomdecile'])} in the lowest to
{pct(st['red_median_topdecile'])} in the highest coupling decile (median over all neurons {pct(st['red_median'])};
shuffled P {pct(st['red_median_shuf'])}, {fmt_p(st['red_vs_shuf_p'])}). Choristers (top tercile of both coupling
and response level within a session): {pct(st['red_choristers'])}, versus {pct(st['red_lowlow'])} for weakly
coupled, weakly driven neurons. A fractional reduction of the CV is about half that of the variance.
**g**, Dispersion of per-neuron quasi-Poisson generalized linear models (log link; responses scaled to unit mean)
with stimulus identity only, then successively adding P, slow drift (cubic polynomial of time in the session) and
five further shared dimensions (top principal components of the stimulus-residual activity of a disjoint random
half of the neurons). Median per coupling tercile (within session). Adding P lowers the dispersion of
high-coupling neurons from {st['glm_disp_stim_high']:.2f} to {st['glm_disp_P_high']:.2f}, and of low-coupling
neurons from {st['glm_disp_stim_low']:.2f} to {st['glm_disp_P_low']:.2f}.
**h**, Shared (P-driven) variability follows the slope of the fitted transfer function. Example strongly coupled
neuron (population coupling {sk['example_pc']:.2f}): squared slope of the response to P per stimulus, measured as
(Var − Var | P) / Var(P) across the trials of each of the {sk['example_nstim']:.0f} orientations (black), versus the
prediction (f′(u_k)γ)² of the fitted model r = f(θ_k + γP + b) (least-squares fit to the deconvolved responses, one γ per neuron) for a linear
(grey; constant) and a sigmoid transfer function (orange).
**i**, Per neuron, Spearman correlation across stimuli between the predicted (Var_t of the fitted rate) and the measured
P-driven variance (Var − Var | P), for each transfer-function family (n = {fmt_n(sk['n_units'])} randomly selected
neurons from {sk['n_sessions']:.0f} sessions). Box, median and IQR; whiskers, 1.5 × IQR. Median ρ: linear
{sk['within_rho_Linear']:.2f}, exponential {sk['within_rho_Exp']:.2f}, power law {sk['within_rho_Powerlaw']:.2f}, softplus
{sk['within_rho_Softplus']:.2f}, sigmoid {sk['within_rho_Sigmoid']:.2f} (positive for {pct(sk['within_fracpos_Sigmoid'])} of
neurons, {fmt_p(sk['within_p_Sigmoid'])}, Wilcoxon signed-rank test against 0). The stimulus dependence of the shared
variability is set by the transfer function alone, and is captured by expansive or saturating functions but not
by a linear (additive) or an exponential (multiplicative) one.

Data: mouse V1, two-photon calcium imaging (deconvolved activity), {st['n_stim']:.0f} grating orientations,
{fmt_n(st['n_trials_min'])}–{fmt_n(st['n_trials_max'])} trials per session; n = {fmt_n(st['n_neurons'])} neurons
from {st['n_sessions']:.0f} sessions in {st['n_animals']:.0f} mice. All tests two-sided. The same
analyses in macaque spiking data are shown in Figs. 7c and S7a–i.
"""
save_legend(legend, os.path.join(FIGDIR, 'Figure_3_legend.md'))
