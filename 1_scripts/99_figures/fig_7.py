"""
Publication Figure 7: the shared-gain framework holds in spiking activity of macaque V1 and V2. The macaque data are introduced
here; the panels follow the mouse figures (a, b: Fig 1; c: Fig 3; d: Fig 4; e, f: Fig 5; g-i: Fig 6; j: Fig 4h).
Composes the panel PDFs made by 08d_macaque_framework (a, b, d, j), 03d_ana_overdispersion_conditional (c),
06b_cone_requirements (e), 06g_ana_cone_geometry (f) and 07j_ana_interarea_poprate (g-i) at native print size; to update a
panel, re-run that script, then this one.
"""

#%%
import os
import re
from sharedgain.figlib import compose_pdf_panels, load_legend_stats, save_legend, fmt_p, fmt_n, fmt_pct
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_08d = pipeline_dir('08d_macaque_framework', 'out')
dir_03d = pipeline_dir('03d_ana_overdispersion_conditional', 'out')
dir_06b = pipeline_dir('06b_cone_requirements', 'out')
dir_06g = pipeline_dir('06g_ana_cone_geometry', 'out')
dir_07j = pipeline_dir('07j_ana_interarea_poprate', 'out')

rows = [
    [('a', os.path.join(dir_08d, 'Poprate_example_units.pdf')),
     ('b', os.path.join(dir_08d, 'Popcoupling_histogram.pdf')),
     ('c', os.path.join(dir_03d, 'Fano_withP_vs_coupling_D.pdf')),
     ('d', os.path.join(dir_08d, 'Covariance_prediction_macaque.pdf'))],
    [('e', os.path.join(dir_06b, 'Cone_macaque_monkey1.pdf')),
     ('f', os.path.join(dir_06g, 'ConeCurvature_models_D.pdf')),
     ('g', os.path.join(dir_07j, 'Cones_V1V2_macaque.pdf'))],
    [('h', os.path.join(dir_07j, 'RingSize_vs_other_poprate_macaque.pdf')),
     ('i', os.path.join(dir_07j, 'CCA_dims_macaque.pdf')),
     ('j', os.path.join(dir_08d, 'NC_deltaOri_mouse_macaque.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_7.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=1, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend, numbers from the legend_stats.csv of the numbered scripts. The tag 'D' is used by both 03d and 06g:
load = lambda d: load_legend_stats(os.path.join(d, 'legend_stats.csv'))
s8, so, sc, s6, sj = load(dir_08d), load(dir_03d)['D'], load(dir_06g)['D'], load(dir_06b)['D_example'], load(dir_07j)
sD, sB, sV, sx, ex, sb, ej = s8['D'], s8['B'], s8['V1'], s8['cross'], s8['B_example'], sj['B'], sj['B_example']
rng = lambda st, key, digits=2: '%.*f (%.*f to %.*f)' % (digits, st[key + '_median'], digits, st[key + '_min'], digits, st[key + '_max'])
msm = lambda key, digits=3: '%.*f ± %.*f' % (digits, sx[key + '_mean'], digits, sx[key + '_sem'])
nb = lambda key: '%d of %d' % (sV['nbetter_Sigmoid_' + key], sV['n_sessions'])
legend = f"""
**Figure 7 | The shared-gain framework holds in spiking activity of macaque V1 and V2.**

**a**, Population rate P (black) and spike counts of three units with strong, intermediate and weak population coupling r (colours) in
macaque V1 on 60 consecutive trials. Stimulus means removed; P, mean z-scored activity of all {fmt_n(ex['n_units'])} units.
**b**, Distribution of population coupling (correlation of each unit with P of the other units of its area) per session, in two
datasets. Median per session {rng(sD, 'coupling_ses')} in the V1 dataset and {rng(sB, 'coupling_ses')} in the V1–V2 dataset;
negative in {fmt_pct(sD['coupling_fracneg'])} and {fmt_pct(sB['coupling_fracneg'])} of units.
**c**, Fano factor over all trials of a stimulus (black) and within deciles of P (orange) versus population coupling. Median per
coupling decile; shading, interquartile range; dotted, Poisson. With P held fixed, the median Fano factor of the most strongly coupled
decile falls from {so['condpc_all_high']:.2f} to {so['condpc_P_high']:.2f}, that of the most weakly coupled from
{so['condpc_all_low']:.2f} to {so['condpc_P_low']:.2f} (all units, {so['cond_median_all']:.2f} to {so['cond_median_P']:.2f},
{fmt_p(so['cond_wilcoxon_p'])}, Wilcoxon signed-rank test, n = {fmt_n(so['cond_n_neurons'])} units). It remains above 1.
**d**, Correlation between the noise covariance of V1 pairs at each stimulus and its prediction from the other half of the trials, over
all pairs and stimuli, as in Fig. 4f. Predictions: product of the couplings (linear transfer function, TF), of coupling and mean response
(multiplicative gain), of coupling and slope of the fitted sigmoid TF, and of the slopes on P fitted per unit and stimulus (free
slope). Ceiling, correlation expected for a perfect prediction given the reliability of the covariance. Symbols, sessions; bars, medians.
Coupling {rng(sV, 'pred_Linear_all')}, multiplicative {rng(sV, 'pred_Multiplicative_all')}, coupling × TF slope
{rng(sV, 'pred_Sigmoid_all')}, free slope {rng(sV, 'pred_Freeslope_all')}, ceiling {rng(sV, 'pred_Ceiling_all')}. Coupling × TF slope is
better than coupling alone in {nb('Linear_all')} sessions, and better than multiplicative gain in {nb('Multiplicative_all')} by a small
margin. Across the stimuli of a pair: coupling {rng(sV, 'pred_Linear_within')}, multiplicative {rng(sV, 'pred_Multiplicative_within')},
coupling × TF slope {rng(sV, 'pred_Sigmoid_within')}.
**e**, First three principal components of single-trial responses in macaque V1 (monkey 1, {fmt_n(s6['n_neurons'])} units,
{fmt_n(s6['n_trials'])} trials), rotated so that the population-rate axis is vertical, as in Fig. 5b. Hue, orientation.
**f**, Curvature of the cone per monkey, in the data and in cross-validated model predictions, as in Fig. 5h (0, straight; negative, the
orientation ring grows less at high P). Data {rng(sc, 'curv_Data')}, affine {rng(sc, 'curv_Affine')}, sigmoid TF
{rng(sc, 'curv_Sigmoid')}. The cone is curved in two monkeys and nearly straight in the third. The ring grows
{rng(sc, 'ratio_Data', 1)} times from the lowest to the highest bin of P.
**g**, Cones of simultaneously recorded V1 ({fmt_n(ej['n_V1'])} units) and V2 ({fmt_n(ej['n_V2'])} units) in one session, as in Fig. 6f;
each rotated to its own population-rate axis. Bars, directions of the principal components.
**h**, Size of the orientation ring of V1 and V2 with trials sorted by P of the other area, as in Fig. 6g. Thin lines, sessions; thick,
mean ± s.e.m. Highest versus lowest of {sb['n_Pbins']:.0f} bins of P: V1 ring {rng(sb, 'ring_V1')}, V2 ring {rng(sb, 'ring_V2')} (above 1 in
{sb['ring_V1_ngreater']:.0f} and {sb['ring_V2_ngreater']:.0f} of {sb['ring_V1_ntest']:.0f} sessions).
**i**, Canonical correlations between V1 and V2 on held-out trials ({sb['n_cca1_max']:.0f} V1 and
{sb['n_cca2_min']:.0f}–{sb['n_cca2_max']:.0f} V2 units; stimulus means removed), before (black) and after (orange) regressing out P of units
that are not in the analysis; grey, trials shuffled within stimulus. First dimension {rng(sb, 'cca_1')}, without P {rng(sb, 'cca_noP_1')}.
**j**, Noise correlation between tuned neurons of mouse V1 and tuned units of macaque V1, which cannot interact, versus their difference in
preferred orientation, as in Fig. 4h. Trials were matched by orientation and, within orientation, by the rank of P of the non-tuned
neurons (orange) or at random (grey). Rank matching makes P maximally shared, so the orange curve shows what a shared population rate
can produce. Thick line and shading, mean ± s.e.m. across mouse sessions; thin lines, macaque sessions. Co-tuned minus orthogonal:
{msm('sorted')} (shuffled {msm('shuffled', 4)}; {fmt_p(sx['sorted_vs_shuffled_p'])}, Wilcoxon signed-rank test across {sx['n_mouse']:.0f} mouse
sessions), positive in {sx['n_positive']:.0f} of {sx['n_pairs']:.0f} pairs of sessions; {sx['sorted_macaque_min']:.3f} to
{sx['sorted_macaque_max']:.3f} per macaque session. For comparison, pairs of the same session: mouse {sx['within_mouse_mean']:.3f},
macaque {sx['within_macaque_mean']:.3f}. {fmt_n(sx['n_tuned_mouse'])} mouse neurons and {fmt_n(sx['n_tuned_macaque'])} macaque units, top tercile
of tuning variance per session.

Data: anaesthetized macaque, spike counts, drifting gratings. V1 dataset (**b**–**f**; Smith & Kohn, 2008): {fmt_n(sD['n_units'])} units from
{sD['n_sessions']:.0f} sessions in {sD['n_sessions']:.0f} monkeys, {sD['n_stim']:.0f} directions, {fmt_n(sD['n_trials'])} trials per session. V1–V2
dataset (**a**, **b**, **d**, **g**–**j**; Zandvakili & Kohn, 2015): {fmt_n(sb['n1'])} V1 and {fmt_n(sb['n2'])} V2 units from {sB['n_sessions']:.0f}
sessions in {sb['n_animals']:.0f} monkeys, {sB['n_stim']:.0f} orientations, {fmt_n(sB['n_trials'])} trials per session. Values are median (range) across sessions unless
stated otherwise; differences between macaque sessions are not tested statistically because of their number. Tests are two-sided.
"""
legend = re.sub(r'(?<=[ (\n])-(?=\d)', '−', legend)   #typographic minus signs
save_legend(legend, os.path.join(FIGDIR, 'Figure_7_legend.md'))
