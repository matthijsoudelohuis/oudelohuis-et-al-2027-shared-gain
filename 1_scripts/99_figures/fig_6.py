"""
Publication Figure 6: variability shared between areas is mostly population rate, and is carried by choristers (mouse
V1-PM, dataset A_3). Composes the panel PDFs made by 07j_ana_interarea_poprate (a-c, e-i, computed in 07i) and
07b_ana_NC_interarea (d, computed in 07a) at native print size; to update a panel, re-run that script, then this one.
Supporting panels are in Fig S6.
"""

#%%
import os
import re
from sharedgain.figlib import compose_pdf_panels, load_legend_stats, save_legend, fmt_p, fmt_n, fmt_pct
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_07b = pipeline_dir('07b_ana_NC_interarea', 'out')
dir_07j = pipeline_dir('07j_ana_interarea_poprate', 'out')

rows = [
    [('a', os.path.join(dir_07j, 'Poprate_excerpt_V1PMAL.pdf')),
     ('b', os.path.join(dir_07j, 'Poprate_corr_V1PM.pdf')),
     ('c', os.path.join(dir_07j, 'Coupling_own_vs_other.pdf'))],
    [('d', os.path.join(dir_07b, 'NC_map_V1PM.pdf')),
     ('e', os.path.join(dir_07j, 'Covariance_prediction_V1PM.pdf')),
     ('f', os.path.join(dir_07j, 'Cones_V1PMAL.pdf'))],
    [('g', os.path.join(dir_07j, 'RingSize_vs_other_poprate.pdf')),
     ('h', os.path.join(dir_07j, 'CCA_dims_V1PM.pdf')),
     ('i', os.path.join(dir_07j, 'CCA1_vs_coupling.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_6.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=1, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend, numbers from the legend_stats.csv of 07b and 07j:
stats = load_legend_stats(*[os.path.join(d, 'legend_stats.csv') for d in (dir_07b, dir_07j)])
ex, st = stats['A3_example'], stats['A3']
med = lambda key, digits=2: '%.*f (%.*f to %.*f)' % (digits, st[key + '_median'], digits, st[key + '_q1'], digits, st[key + '_q3'])
frac = lambda key: '%d of %d' % (st[key + '_ngreater'], st[key + '_ntest'])
ms = lambda key, digits=3: '%.*f ± %.*f' % (digits, st[key + '_mean'], digits, st[key + '_sem'])
legend = f"""
**Figure 6 | Variability shared between visual areas is dominated by the population rate and carried by choristers (mouse
V1 and PM).**

**a**, Population rate P (mean z-scored activity of all neurons of an area) of V1, PM and AL in 100 consecutive trials of an
example session. Over the whole session, with stimulus means removed, P correlates at r = {ex['P_r_V1_PM']:.2f} (V1–PM),
{ex['P_r_V1_AL']:.2f} (V1–AL) and {ex['P_r_PM_AL']:.2f} (PM–AL).
**b**, Correlation of P between V1 and PM over trials: {med('P_raw')} for all trials, {med('P_corr')} with stimulus means removed
and {med('P_beh')} with running speed, video motion energy and video principal components also regressed out (each
{fmt_p(st['P_beh_p'])}). Dots, sessions; bars, medians.
**c**, Left, correlation of each neuron with P of its own area (without itself) and with P of the other area, from separate
halves of the trials (example session, {fmt_n(ex['n_V1'])} V1 and {fmt_n(ex['n_PM'])} PM neurons; stimulus means removed; dashed,
equality). Right, correlation of the two across neurons in all sessions, V1 {med('c_own_other_V1')} and PM
{med('c_own_other_PM')}, close to the reliability of the coupling to the own area between trial halves (own–own; V1
{med('c_own_own_V1')}, PM {med('c_own_own_PM')}).
**d**, Noise correlation of V1–PM pairs of tuned neurons (OSI > {st['map_OSI_thr']:.1f}) as a function of signal correlation and
joint coupling (product of the population couplings), mean over sessions; grey, no data. Regression weights per session (z-scored
predictors): joint coupling {ms('beta2_V1-PM', 4)} ({fmt_p(st['beta2_V1-PM_p'])}), signal correlation {ms('beta1_V1-PM', 4)}
({fmt_p(st['beta1_V1-PM_p'])}), interaction {ms('beta3_V1-PM', 4)} ({fmt_p(st['beta3_V1-PM_p'])}).
**e**, Correlation between the noise covariance of V1–PM pairs at each stimulus and its prediction from the other half of the
trials, over all pairs and stimuli (blue) and across stimuli within pairs (orange). Coupling, product of the couplings (linear
transfer function, TF); coupling × f′, multiplied by the slopes of the fitted sigmoid TFs at each stimulus; free slope,
slope on P fitted per neuron and stimulus without assuming a TF; ceiling, correlation expected for a perfect prediction
given the reliability of the covariance. All pairs: coupling {med('pred_V1-PM_Linear_all')}, coupling × f′
{med('pred_V1-PM_Sigmoid_all')} (better in {frac('pred_V1-PM_TF_vs_linear_all')} sessions,
{fmt_p(st['pred_V1-PM_TF_vs_linear_all_p'])}), free slope {med('pred_V1-PM_Freeslope_all')}, ceiling {med('pred_V1-PM_Ceiling_all')}.
Within pairs: {med('pred_V1-PM_Linear_within')}, {med('pred_V1-PM_Sigmoid_within')} (better in
{frac('pred_V1-PM_TF_vs_linear_within')}, {fmt_p(st['pred_V1-PM_TF_vs_linear_within_p'])}), {med('pred_V1-PM_Freeslope_within')} and
{med('pred_V1-PM_Ceiling_within')}.
**f**, First three principal components of the single-trial responses in each area, rotated so that the population-rate axis is
vertical. Same session as **a**, {fmt_n(ex['n_trials'])} trials (dots); hue, orientation; {fmt_n(ex['n_tuned_V1'])} V1,
{fmt_n(ex['n_tuned_PM'])} PM and {fmt_n(ex['n_tuned_AL'])} AL tuned neurons. Axes are scaled per area.
**g**, Size of the orientation ring of one area (projection of the stimulus means on a template ring from separate trials, mean
over bins = 1) versus P of the other area, in {st['n_Pbins']:.0f} quantile bins within stimulus. Thin lines, sessions; thick,
mean ± s.e.m. of both axes. Ratio of the highest to the lowest bin: V1 {med('ring_V1', 1)} ({fmt_p(st['ring_V1_p'])}), PM
{med('ring_PM', 1)} ({fmt_p(st['ring_PM_p'])}); AL with P of V1: median {st['ring_AL_median']:.1f} (range {st['ring_AL_min']:.1f} to
{st['ring_AL_max']:.1f}, {st['ring_AL_n']:.0f} sessions, not tested).
**h**, Canonical correlations between V1 and PM on held-out trials ({st['n_cca2_max']:.0f} neurons per area or fewer, stimulus means
removed), before (black) and after (orange) regressing out P of neurons that are not in the analysis; grey, trials shuffled
within stimulus. First dimension {med('cca_1')}, without P {med('cca_noP_1')} ({fmt_p(st['cca_drop_1_p'])}); second dimension
{med('cca_2')} and {med('cca_noP_2')} ({fmt_p(st['cca_drop_2_p'])}). The first dimension correlates with P at
{med('cca_rP_1')}, the second at {med('cca_rP_2')} (Fig. S6b). Thin lines, sessions; thick, mean ± s.e.m.
**i**, First canonical correlation between groups of V1 and PM neurons of the same quintile of population coupling, measured
within their own area on separate trials. Lowest quintile {med('q_all_1')}, highest {med('q_all_5')} ({fmt_p(st['q_all_p'])}, n =
{st['q_all_ntest']:.0f} sessions with enough neurons). Blue, quintiles matched for mean response: {med('q_match_1')} and
{med('q_match_5')} ({fmt_p(st['q_match_p'])}, n = {st['q_match_ntest']:.0f}).

Data: mouse visual cortex, two-photon calcium imaging (deconvolved activity), {st['n_stim']:.0f} grating directions,
{fmt_n(st['n_trials_min'])}–{fmt_n(st['n_trials_max'])} trials per session; n = {fmt_n(st['n1'])} V1 and {fmt_n(st['n2'])} PM neurons
from {st['n_sessions']:.0f} sessions in {st['n_animals']:.0f} mice. Values are median (interquartile range) or mean ± s.e.m. across
sessions; all tests are two-sided Wilcoxon signed-rank tests across sessions.
"""
legend = re.sub(r'(?<=[ (\n])-(?=\d)', '−', legend)   #typographic minus signs
save_legend(legend, os.path.join(FIGDIR, 'Figure_6_legend.md'))
