"""
Supplementary Figure S6, supports Figure 6: controls for the variability shared between mouse V1 and PM, and macaque V1-V2.
Composes the panel PDFs made by 07j_ana_interarea_poprate (a, b, d-i, computed in 07i) and 07b_ana_NC_interarea (c,
computed in 07a) at native print size; to update a panel, re-run that script, then this one.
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
    [('a', os.path.join(dir_07j, 'Covariance_left_V1PM.pdf')),
     ('b', os.path.join(dir_07j, 'CCA_dims_corr_P.pdf')),
     ('c', os.path.join(dir_07b, 'NC_deltaOri_tuned_areapairs.pdf'))],
    [('d', os.path.join(dir_07j, 'Covariance_prediction_TFs.pdf')),
     ('e', os.path.join(dir_07j, 'CCA1_vs_coupling_noP.pdf'))],
    [('f', os.path.join(dir_07j, 'CCA1_convexity.pdf')),
     ('g', os.path.join(dir_07j, 'Coupling_own_other_epochs.pdf')),
     ('h', os.path.join(dir_07j, 'Poprate_corr_macaque.pdf')),
     ('i', os.path.join(dir_07j, 'CCA_dims_macaque.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S6.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=1, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend, numbers from the legend_stats.csv of 07b and 07j:
stats = load_legend_stats(*[os.path.join(d, 'legend_stats.csv') for d in (dir_07b, dir_07j)])
st, sb = stats['A3'], stats['B']
med = lambda key, digits=2: '%.*f (%.*f to %.*f)' % (digits, st[key + '_median'], digits, st[key + '_q1'], digits, st[key + '_q3'])
rngB = lambda key: '%.2f (%.2f to %.2f)' % (sb[key + '_median'], sb[key + '_min'], sb[key + '_max'])
ms = lambda key, digits=3: '%.*f ± %.*f' % (digits, st[key + '_mean'], digits, st[key + '_sem'])
pred = lambda pair: 'linear %s, sigmoid %s, free slope %s, ceiling %s' % tuple('%.2f' % st['pred_%s_%s_all_median' % (pair, m)] for m in ('Linear', 'Sigmoid', 'Freeslope', 'Ceiling'))
predw = lambda pair: '%.2f, %.2f, %.2f and %.2f' % tuple(st['pred_%s_%s_within_median' % (pair, m)] for m in ('Linear', 'Sigmoid', 'Freeslope', 'Ceiling'))
legend = f"""
**Figure S6 | Population rate and behaviour account for most, but not all, of the variability shared between areas, in mouse
and macaque.**

**a**, V1–PM noise covariance that is left (squared norm of the covariance matrix on held-out trials, relative to before) after
regressing out P of the other half of the neurons, with one slope per neuron ({med('left_P')}) or per neuron and stimulus
({med('left_Pperstimulus')}), behaviour (running speed, video motion energy and video principal components;
{med('left_Behaviour')}), or behaviour and P ({med('left_Behaviour_P')}). P versus behaviour,
{fmt_p(st['left_P_vs_Behaviour_p'])}; both together remove more than behaviour alone
({fmt_p(st['left_Both_vs_Behaviour_p'])}). Shuffled P: {med('left_ShuffledP')}. Dots, sessions; bars, medians.
**b**, Absolute correlation of each canonical dimension of Fig. 6h with P of neurons that are not in the analysis, on held-out trials
(mean of the V1 and PM projections). First dimension {med('cca_rP_1')}, second {med('cca_rP_2')}.
**c**, Noise correlation versus difference in preferred direction for tuned neurons (top {st['tuning_perc']:.0f}% of tuning variance per
area), within and across areas, mean ± s.e.m. over sessions. Co-tuned (0° and 180°) minus orthogonal (90°) pairs: V1–V1 {ms('tmod_V1-V1')}
({fmt_p(st['tmod_V1-V1_p'])}), PM–PM {ms('tmod_PM-PM')} ({fmt_p(st['tmod_PM-PM_p'])}), V1–PM {ms('tmod_V1-PM')}
({fmt_p(st['tmod_V1-PM_p'])}).
**d**, Prediction of the per-stimulus noise covariance as in Fig. 6e, for each family of transfer functions (TFs) and for pairs
within and across areas. Dots and error bars, median and interquartile range; dotted line, free slope on P per neuron and stimulus; solid
line, ceiling. The free slope has more parameters than a TF, so a TF can exceed it on held-out trials. All pairs and stimuli, medians: V1–PM {pred('V1-PM')}; V1–V1 {pred('V1-V1')}; PM–PM {pred('PM-PM')}. Within pairs, in the same
order: V1–PM {predw('V1-PM')}; V1–V1 {predw('V1-V1')}; PM–PM {predw('PM-PM')}.
**e**, First canonical correlation per coupling quintile as in Fig. 6i, before (black) and after (orange) regressing out P of the
other neurons. After removing P: lowest quintile {med('q_noP_1')}, highest {med('q_noP_5')} ({fmt_p(st['q_noP_p'])}, n =
{st['q_noP_ntest']:.0f} sessions).
**f**, First canonical correlation between V1 and PM neurons of the highest and lowest tercile of coupling (c.), split into neurons
with a more or less convex dependence on P at matched coupling (convexity, correlation with the part of P² that is orthogonal
to P, on training trials). Strong coupling: convex {med('conv_high_convex')}, less convex {med('conv_high_concave')} (convex
higher in {st['conv_high_ngreater']:.0f} of {st['conv_high_ntest']:.0f} sessions, {fmt_p(st['conv_high_p'])}). Weak coupling:
{med('conv_low_convex')} and {med('conv_low_concave')} ({fmt_p(st['conv_low_p'])}). A supralinear dependence on P therefore does not
explain the shared variability of strongly coupled neurons.
**g**, Correlation across neurons between coupling to the own and to the other area (mean of V1 and PM), in the epochs of 100 trials with the
lowest and the highest correlation of P between the areas (a quarter of the epochs each, at least four). Low {med('c_epoch_low')},
high {med('c_epoch_high')} ({fmt_p(st['c_epoch_p'])}). P was correlated in all epochs used (lowest quarter:
{med('P_epoch_low')}).
**h**, Macaque V1–V2: correlation of P between the areas with stimulus means removed ({rngB('P_corr')}) and noise covariance left after
regressing out P ({rngB('left_P')}) or shuffled P ({rngB('left_ShuffledP')}), as in **a**.
**i**, Canonical correlations between macaque V1 and V2 before and after regressing out P, as in Fig. 6h ({sb['n_cca1_max']:.0f} V1 and
{sb['n_cca2_min']:.0f}–{sb['n_cca2_max']:.0f} V2 units). First dimension {rngB('cca_1')}, without P {rngB('cca_noP_1')}.

Data: **a**–**g**, mouse visual cortex, two-photon calcium imaging (deconvolved activity), {st['n_stim']:.0f} grating directions; n =
{fmt_n(st['n1'])} V1 and {fmt_n(st['n2'])} PM neurons from {st['n_sessions']:.0f} sessions in {st['n_animals']:.0f} mice. Values are median
(interquartile range) or mean ± s.e.m. across sessions; two-sided Wilcoxon signed-rank tests across sessions. **h**, **i**,
macaque V1 and V2, spike counts, {sb['n_stim']:.0f} grating directions, {fmt_n(sb['n_trials_min'])} trials per session; n =
{fmt_n(sb['n1'])} V1 and {fmt_n(sb['n2'])} V2 units from {sb['n_sessions']:.0f} sessions; values are median (range), not tested
statistically because of the number of sessions.
"""
legend = re.sub(r'(?<=[ (\n])-(?=\d)', '−', legend)   #typographic minus signs
save_legend(legend, os.path.join(FIGDIR, 'Figure_S6_legend.md'))
