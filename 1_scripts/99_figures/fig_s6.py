"""
Supplementary Figure S6, supports Figure 6: controls for the variability shared between mouse V1 and PM, and macaque V1-V2.
Composes the panel PDFs made by 07j_ana_interarea_poprate (a, b, d-g, computed in 07i) and
07k_NC_crosssession_interarea (c) at native print size; to update a panel, re-run that script, then this one.
"""

#%%
import os
import re
from sharedgain.figlib import compose_pdf_panels, load_legend_stats, save_legend, fmt_p, fmt_n, fmt_pct
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_07j = pipeline_dir('07j_ana_interarea_poprate', 'out')
dir_07k = pipeline_dir('07k_NC_crosssession_interarea', 'out')

rows = [
    [('a', os.path.join(dir_07j, 'CCA_dims_V1PM.pdf')),
     ('b', os.path.join(dir_07j, 'Covariance_prediction_TFs.pdf')),
     ('c', os.path.join(dir_07k, 'NC_deltaOri_crosssession_V1PM.pdf'))],
    [('d', os.path.join(dir_07j, 'CCA1_convexity.pdf')),
     ('e', os.path.join(dir_07j, 'Coupling_own_other_epochs.pdf')),
     ('f', os.path.join(dir_07j, 'Poprate_corr_macaque.pdf')),
     ('g', os.path.join(dir_07j, 'CCA_dims_macaque.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S6.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=1, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend, numbers from the legend_stats.csv of 07j and 07k:
stats = load_legend_stats(*[os.path.join(d, 'legend_stats.csv') for d in (dir_07j, dir_07k)])
st, sb, sc = stats['A3'], stats['B'], stats['A3_cross']
med = lambda key, digits=2: '%.*f (%.*f to %.*f)' % (digits, st[key + '_median'], digits, st[key + '_q1'], digits, st[key + '_q3'])
rngB = lambda key: '%.2f (%.2f to %.2f)' % (sb[key + '_median'], sb[key + '_min'], sb[key + '_max'])
msc = lambda key: '%.4f ± %.4f (%s)' % (sc[key + '_mean'], sc[key + '_sem'], fmt_p(sc[key + '_p']))
frac = lambda key: '%d of %d' % (st[key + '_ngreater'], st[key + '_ntest'])
pred = lambda pair: 'linear %s, sigmoid %s, free slope %s, ceiling %s' % tuple('%.2f' % st['pred_%s_%s_all_median' % (pair, m)] for m in ('Linear', 'Sigmoid', 'Freeslope', 'Ceiling'))
predw = lambda pair: '%.2f, %.2f, %.2f and %.2f' % tuple(st['pred_%s_%s_within_median' % (pair, m)] for m in ('Linear', 'Sigmoid', 'Freeslope', 'Ceiling'))
legend = f"""
**Figure S6 | Shared dimensions, transfer functions and controls for the variability shared between areas, in mouse and
macaque.**

**a**, Canonical correlations between V1 and PM on held-out trials ({st['n_cca2_max']:.0f} neurons per area, fewer in small populations,
minimum {st['n_cca_min']:.0f}; stimulus means removed), before (black) and after (orange) regressing out P of neurons that are not in the
analysis; grey, trials shuffled within stimulus. First dimension {med('cca_1')}, without P {med('cca_noP_1')}
({fmt_p(st['cca_drop_1_p'])}); second dimension {med('cca_2')} and {med('cca_noP_2')} ({fmt_p(st['cca_drop_2_p'])}). Thin lines,
sessions; thick, mean ± s.e.m.
**b**, Correlation between the noise covariance of pairs at each stimulus and its prediction from the other half of the trials,
over all pairs and stimuli (left) and across stimuli within pairs (right), for pairs within and across areas. Prediction, product of the
two couplings to P and of the slopes of the fitted transfer functions (TFs) at each stimulus; for a linear TF this is coupling only. Dots
and error bars, median and interquartile range over sessions; dotted line, slope on P fitted per neuron and stimulus without assuming a
TF; solid line, ceiling, correlation expected for a perfect prediction given the reliability of the covariance. The free slope has more
parameters than a TF, so a TF can exceed it on held-out trials. V1–PM, sigmoid versus linear TF: better in
{frac('pred_V1-PM_TF_vs_linear_all')} sessions over all pairs and stimuli ({fmt_p(st['pred_V1-PM_TF_vs_linear_all_p'])}) and in
{frac('pred_V1-PM_TF_vs_linear_within')} within pairs ({fmt_p(st['pred_V1-PM_TF_vs_linear_within_p'])}). Medians, all pairs and
stimuli: V1–PM {pred('V1-PM')}; V1–V1 {pred('V1-V1')}; PM–PM {pred('PM-PM')}. Within pairs, in the same order: V1–PM
{predw('V1-PM')}; V1–V1 {predw('V1-V1')}; PM–PM {predw('PM-PM')}.
**c**, Noise correlation versus difference in preferred orientation for tuned V1–PM pairs of the same session (black, as in Fig. 6e) and for V1
neurons of one session paired with PM neurons of another session, which cannot interact (orange), as in Fig. 4h. Trials of the two
sessions were matched by stimulus and, within stimulus, by rank of P of the non-tuned neurons of the same area; grey, random order
within stimulus. Rank matching makes P maximally shared, so the orange curve shows what a shared population rate can
produce. Mean ± s.e.m. across sessions, each averaged over all session pairs it is part of ({sc['n_pairs']:.0f} pairs;
{fmt_n(sc['n_tuned_V1'])} V1 and {fmt_n(sc['n_tuned_PM'])} PM neurons, top tercile of tuning variance per area). Co-tuned minus orthogonal: same
session {msc('within')}, different sessions {msc('sorted')}, shuffled {msc('shuffled')}; sorted versus shuffled,
{fmt_p(sc['sorted_vs_shuffled_p'])}. Positive in {sc['npairs_positive']:.0f} of {sc['n_pairs']:.0f} session pairs.
**d**, First canonical correlation between V1 and PM neurons of the highest and lowest tercile of coupling (c.), split into neurons
with a more or less convex dependence on P at matched coupling (convexity, correlation with the part of P² that is orthogonal
to P, on training trials). Strong coupling: convex {med('conv_high_convex')}, less convex {med('conv_high_concave')} (convex
higher in {st['conv_high_ngreater']:.0f} of {st['conv_high_ntest']:.0f} sessions, {fmt_p(st['conv_high_p'])}). Weak coupling:
{med('conv_low_convex')} and {med('conv_low_concave')} ({fmt_p(st['conv_low_p'])}). A supralinear dependence on P therefore does not
explain the shared variability of strongly coupled neurons.
**e**, Correlation across neurons between coupling to the own and to the other area (mean of V1 and PM), in the epochs of 100 trials with the
lowest and the highest correlation of P between the areas (a quarter of the epochs each, at least four). Low {med('c_epoch_low')},
high {med('c_epoch_high')} ({fmt_p(st['c_epoch_p'])}). P was correlated in all epochs used (lowest quarter:
{med('P_epoch_low')}).
**f**, Macaque V1–V2: correlation of P between the areas with stimulus means removed ({rngB('P_corr')}) and noise covariance left after
regressing out P ({rngB('left_P')}) or shuffled P ({rngB('left_ShuffledP')}), as in Fig. 6d.
**g**, Canonical correlations between macaque V1 and V2 before and after regressing out P, as in **a** ({sb['n_cca1_max']:.0f} V1 and
{sb['n_cca2_min']:.0f}–{sb['n_cca2_max']:.0f} V2 units). First dimension {rngB('cca_1')}, without P {rngB('cca_noP_1')}.

Data: **a**–**e**, mouse visual cortex, two-photon calcium imaging (deconvolved activity), {st['n_stim']:.0f} grating directions; n =
{fmt_n(st['n1'])} V1 and {fmt_n(st['n2'])} PM neurons from {st['n_sessions']:.0f} sessions in {st['n_animals']:.0f} mice. Values are median
(interquartile range) or mean ± s.e.m. across sessions; two-sided Wilcoxon signed-rank tests across sessions. **f**, **g**,
macaque V1 and V2, spike counts, {sb['n_stim']:.0f} grating directions, {fmt_n(sb['n_trials_min'])} trials per session; n =
{fmt_n(sb['n1'])} V1 and {fmt_n(sb['n2'])} V2 units from {sb['n_sessions']:.0f} sessions; values are median (range), not tested
statistically because of the number of sessions.
"""
legend = re.sub(r'(?<=[ (\n])-(?=\d)', '−', legend)   #typographic minus signs
save_legend(legend, os.path.join(FIGDIR, 'Figure_S6_legend.md'))
