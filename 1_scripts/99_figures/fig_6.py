"""
Publication Figure 6: variability shared between areas is mostly population rate, and is carried by choristers (mouse
V1-PM, dataset A_3). Composes the panel PDFs made by 07j_ana_interarea_poprate (a-d, f-j, computed in 07i) and
07k_NC_crosssession_interarea (e) at native print size; to update a panel, re-run that script, then this one.
Supporting panels are in Fig S6.
"""

#%%
import os
import re
from sharedgain.figlib import compose_pdf_panels, load_legend_stats, save_legend, fmt_p, fmt_n, fmt_pct
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_07k = pipeline_dir('07k_NC_crosssession_interarea', 'out')
dir_07j = pipeline_dir('07j_ana_interarea_poprate', 'out')

rows = [
    [('a', os.path.join(dir_07j, 'Poprate_excerpt_V1PMAL.pdf')),
     ('b', os.path.join(dir_07j, 'Poprate_corr_V1PM.pdf')),
     ('c', os.path.join(dir_07j, 'Coupling_own_vs_other.pdf')),
     ('d', os.path.join(dir_07j, 'Covariance_left_V1PM.pdf'))],
    [('e', os.path.join(dir_07k, 'NC_deltaOri_tuned_areapairs.pdf')),
     ('f', os.path.join(dir_07j, 'Cones_V1PMAL.pdf')),
     ('g', os.path.join(dir_07j, 'RingSize_vs_other_poprate.pdf'))],
    [('h', os.path.join(dir_07j, 'CCA_dims_corr_P.pdf')),
     ('i', os.path.join(dir_07j, 'CCA_dims_vs_coupling.pdf')),
     ('j', os.path.join(dir_07j, 'CCA1_vs_coupling_noP.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_6.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=1, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend, numbers from the legend_stats.csv of 07j and 07k:
stats = load_legend_stats(*[os.path.join(d, 'legend_stats.csv') for d in (dir_07j, dir_07k)])
ex, st, sc = stats['A3_example'], stats['A3'], stats['A3_cross']
med = lambda key, digits=2: '%.*f (%.*f to %.*f)' % (digits, st[key + '_median'], digits, st[key + '_q1'], digits, st[key + '_q3'])
frac = lambda key: '%d of %d' % (st[key + '_ngreater'], st[key + '_ntest'])
msc = lambda key: '%.3f ± %.3f (%s)' % (sc[key + '_mean'], sc[key + '_sem'], fmt_p(sc[key + '_p']))
legend = f"""
**Figure 6 | Variability shared between visual areas is dominated by the population rate and carried by choristers (mouse
V1 and PM).**

**a**, Population rate P (mean z-scored activity of all neurons of an area) of V1, PM and AL in 100 consecutive trials of an
example session. Over the whole session, with stimulus means removed, P correlates at r = {ex['P_r_V1_PM']:.2f} (V1–PM),
{ex['P_r_V1_AL']:.2f} (V1–AL) and {ex['P_r_PM_AL']:.2f} (PM–AL).
**b**, Correlation of P between V1 and PM over trials: {med('P_raw')} for all trials, {med('P_corr')} with stimulus means removed
and {med('P_beh')} with running speed, video motion energy and video principal components also regressed out (each
{fmt_p(st['P_beh_p'])}). Dots, sessions; bars, medians.
**c**, Correlation of each neuron with P of its own area (without itself) and with P of the other area, from separate halves of
the trials (example session, {fmt_n(ex['n_V1'])} V1 and {fmt_n(ex['n_PM'])} PM neurons; stimulus means removed; dashed, equality). In
all sessions the two correlate across neurons at {med('c_own_other_V1')} (V1) and {med('c_own_other_PM')} (PM), close to the
reliability of the coupling to the own area between trial halves (V1 {med('c_own_own_V1')}, PM {med('c_own_own_PM')}).
**d**, V1–PM noise covariance that is left (squared norm of the covariance matrix on held-out trials, relative to before) after
regressing out P of the other half of the neurons, with one slope per neuron ({med('left_P')}) or per neuron and stimulus
({med('left_Pperstimulus')}), behaviour as in **b** ({med('left_Behaviour')}), or behaviour and P ({med('left_Behaviour_P')}). P versus
behaviour, {fmt_p(st['left_P_vs_Behaviour_p'])}; both together remove more than behaviour alone
({fmt_p(st['left_Both_vs_Behaviour_p'])}). Shuffled P: {med('left_ShuffledP')}.
**e**, Noise correlation (residuals pooled over stimuli) versus difference in preferred orientation for tuned neurons (top tercile of
tuning variance per area; {fmt_n(sc['n_tuned_V1'])} V1 and {fmt_n(sc['n_tuned_PM'])} PM neurons), within and across areas, mean ± s.e.m. over
sessions. Co-tuned (0°) minus orthogonal (90°) pairs: V1–V1 {msc('V1-V1')}, PM–PM {msc('PM-PM')}, V1–PM {msc('within')}.
**f**, First three principal components of the single-trial responses in each area, rotated so that the population-rate axis is
vertical; bars below each cloud, directions of the three components (equal length per area, arbitrary sign). Same session as **a**, {fmt_n(ex['n_trials'])} trials (dots); hue, orientation; {fmt_n(ex['n_tuned_V1'])} V1,
{fmt_n(ex['n_tuned_PM'])} PM and {fmt_n(ex['n_tuned_AL'])} AL tuned neurons. Axes are scaled per area.
**g**, Size of the orientation ring of one area (projection of the stimulus means on a template ring from separate trials, mean
over bins = 1) versus P of the other area, in {st['n_Pbins']:.0f} quantile bins within stimulus. Thin lines, sessions; thick,
mean ± s.e.m. of both axes. Ratio of the highest to the lowest bin: V1 {med('ring_V1', 1)} ({fmt_p(st['ring_V1_p'])}), PM
{med('ring_PM', 1)} ({fmt_p(st['ring_PM_p'])}); AL with P of V1: median {st['ring_AL_median']:.1f} (range {st['ring_AL_min']:.1f} to
{st['ring_AL_max']:.1f}, {st['ring_AL_n']:.0f} sessions, not tested).
**h**, Absolute correlation of each canonical dimension between V1 and PM (Fig. S6a) with P of neurons that are not in the
analysis, on held-out trials (mean of the V1 and PM projections). First dimension {med('cca_rP_1')}, second {med('cca_rP_2')}.
**i**, Canonical correlations on held-out trials between groups of {st['n_group']:.0f} V1 and {st['n_group']:.0f} PM neurons of the same
quintile of population coupling (Q1, lowest; Q5, highest), measured within their own area on the training trials. Mean ± s.e.m. over
n = {st['qdim_1_ntest']:.0f} sessions with enough neurons. Q5 versus Q1: first dimension {med('qdim_1_5')} versus {med('qdim_1_1')}
({fmt_p(st['qdim_1_p'])}), second {med('qdim_2_5')} versus {med('qdim_2_1')} ({fmt_p(st['qdim_2_p'])}), fifth {med('qdim_5_5')} versus
{med('qdim_5_1')} ({fmt_p(st['qdim_5_p'])}). With quintiles matched for mean response, the first dimension is {med('q_match_5')} versus
{med('q_match_1')} ({fmt_p(st['q_match_p'])}, n = {st['q_match_ntest']:.0f}).
**j**, First dimension of **i** per quintile, before (black) and after (orange) regressing out P of the other neurons. After removing P:
lowest quintile {med('q_noP_1')}, highest {med('q_noP_5')} ({fmt_p(st['q_noP_p'])}, n = {st['q_noP_ntest']:.0f}). Thin lines, sessions; thick,
mean ± s.e.m.

Data: mouse visual cortex, two-photon calcium imaging (deconvolved activity), {st['n_stim']:.0f} grating directions,
{fmt_n(st['n_trials_min'])}–{fmt_n(st['n_trials_max'])} trials per session; n = {fmt_n(st['n1'])} V1 and {fmt_n(st['n2'])} PM neurons
from {st['n_sessions']:.0f} sessions in {st['n_animals']:.0f} mice. Values are median (interquartile range) or mean ± s.e.m. across
sessions; all tests are two-sided Wilcoxon signed-rank tests across sessions.
"""
legend = re.sub(r'(?<=[ (\n])-(?=\d)', '−', legend)   #typographic minus signs
save_legend(legend, os.path.join(FIGDIR, 'Figure_6_legend.md'))
