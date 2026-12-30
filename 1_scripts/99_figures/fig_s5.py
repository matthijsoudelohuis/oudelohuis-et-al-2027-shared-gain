"""
Supplementary Figure S5, supports Figure 5: conditions for the cone (mouse V1) and other animals. Macaque: Figs 7, S7.
Composes the panel PDFs made by 06b_cone_requirements (a-d, f) and 06g_ana_cone_geometry (e, computed in 06f)
at native print size; to update a panel, re-run that script, then this one.
"""

#%%
import os
import re
from sharedgain.figlib import compose_pdf_panels, load_legend_stats, save_legend, fmt_p, fmt_n, fmt_pct
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_06b = pipeline_dir('06b_cone_requirements', 'out')
dir_06g = pipeline_dir('06g_ana_cone_geometry', 'out')

rows = [
    [('a', os.path.join(dir_06b, 'Cone_tuned_untuned.pdf')),
     ('b', os.path.join(dir_06b, 'Cone_coupled_uncoupled.pdf'))],
    [('c', os.path.join(dir_06b, 'Cone_high_low_Pvariance.pdf')),
     ('d', os.path.join(dir_06b, 'Cone_stationary.pdf')),
     ('e', os.path.join(dir_06g, 'ConeConditions_A2_V1.pdf'))],
    [('f', os.path.join(dir_06b, 'Cone_other_animals.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S5.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=1, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend, numbers from the legend_stats.csv of 06b and 06g:
stats = load_legend_stats(*[os.path.join(d, 'legend_stats.csv') for d in (dir_06b, dir_06g)])
ex, an, st = [stats[k] for k in ('A1_example', 'A2_animals', 'A2_V1')]
med = lambda key: '%.2f (%.2f to %.2f)' % (st[key + '_median'], st[key + '_q1'], st[key + '_q3'])
legend = f"""
**Figure S5 | The cone requires tuned neurons, population coupling and population-rate fluctuations, and is also present in
other mice.**

**a**–**d**, First three principal components of single-trial responses in the example session of Fig. 5b, for subsets of
neurons or trials. Clouds are rotated so that the population-rate axis is vertical; paired clouds share their scale. One dot
per trial; hue, orientation.
**a**, Tuned and untuned neurons (top and bottom tercile of gOSI; {fmt_n(ex['n_tuning'])} neurons each).
**b**, Strongly and weakly coupled neurons (top and bottom quintile of population coupling; {fmt_n(ex['n_coupling'])} neurons
each).
**c**, Outer and central 50% of the trials of each stimulus, ranked by population rate P ({fmt_n(ex['n_trials_central'])}
trials each, {fmt_n(ex['n_tuned'])} tuned neurons).
**d**, Stationary trials only (running speed < {ex['thr_still']:.1f} cm/s; {fmt_n(ex['n_trials_still'])} trials).
**e**, Growth of the orientation ring from the lowest to the highest quintile of P, for the subsets in **a**–**d** in all
sessions, relative to all neurons and trials (dashed line). Dots, sessions; bars, medians. Tuned {med('cond_Tuned')},
untuned {med('cond_Untuned')} ({fmt_p(st['cond_Tuned_vs_Untuned_p'])}); coupled {med('cond_Coupled')}, uncoupled
{med('cond_Uncoupled')} ({fmt_p(st['cond_Coupled_vs_Uncoupled_p'])}); high P variance {med('cond_HighPvariance')}, low P
variance {med('cond_LowPvariance')} ({fmt_p(st['cond_HighPvariance_vs_LowPvariance_p'])}); stationary
{med('cond_Stationary')} ({fmt_p(st['cond_Stationary_p0'])} versus 0).
**f**, Cones of four other mice (largest session of each; {fmt_n(an['n_neurons_2'])}, {fmt_n(an['n_neurons_3'])},
{fmt_n(an['n_neurons_4'])} and {fmt_n(an['n_neurons_5'])} tuned neurons).

Data: mouse V1, two-photon calcium imaging (deconvolved activity); **e**, n = {fmt_n(st['n_neurons'])} neurons from
{st['n_sessions']:.0f} sessions in {st['n_animals']:.0f} mice, values are median (interquartile range), two-sided Wilcoxon signed-rank tests
across sessions.
"""
legend = re.sub(r'(?<=[ (\n])-(?=\d)', '−', legend)   #typographic minus signs
save_legend(legend, os.path.join(FIGDIR, 'Figure_S5_legend.md'))
