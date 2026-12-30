"""
Publication Figure S8: information and decoding versus population rate in macaque V1 (dataset D), same analysis as Fig 8h-m.
Composes the panel PDFs made by 09g_information_vs_poprate (a-c) and 09h_decoding_vs_poprate (d, e) at native print size; to update a panel, re-run that script,
then this one.
"""

#%%
import os
import re
from sharedgain.figlib import compose_pdf_panels, load_legend_stats, save_legend, fmt_p, fmt_n
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_09g = pipeline_dir('09g_information_vs_poprate', 'out')
dir_09h = pipeline_dir('09h_decoding_vs_poprate', 'out')

rows = [
    [('a', os.path.join(dir_09g, 'Info_vs_poprate_coupling_D.pdf')),
     ('b', os.path.join(dir_09g, 'Info_gain_units_vs_coupling_D.pdf')),
     ('c', os.path.join(dir_09g, 'Info_slope_vs_noise_D.pdf'))],
    [('d', os.path.join(dir_09h, 'Decoding_vs_poprate_D.pdf')),
     ('e', os.path.join(dir_09h, 'Decoding_gain_shuffle_D.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S8.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=1, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend, numbers from the legend_stats.csv of 09g and 09h:
st = load_legend_stats(os.path.join(dir_09g, 'legend_stats.csv'))['D']
sd = load_legend_stats(os.path.join(dir_09h, 'legend_stats.csv'))['D']
pp = lambda key: '%.1f ± %.1f' % (100 * sd[key + '_mean'], 100 * sd[key + '_sem'])   #percentage points
qs = range(1, 6)
legend = f"""
**Figure S8 | In macaque V1, information also increases with population rate, but not more in strongly coupled units.**

**a**, Information per unit about grating direction (d′² between neighbouring directions, {st['step']:.0f}° apart, corrected for the
number of trials) versus population rate P, per quintile of population coupling, relative to the mean over P. Same analysis as
Fig. 8h: P was measured in one half of the units and information in the other half, with the response variance measured in
the same bin of P. Mean ± s.e.m. across sessions; dashed, P shuffled within direction. Over all units, information in the
highest bin is {st['ratio_all_median']:.1f} times that in the lowest bin (median; higher in {st['ratio_all_n_up']:.0f} of
{st['n_sessions']:.0f} sessions; P shuffled, {st['shuffleP_ratio']:.2f}).
**b**, Information gain (d′² in the highest minus the lowest bin of P) per coupling quintile (within session), mean ± s.e.m. over units.
The gain is above zero over all units ({fmt_p(st['unit_dI_p'])}) and does not depend on coupling (Spearman
ρ = {st['unit_dI_pc_rho']:.2f}, {fmt_p(st['unit_dI_pc_p'])}). Quintiles 1–5: {', '.join(fmt_p(st['unit_dI%d_p' % q]) for q in qs)}.
**c**, Ratio between the highest and the lowest bin of P of the squared response difference between neighbouring directions (orange)
and of the response variance (grey), as in Fig. 8j; geometric mean ± s.e.m. across sessions. Median ratio in quintiles 1–5:
squared slope {', '.join('%.1f' % st['sig%d_ratio' % q] for q in qs)}; variance
{', '.join('%.1f' % st['var%d_ratio' % q] for q in qs)}.
**d**, Decoding of grating orientation (chance {100 * sd['chance']:.1f}%) from {sd['ndec']:.0f} randomly drawn units versus P, for the data, for trials
shuffled within direction and bin of P (no noise correlations) and for trials assigned to bins of P at random, as in Fig. 8l. The
vertical axis does not start at zero.
**e**, Decoding gain, highest minus lowest bin of P, as in Fig. 8m: data {pp('full_data_gain')} percentage points
({sd['full_data_gain_n_up']:.0f} of {sd['full_data_gain_n']:.0f} sessions), trials shuffled {pp('full_shuffled_gain')}, P shuffled
{pp('full_shuffleP_gain')}. In **d** and **e**, mean ± s.e.m. across sessions, not tested (n = {sd['n_sessions']:.0f}).

Data: macaque V1, spike counts from electrode arrays, {st['n_stim']:.0f} grating directions, {fmt_n(st['n_trials_min'])} trials per session,
{st['n_Pbins']:.0f} quantile bins of P within direction ({st['trials_bin_min']:.0f} trials per direction and bin); n = {fmt_n(st['n_neurons'])}
units from {st['n_sessions']:.0f} sessions in {st['n_animals']:.0f} monkeys. With {st['n_sessions']:.0f} sessions, tests in **b** are over units
(two-sided Wilcoxon signed-rank tests and Spearman correlation). No unit was negatively coupled in both halves of the trials.
"""
assert st['neg_n'] == 0     #last sentence of the legend
legend = re.sub(r'(?<=[ (\n])-(?=\d)', '−', legend)   #typographic minus signs
save_legend(legend, os.path.join(FIGDIR, 'Figure_S8_legend.md'))
