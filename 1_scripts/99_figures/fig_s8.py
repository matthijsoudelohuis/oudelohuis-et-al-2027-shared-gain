"""
Publication Figure S8: single-neuron information versus population rate in macaque V1 (dataset D), same analysis as Fig 8h-j.
Composes the panel PDFs made by 09g_information_vs_poprate at native print size; to update a panel, re-run that script,
then this one.
"""

#%%
import os
import re
from sharedgain.figlib import compose_pdf_panels, load_legend_stats, save_legend, fmt_p, fmt_n
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_09g = pipeline_dir('09g_information_vs_poprate', 'out')

rows = [
    [('a', os.path.join(dir_09g, 'Info_vs_poprate_coupling_D.pdf')),
     ('b', os.path.join(dir_09g, 'Info_gain_units_vs_coupling_D.pdf')),
     ('c', os.path.join(dir_09g, 'Info_slope_vs_noise_D.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S8.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=1, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend, numbers from the legend_stats.csv of 09g:
st = load_legend_stats(os.path.join(dir_09g, 'legend_stats.csv'))['D']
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

Data: macaque V1, spike counts from electrode arrays, {st['n_stim']:.0f} grating directions, {fmt_n(st['n_trials_min'])} trials per session,
{st['n_Pbins']:.0f} quantile bins of P within direction ({st['trials_bin_min']:.0f} trials per direction and bin); n = {fmt_n(st['n_neurons'])}
units from {st['n_sessions']:.0f} sessions in {st['n_animals']:.0f} monkeys. With {st['n_sessions']:.0f} sessions, tests are over units
(two-sided Wilcoxon signed-rank tests and Spearman correlation). No unit was negatively coupled in both halves of the trials.
"""
assert st['neg_n'] == 0     #last sentence of the legend
legend = re.sub(r'(?<=[ (\n])-(?=\d)', '−', legend)   #typographic minus signs
save_legend(legend, os.path.join(FIGDIR, 'Figure_S8_legend.md'))
