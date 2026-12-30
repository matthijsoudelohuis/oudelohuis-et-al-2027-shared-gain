"""
Supplementary Figure S4, supports Figure 4: example pairs, all transfer-function families, controls.
Composes the panel PDFs made by 05d_ana_NC_perstim_prediction (a-g), 05e_NC_crosssession (h) and
07b_ana_NC_interarea (i) at native print size; to update a panel, re-run that script, then this one.
"""

#%%
import os
from sharedgain.figlib import compose_pdf_panels, load_legend_stats, save_legend, fmt_p, fmt_n, fmt_pct
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_05d = pipeline_dir('05d_ana_NC_perstim_prediction', 'out')
dir_05e = pipeline_dir('05e_NC_crosssession', 'out')
dir_07b = pipeline_dir('07b_ana_NC_interarea', 'out')

rows = [
    [('a', os.path.join(dir_05d, 'Example_pair_cotuned.pdf')),
     ('b', os.path.join(dir_05d, 'Hockeystick_all_TFs.pdf'))],
    [('c', os.path.join(dir_05d, 'Example_pair_orthogonal.pdf')),
     ('d', os.path.join(dir_05d, 'NCperstim_observed_vs_predicted_cv.pdf'))],
    [('e', os.path.join(dir_05d, 'NCprofile_gOSI_vs_SCxJC.pdf')),
     ('f', os.path.join(dir_05d, 'NCperstim_prediction_cv_allTF.pdf'))],
    [('g', os.path.join(dir_05d, 'NC_by_couplingsign_cv.pdf')),
     ('h', os.path.join(dir_05e, 'NC_crosssession_tuningmod_perpair.pdf')),
     ('i', os.path.join(dir_07b, 'NearFar_deltaRF_GR_V1V1.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S4.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=1, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend, numbers from the legend_stats.csv of 05d, 05e and 07b:
stats = load_legend_stats(*[os.path.join(d, 'legend_stats.csv') for d in (dir_05d, dir_05e, dir_07b)])
st, rf = stats['A2_V1'], stats['A3_V1V1']
ms  = lambda key, digits=3: '%.*f ± %.*f' % (digits, st[key + '_mean'], digits, st[key + '_sem'])
tfs = ['Linear', 'ReLU', 'Softplus', 'Exp', 'Power-law', 'Sigmoid']
legend = f"""
**Figure S4 | Noise correlations in example pairs, predictions of all transfer-function families, and controls (supports
Fig. 4; mouse V1).**

**a**, Example co-tuned pair (same pair as Fig. 4e). Left, tuning curves (mean ± s.e.m. across trials); middle, residual
responses of the two neurons (one dot per trial, coloured by orientation); right, per-stimulus noise correlation at
each grating direction, same colours (mean {st['ex_nc_co']:.2f}).
**b**, Noise correlation versus signal correlation in the data (black) and as predicted by each transfer-function (TF)
family, as in Fig. 4d. Mean across sessions. Rise from uncorrelated to similarly tuned pairs: data {ms('rise_Data')};
{'; '.join('%s %s' % (n, ms('rise_' + n)) for n in tfs)}.
**c**, As **a**, for a pair with orthogonal preferred orientations (mean noise correlation {st['ex_nc_orth']:.2f}). Pairs
in **a** and **c** were taken at a fixed percentile among well-tuned, coupled pairs, not as the best examples.
**d**, Observed versus predicted per-stimulus noise correlation in held-out trials, in 20 quantile bins of the
prediction. Dashed, identity. The highest bins of the linear TF fall outside the axis.
**e**, Orientation tuning of the per-stimulus noise correlation of a pair. Left, global orientation selectivity index
(gOSI) of the noise-correlation profile across directions (negative values set to 0) versus the product of signal
correlation and joint population coupling (quantile bins; up to {fmt_n(st['gosi_n_pairs'])} random pairs per session).
Black, data; grey, same profiles with shuffled directions, the gOSI expected from noise. Mean ± s.e.m. across sessions.
gOSI above shuffle: {ms('gosi_ex_high')} in the highest bin, {ms('gosi_ex_mid')} around zero
({fmt_p(st['gosi_high_vs_mid_p'])}) and {ms('gosi_ex_low')} in the lowest bin ({fmt_p(st['gosi_high_vs_low_p'])}). Right,
Spearman correlation over pairs between gOSI above shuffle and signal correlation ({ms('gosi_rho_sc', 2)},
{fmt_p(st['gosi_rho_sc_p'])}), joint coupling ({ms('gosi_rho_jc', 2)}, {fmt_p(st['gosi_rho_jc_p'])}) and their product
({ms('gosi_rho_scjc', 2)}, {fmt_p(st['gosi_rho_scjc_p'])}). Dots, sessions. In a joint regression, the product adds to the
two factors (standardized β = {ms('gosi_beta_scjc')}, {fmt_p(st['gosi_beta_scjc_p'])}).
**f**, Cross-validated prediction of per-stimulus noise covariance (left) and noise correlation (right) from coupling
(γᵢγⱼ), TF slope (f′ᵢf′ⱼ) or both, per TF family. Dotted, product of the mean responses; dashed, coupling × response
(purely multiplicative modulation). Mean ± s.e.m. across sessions. TF family with the highest held-out R², % of neurons:
{'; '.join('%s %s' % (n, fmt_pct(st['best_' + n])) for n in tfs)}.
**g**, Noise correlation by the sign of the input couplings γ of the two neurons, estimated on the other half of the
trials. Since f′ ≥ 0, the model predicts negative noise correlations only for couplings of opposite sign. Dots, sessions;
black, mean ± s.e.m. Both positive {ms('sign_pp')} ({fmt_p(st['sign_pp_p'])}); opposite {ms('sign_pm')}
({fmt_p(st['sign_pm_p'])}); both negative {ms('sign_mm')} ({fmt_p(st['sign_mm_p'])}, n = {st['sign_mm_n']:.0f}
sessions with ≥ 30 pairs). {fmt_pct(st['frac_neg_gamma'])} of
neurons have γ < 0.
**h**, Co-tuned minus orthogonal noise correlation between neurons of different sessions, for each of the
{st['cross_n_pairs']:.0f} session pairs (lines), with trials matched by population rate or shuffled within orientation;
positive in {st['cross_npairs_positive']:.0f} of {st['cross_n_pairs']:.0f} pairs. Coloured, mean ± s.e.m.
(n = {st['cross_n_sessions']:.0f} sessions; {fmt_p(st['cross_sorted_vs_shuffled_p'])}).
**i**, Difference in noise correlation between V1 pairs with nearby (< 20°) and distant (30–50°) receptive fields, versus
difference in preferred orientation. Grey, sessions; black, mean ± s.e.m. Co-tuned pairs {rf['nearfar_0_mean']:.4f} ±
{rf['nearfar_0_sem']:.4f} ({fmt_p(rf['nearfar_0_p'])}), orthogonal pairs {rf['nearfar_90_mean']:.4f} ±
{rf['nearfar_90_sem']:.4f} ({fmt_p(rf['nearfar_90_p'])}); n = {rf['nearfar_0_n']:.0f} sessions.

Data: as in Fig. 4 (n = {fmt_n(st['n_neurons'])} neurons, {st['n_sessions']:.0f} sessions, {st['n_animals']:.0f} mice).
Values are mean ± s.e.m. across sessions; all tests are two-sided Wilcoxon signed-rank tests across sessions.
"""
save_legend(legend, os.path.join(FIGDIR, 'Figure_S4_legend.md'))
