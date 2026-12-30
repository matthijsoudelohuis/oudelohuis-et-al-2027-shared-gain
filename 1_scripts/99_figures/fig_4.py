"""
Publication Figure 4: shared gain passed through a nonlinear transfer function explains tuning-dependent noise
correlations (mouse V1, dataset A_2).
Composes the panel PDFs made by 05k_schematic_NC_TF (a), 05a_NC_tuning_dependence (b, c),
05d_ana_NC_perstim_prediction (d-g) and 05e_NC_crosssession (h) at native print size; to update a panel, re-run that
script, then this one. Supporting panels are in Fig S4.
"""

#%%
import os
from sharedgain.figlib import compose_pdf_panels, load_legend_stats, save_legend, fmt_p, fmt_n, fmt_pct
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_05k = pipeline_dir('05k_schematic_NC_TF', 'out')
dir_05a = pipeline_dir('05a_NC_tuning_dependence', 'out')
dir_05d = pipeline_dir('05d_ana_NC_perstim_prediction', 'out')
dir_05e = pipeline_dir('05e_NC_crosssession', 'out')

rows = [
    [('a', os.path.join(dir_05k, 'Schematic_TFslope_product.pdf')),
     ('b', os.path.join(dir_05a, 'NC_deltaOri_tuned_coupled_groups_panel.pdf')),
     ('c', os.path.join(dir_05a, 'NC_map_signalcorr_coupling_V1.pdf'))],
    [('d', os.path.join(dir_05d, 'Hockeystick_data_vs_TF.pdf')),
     ('e', os.path.join(dir_05d, 'Example_pair_cov_vs_TFslope.pdf')),
     ('f', os.path.join(dir_05d, 'NCperstim_prediction_cv.pdf'))],
    [('g', os.path.join(dir_05d, 'NCperstim_withinpair_cv.pdf')),
     ('h', os.path.join(dir_05e, 'NC_deltaOri_crosssession_vs_within.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_4.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend, numbers from the legend_stats.csv of 05a, 05d and 05e:
st  = load_legend_stats(*[os.path.join(d, 'legend_stats.csv') for d in (dir_05a, dir_05d, dir_05e)])['A2_V1']
ms  = lambda key, digits=3: '%.*f ± %.*f' % (digits, st[key + '_mean'], digits, st[key + '_sem'])
legend = f"""
**Figure 4 | Tuning-dependent noise correlations follow from shared population input passed through a nonlinear
transfer function (mouse V1).**

**a**, Model schematic. A shared input fluctuation γ·δP changes the response of each neuron in proportion to the local
slope f′ of its transfer function (TF). Top, TF slope of two neurons across orientations; bottom, product of the two
slopes, which sets their noise covariance, Cov ∝ γᵢγⱼf′ᵢf′ⱼVar(P). Co-tuned neurons (left) are steep for the same
stimuli, orthogonally tuned neurons (right) are not. Grey dashed, a linear TF has a constant slope and predicts no
dependence on tuning.
**b**, Noise correlation versus difference in preferred orientation, for pairs of tuned or untuned (top or bottom
tercile of tuning strength) and coupled or uncoupled (top or bottom tercile of population coupling) neurons. Mean ±
s.e.m. across sessions. Difference between co-tuned (0°) and orthogonal (90°) pairs: tuned, coupled
{ms('tunemod_TC')} ({fmt_p(st['tunemod_TC_p'])}, n = {st['tunemod_TC_n']:.0f} sessions); tuned, uncoupled
{ms('tunemod_TU')} ({fmt_p(st['tunemod_TU_p'])}, n = {st['tunemod_TU_n']:.0f}); untuned, coupled {ms('tunemod_UC')}
({fmt_p(st['tunemod_UC_p'])}, n = {st['tunemod_UC_n']:.0f}); untuned, uncoupled {ms('tunemod_UU')}
({fmt_p(st['tunemod_UU_p'])}, n = {st['tunemod_UU_n']:.0f}). Tuned, coupled versus tuned, uncoupled:
{fmt_p(st['tunemod_TC_vs_TU_p'])}.
**c**, Mean noise correlation per bin of joint population coupling (product of the population couplings of the two
neurons) and signal correlation, for neurons with OSI > {st['map_osi_thr']:.1f} (n = {fmt_n(st['map_n_pairs'])} pairs;
grey, no pairs). Rank regression of noise correlation on both factors, per session: joint coupling
β = {ms('map_beta_jc', 2)} ({fmt_p(st['map_beta_jc_p'])}), signal correlation β = {ms('map_beta_sc', 2)}
({fmt_p(st['map_beta_sc_p'])}).
**d**, Noise correlation (residuals pooled over stimuli) versus signal correlation. Black, data; colours, prediction
from TF fits with a linear or a sigmoid TF, driven by the measured population rate P of trials not used for the fit.
Mean ± s.e.m. across sessions. Rise from uncorrelated (|signal correlation| < 0.1) to similarly tuned pairs (> 0.6):
data {ms('rise_Data')}, sigmoid TF {ms('rise_Sigmoid')}, linear TF {ms('rise_Linear')} (sigmoid versus linear
{fmt_p(st['rise_tf_vs_linear_p'])}, n = {st['rise_n']:.0f} sessions with enough pairs in all bins).
Dashed, ceiling for any TF of P: a free slope on P for each neuron and stimulus, fitted and tested on separate trials;
{ms('rise_ceiling')} (versus sigmoid {fmt_p(st['rise_ceiling_vs_tf_p'])}, versus data
{fmt_p(st['rise_data_vs_ceiling_p'])}). At signal correlations > 0.9: data {ms('top_data')}, sigmoid {ms('top_tf')},
ceiling {ms('top_ceiling')}.
**e**, Example co-tuned pair. Top, noise covariance of the z-scored responses at each grating direction (black) and the
product of the fitted TF slopes, scaled to the data (orange; r = {st['ex_r']:.2f}). Bottom, tuning curves of the two
neurons.
**f**, Cross-validated prediction of the noise covariance of each pair at each stimulus. TF parameters, response means
and Var(P) come from one half of the trials, noise covariance from the other half. Pearson correlation between
prediction and data over pairs × stimuli; dots, sessions; black, mean ± s.e.m. Coupling, γᵢγⱼVar(P); TF slope, f′ᵢf′ⱼ
(both sigmoid TF); response, product of the mean responses; linear TF, additive modulation; coupling × response, purely
multiplicative modulation; coupling × TF slope, full model with a sigmoid TF. Full model {ms('covariance_full', 2)};
versus coupling {ms('covariance_PC', 2)} ({fmt_p(st['covariance_full_vs_PC_p'])}), TF slope {ms('covariance_DT', 2)}
({fmt_p(st['covariance_full_vs_DT_p'])}), response {ms('covariance_resp', 2)} ({fmt_p(st['covariance_full_vs_resp_p'])}),
linear TF {ms('covariance_linear', 2)} ({fmt_p(st['covariance_full_vs_linear_p'])}) and coupling × response
{ms('covariance_coupresp', 2)} ({fmt_p(st['covariance_full_vs_coupresp_p'])}).
**g**, Within-pair test, in which γᵢγⱼ is constant. Correlation across the {st['n_stim']:.0f} stimuli between the
held-out noise covariance of a pair and the product of its TF slopes (orange), the product of its mean responses (green)
or its TF slopes with shuffled stimuli (grey). Left, distribution over pairs with positive input coupling
(n = {fmt_n(st['wp_n_pairs'])}); right, median per session. TF slope {ms('wp_tf', 2)}, shuffled {ms('wp_shuffle', 2)}
({fmt_p(st['wp_tf_vs_shuffle_p'])}), response {ms('wp_resp', 2)} ({fmt_p(st['wp_tf_vs_resp_p'])} versus TF slope).
Partial correlation, TF slope given response: {ms('wp_partial_tf')} ({fmt_p(st['wp_partial_tf_p'])}); response given TF
slope: {ms('wp_partial_resp')} ({fmt_p(st['wp_partial_resp_p'])}).
**h**, Noise correlation versus difference in preferred orientation for tuned neurons of the same session (black) and of
different sessions, which cannot interact (orange). Trials of two sessions were matched by orientation and, within
orientation, by rank of the population rate (of the non-tuned neurons, so that no neuron contributes to its own
sorting); grey, random order within orientation. Rank matching makes P maximally shared, so the orange curve shows what
shared gain can produce. Mean ± s.e.m. across sessions, each averaged over its partner sessions
({st['cross_n_pairs']:.0f} session pairs). Co-tuned − orthogonal: same session {ms('cross_within')}, different sessions
{ms('cross_sorted')} ({fmt_p(st['cross_sorted_p'])}), shuffled {ms('cross_shuffled')} ({fmt_p(st['cross_shuffled_p'])}).

Data: mouse V1, two-photon calcium imaging (deconvolved activity), {st['n_stim']:.0f} grating directions,
{fmt_n(st['n_trials_min'])}–{fmt_n(st['n_trials_max'])} trials per session; n = {fmt_n(st['n_neurons'])} neurons from
{st['n_sessions']:.0f} sessions in {st['n_animals']:.0f} mice. Values are mean ± s.e.m. across sessions; all tests are
two-sided Wilcoxon signed-rank tests across sessions.
"""
save_legend(legend, os.path.join(FIGDIR, 'Figure_4_legend.md'))
