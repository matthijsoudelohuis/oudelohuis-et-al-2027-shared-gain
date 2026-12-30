"""
Publication Figure 8: population rate and sensory coding. Composes the panel PDFs made by
09f_schematic_fisher_information (a-g, model only) , 09g_information_vs_poprate (h-k, mouse V1) and 09h_decoding_vs_poprate
(l-n, mouse V1) at native print size; to update a panel, re-run that script, then this one.
"""

#%%
import os
import re
from sharedgain.figlib import compose_pdf_panels, load_legend_stats, save_legend, fmt_p, fmt_n, fmt_pct
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_09f = pipeline_dir('09f_schematic_fisher_information', 'out')
dir_09g = pipeline_dir('09g_information_vs_poprate', 'out')
dir_09h = pipeline_dir('09h_decoding_vs_poprate', 'out')

rows = [
    [('a', os.path.join(dir_09f, 'Schematic_FI_definition.pdf')),
     ('b', os.path.join(dir_09f, 'Schematic_FI_TFslope.pdf')),
     ('c', os.path.join(dir_09f, 'Schematic_FI_neurontypes.pdf'))],
    [('d', os.path.join(dir_09f, 'Schematic_FI_operatingpoint.pdf')),
     ('e', os.path.join(dir_09f, 'Schematic_FI_pairgeometry.pdf')),
     ('f', os.path.join(dir_09f, 'Schematic_FI_coupling.pdf')),
     ('g', os.path.join(dir_09f, 'Schematic_FI_population.pdf'))],
    [('h', os.path.join(dir_09g, 'Info_vs_poprate_coupling_A2_V1.pdf')),
     ('i', os.path.join(dir_09g, 'Info_gain_vs_coupling_A2_V1.pdf')),
     ('j', os.path.join(dir_09g, 'Info_slope_vs_noise_A2_V1.pdf')),
     ('k', os.path.join(dir_09g, 'Info_vs_poprate_negative_A2_V1.pdf'))],
    [('l', os.path.join(dir_09h, 'Decoding_vs_poprate_A2_V1.pdf')),
     ('m', os.path.join(dir_09h, 'Decoding_gain_shuffle_A2_V1.pdf')),
     ('n', os.path.join(dir_09h, 'Decoding_gain_vs_coupling_A2_V1.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_8.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=1, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend, numbers from the legend_stats.csv of 09f, 09g and 09h:
stats = load_legend_stats(*[os.path.join(x, 'legend_stats.csv') for x in (dir_09f, dir_09g)])
a, b, c, f, g = [stats['panel_' + k] for k in 'abcfg']
st = stats['A2_V1']
sd = load_legend_stats(os.path.join(dir_09h, 'legend_stats.csv'))['A2_V1']     #separate: same tag as 09g
pp = lambda key: '%.1f ± %.1f' % (100 * sd[key + '_mean'], 100 * sd[key + '_sem'])   #percentage points
assert all(sd['full_shuffle_effect_bin%d_mean' % b] > 0 for b in range(1, 6))     #statement in panel l
ms = lambda key: '%.2f ± %.2f' % (st[key + '_mean'], st[key + '_sem'])
legend = f"""
**Figure 8 | Population rate changes sensory information by moving neurons along their nonlinear transfer function,
and most in strongly coupled neurons.**

**a**–**g**, Model. **a**, Fisher information of one neuron about orientation. Top, tuning curve (shading, ± s.d. of the response) with two pairs
of stimuli 12° apart, on the flank (orange) and around the peak (grey); right, response distributions for each pair
(solid and dashed). The flank pair can be told apart (d′ = {a['dprime_flank']:.1f}), the peak pair cannot
(d′ = {a['dprime_peak']:.1f}). Bottom, Fisher information, the squared slope of the tuning curve divided by the response
variance.
**b**, The slope of the tuning curve is the slope of the tuned input s′(θ) times the local slope f′(u) of the transfer
function (TF). The population rate P adds γΔP to the input and moves the neuron to a steeper part of the TF, where the same
step in tuned input (bars on the horizontal axis) gives a larger step in response (bars on the vertical axis;
{b['step_ratio']:.1f} times larger in this example).
**c**, Tuning curves (top) and Fisher information (bottom) at low and high P (z-score −1 and 1) for four model neurons that
differ only in coupling γ and baseline input. Shading, information gained (orange) or lost (blue) at high P; numbers, ratio of
the information summed over orientations. In the saturating neuron the information falls and its peak moves outward, from
{c['Saturating_chorister_peak_lo']:.0f}° to {c['Saturating_chorister_peak_hi']:.0f}° from the preferred orientation.
**d**, Information per unit of squared input slope, f′(u)²/f(u), along the TF (black; grey, TF). It is largest where the response is
{fmt_pct(stats['model']['f_opt'], 0)} of its maximum (dotted), below the steepest point of the TF. Arrows, shift from low to
high P for the four types of neuron in **c**.
**e**, Mean responses of two choristers to two nearby stimuli (θ₁, θ₂) while P increases (arrows); ellipses, private noise
(0.5 s.d.) at three levels of P. For neurons with the stimuli on opposite flanks of their tuning curves (left), P moves the
responses along a different direction than the stimulus, and the two stimuli move apart as P increases. For neurons with the stimuli
on the same flank (right), a change in P resembles a change in stimulus.
**f**, Information per neuron versus P, relative to P = 0, for model neurons with strong (γ > 0.6), weak (|γ| < 0.2) and
negative (γ < −0.2) coupling.
**g**, Information in the whole population (linear Fisher information) versus the mean level of P, relative to the black curve at
P = 0. At each level, a higher P moves all neurons along their TF, which changes their tuning slopes; this happens in all three
curves. They differ only in the trial-to-trial noise around that level. Black, private noise only (P is the same on every trial of a level); orange,
P also fluctuates from trial to trial (s.d. {g['sd_P']:.1f}), which adds variance that is correlated between neurons; grey, the same
variance, with the correlations removed by shuffling trials within each level. The increase with P is similar in all three (highest versus
lowest level: {g['boost_fixed']:.2f}, {g['boost_correlated']:.2f} and {g['boost_shuffled']:.2f} times), so it comes from the TF
slope and not from the correlations. The correlated fluctuations cost {fmt_pct(g['loss_correlated'])} of the information,
because the effects of P on neurons with opposite tuning slopes cancel; without correlations the same variance acts as extra private noise
and costs {fmt_pct(g['loss_shuffled'])}. Dotted, information at P = 0 with private noise only. The vertical axis does not start at zero.
**h**, Mouse V1: information per neuron about grating direction (d′² between neighbouring directions, {st['step']:.1f}° apart,
corrected for the number of trials) versus P, per quintile of population coupling, relative to the mean over P. The noise is the
response variance measured in the same bin of P. Mean ± s.e.m. across sessions; dashed, P shuffled within direction. P was
measured in one half of the neurons and information in the other half. Over all neurons, information in the highest bin is
{st['ratio_all_median']:.1f} ({st['ratio_all_q1']:.1f}–{st['ratio_all_q3']:.1f}) times that in the lowest bin (median and
interquartile range; higher in {st['ratio_all_n_up']:.0f} of {st['n_sessions']:.0f} sessions, {fmt_p(st['ratio_all_p'])}; P shuffled,
{st['shuffleP_ratio']:.2f}, {fmt_p(st['shuffleP_p'])}).
**i**, Information gain (highest minus lowest bin of P, relative to the mean over P) per coupling quintile, with quintiles matched
for number of neurons and mean response. Grey, sessions; black, mean ± s.e.m. Lowest quintile {ms('qm1')} ({fmt_p(st['qm1_p'])}
versus 0), highest {ms('qm5')} ({fmt_p(st['qm5_p'])}); highest versus lowest {fmt_p(st['qm_5v1_p'])}, n = {st['qm_n']:.0f} sessions
with enough neurons.
**j**, Ratio between the highest and the lowest bin of P of the squared response difference between neighbouring directions (orange) and
of the response variance (grey), each normalised per neuron by its variance averaged over P; geometric mean ± s.e.m. across sessions. Both increase with
coupling. The squared slope increases more than the variance in {sum(st['sigvar%d_p' % q] < 0.05 for q in range(1, 6))} of 5 quintiles
(quintiles 1–5: {', '.join(fmt_p(st['sigvar%d_p' % q]) for q in range(1, 6))}).
**k**, Information versus P for negatively coupled neurons (negative correlation with P in both halves of the trials;
{fmt_pct(st['neg_frac'])} of neurons). Mean ± s.e.m. over neurons. As predicted, information is lower in the highest than in the lowest bin of P
({st['neg_high']:.3f} ± {st['neg_high_sem']:.3f} versus {st['neg_low']:.3f} ± {st['neg_low_sem']:.3f}; {fmt_p(st['neg_p_neurons'])}, Wilcoxon
signed-rank test over n = {st['neg_n']:.0f} neurons from {st['neg_nses_all']:.0f} sessions).
**l**, Decoding of grating orientation (cross-validated linear classifier; chance {fmt_pct(sd['chance'])}) from
{sd['ndec']:.0f} randomly drawn neurons versus P, measured in the neurons that were not decoded. The classifier was trained and
tested within each bin of P. Black, data; orange, trials shuffled within direction and bin of P, separately for each neuron, which removes
noise correlations but keeps tuning and variance; grey, trials assigned to bins of P at random. Mean ± s.e.m. across sessions. Shuffling trials
increases accuracy slightly in every bin (mean {pp('full_shuffle_effect')} percentage points, {fmt_p(sd['full_shuffle_effect_p'])}), whereas the model in
**g**, in which coupling is independent of tuning, predicts a small decrease. The vertical axis does not start at zero.
**m**, Decoding gain, accuracy in the highest minus the lowest bin of P. Grey, sessions; colours, mean ± s.e.m. Data {pp('full_data_gain')}
percentage points ({fmt_p(sd['full_data_gain_p'])}, {sd['full_data_gain_n_up']:.0f} of {sd['full_data_gain_n']:.0f} sessions), trials shuffled
{pp('full_shuffled_gain')} (difference {pp('full_gain_shuffled_minus_data')}, {fmt_p(sd['full_gain_shuffled_minus_data_p'])}), P shuffled
{pp('full_shuffleP_gain')} ({fmt_p(sd['full_shuffleP_gain_p'])}). The gain therefore does not need noise correlations.
**n**, Decoding gain for populations of {sd['ndec']:.0f} neurons from one quintile of population coupling, matched for mean response. Grey, sessions
(data); black and orange, mean ± s.e.m. of data and shuffled trials. Lowest quintile {pp('full_coup_data_q1')} ({fmt_p(sd['full_coup_data_q1_p'])} versus 0),
highest {pp('full_coup_data_q5')} ({fmt_p(sd['full_coup_data_q5_p'])}); highest versus lowest {fmt_p(sd['full_coup_data_5v1_p'])},
n = {sd['full_coup_nses']:.0f} sessions with enough neurons.

Model: input u = s(θ) + γP + b, sigmoid TF, response variance equal to the mean. In **f** and **g**, mean of
{g['npop']:.0f} simulated populations of {g['N']:.0f} neurons with evenly distributed preferred orientations and with coupling and
baseline input drawn independently of tuning.

Data (**h**–**n**): mouse V1, two-photon calcium imaging (deconvolved activity), {st['n_stim']:.0f} grating directions,
{fmt_n(st['n_trials_min'])}–{fmt_n(st['n_trials_max'])} trials per session, {st['n_Pbins']:.0f} quantile bins of P within direction
({st['trials_bin_min']:.0f}–{st['trials_bin_max']:.0f} trials per direction and bin); n = {fmt_n(st['n_neurons'])} neurons from
{st['n_sessions']:.0f} sessions in {st['n_animals']:.0f} mice (**l**, **m**: {sd['n_sessions']:.0f} sessions in {sd['n_animals']:.0f} mice with enough neurons;
mean over {sd['nrep']:.0f} random populations per session). All tests are two-sided Wilcoxon signed-rank tests, across sessions in **h**–**j** and **l**–**n** and across neurons in **k**.
"""
legend = re.sub(r'(?<=[ (\n])-(?=\d)', '−', legend)   #typographic minus signs
save_legend(legend, os.path.join(FIGDIR, 'Figure_8_legend.md'))
