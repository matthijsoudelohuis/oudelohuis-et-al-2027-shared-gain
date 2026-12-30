"""
Publication Figure 5: population rate scales the orientation manifold into a curved cone (mouse V1, dataset A_2).
Composes the panel PDFs made by 06h_schematic_cone_shapes (a), 06a_example_cone (b, c, f) and 06g_ana_cone_geometry (d, e, g-i,
computed in 06f) at native print size; to update a panel, re-run that script, then this one. Supporting panels are in
Fig S5.
"""

#%%
import os
import re
from sharedgain.figlib import compose_pdf_panels, load_legend_stats, save_legend, fmt_p, fmt_n, fmt_pct
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_06h = pipeline_dir('06h_schematic_cone_shapes', 'out')
dir_06a = pipeline_dir('06a_example_cone', 'out')
dir_06g = pipeline_dir('06g_ana_cone_geometry', 'out')

rows = [
    [('a', os.path.join(dir_06h, 'Schematic_cone_shapes.pdf')),
     ('b', os.path.join(dir_06a, 'Example_Cone_3D_V1_LPE12223_2024_06_10.pdf')),
     ('c', os.path.join(dir_06a, 'Example_Cone_topview_LPE12223_2024_06_10.pdf'))],
    [('d', os.path.join(dir_06g, 'RingSize_vs_poprate_A2_V1.pdf')),
     ('e', os.path.join(dir_06g, 'RingGrowth_vs_coupling_A2_V1.pdf')),
     ('f', os.path.join(dir_06a, 'Example_Cone_arm_LPE12223_2024_06_10.pdf'))],
    [('g', os.path.join(dir_06g, 'ConeSlice_example_A2_V1.pdf')),
     ('h', os.path.join(dir_06g, 'ConeCurvature_models_A2_V1.pdf')),
     ('i', os.path.join(dir_06g, 'ConeError_models_A2_V1.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_5.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=1, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))

#%% Figure legend, numbers from the legend_stats.csv of 06a and 06g:
stats = load_legend_stats(*[os.path.join(d, 'legend_stats.csv') for d in (dir_06a, dir_06g)])
ex, st = stats['A1_example'], stats['A2_V1']
med = lambda key, digits=2: '%.*f (%.*f to %.*f)' % (digits, st[key + '_median'], digits, st[key + '_q1'], digits, st[key + '_q3'])
ms = lambda key, digits=2: '%.*f ± %.*f' % (digits, st[key + '_mean'], digits, st[key + '_sem'])
neg = lambda key: '%d of %d' % (st[key + '_n_neg'], st[key + '_n'])
legend = f"""
**Figure 5 | Population rate scales the orientation manifold into a cone whose curvature rules out purely affine gain
(mouse V1).**

**a**, Schematic of the path of the orientation ring as the population rate P increases (dark to light rings; thin lines,
orientations). Additive modulation through a linear transfer function (TF) moves the ring at constant size (cylinder),
multiplicative gain scales it in proportion to its position (straight cone), and additive input through a saturating TF
gives a ring that grows less at high P (bullet).
**b**, Example session: first three principal components of the single-trial responses of {fmt_n(ex['n_neurons'])} tuned V1
neurons ({fmt_n(ex['n_trials'])} trials, one dot each; {fmt_pct(ex['ev_3pcs'], 0)} of the variance). Hue, orientation; larger
and darker dots, higher P; black line, population-rate axis.
**c**, The cone in **b** seen along the population-rate axis (cross), projected on the plane orthogonal to that axis. Each ring
connects the mean responses to the eight orientations in one of {ex['n_bins']:.0f} quantile bins of P (dark to light, low to high);
thin lines, path of each orientation with increasing P.
**d**, Size of the orientation ring versus P (z-scored per session; mean P of the trials in each of {st['n_Pbins']:.0f} quantile
bins within stimulus), measured without dimensionality reduction as the
projection of the stimulus means in each bin on a template ring from separate trials (mean over bins = 1). Trials were
sorted by P of one half of the neurons and the ring was measured in the other half, so that private noise cannot produce
the effect. Grey, sessions; black, mean ± s.e.m. of both axes; dashed,
P shuffled within stimulus. Ratio of the highest to the lowest bin: median
{med('ratio_Data', 1)} ({fmt_p(st['ratio_p'])}).
**e**, Ring growth (highest minus lowest quintile of P, relative to the mean ring size) per quintile of population coupling,
with quintiles matched for number of neurons and mean response. Lowest quintile {ms('coup_q1')}, highest {ms('coup_q5')}
({fmt_p(st['coup_p'])}, n = {st['coup_n']:.0f} sessions with enough neurons).
**f**, One arm of the cone in the same session: all {ex['arm_n_trials']:.0f} trials of the {ex['arm_dir']:.0f}° grating (dots),
projected on the population-rate axis and on the orientation axis (mean response to this grating in the other half of the
trials, orthogonal to the population-rate axis); each divided by its mean. {fmt_n(ex['arm_n_neurons'])} neurons with
gOSI > 0.5, responses not z-scored. Dashed, linear fit (cross-validated R² = {ex['arm_r2_lin']:.2f}); solid, saturating
exponential (R² = {ex['arm_r2_sat']:.2f}). The saturating fit is better in {ex['arm_n_better']:.0f} of {ex['arm_n_dirs']:.0f}
grating directions of this session.
**g**, Slice through the cone of the session in **b**, averaged over orientations: ring size versus position along the population-rate axis (mean
z-scored response), per bin of P. Black, data; colours, held-out predictions of models fitted to each neuron on the other
half of the trials and driven by the measured P. Any model that is linear in P (linear TF, affine) gives a straight line.
**h**, Curvature of the slice (quadratic coefficient; 0, straight; negative, bullet) in the data and in each model. Dots,
sessions; bars, medians; triangle, session outside the axis. Data {med('curv_Data')}, negative in {neg('curv_Data')}
sessions ({fmt_p(st['curv_Data_p'])}); affine {med('curv_Affine')} ({fmt_p(st['curv_Data_vs_Affine_p'])} versus data);
sigmoid TF {med('curv_Sigmoid')}, negative in {neg('curv_Sigmoid')} ({fmt_p(st['curv_Sigmoid_p'])}), but smaller than in
the data ({fmt_p(st['curv_Data_vs_Sigmoid_p'])}). The curvature arises at high P: without the top decile it is
{med('curvlow_Data')} in the data ({fmt_p(st['curvlow_Data_p'])}).
**i**, Held-out error of the predicted ring size (root mean squared error over bins of P). Linear TF
{med('err_Linear')}, multiplicative {med('err_Multiplicative')}, affine {med('err_Affine')}, softplus TF
{med('err_Softplus')}, sigmoid TF {med('err_Sigmoid')}. The sigmoid TF is better than the linear TF
({fmt_p(st['err_Sigmoid_vs_Linear_p'])}) but worse than the affine model ({fmt_p(st['err_Sigmoid_vs_Affine_p'])}), because
it overestimates the ring at low P. Triangles, one session with {st['diverging_n_neurons']:.0f} neurons in which the
softplus and sigmoid predictions diverge.

Data: mouse V1, two-photon calcium imaging (deconvolved activity), {st['n_stim']:.0f} grating directions,
{fmt_n(st['n_trials_min'])}–{fmt_n(st['n_trials_max'])} trials per session; n = {fmt_n(st['n_neurons'])} neurons from
{st['n_sessions']:.0f} sessions in {st['n_animals']:.0f} mice. Values are median (interquartile range) or mean ± s.e.m. across
sessions; all tests are two-sided Wilcoxon signed-rank tests across sessions. Macaque spiking data: Figs. 7e–g and S7j, k.
"""
legend = re.sub(r'(?<=[ (\n])-(?=\d)', '−', legend)   #typographic minus signs
save_legend(legend, os.path.join(FIGDIR, 'Figure_5_legend.md'))
