# -*- coding: utf-8 -*-
"""
Figure 1 -- Population rate fluctuations, population coupling, and gain by locomotion vs population rate

Panels (assembled from existing panel PDFs in 2_pipeline/<script>/out, placed at native print size)
-----------------------------------------------------------------------------------------------
a. Population rate excerpt (30 s, smoothed over one trial period)        01a_stPR_popcoupling
b. Population rate histogram                                             01a_stPR_popcoupling
c. Population coupling histogram, one line per session (dataset A3)     01a_stPR_popcoupling
d. Population rate in still vs running trials                            01c_locomotion_gain
e. Tuning curves still vs running                                        01c_locomotion_gain
f. Tuning curves low vs high population rate, still trials only          01c_locomotion_gain

To update a panel: re-run the numbered script that makes it, then re-run this script.

Earlier plan for Figure 1 (kept for reference)
----------------------------------------------
a. Population rate outperforms locomotion and other behavioral variables in explaining trial-to-trial affine modulation
b. Affine model decomposition: multiplicative (alpha) and additive (beta) components are negatively correlated across neurons
c. Neurons heterogeneously coupled to population rate: soloists vs. choristers
d. Population coupling during spontaneous activity predicts gain during stimulus presentation -> coupling is a stable neuronal property
"""

#%%
import os
from sharedgain.figlib import compose_pdf_panels
from sharedgain.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_01a = pipeline_dir('01a_stPR_popcoupling', 'out')
dir_01c = pipeline_dir('01c_locomotion_gain', 'out')

rows = [
    [('a', os.path.join(dir_01a, 'Poprate_excerpt_30s_LPE12223_2024_06_10.pdf')),
     ('b', os.path.join(dir_01a, 'Poprate_histogram_LPE12223_2024_06_10.pdf')),
     ('c', os.path.join(dir_01a, 'Popcoupling_histogram_persession_dataset_A_3_all.pdf'))],
    [('d', os.path.join(dir_01c, 'Poprate_hist_still_vs_running_1sessions.pdf')),
     ('e', os.path.join(dir_01c, 'RunningModulation_886neurons_1sessions.pdf')),
     ('f', os.path.join(dir_01c, 'PopulationRateTuningStill_886neurons_1sessions.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_1.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
