"""
Publication Figure 1: population rate fluctuations, population coupling, and gain by locomotion
vs population rate. Composes the panel PDFs made by 01a_stPR_popcoupling (a-c) and
01c_locomotion_gain (d-f) at native print size; to update a panel, re-run that script, then this one.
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
