"""
Placeholder (analysis plan 6.5): are the gain-induced, tuning-dependent noise correlations
information limiting? Not implemented yet.
"""

#%% ###################################################
import os
import numpy as np
import matplotlib.pyplot as plt

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('06h_NC_info_limiting','out')

#%% TODO: load dataset A (grating sessions, V1 neurons only)
# data      = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_2_V1only.npz'),allow_pickle=True)
# sessions  = data['sessions']

#%% TODO: differential correlations
# Project the noise covariance per stimulus onto f'f'^T (derivative of the tuning curves between
# neighbouring orientations) and compare with the projection onto the population gain axis.

#%% TODO: linear Fisher information vs population size
# Bias-corrected linear Fisher information (Kanitscheider et al. 2015) for neighbouring orientations
# as a function of the number of neurons, with original vs trial-shuffled responses.

#%% TODO: effect of removing the gain component
# Fisher information after projecting out the population-rate axis, to test whether gain
# fluctuations limit information (see also 10_decoding).

