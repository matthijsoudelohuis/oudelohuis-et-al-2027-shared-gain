"""
Signal vs noise correlation ('hockey stick') under different transfer functions: synthetic
populations with a shared additive population-rate input passed through a linear, power-law,
exponential or sigmoid transfer function, showing noise correlation vs difference in preferred
orientation per tuning-strength decile. The comparison with real data is still to be done (TODO).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.corr_lib import compute_signal_noise_correlation
from sharedgain.utils.tuning import compute_tuning_wrapper
from sharedgain.utils.nonlin_lib import generate_nonlin_data, NL_CONFIGS
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('06b_NC_hockeystick_models','out')

#%% Synthetic population: additive population-rate input through a nonlinear transfer function
nonlin      = 'Exp' # one of the names in NL_CONFIGS: Linear, ReLU, Softplus, Exp, Power-law (p=2), Sigmoid
print('Transfer functions: %s' % [c[0] for c in NL_CONFIGS])

model_ses   = generate_nonlin_data(nonlin=nonlin,tuning_level=1,popmodulation_level=1,noise_std=.15)
model_ses   = compute_tuning_wrapper([model_ses])[0]

#%% ########################### Compute signal and noise correlations: ###################################
model_ses   = compute_signal_noise_correlation([model_ses],filter_stationary=False,uppertriangular=False)[0]

#%% Noise correlation as a function of the difference in preferred orientation, per tuning decile:
tuning_var          = model_ses.celldata['tuning_var'].to_numpy()
tuning_perc_labels  = np.linspace(0,100,11)
tuning_percentiles  = np.percentile(tuning_var,tuning_perc_labels)
clrs_percentiles    = sns.color_palette('inferno', len(tuning_percentiles))

fig,ax = plt.subplots(1,1,figsize=(7.6*cm,6.3*cm))
for ip in range(len(tuning_percentiles)-1):
    filter_tuning   = np.logical_and(tuning_percentiles[ip] <= tuning_var,tuning_var <= tuning_percentiles[ip+1])
    df              = pd.DataFrame({'NoiseCorrelation': model_ses.noise_corr[filter_tuning,:].flatten(),
                                    'DeltaPrefOri': model_ses.delta_pref[filter_tuning,:].flatten()}).dropna(how='any')
    histdata        = df.groupby(['DeltaPrefOri'], as_index=False)['NoiseCorrelation'].mean()
    ax.plot(histdata['DeltaPrefOri'],histdata['NoiseCorrelation'],color=clrs_percentiles[ip])
ax.set_xlabel(r'$\Delta$ pref. ori')
ax.set_ylabel('Noise correlation')
ax.set_title('%s transfer function' % nonlin)
ax.legend(tuning_perc_labels[1:].astype(int),fontsize=6,loc='best',frameon=False,title='tuning perc.',title_fontsize=6)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NC_deltaOri_tuningperc_synthetic_%s' % nonlin)

#%% TODO (analysis plan 6.1.3): hockey stick per transfer-function family in synthetic data
# For each TF in NL_CONFIGS (linear, power law, exp, sigmoid): noise correlation vs signal correlation
# (binned), split by mean response level. Prediction: flat for linear, increasingly superlinear for
# power law / exp, capped or inverted at high signal correlation for sigmoid.

#%% TODO (analysis plan 6.1.2): hockey stick in the data (dataset A)
# Noise correlation vs signal correlation for all pairs, split by mean response at the preferred
# orientation (high/low) and colored by the fitted TF exponent / best TF type (from 03a_run_fit_nonlin
# store), and compared with the synthetic populations above.

