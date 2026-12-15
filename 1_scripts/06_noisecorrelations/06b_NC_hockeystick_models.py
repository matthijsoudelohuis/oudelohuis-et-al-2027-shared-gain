"""
Signal vs noise correlation ('hockey stick') under different transfer functions (analysis plan 6.1):
synthetic populations with a shared additive population-rate input passed through each TF family in
NL_CONFIGS (linear, ReLU, softplus, exponential, power law, sigmoid). Noise correlation vs difference in
preferred orientation per tuning decile, and noise vs signal correlation split by response level.
The same hockey stick in the data, by fitted TF, is in 06d.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import binned_statistic

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.corr_lib import compute_signal_noise_correlation
from sharedgain.utils.tuning import compute_tuning_wrapper
from sharedgain.utils.nonlin_lib import generate_nonlin_data, NL_CONFIGS
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('06b_NC_hockeystick_models','out')

#%% Simulation settings
# generate_nonlin_data only adds noise to the input (before f). Then each neuron's response sd at a
# stimulus scales with f' just like its shared (population-rate) component, so f' cancels in the noise
# *correlation* and no tuning dependence can arise. Tuning dependence of correlations requires variability
# added after the nonlinearity (spiking / indicator noise, cf. analysis plan 5.4). Output noise is added
# here: Poisson-like (variance proportional to the response) plus a constant floor.
popmodulation_level = 0.5   #range of the shared population rate
input_noise         = 0.15  #private noise on the input (before f)
output_noise        = 0.6   #private noise on the output (after f), in units of the response sd

def add_output_noise(ses,output_noise=output_noise):
    r           = ses.respmat
    sd_out      = output_noise * np.std(r) * np.sqrt(np.maximum(r,0)/np.mean(np.abs(r)) + 0.5)
    ses.respmat = r + sd_out * np.random.randn(*r.shape)
    return ses

def simulate_population(nonlin,seed=0):
    np.random.seed(seed)
    ses = generate_nonlin_data(nonlin=nonlin,tuning_level=1,popmodulation_level=popmodulation_level,noise_std=input_noise)
    ses = add_output_noise(ses)
    return ses

#%% Synthetic population: additive population-rate input through a nonlinear transfer function
nonlin      = 'Exp' # one of the names in NL_CONFIGS: Linear, ReLU, Softplus, Exp, Power-law (p=2), Sigmoid
print('Transfer functions: %s' % [c[0] for c in NL_CONFIGS])

model_ses   = simulate_population(nonlin)
model_ses   = compute_tuning_wrapper([model_ses])[0]

#%% ########################### Compute signal and noise correlations: ###################################
model_ses   = compute_signal_noise_correlation([model_ses],filter_stationary=False,uppertriangular=False)[0]

#%% Noise correlation as a function of the difference in preferred orientation, per tuning decile:
tuning_var          = model_ses.celldata['tuning_var'].to_numpy()
tuning_perc_labels  = np.linspace(0,100,11)
tuning_percentiles  = np.percentile(tuning_var,tuning_perc_labels)
clrs_percentiles    = sns.color_palette('inferno', len(tuning_percentiles))

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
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

#%% Hockey stick per transfer-function family (analysis plan 6.1.3):
# For each TF, simulate a population, compute signal and noise correlations, and bin noise correlation
# by signal correlation, separately for pairs where both neurons respond strongly (mean response at the
# preferred orientation above the median) or both respond weakly. Prediction: flat for linear, increasingly
# superlinear for supralinear TFs (power law, exp), capped or inverted at high signal correlation for sigmoid.
sc_binedges     = np.arange(-1,1.01,0.1)
sc_bincenters   = sc_binedges[:-1] + np.diff(sc_binedges)/2
resp_levels     = ['Low','High']
min_pairs       = 50 #minimum number of pairs per signal-correlation bin
hockey_synth    = np.full((len(NL_CONFIGS),len(resp_levels),len(sc_bincenters)),np.nan)

for inl,(name,*_) in enumerate(NL_CONFIGS):
    ses_nl      = simulate_population(name,seed=inl)
    ses_nl      = compute_tuning_wrapper([ses_nl])[0]
    ses_nl      = compute_signal_noise_correlation([ses_nl],filter_stationary=False,uppertriangular=False)[0]

    oris        = np.sort(ses_nl.trialdata['Orientation'].unique())
    resp_meanori = np.stack([ses_nl.respmat[:,ses_nl.trialdata['Orientation']==o].mean(axis=1) for o in oris],axis=1)
    resp_pref   = resp_meanori.max(axis=1)      #mean response at the preferred orientation
    high        = resp_pref > np.median(resp_pref)
    for il,levelfilter in enumerate([~high,high]):
        pairfilter  = np.outer(levelfilter,levelfilter) & ~np.eye(len(high),dtype=bool)
        binmean,_,_ = binned_statistic(ses_nl.sig_corr[pairfilter],ses_nl.noise_corr[pairfilter],statistic='mean',bins=sc_binedges)
        bincount,_,_ = binned_statistic(ses_nl.sig_corr[pairfilter],ses_nl.noise_corr[pairfilter],statistic='count',bins=sc_binedges)
        binmean[bincount<min_pairs] = np.nan
        hockey_synth[inl,il,:] = binmean

#%% Plot noise vs signal correlation per TF family:
clrs_levels = ['#56B4E9','#E69F00']
fig,axes = plt.subplots(1,len(NL_CONFIGS),figsize=panel_figsize(len(NL_CONFIGS),1),sharex=True)
for inl,(name,*_) in enumerate(NL_CONFIGS):
    ax = axes[inl]
    for il,level in enumerate(resp_levels):
        ax.plot(sc_bincenters,hockey_synth[inl,il,:],color=clrs_levels[il],lw=1,label='%s resp.' % level)
    ax.axhline(0,color='k',ls=':',lw=0.5)
    ax.set_title(name,fontsize=8)
    ax.set_xlabel('Signal correlation')
    ax_nticks(ax,3)
axes[0].set_ylabel('Noise correlation')
axes[0].legend(frameon=False,fontsize=6)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NC_vs_SC_hockeystick_synthetic_TFfamilies')
