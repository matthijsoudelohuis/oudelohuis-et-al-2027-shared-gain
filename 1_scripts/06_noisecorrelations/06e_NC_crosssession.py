"""
Cross-session noise correlations: neurons from two different sessions (no possible synaptic
interaction) are paired trial by trial after sorting the trials by orientation and, within
orientation, by population rate. Tuning-dependent noise correlations between V1 neurons of different
sessions show that shared gain alone can produce them. Session-pair aggregate and shuffle are TODO.
"""

#%% ###################################################
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic,zscore

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.tuning import mean_resp_gr
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('06e_NC_crosssession','out')

#%% Load dataset A (grating sessions, V1 neurons only):
data        = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_2_V1only.npz'),allow_pickle=True)
sessions    = data['sessions']
nSessions   = len(sessions)

#%% Example pair of sessions: sort trials by orientation and, within orientation, by population rate
idx_ses_1   = 3
idx_ses_2   = 6
ses1,ses2   = sessions[idx_ses_1],sessions[idx_ses_2]
assert len(ses1.trialdata)==len(ses2.trialdata), 'sessions need the same number of trials to pair them'

alloris     = np.sort(ses1.trialdata['Orientation'].unique())

def sort_residuals(ses):
    """Residual responses (mean per orientation subtracted) with trials sorted by orientation and,
    within orientation, by population rate (descending), plus each neuron's preferred direction."""
    oris                    = ses.trialdata['Orientation'].to_numpy()
    poprate                 = np.nanmean(zscore(ses.respmat,axis=1),axis=0)
    resp_meanori,respmat_res = mean_resp_gr(ses)
    prefori                 = alloris[np.argmax(resp_meanori,axis=1)]
    sort_idx_trials         = np.lexsort((poprate, oris))[::-1]
    return respmat_res[:,sort_idx_trials],oris[sort_idx_trials],prefori

respmat_res1,oris1,prefori1 = sort_residuals(ses1)
respmat_res2,oris2,prefori2 = sort_residuals(ses2)
assert np.all(oris1==oris2), 'sorted trials should have the same orientation in both sessions'

fig,axes = plt.subplots(1,2,figsize=(20.3*cm,10.2*cm))
axes[0].imshow(respmat_res1,vmin=0,vmax=100,aspect='auto')
axes[0].set_title(ses1.session_id)
axes[1].imshow(respmat_res2,vmin=0,vmax=100,aspect='auto')
axes[1].set_title(ses2.session_id)
for ax in axes:
    ax.set_xlabel('Trials (sorted by ori, pop. rate)')
axes[0].set_ylabel('Neurons')
plt.tight_layout()

#%% Noise correlations between all neurons of the two sessions (over the paired trials):
M,N                 = np.shape(respmat_res1)[0],np.shape(respmat_res2)[0]
respmat_res         = np.concatenate((respmat_res1,respmat_res2),axis=0)
twoses_noise_corr   = np.corrcoef(respmat_res)

#%% Noise correlation as a function of the difference in preferred direction, per area pair,
# only for pairs of neurons from different sessions:
areapairs   = ['V1-V1']
binedges    = np.arange(0,360+22.5,22.5)-22.5/2
data        = np.full((len(areapairs),len(alloris)),np.nan)

delta_pref  = np.abs(np.subtract.outer(np.concatenate((prefori1,prefori2)),np.concatenate((prefori1,prefori2))))
sesidx      = np.concatenate((np.zeros(M,dtype=bool),np.ones(N,dtype=bool)))
roi_names   = np.concatenate((ses1.celldata['roi_name'],ses2.celldata['roi_name']))
tunevar     = np.concatenate((ses1.celldata['tuning_var'],ses2.celldata['tuning_var']))

tunefilter      = np.outer(tunevar>0.01,tunevar>0.01)
nanfilter       = np.all((~np.isnan(twoses_noise_corr),~np.isnan(delta_pref)),axis=0)
diffsesfilter   = np.outer(sesidx==0,sesidx==1)
for iap,areapair in enumerate(areapairs):
    area1,area2     = areapair.split('-')
    areafilter      = np.outer(roi_names==area1, roi_names==area2)
    cellfilter      = np.all((areafilter,tunefilter,nanfilter,diffsesfilter),axis=0)
    data[iap,:]     = binned_statistic(x=delta_pref[cellfilter].flatten(),
                                       values=twoses_noise_corr[cellfilter].flatten(),statistic='mean',bins=binedges)[0]

#%% Noise correlations between V1 neurons from different sessions:
clrs_areapairs = [get_clr_area_pairs(areapairs)] if len(areapairs)==1 else get_clr_area_pairs(areapairs)
iap = 0
fig,ax = plt.subplots(1,1,figsize=(7.6*cm,7.6*cm))
ax.plot(alloris,data[iap,:],color=clrs_areapairs[iap],lw=2)
ax.set_xlabel(r'$\Delta$ Pref. Ori')
ax.set_ylabel('Noise Correlation')
ax.set_ylim([0.02,my_ceil(np.nanmax(data),2)])
ax.set_title('Noise correlations between V1 neurons from different \nsessions when sorted along population rate',fontsize=8)
ax_nticks(ax,3)
sns.despine(top=True,right=True,offset=3)
ax.set_xticks(alloris[::2],alloris[::2].astype(int),rotation=45)
plt.tight_layout()
my_savefig(fig, figdir, 'NC_deltaOri_V1-V1_diffses_%s_%s' % (ses1.session_id,ses2.session_id))

#%% TODO: all session pairs
# Repeat for all pairs of sessions with the same number of trials and average the curves per area pair.

#%% TODO: shuffle control
# Same analysis with trials sorted by orientation only (population rate order shuffled within each
# orientation): tuning dependence should disappear, isolating the contribution of shared gain.

