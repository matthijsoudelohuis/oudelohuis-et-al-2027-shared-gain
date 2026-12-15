"""
Stability of signal and noise correlations: split-half heatmaps of signal and noise correlations
in an example GR session, and how similar different correlation measures (trace, response,
noise, noise during stationary trials, noise with the first PC removed) are to each other.
"""

#%% ###################################################
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sharedgain.loaddata.session_info import load_sessions
from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.corr_lib import compute_signal_noise_correlation
from sharedgain.utils.tuning import mean_resp_gr
from sharedgain.utils.psth import compute_tensor
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('06j_NC_stability','out')

#%% Load an example session:
session_list        = np.array([['LPE09665','2023_03_21']]) #GR
sessions,nSessions  = load_sessions(protocol = 'GR',session_list=session_list)

ises = 0
sessions[ises].load_respmat(load_behaviordata=True, load_calciumdata=True,load_videodata=True,
                            calciumversion='deconv',keepraw=True)

respmat_backup      = sessions[ises].respmat
trialdata_backup    = sessions[ises].trialdata
[N,K]               = np.shape(respmat_backup) #get dimensions of response matrix
session_id          = sessions[ises].sessiondata['session_id'][0]

#%% Signal and noise correlations in the first and second half of the session:
nchunks = 2
SCdata = np.empty([N,N,nchunks])
NCdata = np.empty([N,N,nchunks])
for ichunk in range(nchunks):
    start_trial = int(ichunk * K/nchunks)
    end_trial   = int((ichunk+1) * K/nchunks)

    sessions[ises].respmat      = respmat_backup[:,start_trial:end_trial]
    sessions[ises].trialdata    = trialdata_backup[start_trial:end_trial]

    sessions = compute_signal_noise_correlation(sessions,uppertriangular=False,filter_stationary=False)
    SCdata[:,:,ichunk] = sessions[ises].sig_corr
    NCdata[:,:,ichunk] = sessions[ises].noise_corr

# restore the full session:
sessions[ises].respmat      = respmat_backup
sessions[ises].trialdata    = trialdata_backup

#%% Split-half heatmaps:
def plot_splithalf(corrdata,label,prctiles):
    fig,axes = plt.subplots(1,2,figsize=panel_figsize(2,1))
    for ichunk in range(nchunks):
        axes[ichunk].imshow(corrdata[:,:,ichunk], cmap='coolwarm',
                vmin=np.nanpercentile(corrdata[:,:,0],prctiles[0]),
                vmax=np.nanpercentile(corrdata[:,:,0],prctiles[1]))
        axes[ichunk].set_title(session_id + ' - Half %s' % (ichunk+1))
    xdata = corrdata[:,:,0].flatten()
    ydata = corrdata[:,:,1].flatten()
    nanfilter = ~np.isnan(xdata) & ~np.isnan(ydata)
    fig.suptitle('%s stability r=%1.2f' % (label,np.corrcoef(xdata[nanfilter],ydata[nanfilter])[0,1]))
    plt.tight_layout()
    return fig

fig = plot_splithalf(SCdata,'Signal correlation',[30,80])
my_savefig(fig,figdir,'SC_stability_%s' % session_id)

fig = plot_splithalf(NCdata,'Noise correlation',[20,80])
my_savefig(fig,figdir,'NC_stability_deconv_%s' % session_id)

#%% Different types of correlations and the similarity between them:
idx         = np.zeros(np.shape(sessions[ises].ts_F)[0],dtype=bool)
for it in range(sessions[ises].trialdata.shape[0]):
    idx[np.logical_and(sessions[ises].ts_F>=sessions[ises].trialdata['tOnset'][it],
        sessions[ises].ts_F<=sessions[ises].trialdata['tOnset'][it]+0.75)] = True

N       = sessions[ises].calciumdata.shape[1]
labels  = ['trace','trace-act','tensor','resp','noise','noise-still','noise-PC']
M       = len(labels)

corrmats = np.empty([M,N,N])
corrmats[0,:,:]  = np.corrcoef(sessions[ises].calciumdata.T.to_numpy())
corrmats[1,:,:]  = np.corrcoef(sessions[ises].calciumdata[idx].T.to_numpy())

[tensor,t_axis] = compute_tensor(sessions[ises].calciumdata, sessions[ises].ts_F, sessions[ises].trialdata['tOnset'],
                                 t_pre=-1, t_post=2,method='nearby')
corrmats[2,:,:]  = np.corrcoef(np.reshape(tensor,(N,-1)))
corrmats[3,:,:]  = np.corrcoef(sessions[ises].respmat)

resp_meanori,respmat_res = mean_resp_gr(sessions[ises])
corrmats[4,:,:]  = np.corrcoef(respmat_res)

sessions = compute_signal_noise_correlation(sessions,filter_stationary=True,uppertriangular=False)
corrmats[5,:,:]  = sessions[ises].noise_corr

sessions = compute_signal_noise_correlation(sessions,filter_stationary=False,uppertriangular=False,remove_method='PCA',remove_rank=1)
corrmats[6,:,:]  = sessions[ises].noise_corr

crosscorr = np.empty([M,M])
for ix in range(M):
    for iy in range(M):
        data1 = corrmats[ix,:,:]
        data2 = corrmats[iy,:,:]
        nanfilter = np.all((~np.isnan(data1),~np.isnan(data2),np.eye(N,N)==0),axis=0)
        crosscorr[ix,iy] = np.corrcoef(data1[nanfilter].flatten(),data2[nanfilter].flatten())[0,1]

#%% Heatmaps of the correlation matrices:
fig,axes = plt.subplots(1,M,figsize=panel_figsize(M,1))
for iM in range(M):
    ax = axes[iM]
    ax.imshow(corrmats[iM,:,:] , cmap='coolwarm',
            vmin=np.nanpercentile(corrmats,10),
            vmax=np.nanpercentile(corrmats,90))
    ax.set_title(labels[iM])
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
my_savefig(fig,figdir,'Corr_types_%s' % session_id)

#%% Similarity between correlation types:
fig,ax = plt.subplots(figsize=panel_figsize())
sns.heatmap(crosscorr,vmin=-1,vmax=1,cmap="vlag",xticklabels=labels,yticklabels=labels,ax=ax)
plt.tight_layout()
my_savefig(fig,figdir,'Crosscorr_corrtypes_%s' % session_id)

