"""
Spatial structure of correlations in spontaneous activity (SP): trace correlations and covariance
(first FA mode removed) as a function of anatomical and receptive-field distance, and the split into
behavior-related and behavior-unrelated covariance (reduced-rank regression on video/running).
Comparison of SP correlations with GR signal correlations in the same neurons is a TODO.
"""

#%% ###################################################
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy.stats import zscore
from scipy import linalg
from scipy.sparse.linalg import svds
from sklearn.decomposition import FactorAnalysis as FA
from sklearn.impute import SimpleImputer

from sharedgain.loaddata.session_info import filter_sessions
from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.corr_lib import *
from sharedgain.utils.pair_lib import compute_pairwise_anatomical_distance
from sharedgain.utils.regress_lib import LM
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('06g_SP_spatial_likelike','out')

#%% Load all spontaneous sessions with V1 and PM and receptive fields:
sessions,nSessions   = filter_sessions(protocols = ['SP'],filter_areas=['V1','PM'],session_rf=True,filter_noiselevel=True)

#%% Load data:
for ises in range(nSessions):
    sessions[ises].load_data(load_behaviordata=True, load_calciumdata=True,load_videodata=True,
                                calciumversion='dF')

#%% Compute pairwise neuronal distances:
sessions = compute_pairwise_anatomical_distance(sessions)

#%% Trace correlations and covariance after removing the first FA mode:
n_components    = 20
fa              = FA(n_components=n_components)
comps           = np.arange(1,n_components) #keep all but the first component

for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Computing trace correlations'):
    data                = zscore(ses.calciumdata,axis=0)
    ses.trace_corr      = np.corrcoef(data.T)
    fa.fit(data)
    data_T              = fa.transform(data)
    data_hat            = np.dot(data_T[:,comps], fa.components_[comps,:])       # Reconstruct data
    ses.noise_cov       = np.cov(data_hat.T)

#%% Pairwise correlations as a function of pairwise anatomical distance:
areapairs       = ['V1-V1','PM-PM']
clrs_areapairs  = get_clr_area_pairs(areapairs)

for corr_type in ['trace_corr','noise_cov']:
    [binmean,binedges] = bin_corr_distance(sessions,areapairs,corr_type=corr_type,absolute=False)
    fig = plot_bin_corr_distance(sessions,binmean,binedges,areapairs,corr_type=corr_type)
    my_savefig(fig,figdir,'Corr_anatomicaldist_SP_%s' % (corr_type))

#%% Correlations as a function of delta RF, per area pair:
areapairs           = ['V1-V1','PM-PM','V1-PM']
layerpairs          = ' '
projpairs           = ' '
rf_type             = 'F'
corr_type           = 'noise_cov'
binresolution       = 10

[bins2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,binsdRF,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,binsangle] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,
                        binresolution=binresolution,normalize=False,absolute=False,
                        shufflefield=None,r2_thr=0.1)

#%% Plot radial tuning:
fig = plot_corr_radial_tuning_areas_sessions(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,
                                             areapairs,layerpairs,projpairs,min_counts=100)
my_savefig(fig,figdir,'RadialTuning_Areas_SP_%s' % (corr_type))

#%% Plot radial tuning with exponential fits:
fig = plot_corr_radial_tuning_areas(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,areapairs,layerpairs,projpairs)
my_savefig(fig,figdir,'RadialTuning_ExponentialFits_areas_SP_%s' % (corr_type))

#%% Behavior-related vs behavior-unrelated covariance:
# Reduced-rank regression of activity onto video PCs, pupil and running speed; covariance of the
# predicted (behavior-related) and residual (behavior-unrelated) activity.
vidfields       = np.concatenate((['videoPC_%d'%i for i in range(30)],
                            ['pupil_area','pupil_ypos','pupil_xpos']),axis=0)
si              = SimpleImputer()
rank            = 5

for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Computing behavior-related covariance'):
    Y                   = zscore(ses.calciumdata,axis=0).to_numpy()

    B = np.empty((len(ses.ts_F),len(vidfields)+1))
    for ifie,field in enumerate(vidfields):
        B[:,ifie] = np.interp(x=ses.ts_F, xp=ses.videodata['ts'],fp=ses.videodata[field])
    B[:,-1] = np.interp(x=ses.ts_F, xp=ses.behaviordata['ts'],fp=ses.behaviordata['runspeed'])

    B                   = si.fit_transform(B)
    B                   = zscore(B,axis=0,nan_policy='omit')

    #Reduced rank regression:
    B_hat               = LM(Y,B,lam=0)
    Y_hat               = B @ B_hat

    # low rank approximation of Y_hat:
    U, s, V             = svds(Y_hat,k=rank)
    U, s, V             = U[:, ::-1], s[::-1], V[::-1, :]
    S                   = linalg.diagsvd(s,U.shape[0],s.shape[0])
    Y_hat_rr            = U[:,:rank] @ S[:rank,:rank] @ V[:rank,:]

    ses.noise_cov_B     = np.cov(Y_hat_rr.T)
    np.fill_diagonal(ses.noise_cov_B,np.nan)

    ses.noise_cov_noB   = np.cov((Y-Y_hat_rr).T)
    np.fill_diagonal(ses.noise_cov_noB,np.nan)

#%% Behavior-related vs unrelated covariance as a function of anatomical distance:
corrtypes       = ['noise_cov_B','noise_cov_noB']
corrtypelabels  = ['Beh. related','Beh. unrelated']
clrs            = ['#7F7F7F','#D55E00']

[binmean_B,binedges]    = bin_corr_distance(sessions,areapairs=' ',corr_type='noise_cov_B',absolute=False)
[binmean_noB,binedges]  = bin_corr_distance(sessions,areapairs=' ',corr_type='noise_cov_noB',absolute=False)
binmean                 = np.concatenate((binmean_B,binmean_noB),axis=1)

fig,ax = plt.subplots(1,1,figsize=(7.6*cm,6.3*cm))
handles = []
for ict,corr_type in enumerate(corrtypes):
    for ises in range(nSessions):
        ax.plot(binedges[:-1],binmean[ises,ict,:].squeeze(),linewidth=0.15,color=clrs[ict])
    handles.append(shaded_error(ax=ax,x=binedges[:-1],y=binmean[:,ict,:].squeeze(),
                                error='sem',color=clrs[ict],linewidth=3))
ax.legend(handles,corrtypelabels,loc='upper right',frameon=False,fontsize=9)
ax.set_xlabel(r'Anatomical distance ($\mu$m)')
ax.set_ylabel('Correlation')
ax.set_xlim([20,600])
ax_nticks(ax,3)
ax.set_ylim([0,0.03])
ax.tick_params(axis='both', which='major', labelsize=8)
sns.despine(top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'RadialTuning_BehaviorRelated_SP_%dsessions' % nSessions)

#%% Behavior-related vs unrelated covariance as a function of delta RF (all area pairs pooled):
bin_dist_mean_ct = []
for corr_type in corrtypes:
    [_,_,_,bin_dist_mean_ses,_,binsdRF,_,_,_,_,_] = bin_corr_deltarf_ses(sessions,rf_type='F',
                        areapairs=' ',layerpairs=' ',projpairs=' ',
                        method='mean',filtersign=None,corr_type=corr_type,
                        binresolution=5,normalize=False,absolute=False,
                        shufflefield=None,r2_thr=0.1)
    bin_dist_mean_ct.append(bin_dist_mean_ses)

binmean = np.concatenate(bin_dist_mean_ct,axis=2)
binmean = np.transpose(np.squeeze(binmean),(0,2,1))

fig,ax = plt.subplots(1,1,figsize=(7.6*cm,7.6*cm))
handles = []
for ict,corr_type in enumerate(corrtypes):
    for ises in range(nSessions):
        ax.plot(binsdRF,binmean[ises,ict,:].squeeze(),linewidth=0.15,color=clrs[ict])
    handles.append(shaded_error(ax=ax,x=binsdRF,y=binmean[:,ict,:].squeeze(),
                                error='sem',color=clrs[ict],linewidth=3))
ax.legend(handles,corrtypelabels,loc='upper right',frameon=False,fontsize=9)
ax.set_xlabel(u'Δ RF (\N{DEGREE SIGN})')
ax.set_ylabel('Correlation')
ax_nticks(ax,5)
ax.set_ylim([0,0.017])
ax.tick_params(axis='both', which='major', labelsize=8)
sns.despine(top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'DeltaRF_RadialTuning_BehaviorRelated_SP_%dsessions' % nSessions)

#%% TODO (6.4.3): SP correlations vs GR signal correlation in the same neurons
# For sessions with both SP and GR recordings of the same neurons (matched cell_id), relate the
# spontaneous trace correlation of each pair to its signal correlation under gratings
# ("like-to-like" structure of spontaneous activity).

