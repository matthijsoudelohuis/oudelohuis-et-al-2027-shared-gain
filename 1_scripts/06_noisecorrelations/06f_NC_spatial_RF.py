"""
Spatial structure of noise correlations in GR and GN sessions: noise correlation and noise
covariance (first FA mode removed per area) as a function of anatomical distance and of
receptive-field distance (delta RF), per area pair, with exponential fits of the radial profile.
RF distance among co-tuned pairs is a TODO placeholder.
"""

#%% ###################################################
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy.stats import zscore
from sklearn.decomposition import FactorAnalysis as FA

from sharedgain.loaddata.session_info import filter_sessions
from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.corr_lib import *
from sharedgain.utils.pair_lib import compute_pairwise_anatomical_distance
from sharedgain.utils.tuning import compute_tuning_wrapper, mean_resp_gr, mean_resp_gn
from sharedgain.utils.arrayop_lib import nanweightedaverage
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('06f_NC_spatial_RF','out')

#%% Load all GR and GN sessions with V1 and PM and receptive fields:
sessions,nSessions   = filter_sessions(protocols = ['GR','GN'],filter_areas=['V1','PM'],session_rf=True,filter_noiselevel=True)

#%% Remove sessions with too much drift in them:
sessiondata         = pd.concat([ses.sessiondata for ses in sessions]).reset_index(drop=True)
sessions_in_list    = np.where(~sessiondata['session_id'].isin(['LPE12013_2024_05_02','LPE10884_2023_10_20','LPE09830_2023_04_12']))[0]
sessions            = [sessions[i] for i in sessions_in_list]
nSessions           = len(sessions)

#%% Load data:
calciumversion = 'dF'
for ises in range(nSessions):
    sessions[ises].load_respmat(load_behaviordata=True, load_calciumdata=True,load_videodata=True,
                                calciumversion=calciumversion,keepraw=False)

#%% Compute pairwise neuronal distances:
sessions = compute_pairwise_anatomical_distance(sessions)

#%% Compute tuning metrics:
sessions = compute_tuning_wrapper(sessions)

#%% Compute signal and noise correlations:
sessions = compute_signal_noise_correlation(sessions,uppertriangular=False)

#%% Per-stimulus noise correlation and noise covariance with the first FA mode removed per area
# (Huang et al. 2019: remove the first mode of the covariance, then bin by pairwise distance)
areas           = ['V1','PM']
n_components    = 20
fa              = FA(n_components=n_components)
comps           = np.arange(1,n_components) #keep all but the first component

for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Computing noise correlations'):
    [N,K]                           = np.shape(ses.respmat) #get dimensions of response matrix
    if ses.sessiondata['protocol'][0]=='GR':
        resp_meanori,respmat_res        = mean_resp_gr(ses)
    elif ses.sessiondata['protocol'][0]=='GN':
        resp_meanori,respmat_res        = mean_resp_gn(ses)

    stims        = np.sort(ses.trialdata['stimCond'].unique())
    trial_stim   = ses.trialdata['stimCond']
    noise_corr   = np.empty((N,N,len(stims)))
    noise_cov    = np.empty((N,N,len(stims)))
    for i,stim in enumerate(stims):
        data                = zscore(respmat_res[:,trial_stim==stim],axis=1)
        noise_corr[:,:,i]   = np.corrcoef(data)

        for area in areas:
            idx_N               = ses.celldata['roi_name']==area
            fa.fit(data[idx_N,:].T)
            data_T              = fa.transform(data[idx_N,:].T)
            data[idx_N,:]       = np.dot(data_T[:,comps], fa.components_[comps,:]).T        # Reconstruct data
        noise_cov[:,:,i]    = np.cov(data)

    ses.noise_corr       = np.mean(noise_corr,axis=2)
    ses.noise_cov        = np.mean(noise_cov,axis=2)

#%% #####################################################################################################
# DELTA ANATOMICAL DISTANCE :
# #######################################################################################################

#%% Pairwise correlations as a function of pairwise anatomical distance:
areapairs       = ['V1-V1','PM-PM']
clrs_areapairs  = get_clr_area_pairs(areapairs)

for corr_type in ['noise_corr','noise_cov']:
    [binmean,binedges] = bin_corr_distance(sessions,areapairs,corr_type=corr_type,absolute=False)
    fig = plot_bin_corr_distance(sessions,binmean,binedges,areapairs,corr_type=corr_type)
    my_savefig(fig,figdir,'Corr_anatomicaldist_GRGN_%s' % corr_type)

#%% Mean and fraction of significantly positive/negative correlations as a function of delta XY:
areapairs           = ['V1-V1','PM-PM']
layerpairs          = ' '
projpairs           = ' '
corr_type           = 'noise_cov'
corr_thr            = 0.025 #thr in percentile of total corr for significant pos or neg

[bins2d,bin_2d_mean,bin_2d_count,bin_dist_mean,bin_dist_count,binsdXY,
bin_angle_cent_mean,bin_angle_cent_count,bin_angle_surr_mean,
bin_angle_surr_count,binsangle] = bin_corr_deltaxy(sessions,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,binresolution=5)

[_,bin_2d_posf,_,bin_dist_posf,_,_,_,_,_,_,_] = bin_corr_deltaxy(sessions,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='frac',filtersign='pos',corr_type=corr_type,binresolution=5,corr_thr=corr_thr)

[_,bin_2d_negf,_,bin_dist_negf,_,_,_,_,_,_,_] = bin_corr_deltaxy(sessions,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='frac',filtersign='neg',corr_type=corr_type,binresolution=5,corr_thr=corr_thr)

fig = plot_mean_frac_corr_areas(bins2d,bin_2d_count,bin_2d_mean,bin_2d_posf,bin_2d_negf,
                        binsdXY,bin_dist_count,bin_dist_mean,bin_dist_posf,bin_dist_negf,areapairs,layerpairs,projpairs)
my_savefig(fig,figdir,'Corr_deltaXY_%s_%s_GRGN' % (corr_type,calciumversion))

#%% #####################################################################################################
# DELTA RECEPTIVE FIELD:
# #######################################################################################################

#%% Correlations as a function of delta RF, per session and area pair:
areapairs           = ['V1-V1','PM-PM','V1-PM']
layerpairs          = ' '
projpairs           = ' '
rf_type             = 'F'
corr_type           = 'noise_cov'
corr_thr            = 0.01 #thr in percentile of total corr for significant pos or neg
binresolution       = 10

[bins2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,binsdRF,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,binsangle] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,
                        binresolution=binresolution,normalize=False,absolute=False,
                        shufflefield=None,r2_thr=0.1)

[_,_,_,bin_dist_posf_ses,_,_,_,_,_,_,_] = bin_corr_deltarf_ses(sessions,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,rf_type=rf_type,
                        method='frac',filtersign='pos',corr_type=corr_type,corr_thr=corr_thr,
                        binresolution=binresolution,r2_thr=0.1)

[_,_,_,bin_dist_negf_ses,_,_,_,_,_,_,_] = bin_corr_deltarf_ses(sessions,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,rf_type=rf_type,
                        method='frac',filtersign='neg',corr_type=corr_type,corr_thr=corr_thr,
                        binresolution=binresolution,r2_thr=0.1)

#%% Plot radial tuning (mean across sessions):
filestring = 'RadialTuning_areas_%s_' % (corr_type)

fig = plot_corr_radial_tuning_areas_sessions(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,
                                             areapairs,layerpairs,projpairs,min_counts=100)
my_savefig(fig,figdir,filestring + 'mean_sessions')

fig = plot_corr_radial_tuning_areas_sessions(binsdRF,bin_dist_count_ses,bin_dist_posf_ses,
                                             areapairs,layerpairs,projpairs,datatype='Fraction Pos.')
my_savefig(fig,figdir,filestring + 'posf_sessions')

fig = plot_corr_radial_tuning_areas_sessions(binsdRF,bin_dist_count_ses,bin_dist_negf_ses,
                                             areapairs,layerpairs,projpairs,datatype='Fraction Neg.')
my_savefig(fig,figdir,filestring + 'negf_sessions')

#%% Plot radial tuning with exponential fits:
filestring = 'RadialTuning_ExponentialFits_areas_%s_' % (corr_type)
fig = plot_corr_radial_tuning_areas(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,areapairs,layerpairs,projpairs)
my_savefig(fig,figdir,filestring + 'mean')

#%% Delta RF, weighted mean across sessions:
bin_dist_mean   = nanweightedaverage(bin_dist_mean_ses,weights=bin_dist_count_ses,axis=0)
bin_dist_count  = np.nansum(bin_dist_count_ses,axis=0)

fig = plot_corr_radial_tuning_areas_mean(binsdRF,bin_dist_count,bin_dist_mean,areapairs,layerpairs,projpairs)
my_savefig(fig,figdir,'RadialTuning_areas_%s_weightedmean' % (corr_type))

#%% Delta RF, individual sessions:
clrs_areapairs  = get_clr_area_pairs(areapairs)
min_counts      = 50

bin_dist_data_ses = bin_dist_mean_ses.copy()
bin_dist_data_ses[bin_dist_count_ses<min_counts] = np.nan

fig,axes    = plt.subplots(nSessions,len(areapairs),figsize=(5.1*len(areapairs)*cm,nSessions*5.1*cm),
                           sharex=True,sharey=True,squeeze=False)
ilp,ipp = 0,0
for ises,ses in enumerate(sessions):
    for iap,areapair in enumerate(areapairs):
        ax = axes[ises,iap]
        ax.set_title(ses.session_id,fontsize=8)
        ax.plot(binsdRF,bin_dist_data_ses[ises,:,iap,ilp,ipp],color=clrs_areapairs[iap],
                alpha=0.5,linewidth=2)
ax.set_xlim([0,65])
ax.set_ylim([0,0.04])
for ax in axes[-1,:]:
    ax.set_xlabel(u'Δ RF (\N{DEGREE SIGN})')
sns.despine(fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'RadialTuning_areas_%s_indiv_sessions' % (corr_type))

#%% TODO: RF distance among co-tuned pairs
# Noise correlation vs delta RF restricted to pairs with similar preferred orientation
# (e.g. delta pref < 22.5 deg) vs orthogonally tuned pairs, to test whether retinotopic
# specificity of noise correlations depends on tuning similarity (bin_corr_deltarf_ses with
# rotate_prefori / deltaori).

