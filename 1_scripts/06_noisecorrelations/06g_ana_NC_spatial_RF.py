"""
Spatial structure of noise correlations in GR and GN sessions (computed in 06f): noise correlation
and noise covariance (first FA mode removed per area) as a function of anatomical distance and of
receptive-field distance (delta RF), per area pair, with exponential fits of the radial profile,
and the delta-RF dependence for co-tuned vs orthogonally tuned pairs.
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.corr_lib import *
from sharedgain.utils.arrayop_lib import nanweightedaverage
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('06g_ana_NC_spatial_RF','out')
resultdir   = pipeline_dir('06f_run_NC_spatial_RF','store')

#%% Load the sessions with noise correlations / covariances computed in 06f:
resultfiles = sorted([f for f in os.listdir(resultdir) if f.startswith('session_') and f.endswith('.pkl')])
if len(resultfiles)==0:
    raise FileNotFoundError('No results in %s: run 06f_run_NC_spatial_RF.py first' % resultdir)
sessions    = []
for f in resultfiles:
    with open(os.path.join(resultdir,f),'rb') as fh:
        sessions.append(pickle.load(fh))
nSessions   = len(sessions)
calciumversion = 'dF'
print('%d sessions loaded from %s' % (nSessions,resultdir))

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

#%% RF distance among co-tuned vs orthogonally tuned pairs
# Noise covariance vs delta RF for pairs of tuned neurons (tuning_var > 0.05) with similar preferred
# orientation (difference <= 22.5 deg) or orthogonal preference (>= 67.5 deg). Manuscript claim: RF distance
# remains a factor even among similarly tuned neurons (retinotopically local connectivity contribution).
for ses in sessions: #orientation difference folded to 0-90 deg (direction ignored)
    dpref           = np.abs(np.subtract.outer(ses.celldata['pref_ori'].values,ses.celldata['pref_ori'].values))
    ses.delta_pref  = np.abs(np.mod(dpref+90,180)-90)

tunegroups      = {'Co-tuned':[0,22.5],'Orthogonal':[67.5,90]}
clrs_tunegroups = ['#D55E00','#0072B2']
bin_dist_tunegroups = {}
for group,deltaori in tunegroups.items():
    [_,_,_,bin_dist_mean_ses,bin_dist_count_ses,binsdRF,_,_,_,_,_] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,binresolution=binresolution,
                        normalize=False,absolute=False,r2_thr=0.1,tuned_thr=0.05,deltaori=deltaori)
    bin_dist_mean_ses[bin_dist_count_ses<min_counts] = np.nan
    bin_dist_tunegroups[group] = bin_dist_mean_ses

#%% Plot and test: covariance near (delta RF < 15 deg) vs far (30-50 deg) per session, co-tuned pairs
near,far    = binsdRF<15,(binsdRF>=30) & (binsdRF<50)
fig,axes    = plt.subplots(1,len(areapairs),figsize=(5*len(areapairs)*cm,5*cm),sharex=True,sharey=True)
for iap,areapair in enumerate(areapairs):
    ax = axes[iap]
    handles = []
    for igroup,group in enumerate(tunegroups):
        y = bin_dist_tunegroups[group][:,:,iap,0,0]
        handles.append(shaded_error(ax=ax,x=binsdRF,y=y,center='mean',error='sem',color=clrs_tunegroups[igroup]))
        diff = np.nanmean(y[:,near],axis=1) - np.nanmean(y[:,far],axis=1)
        diff = diff[~np.isnan(diff)]
        if len(diff)>=5:
            print('%s %s: covariance near - far delta RF = %.4f +- %.4f (n=%d sessions), Wilcoxon p=%.2g' % (
                  areapair,group,np.mean(diff),np.std(diff)/np.sqrt(len(diff)),len(diff),stats.wilcoxon(diff)[1]))
    ax.set_title(areapair,fontsize=8)
    ax.set_xlabel(u'Δ RF (\N{DEGREE SIGN})')
    ax.set_xlim([0,60])
axes[0].set_ylabel('Noise covariance')
axes[0].legend(handles,list(tunegroups.keys()),frameon=False,fontsize=6)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'RadialTuning_%s_cotuned_vs_orthogonal' % corr_type)
