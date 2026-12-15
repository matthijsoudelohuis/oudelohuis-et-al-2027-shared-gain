"""
Spatial structure of correlations between V1 neurons (computed in 06f): GR/GN noise correlation and noise
covariance (first FA mode removed) and spontaneous (SP) trace correlation and covariance as a function of
anatomical distance, the split of SP covariance into behavior-related and behavior-unrelated parts, and
like-to-like structure: SP correlations vs GR signal correlation and preferred orientation of the same V1
neurons, by anatomical distance (analysis plan 6.4.3). The across-area and delta-RF analyses are in 08b.
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import binned_statistic

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.corr_lib import *
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('06g_ana_NC_spatial_V1','out')
resultdir   = pipeline_dir('06f_run_NC_spatial_V1','store')

def load_pickles(prefix):
    files = sorted([f for f in os.listdir(resultdir) if f.startswith(prefix) and f.endswith('.pkl')])
    if len(files)==0:
        raise FileNotFoundError('No %s*.pkl in %s: run 06f_run_NC_spatial_V1.py first' % (prefix,resultdir))
    out = []
    for f in files:
        with open(os.path.join(resultdir,f),'rb') as fh:
            out.append(pickle.load(fh))
    return out

areapairs       = ['V1-V1']
dist_binwidth   = 40    #anatomical distance bin width (um)
dist_minpairs   = 50    #distance bins with fewer pairs are interpolated from neighbouring bins
calciumversion  = 'dF'

#%% #####################################################################################################
# GRATING NOISE CORRELATIONS VS ANATOMICAL DISTANCE
# #######################################################################################################

#%% Load the GR/GN sessions computed in 06f:
sessions    = load_pickles('session_')
nSessions   = len(sessions)
print('%d GR/GN sessions loaded from %s' % (nSessions,resultdir))

#%% Pairwise correlations as a function of pairwise anatomical distance:
for corr_type in ['noise_corr','noise_cov']:
    [binmean,binedges] = bin_corr_distance(sessions,areapairs,corr_type=corr_type,absolute=False,binwidth=dist_binwidth,min_pairs=dist_minpairs)
    fig = plot_bin_corr_distance(sessions,binmean,binedges,areapairs,corr_type=corr_type)
    my_savefig(fig,figdir,'Corr_anatomicaldist_GRGN_V1_%s' % corr_type)

#%% Mean and fraction of significantly positive/negative correlations as a function of delta XY:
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
my_savefig(fig,figdir,'Corr_deltaXY_%s_%s_GRGN_V1' % (corr_type,calciumversion))

#%% #####################################################################################################
# SPONTANEOUS CORRELATIONS VS ANATOMICAL DISTANCE
# #######################################################################################################

#%% Load the SP sessions computed in 06f:
sessions    = load_pickles('SPsession_')
nSessions   = len(sessions)
print('%d SP sessions loaded from %s' % (nSessions,resultdir))

#%% Pairwise correlations as a function of pairwise anatomical distance:
for corr_type in ['trace_corr','noise_cov']:
    [binmean,binedges] = bin_corr_distance(sessions,areapairs,corr_type=corr_type,absolute=False,binwidth=dist_binwidth,min_pairs=dist_minpairs)
    fig = plot_bin_corr_distance(sessions,binmean,binedges,areapairs,corr_type=corr_type)
    my_savefig(fig,figdir,'Corr_anatomicaldist_SP_V1_%s' % (corr_type))

#%% Behavior-related vs unrelated covariance as a function of anatomical distance:
corrtypes       = ['noise_cov_B','noise_cov_noB']
corrtypelabels  = ['Beh. related','Beh. unrelated']
clrs            = ['#7F7F7F','#D55E00']

[binmean_B,binedges]    = bin_corr_distance(sessions,areapairs=' ',corr_type='noise_cov_B',absolute=False,binwidth=dist_binwidth,min_pairs=dist_minpairs)
[binmean_noB,binedges]  = bin_corr_distance(sessions,areapairs=' ',corr_type='noise_cov_noB',absolute=False,binwidth=dist_binwidth,min_pairs=dist_minpairs)
binmean                 = np.concatenate((binmean_B,binmean_noB),axis=1)
bincenters              = binedges[:-1] + np.diff(binedges)/2

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
handles = []
for ict,corr_type in enumerate(corrtypes):
    for ises in range(nSessions):
        ax.plot(bincenters,binmean[ises,ict,:].squeeze(),color=clrs[ict],alpha=0.2)
    handles.append(shaded_error(ax=ax,x=bincenters,y=binmean[:,ict,:].squeeze(),
                                error='sem',color=clrs[ict]))
ax.legend(handles,corrtypelabels,loc='upper right',frameon=False)
ax.set_xlabel(r'Anatomical distance ($\mu$m)')
ax.set_ylabel('Correlation')
ax.set_xlim([20,600])
set_ylim_percentile(ax,binmean[:,:,(bincenters>=20) & (bincenters<=600)])
ax_nticks(ax,3)
sns.despine(top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'RadialTuning_BehaviorRelated_SP_V1_%dsessions' % nSessions)

#%% #####################################################################################################
# LIKE-TO-LIKE STRUCTURE OF SPONTANEOUS CORRELATIONS IN V1 (analysis plan 6.4.3)
# For sessions with both spontaneous (SP) and grating (GR) recordings of the same neurons (matched on
# cell_id), relate the spontaneous trace correlation of each pair to its signal correlation and difference
# in preferred orientation under gratings, split by anatomical distance. Without a stimulus there is no
# tuning-dependent gain modulation, so remaining like-to-like structure should reflect local connectivity
# and be restricted to nearby pairs (manuscript), unlike the stimulus-evoked noise correlations of the same pairs.
# #######################################################################################################

#%% Load the pair table (06f):
pairdata        = pd.read_pickle(os.path.join(resultdir,'pairdata_SP_GR_likelike_V1.pkl'))
both_ids        = sorted(pairdata['session_id'].unique())
nBoth           = len(both_ids)
print('%d matched V1 pairs in %d sessions with SP and GR' % (len(pairdata),nBoth))

#%% SP correlation and GR noise correlation vs GR signal correlation (mean over sessions):
sc_binedges     = np.arange(-1,1.01,0.1)
sc_bins         = sc_binedges[:-1]+0.05
min_pairs       = 50
def binned_per_session(df,xfield,yfield,binedges):
    out = np.full((nBoth,len(binedges)-1),np.nan)
    for ises,sid in enumerate(both_ids):
        d = df[df['session_id']==sid].dropna(subset=[xfield,yfield])
        if len(d)==0: continue
        m = binned_statistic(d[xfield],d[yfield],statistic='mean',bins=binedges)[0]
        c = binned_statistic(d[xfield],d[yfield],statistic='count',bins=binedges)[0]
        m[c<min_pairs] = np.nan
        out[ises] = m
    return out

clrs_ct = ['#009E73','#D55E00']
corrtypes_ll    = {'sp_corr':'Spontaneous','noise_corr':'Noise corr. (GR)'}
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
handles = []
for ict,ct in enumerate(corrtypes_ll):
    y = binned_per_session(pairdata,'sig_corr',ct,sc_binedges)
    handles.append(shaded_error(ax=ax,x=sc_bins,y=y,center='mean',error='sem',color=clrs_ct[ict]))
ax.set_xlabel('Signal correlation (GR)')
ax.set_ylabel('Correlation')
ax.legend(handles,list(corrtypes_ll.values()),frameon=False)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'SPcorr_vs_GRsigcorr_V1_%dsessions' % nBoth)

#%% Like-to-like modulation by anatomical distance (tuned V1 pairs):
# corr(delta ori <= 22.5) - corr(delta ori >= 67.5) per session and distance bin, for spontaneous
# correlations and for the stimulus-evoked noise correlations of the same pairs
dist_binedges   = np.array([0,100,200,300,500,1000])
dist_labels     = ['%d-%d' % (a,b) for a,b in zip(dist_binedges[:-1],dist_binedges[1:])]
dist_centers    = dist_binedges[:-1] + np.diff(dist_binedges)/2
tunemod_dist    = np.full((len(corrtypes_ll),nBoth,len(dist_labels)),np.nan)
for ises,sid in enumerate(both_ids):
    d = pairdata[(pairdata['session_id']==sid) & pairdata['bothtuned']]
    for idist in range(len(dist_labels)):
        dd = d[(d['dist']>=dist_binedges[idist]) & (d['dist']<dist_binedges[idist+1])]
        co,orth = dd[dd['dori']<=22.5],dd[dd['dori']>=67.5]
        if len(co)<min_pairs or len(orth)<min_pairs: continue
        for ict,ct in enumerate(corrtypes_ll):
            tunemod_dist[ict,ises,idist] = np.nanmean(co[ct]) - np.nanmean(orth[ct])

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
handles = []
for ict,ct in enumerate(corrtypes_ll):
    handles.append(shaded_error(ax=ax,x=dist_centers,y=tunemod_dist[ict],center='mean',error='sem',color=clrs_ct[ict]))
    for idist in range(len(dist_labels)):
        vals = tunemod_dist[ict,:,idist]
        vals = vals[~np.isnan(vals)]
        if len(vals)>=5:
            print('V1-V1 %s, distance %s um: like-to-like modulation %.4f +- %.4f (n=%d sessions), Wilcoxon p=%.2g' % (
                  corrtypes_ll[ct],dist_labels[idist],np.mean(vals),np.std(vals)/np.sqrt(len(vals)),len(vals),stats.wilcoxon(vals)[1]))
ax.axhline(0,color='k',ls=':')
ax.set_xlabel(r'Anatomical distance ($\mu$m)')
ax.set_ylabel('Corr(co-tuned) - corr(orth.)')
ax.legend(handles,list(corrtypes_ll.values()),frameon=False)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'LikeToLike_SP_vs_GR_distance_V1_%dsessions' % nBoth)
