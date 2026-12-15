"""
Spatial structure of correlations in spontaneous activity (SP, computed in 06h): trace correlations
and covariance (first FA mode removed) as a function of anatomical and receptive-field distance, the
split into behavior-related and behavior-unrelated covariance, and like-to-like structure: SP
correlations vs GR signal correlation and preferred orientation of the same neurons, by area pair and
anatomical distance (analysis plan 6.4.3).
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

figdir      = pipeline_dir('06i_ana_SP_spatial_likelike','out')
resultdir   = pipeline_dir('06h_run_SP_spatial_likelike','store')

#%% Load the SP sessions with correlations computed in 06h:
resultfiles = sorted([f for f in os.listdir(resultdir) if f.startswith('SPsession_') and f.endswith('.pkl')])
if len(resultfiles)==0:
    raise FileNotFoundError('No results in %s: run 06h_run_SP_spatial_likelike.py first' % resultdir)
sessions    = []
for f in resultfiles:
    with open(os.path.join(resultdir,f),'rb') as fh:
        sessions.append(pickle.load(fh))
nSessions   = len(sessions)
print('%d SP sessions loaded from %s' % (nSessions,resultdir))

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

#%% #####################################################################################################
# LIKE-TO-LIKE STRUCTURE OF SPONTANEOUS CORRELATIONS (analysis plan 6.4.3)
# For sessions with both spontaneous (SP) and grating (GR) recordings of the same neurons (matched on
# cell_id), relate the spontaneous trace correlation of each pair to its signal correlation and difference
# in preferred orientation under gratings, within and across areas, and split by anatomical distance.
# Without a stimulus there is no tuning-dependent gain modulation, so remaining like-to-like structure
# should reflect local connectivity and be restricted to nearby pairs (manuscript), unlike the
# stimulus-evoked noise correlations of the same pairs.
# #######################################################################################################

#%% Load the pair table (06h):
pairdata        = pd.read_pickle(os.path.join(resultdir,'pairdata_SP_GR_likelike.pkl'))
both_ids        = sorted(pairdata['session_id'].unique())
nBoth           = len(both_ids)
areapairs_ll    = ['V1-V1','PM-PM','V1-PM']
print('%d matched pairs in %d sessions with SP and GR' % (len(pairdata),nBoth))

#%% SP correlation and GR noise correlation vs GR signal correlation, per area pair (mean over sessions):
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

clrs_ap = get_clr_area_pairs(areapairs_ll)
fig,axes = plt.subplots(1,2,figsize=(11*cm,5*cm),sharex=True)
for ax,yfield,ylabel in zip(axes,['sp_corr','noise_corr'],['Spontaneous correlation','Noise correlation (GR)']):
    handles = []
    for iap,ap in enumerate(areapairs_ll):
        y = binned_per_session(pairdata[pairdata['areapair']==ap],'sig_corr',yfield,sc_binedges)
        handles.append(shaded_error(ax=ax,x=sc_bins,y=y,center='mean',error='sem',color=clrs_ap[iap]))
    ax.set_xlabel('Signal correlation (GR)')
    ax.set_ylabel(ylabel)
axes[0].legend(handles,areapairs_ll,frameon=False,fontsize=6)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'SPcorr_vs_GRsigcorr_areapairs_%dsessions' % nBoth)

#%% Like-to-like modulation by anatomical distance (tuned pairs within V1 and within PM):
# corr(delta ori <= 22.5) - corr(delta ori >= 67.5) per session and distance bin, for spontaneous
# correlations and for the stimulus-evoked noise correlations of the same pairs
dist_binedges   = np.array([0,100,200,300,500,1000])
dist_labels     = ['%d-%d' % (a,b) for a,b in zip(dist_binedges[:-1],dist_binedges[1:])]
dist_centers    = dist_binedges[:-1] + np.diff(dist_binedges)/2
corrtypes_ll    = {'sp_corr':'Spontaneous','noise_corr':'Noise corr. (GR)'}
tunemod_dist    = np.full((len(corrtypes_ll),2,nBoth,len(dist_labels)),np.nan)
for iarea,ap in enumerate(['V1-V1','PM-PM']):
    for ises,sid in enumerate(both_ids):
        d = pairdata[(pairdata['session_id']==sid) & (pairdata['areapair']==ap) & pairdata['bothtuned']]
        for idist in range(len(dist_labels)):
            dd = d[(d['dist']>=dist_binedges[idist]) & (d['dist']<dist_binedges[idist+1])]
            co,orth = dd[dd['dori']<=22.5],dd[dd['dori']>=67.5]
            if len(co)<min_pairs or len(orth)<min_pairs: continue
            for ict,ct in enumerate(corrtypes_ll):
                tunemod_dist[ict,iarea,ises,idist] = np.nanmean(co[ct]) - np.nanmean(orth[ct])

clrs_ct = ['#009E73','#D55E00']
fig,axes = plt.subplots(1,2,figsize=(11*cm,5*cm))
for iarea,ap in enumerate(['V1-V1','PM-PM']):
    ax = axes[iarea]
    handles = []
    for ict,ct in enumerate(corrtypes_ll):
        handles.append(shaded_error(ax=ax,x=dist_centers,y=tunemod_dist[ict,iarea],center='mean',error='sem',color=clrs_ct[ict]))
        for idist in range(len(dist_labels)):
            vals = tunemod_dist[ict,iarea,:,idist]
            vals = vals[~np.isnan(vals)]
            if len(vals)>=5:
                print('%s %s, distance %s um: like-to-like modulation %.4f +- %.4f (n=%d sessions), Wilcoxon p=%.2g' % (
                      ap,corrtypes_ll[ct],dist_labels[idist],np.mean(vals),np.std(vals)/np.sqrt(len(vals)),len(vals),stats.wilcoxon(vals)[1]))
    ax.axhline(0,color='k',ls=':',lw=0.5)
    ax.set_title(ap,fontsize=8)
    ax.set_xlabel(r'Anatomical distance ($\mu$m)')
axes[0].set_ylabel('Corr(co-tuned) - corr(orth.)')
axes[0].legend(handles,list(corrtypes_ll.values()),frameon=False,fontsize=6)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'LikeToLike_SP_vs_GR_distance_%dsessions' % nBoth)

