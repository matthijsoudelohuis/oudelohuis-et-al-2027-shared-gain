"""
Noise correlations within and across areas (V1-V1, PM-PM, V1-PM; computed in 08a): (1) noise correlations
across areas are also tuning dependent (noise correlation vs difference in preferred orientation for untuned
and tuned neurons, per area pair); (2) they depend jointly on signal correlation and population coupling
(2D maps and a per-session regression on signal correlation, joint coupling and their product); (3) noise
covariance as a function of receptive-field distance (delta RF) in grating (GR/GN) and spontaneous (SP)
sessions, incl. co-tuned vs orthogonally tuned pairs and behavior-related vs unrelated SP covariance.
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import binned_statistic,binned_statistic_2d

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.corr_lib import *
from sharedgain.utils.arrayop_lib import nanweightedaverage
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('08b_ana_NC_interarea','out')
resultdir   = pipeline_dir('08a_run_NC_interarea','store')

def load_pickles(prefix):
    files = sorted([f for f in os.listdir(resultdir) if f.startswith(prefix) and f.endswith('.pkl')])
    if len(files)==0:
        raise FileNotFoundError('No %s*.pkl in %s: run 08a_run_NC_interarea.py first' % (prefix,resultdir))
    out = []
    for f in files:
        with open(os.path.join(resultdir,f),'rb') as fh:
            out.append(pickle.load(fh))
    return out

def areapair_filter(ses,areapair):
    """Pairs with one neuron in each area of the pair (both orders for across-area pairs), excluding self-pairs."""
    a1,a2   = areapair.split('-')
    roi     = ses.celldata['roi_name'].to_numpy()
    filt    = np.outer(roi==a1,roi==a2) | np.outer(roi==a2,roi==a1)
    np.fill_diagonal(filt,False)
    return filt

areapairs       = ['V1-V1','PM-PM','V1-PM']
clrs_areapairs  = get_clr_area_pairs(areapairs)
layerpairs      = ' '
projpairs       = ' '

#%% #####################################################################################################
# (1) TUNING DEPENDENCE OF NOISE CORRELATIONS WITHIN AND ACROSS AREAS (dataset A_3)
# #######################################################################################################

#%% Load the A_3 sessions computed in 08a:
sessions    = load_pickles('A3session_')
nSessions   = len(sessions)
oris        = np.arange(0,360,22.5)
print('%d A_3 sessions loaded from %s' % (nSessions,resultdir))

#%% Noise correlation vs difference in preferred direction, for the bottom and top tuned neurons per area
# (tuning_var percentiles within area), per area pair:
extremefrac = 15
binedges    = np.arange(0,360+22.5,22.5)-22.5/2
tunelabels  = ['All','Untuned','Tuned']
data        = np.full((nSessions,len(areapairs),len(oris),len(tunelabels)),np.nan)

for ises,ses in enumerate(sessions):
    cd          = ses.celldata
    delta_pref  = np.abs(np.subtract.outer(cd['pref_ori'].values,cd['pref_ori'].values))
    tv          = cd['tuning_var'].to_numpy()
    idx_unt     = np.zeros(len(cd),dtype=bool)
    idx_tune    = np.zeros(len(cd),dtype=bool)
    for area in cd['roi_name'].unique():
        ia              = cd['roi_name'].to_numpy()==area
        idx_unt[ia]     = tv[ia]<np.nanpercentile(tv[ia],extremefrac)
        idx_tune[ia]    = tv[ia]>np.nanpercentile(tv[ia],100-extremefrac)
    tunefilters = [np.ones((len(cd),len(cd)),dtype=bool),np.outer(idx_unt,idx_unt),np.outer(idx_tune,idx_tune)]
    nanfilter   = ~np.isnan(ses.noise_corr) & ~np.isnan(delta_pref)
    for iap,areapair in enumerate(areapairs):
        afilt = areapair_filter(ses,areapair)
        for itune,tunefilter in enumerate(tunefilters):
            cellfilter = tunefilter & nanfilter & afilt
            if np.sum(cellfilter)>0:
                data[ises,iap,:,itune] = binned_statistic(x=delta_pref[cellfilter],values=ses.noise_corr[cellfilter],
                                                          statistic='mean',bins=binedges)[0]

#%% Plot untuned vs tuned per area pair, and tuned neurons for all area pairs together:
clrs = ['black','blue','green']
fig,axes = plt.subplots(1,len(areapairs)+1,figsize=panel_figsize(len(areapairs)+1,1),sharey=True)
for iap,areapair in enumerate(areapairs):
    ax = axes[iap]
    handles = []
    for itune in [1,2]:
        handles.append(shaded_error(ax=ax,x=oris,y=np.roll(data[:,iap,:,itune],8,axis=1),center='mean',error='sem',color=clrs[itune]))
    ax.set_title(areapair,fontsize=7)
    if iap==0: ax.legend(handles,tunelabels[1:],frameon=False,loc='upper right',fontsize=6)
ax = axes[-1]
handles = []
for iap,areapair in enumerate(areapairs):
    handles.append(shaded_error(ax=ax,x=oris,y=np.roll(data[:,iap,:,2],8,axis=1),center='mean',error='sem',color=clrs_areapairs[iap]))
ax.set_title('Tuned neurons',fontsize=7)
ax.legend(handles,areapairs,frameon=False,loc='upper right',fontsize=6)
for ax in axes:
    ax.set_xticks(oris[::4],(oris[::4]-180).astype(int))
    ax.set_xlim([0,360])
    ax.set_xlabel(r'$\Delta$ pref. ori')
axes[0].set_ylabel('Noise correlation')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NC_deltaOri_areapairs_tuningperc_%dsessions' % nSessions)

#%% Test: tuning modulation NC(co-tuned) - NC(orthogonal) of tuned neurons per area pair
# (delta pref 0/180 deg vs 90/270 deg)
i0,i90  = [0,8],[4,12]
for iap,areapair in enumerate(areapairs):
    tmod = np.nanmean(data[:,iap,i0,2],axis=1) - np.nanmean(data[:,iap,i90,2],axis=1)
    tmod = tmod[~np.isnan(tmod)]
    if len(tmod)>=5:
        print('%s tuned neurons: NC(co-tuned) - NC(orthogonal) = %.4f +- %.4f (n=%d sessions), Wilcoxon p=%.2g' % (
              areapair,np.mean(tmod),np.std(tmod)/np.sqrt(len(tmod)),len(tmod),stats.wilcoxon(tmod)[1]))

#%% #####################################################################################################
# (2) JOINT DEPENDENCE ON SIGNAL CORRELATION AND POPULATION COUPLING, WITHIN AND ACROSS AREAS
# joint coupling = pop_coupling_i * pop_coupling_j (each neuron's coupling to its own area's rate)
# #######################################################################################################

#%% 2D binned map: mean noise correlation per (signal correlation, joint coupling) bin, per area pair:
tunethr     = 0.5   #OSI threshold, as in 06a
x,y         = [np.linspace(-1,1,20),np.linspace(-0.15,0.5,20)] #x: signal correlation, y: joint coupling
data2d      = np.full((nSessions,len(areapairs),len(x)-1,len(y)-1),np.nan)
for ises,ses in enumerate(sessions):
    pc          = ses.celldata['pop_coupling'].to_numpy()
    joint_coupling = np.outer(pc,pc)
    tuned       = ses.celldata['OSI'].to_numpy()>tunethr
    nanfilter   = ~np.isnan(ses.sig_corr) & ~np.isnan(joint_coupling) & ~np.isnan(ses.noise_corr)
    for iap,areapair in enumerate(areapairs):
        cellfilter = np.outer(tuned,tuned) & nanfilter & areapair_filter(ses,areapair)
        if np.sum(cellfilter)>0:
            data2d[ises,iap] = binned_statistic_2d(ses.sig_corr[cellfilter],joint_coupling[cellfilter],
                                                   ses.noise_corr[cellfilter],statistic='mean',bins=[x,y])[0]

X,Y     = np.meshgrid(y,x)
cmaplim = 0.3
fig,axes = plt.subplots(1,len(areapairs),figsize=panel_figsize(len(areapairs),1),sharex=True,sharey=True)
for iap,areapair in enumerate(areapairs):
    ax  = axes[iap]
    pcm = ax.pcolor(X,Y,np.nanmean(data2d[:,iap],axis=0),vmin=-cmaplim,vmax=cmaplim,cmap='bwr')
    ax.set_facecolor('gray')
    ax.set_title(areapair,fontsize=7)
    ax.set_xlabel('Joint coupling')
    ax.axhline(0,c='k',lw=0.25,ls='--')
    ax.axvline(0,c='k',lw=0.25,ls='--')
axes[0].set_ylabel('Signal correlation')
sns.despine(fig=fig,top=True,right=True,offset=3)
fig.tight_layout()
cb_ax = fig.add_axes([0.99,0.35,0.01,0.4])
cb = fig.colorbar(pcm,cax=cb_ax)
cb.ax.tick_params(labelsize=6)
cb.set_label('Noise correlation',fontsize=6)
my_savefig(fig,figdir,'GR_Signal_Coupling_NC_areapairs_%dsessions' % nSessions)

#%% Per session regression NC ~ b1*SC + b2*JC + b3*SC*JC (z-scored predictors, tuned pairs), per area pair.
# A positive interaction b3 means the tuning dependence is stronger for strongly coupled pairs.
coefnames   = ['Signal corr.','Joint coupling','Interaction']
coefs       = np.full((nSessions,len(areapairs),len(coefnames)),np.nan)
for ises,ses in enumerate(sessions):
    pc          = ses.celldata['pop_coupling'].to_numpy()
    joint_coupling = np.outer(pc,pc)
    tuned       = ses.celldata['OSI'].to_numpy()>tunethr
    nanfilter   = ~np.isnan(ses.sig_corr) & ~np.isnan(joint_coupling) & ~np.isnan(ses.noise_corr)
    for iap,areapair in enumerate(areapairs):
        cellfilter = np.outer(tuned,tuned) & nanfilter & areapair_filter(ses,areapair)
        if np.sum(cellfilter)<100: continue
        sc,jc,nc    = stats.zscore(ses.sig_corr[cellfilter]),stats.zscore(joint_coupling[cellfilter]),ses.noise_corr[cellfilter]
        Xr          = np.column_stack((np.ones_like(sc),sc,jc,sc*jc))
        coefs[ises,iap] = np.linalg.lstsq(Xr,nc,rcond=None)[0][1:]

fig,axes = plt.subplots(1,len(coefnames),figsize=panel_figsize(len(coefnames),1))
for icoef,coefname in enumerate(coefnames):
    ax = axes[icoef]
    for iap,areapair in enumerate(areapairs):
        vals = coefs[:,iap,icoef]
        ax.scatter(np.full(nSessions,iap)+np.random.uniform(-0.1,0.1,nSessions),vals,s=4,color=clrs_areapairs[iap],alpha=0.6)
        ax.errorbar(iap,np.nanmean(vals),yerr=np.nanstd(vals)/np.sqrt(np.sum(~np.isnan(vals))),color='k',marker='o',ms=3)
        vals = vals[~np.isnan(vals)]
        if len(vals)>=5:
            p = stats.wilcoxon(vals)[1]
            ax.text(iap,np.nanmax(coefs[:,:,icoef])*1.05,'%s' % ('***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'),ha='center',fontsize=6)
            print('%s, %s: beta = %.4f +- %.4f (n=%d sessions), Wilcoxon p=%.2g' % (
                  areapair,coefname,np.mean(vals),np.std(vals)/np.sqrt(len(vals)),len(vals),p))
    ax.axhline(0,color='k',ls=':',lw=0.5)
    ax.set_xticks(range(len(areapairs)))
    ax.set_xticklabels(areapairs,fontsize=6)
    ax.set_title(coefname,fontsize=7)
axes[0].set_ylabel(r'Regression weight ($\beta$)')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NC_regression_SC_JC_areapairs_%dsessions' % nSessions)

#%% #####################################################################################################
# (3a) NOISE COVARIANCE VS DELTA RF IN GRATING SESSIONS (GR/GN)
# #######################################################################################################

#%% Load the GR/GN sessions computed in 08a:
sessions    = load_pickles('session_')
nSessions   = len(sessions)
print('%d GR/GN sessions loaded from %s' % (nSessions,resultdir))

#%% Correlations as a function of delta RF, per session and area pair:
rf_type             = 'F'
corr_type           = 'noise_cov'
corr_thr            = 0.01 #thr in percentile of total corr for significant pos or neg
binresolution       = 10
min_counts          = 50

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

#%% Plot radial tuning (mean across sessions), fraction positive/negative, exponential fits, weighted mean:
filestring = 'RadialTuning_areas_GRGN_%s_' % (corr_type)
fig = plot_corr_radial_tuning_areas_sessions(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,
                                             areapairs,layerpairs,projpairs,min_counts=100)
my_savefig(fig,figdir,filestring + 'mean_sessions')

fig = plot_corr_radial_tuning_areas_sessions(binsdRF,bin_dist_count_ses,bin_dist_posf_ses,
                                             areapairs,layerpairs,projpairs,datatype='Fraction Pos.')
my_savefig(fig,figdir,filestring + 'posf_sessions')

fig = plot_corr_radial_tuning_areas_sessions(binsdRF,bin_dist_count_ses,bin_dist_negf_ses,
                                             areapairs,layerpairs,projpairs,datatype='Fraction Neg.')
my_savefig(fig,figdir,filestring + 'negf_sessions')

fig = plot_corr_radial_tuning_areas(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,areapairs,layerpairs,projpairs)
my_savefig(fig,figdir,'RadialTuning_ExponentialFits_areas_GRGN_%s_mean' % (corr_type))

bin_dist_mean   = nanweightedaverage(bin_dist_mean_ses,weights=bin_dist_count_ses,axis=0)
bin_dist_count  = np.nansum(bin_dist_count_ses,axis=0)
fig = plot_corr_radial_tuning_areas_mean(binsdRF,bin_dist_count,bin_dist_mean,areapairs,layerpairs,projpairs)
my_savefig(fig,figdir,filestring + 'weightedmean')

#%% Delta RF, individual sessions:
bin_dist_data_ses = bin_dist_mean_ses.copy()
bin_dist_data_ses[bin_dist_count_ses<min_counts] = np.nan

fig,axes    = plt.subplots(nSessions,len(areapairs),figsize=panel_figsize(len(areapairs),nSessions),
                           sharex=True,sharey=True,squeeze=False)
for ises,ses in enumerate(sessions):
    for iap,areapair in enumerate(areapairs):
        ax = axes[ises,iap]
        ax.set_title(ses.session_id,fontsize=8)
        ax.plot(binsdRF,bin_dist_data_ses[ises,:,iap,0,0],color=clrs_areapairs[iap],alpha=0.5,linewidth=2)
ax.set_xlim([0,65])
ax.set_ylim([0,0.04])
for ax in axes[-1,:]:
    ax.set_xlabel(u'Δ RF (\N{DEGREE SIGN})')
sns.despine(fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,filestring + 'indiv_sessions')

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
    [_,_,_,bm_ses,bc_ses,binsdRF,_,_,_,_,_] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,binresolution=binresolution,
                        normalize=False,absolute=False,r2_thr=0.1,tuned_thr=0.05,deltaori=deltaori)
    bm_ses[bc_ses<min_counts] = np.nan
    bin_dist_tunegroups[group] = bm_ses

#%% Plot and test: covariance near (delta RF < 15 deg) vs far (30-50 deg) per session:
near,far    = binsdRF<15,(binsdRF>=30) & (binsdRF<50)
fig,axes    = plt.subplots(1,len(areapairs),figsize=panel_figsize(len(areapairs),1),sharex=True,sharey=True)
for iap,areapair in enumerate(areapairs):
    ax = axes[iap]
    handles = []
    for igroup,group in enumerate(tunegroups):
        yv = bin_dist_tunegroups[group][:,:,iap,0,0]
        handles.append(shaded_error(ax=ax,x=binsdRF,y=yv,center='mean',error='sem',color=clrs_tunegroups[igroup]))
        diff = np.nanmean(yv[:,near],axis=1) - np.nanmean(yv[:,far],axis=1)
        diff = diff[~np.isnan(diff)]
        if len(diff)>=5:
            print('GR/GN %s %s: covariance near - far delta RF = %.4f +- %.4f (n=%d sessions), Wilcoxon p=%.2g' % (
                  areapair,group,np.mean(diff),np.std(diff)/np.sqrt(len(diff)),len(diff),stats.wilcoxon(diff)[1]))
    ax.set_title(areapair,fontsize=8)
    ax.set_xlabel(u'Δ RF (\N{DEGREE SIGN})')
    ax.set_xlim([0,60])
axes[0].set_ylabel('Noise covariance')
axes[0].legend(handles,list(tunegroups.keys()),frameon=False,fontsize=6)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'RadialTuning_GRGN_%s_cotuned_vs_orthogonal' % corr_type)

#%% #####################################################################################################
# (3b) COVARIANCE VS DELTA RF IN SPONTANEOUS ACTIVITY (SP)
# #######################################################################################################

#%% Load the SP sessions computed in 08a:
sessions    = load_pickles('SPsession_')
nSessions   = len(sessions)
print('%d SP sessions loaded from %s' % (nSessions,resultdir))

#%% Covariance (first FA mode removed per area) as a function of delta RF, per area pair:
corr_type   = 'noise_cov'
[_,_,_,bin_dist_mean_ses,bin_dist_count_ses,binsdRF,_,_,_,_,_] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,
                        binresolution=binresolution,normalize=False,absolute=False,
                        shufflefield=None,r2_thr=0.1)

fig = plot_corr_radial_tuning_areas_sessions(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,
                                             areapairs,layerpairs,projpairs,min_counts=100)
my_savefig(fig,figdir,'RadialTuning_areas_SP_%s_mean_sessions' % (corr_type))

fig = plot_corr_radial_tuning_areas(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,areapairs,layerpairs,projpairs)
my_savefig(fig,figdir,'RadialTuning_ExponentialFits_areas_SP_%s_mean' % (corr_type))

#%% Test per area pair: covariance near (delta RF < 15 deg) vs far (30-50 deg):
bin_dist_data_ses = bin_dist_mean_ses.copy()
bin_dist_data_ses[bin_dist_count_ses<min_counts] = np.nan
near,far    = binsdRF<15,(binsdRF>=30) & (binsdRF<50)
for iap,areapair in enumerate(areapairs):
    yv   = bin_dist_data_ses[:,:,iap,0,0]
    diff = np.nanmean(yv[:,near],axis=1) - np.nanmean(yv[:,far],axis=1)
    diff = diff[~np.isnan(diff)]
    if len(diff)>=5:
        print('SP %s: covariance near - far delta RF = %.4f +- %.4f (n=%d sessions), Wilcoxon p=%.2g' % (
              areapair,np.mean(diff),np.std(diff)/np.sqrt(len(diff)),len(diff),stats.wilcoxon(diff)[1]))

#%% Behavior-related vs unrelated covariance as a function of delta RF, per area pair:
corrtypes       = ['noise_cov_B','noise_cov_noB']
corrtypelabels  = ['Beh. related','Beh. unrelated']
clrs            = ['#7F7F7F','#D55E00']
bin_dist_mean_ct = []
for ct in corrtypes:
    [_,_,_,bm_ses,bc_ses,binsdRF_ct,_,_,_,_,_] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=ct,
                        binresolution=5,normalize=False,absolute=False,
                        shufflefield=None,r2_thr=0.1)
    bm_ses[bc_ses<min_counts] = np.nan
    bin_dist_mean_ct.append(bm_ses)

fig,axes = plt.subplots(1,len(areapairs),figsize=panel_figsize(len(areapairs),1),sharex=True,sharey=True)
for iap,areapair in enumerate(areapairs):
    ax = axes[iap]
    handles = []
    for ict,ct in enumerate(corrtypes):
        handles.append(shaded_error(ax=ax,x=binsdRF_ct,y=bin_dist_mean_ct[ict][:,:,iap,0,0],error='sem',color=clrs[ict]))
    ax.set_title(areapair,fontsize=8)
    ax.set_xlabel(u'Δ RF (\N{DEGREE SIGN})')
    ax.set_xlim([0,60])
axes[0].set_ylabel('Covariance (SP)')
axes[0].legend(handles,corrtypelabels,frameon=False,fontsize=6)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'DeltaRF_BehaviorRelated_SP_areapairs_%dsessions' % nSessions)

#%% TODO (analysis plan 9.2.3, Fig. 5): per-stimulus DT*PC prediction of noise correlations (06c/06d) for
# V1-PM pairs (and AL/RSP pairs); needs the 06c computation run on dataset A_3_all instead of A_2_V1only.
