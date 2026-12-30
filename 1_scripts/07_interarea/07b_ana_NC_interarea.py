"""
Noise correlations within and across areas (V1-V1, PM-PM, V1-PM; computed in 07a): (1) noise correlations
across areas are also tuning dependent (noise correlation vs difference in preferred orientation for untuned
and tuned neurons, per area pair); (2) they depend jointly on signal correlation and population coupling
(2D maps and a per-session regression on signal correlation, joint coupling and their product); (3) noise
covariance as a function of receptive-field distance (delta RF) in grating (GR/GN) and spontaneous (SP)
sessions, split by difference in preferred orientation (for SP taken from GR) with a near - far delta RF
test per group, and behavior-related vs unrelated SP covariance.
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
from sharedgain.figlib import save_legend_stats
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('07b_ana_NC_interarea','out')
resultdir   = pipeline_dir('07a_run_NC_interarea','store')

def load_pickles(prefix):
    files = sorted([f for f in os.listdir(resultdir) if f.startswith(prefix) and f.endswith('.pkl')])
    if len(files)==0:
        raise FileNotFoundError('No %s*.pkl in %s: run 07a_run_NC_interarea.py first' % (prefix,resultdir))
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

def set_delta_pref(ses,cd_gr=None):
    """Difference in preferred orientation (0-90 deg, direction ignored) for all pairs, stored in ses.delta_pref.
    cd_gr: GR celldata of the same neurons (for SP sessions); pref_ori and tuning_var are copied over by
    cell_id (with gOSI and tuning_var, for the tuned-neuron selection), neurons without a GR match get NaN."""
    if cd_gr is not None:
        cols = ['pref_ori','tuning_var','gOSI']
        m = ses.celldata[['cell_id']].merge(cd_gr[['cell_id']+cols],on='cell_id',how='left')
        for c in cols:
            ses.celldata[c] = m[c].to_numpy()
    pref            = ses.celldata['pref_ori'].to_numpy()
    ses.delta_pref  = np.abs(np.mod(np.abs(np.subtract.outer(pref,pref))+90,180)-90)
    return ses

def bin_deltarf_by_deltaori(sessions,deltaorigroups,corr_type,rf_type,binresolution,min_counts,tuned_thr,r2_thr):
    """Mean correlation vs delta RF per difference-in-preferred-orientation group (tuned pairs only).
    Returns binsdRF and an array (groups x sessions x dRF bins x areapairs); bins with < min_counts pairs are NaN."""
    out = []
    for deltaori in deltaorigroups:
        [_,_,_,bm_ses,bc_ses,binsdRF,_,_,_,_,_] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,binresolution=binresolution,
                        normalize=False,absolute=False,r2_thr=r2_thr,tuned_thr=tuned_thr,deltaori=deltaori)
        bm_ses[bc_ses<min_counts] = np.nan
        out.append(bm_ses[:,:,:,0,0])
    return binsdRF,np.stack(out)

def plot_and_test_deltarf_by_deltaori(data,binsdRF,label,ylabel):
    """Two figures: (1) correlation vs delta RF per delta ori group (mean +- sem across sessions) per area pair,
    (2) near - far delta RF per delta ori group with per-group Wilcoxon test and a test of the
    dependence on delta ori (per-session Spearman rho of near-far vs delta ori, Wilcoxon across sessions)."""
    ngroups,nses    = data.shape[:2]
    neardiff        = np.nanmean(data[:,:,near_rf,:],axis=2) - np.nanmean(data[:,:,far_rf,:],axis=2) #groups x ses x areapairs
    fig,axes        = plt.subplots(1,len(areapairs),figsize=panel_figsize(len(areapairs),1),sharex=True,sharey=True)
    for iap,areapair in enumerate(areapairs):
        ax = axes[iap]
        handles = []
        for ig in range(ngroups):
            handles.append(shaded_error(ax=ax,x=binsdRF,y=data[ig,:,:,iap],center='mean',error='sem',color=clrs_deltaori[ig]))
        ax.set_title('%s %s' % (label,areapair))
        ax.set_xlabel(u'Δ RF (\N{DEGREE SIGN})')
        ax.set_xlim([0,60])
    axes[0].set_ylabel(ylabel)
    axes[-1].legend(handles,deltaorilabels,frameon=False,title=u'Δ pref. ori.',loc='upper left',bbox_to_anchor=(1,1))
    sns.despine(fig=fig,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,'RadialTuning_%s_%s_deltaori' % (label,corr_type))

    fig,axes        = plt.subplots(1,len(areapairs),figsize=panel_figsize(len(areapairs),1),sharex=True,sharey=True)
    for iap,areapair in enumerate(areapairs):
        ax  = axes[iap]
        d   = neardiff[:,:,iap]
        mu  = np.nanmean(d,axis=1)
        se  = np.nanstd(d,axis=1)/np.sqrt(np.sum(~np.isnan(d),axis=1))
        ax.errorbar(deltaoricenters,mu,yerr=se,color='k',marker=None,zorder=1)
        ax.scatter(deltaoricenters,mu,color=clrs_deltaori,zorder=2)
        ax.axhline(0,color='grey',linestyle=':')
        for ig in range(ngroups):
            dg = d[ig][~np.isnan(d[ig])]
            p  = stats.wilcoxon(dg)[1] if len(dg)>=5 else np.nan
            print('%s %s, delta ori %s: near - far = %.4f +- %.4f (n=%d), Wilcoxon p=%.2g' % (
                  label,areapair,deltaorilabels[ig],np.mean(dg),np.std(dg)/np.sqrt(max(len(dg),1)),len(dg),p))
            if p<0.05:
                ax.text(deltaoricenters[ig],mu[ig]+se[ig],get_sig_asterisks(p),ha='center',va='bottom')
        #dependence on delta ori: per session Spearman correlation of near-far with delta ori
        rhos = np.array([stats.spearmanr(deltaoricenters[~np.isnan(d[:,i])],d[~np.isnan(d[:,i]),i])[0]
                         if np.sum(~np.isnan(d[:,i]))>=3 else np.nan for i in range(nses)])
        rhos = rhos[~np.isnan(rhos)]
        p    = stats.wilcoxon(rhos)[1] if len(rhos)>=5 else np.nan
        print('%s %s: near-far vs delta ori, mean Spearman rho = %.2f (n=%d sessions), Wilcoxon p=%.2g' % (
              label,areapair,np.mean(rhos),len(rhos),p))
        ax.set_title('%s %s\nrho=%.2f, p=%.2g' % (label,areapair,np.mean(rhos),p))
        ax.set_xticks(deltaoricenters)
        ax.set_xlabel(u'Δ pref. ori. (\N{DEGREE SIGN})')
    axes[0].set_ylabel('%s near - far Δ RF' % ylabel)
    sns.despine(fig=fig,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,'RadialTuning_%s_%s_deltaori_nearfar' % (label,corr_type))
    return neardiff

areapairs       = ['V1-V1','PM-PM','V1-PM']
clrs_areapairs  = get_clr_area_pairs(areapairs)
layerpairs      = ' '
projpairs       = ' '

#%% #####################################################################################################
# (1) TUNING DEPENDENCE OF NOISE CORRELATIONS WITHIN AND ACROSS AREAS (dataset A_3)
# #######################################################################################################

#%% Load the A_3 sessions computed in 07a:
sessions    = load_pickles('A3session_')
nSessions   = len(sessions)
oris        = np.arange(0,360,22.5)
print('%d A_3 sessions loaded from %s' % (nSessions,resultdir))

#%% Noise correlation vs difference in preferred direction, for the bottom and top tuned neurons per area
# (tuning_var percentiles within area), per area pair:
extremefrac = 25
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

#%% Fig S6c: tuned neurons, all area pairs, one panel
legend_A3   = [('A3','n_sessions',nSessions),('A3','tuning_perc',extremefrac)]      #(tag, key, value) for the figure legends
fig,ax  = plt.subplots(figsize=panel_figsize())
folded  = 0.5*(data[:,:,:9,2]+data[:,:,-np.arange(9),2])        #differences of d and 360-d deg are the same angle
for iap,(areapair,c) in enumerate(zip(areapairs,(*get_clr_areas(['V1','PM']),'k'))):
    shaded_error(ax=ax,x=oris[:9],y=folded[:,iap],center='mean',error='sem',color=c)
    ax.text(0.5,0.98-0.09*iap,areapair.replace('-','–'),color=c,transform=ax.transAxes,fontsize=6,ha='center',va='top')
ax.set_xticks([0,45,90,135,180]); ax.set_xlim([0,180]); ax.set_ylim([0,None])
ax.set_xlabel(u'Δ pref. direction (deg)'); ax.set_ylabel('Noise correlation')
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'NC_deltaOri_tuned_areapairs')

#%% Test: tuning modulation NC(co-tuned) - NC(orthogonal) of tuned neurons per area pair
# (delta pref 0/180 deg vs 90/270 deg)
i0,i90  = [0,8],[4,12]
for iap,areapair in enumerate(areapairs):
    tmod = np.nanmean(data[:,iap,i0,2],axis=1) - np.nanmean(data[:,iap,i90,2],axis=1)
    tmod = tmod[~np.isnan(tmod)]
    if len(tmod)>=5:
        print('%s tuned neurons: NC(co-tuned) - NC(orthogonal) = %.4f +- %.4f (n=%d sessions), Wilcoxon p=%.2g' % (
              areapair,np.mean(tmod),np.std(tmod)/np.sqrt(len(tmod)),len(tmod),stats.wilcoxon(tmod)[1]))
        legend_A3 += [('A3','tmod_%s_%s' % (areapair,k),v) for k,v in [('mean',np.mean(tmod)),('sem',np.std(tmod,ddof=1)/np.sqrt(len(tmod))),
                                                                       ('n',len(tmod)),('p',stats.wilcoxon(tmod)[1])]]

#%% #####################################################################################################
# (2) JOINT DEPENDENCE ON SIGNAL CORRELATION AND POPULATION COUPLING, WITHIN AND ACROSS AREAS
# joint coupling = pop_coupling_i * pop_coupling_j (each neuron's coupling to its own area's rate)
# #######################################################################################################

#%% 2D binned map: mean noise correlation per (signal correlation, joint coupling) bin, per area pair:
# tunethr     = 0.5   #OSI threshold, as in 05a
tunethr     = 0.3   #OSI threshold, as in 05a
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
cmaplim = 0.5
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

#%% Fig 6d: V1-PM only, one panel
fig,ax  = plt.subplots(figsize=panel_figsize())
pcm     = ax.pcolormesh(X,Y,np.nanmean(data2d[:,areapairs.index('V1-PM')],axis=0),vmin=-cmaplim,vmax=cmaplim,cmap='bwr',rasterized=True)
ax.set_facecolor('0.8')
ax.axhline(0,c='k',lw=0.5,ls='--'); ax.axvline(0,c='k',lw=0.5,ls='--')
ax.set_xlabel('Joint coupling, V1 × PM'); ax.set_ylabel('Signal correlation'); ax.set_yticks([-1,0,1])
cb      = fig.colorbar(pcm,ax=ax,fraction=0.05,pad=0.04,ticks=[-cmaplim,0,cmaplim])
cb.ax.tick_params(labelsize=5); cb.set_label('Noise correlation',fontsize=5,labelpad=0)
my_savefig(fig,figdir,'NC_map_V1PM')
legend_A3 += [('A3','map_OSI_thr',tunethr)]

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
            legend_A3 += [('A3','beta%d_%s_%s' % (icoef+1,areapair,k),v) for k,v in [('mean',np.mean(vals)),
                          ('sem',np.std(vals,ddof=1)/np.sqrt(len(vals))),('n',len(vals)),('p',p)]]
    ax.axhline(0,color='k',ls=':',lw=0.5)
    ax.set_xticks(range(len(areapairs)))
    ax.set_xticklabels(areapairs)
    ax.set_title(coefname)
axes[0].set_ylabel(r'Regression weight ($\beta$)')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NC_regression_SC_JC_areapairs_%dsessions' % nSessions)

#%% #####################################################################################################
# (3a) NOISE COVARIANCE VS DELTA RF IN GRATING SESSIONS (GR/GN)
# #######################################################################################################

#%% Load the GR/GN sessions computed in 07a:
sessions    = load_pickles('session_')
nSessions   = len(sessions)
print('%d GR/GN sessions loaded from %s' % (nSessions,resultdir))

#%% Correlations as a function of delta RF, per session and area pair:
rf_type             = 'F'
# corr_type           = 'noise_cov'
corr_type           = 'noise_corr'
binresolution       = 10
min_counts          = 100

[bins2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,binsdRF,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,binsangle] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,
                        binresolution=binresolution,normalize=False,absolute=False,
                        shufflefield=None,r2_thr=0)

#%% Plot radial tuning (mean across sessions), exponential fits:
filestring = 'RadialTuning_areas_GRGN_%s_' % (corr_type)
fig = plot_corr_radial_tuning_areas_sessions(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,
                                             areapairs,layerpairs,projpairs,min_counts=min_counts)
my_savefig(fig,figdir,filestring + 'mean_sessions')

fig = plot_corr_radial_tuning_areas(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,areapairs,layerpairs,projpairs)
my_savefig(fig,figdir,'RadialTuning_ExponentialFits_areas_GRGN_%s_mean' % (corr_type))


#%% Delta RF, individual sessions (not used):
# bin_dist_data_ses = bin_dist_mean_ses.copy()
# bin_dist_data_ses[bin_dist_count_ses<min_counts] = np.nan

# fig,axes    = plt.subplots(nSessions,len(areapairs),figsize=panel_figsize(len(areapairs),nSessions),
#                            sharex=True,sharey=True,squeeze=False)
# for ises,ses in enumerate(sessions):
#     for iap,areapair in enumerate(areapairs):
#         ax = axes[ises,iap]
#         ax.set_title(ses.session_id,fontsize=8)
#         ax.plot(binsdRF,bin_dist_data_ses[ises,:,iap,0,0],color=clrs_areapairs[iap],alpha=0.5,linewidth=2)
# ax.set_xlim([0,65])
# ax.set_ylim([0,0.04])
# for ax in axes[-1,:]:
#     ax.set_xlabel(u'Δ RF (\N{DEGREE SIGN})')
# sns.despine(fig,top=True,right=True,offset=3)
# plt.tight_layout()
# my_savefig(fig,figdir,filestring + 'indiv_sessions')

#%% Delta RF dependence per difference in preferred orientation (like-to-like), tuned pairs only, GR sessions only
# (GN shows only 3 orientations, 30/90/150 deg, so its pairs can only differ by 0 or 60 deg).
# Noise covariance vs delta RF for pairs of tuned neurons (tuning_var > 0.05), split by the difference in
# preferred orientation (0-90 deg). If the delta RF dependence reflects retinotopically local connectivity
# among like-tuned neurons, the near - far difference should be largest for co-tuned pairs.
tuned_thr       = 0.025
# tuned_thr       = 25
deltaorigroups  = [[0,11.25],[11.26,33.75],[33.76,56.25],[56.26,78.75],[78.76,90]]
deltaoricenters = np.array([0,22.5,45,67.5,90])
deltaorilabels  = [u'%d\N{DEGREE SIGN}' % d for d in deltaoricenters]
clrs_deltaori   = plt.cm.plasma(np.linspace(0,0.85,len(deltaorigroups)))

sessions_GR     = [ses for ses in sessions if ses.sessiondata['protocol'][0]=='GR']
print('%d of %d grating sessions are GR' % (len(sessions_GR),nSessions))
gr_celldata     = {ses.session_id:ses.celldata for ses in sessions_GR} #pref ori from GR, used for SP below
sessions_GR     = [set_delta_pref(ses) for ses in sessions_GR]
binsdRF,bin_dist_deltaori_GR = bin_deltarf_by_deltaori(sessions_GR,deltaorigroups,corr_type,rf_type,
                                                       binresolution,min_counts,tuned_thr,r2_thr=0)
near_rf,far_rf  = binsdRF<20,(binsdRF>=30) & (binsdRF<50)

#%% Plot and test: GR
neardiff_GR = plot_and_test_deltarf_by_deltaori(bin_dist_deltaori_GR,binsdRF,'GR',
                                                {'noise_corr':'Noise correlation','noise_cov':'Noise covariance'}[corr_type])

#%% Fig S4i: V1-V1 only, one panel, with legend statistics
d11     = neardiff_GR[:,:,areapairs.index('V1-V1')]
mu,se   = np.nanmean(d11,axis=1),np.nanstd(d11,axis=1,ddof=1)/np.sqrt(np.sum(~np.isnan(d11),axis=1))
fig,ax  = plt.subplots(1,1,figsize=panel_figsize())
ax.plot(deltaoricenters,d11,color='0.8',lw=0.3,zorder=0)
ax.errorbar(deltaoricenters,mu,yerr=se,color='k',marker='o',ms=3,lw=1)
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xticks([0,45,90]); ax.set_xlabel(u'Δ pref. orientation (deg)')
ax.set_ylabel(u'%s\nnear - far ΔRF' % {'noise_corr':'Noise correlation','noise_cov':'Noise covariance'}[corr_type])
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NearFar_deltaRF_GR_V1V1')
rows    = legend_A3 + [('A3_V1V1','corr_type',corr_type)]
for ig in range(len(deltaoricenters)):
    v = d11[ig][~np.isnan(d11[ig])]
    rows += [('A3_V1V1','nearfar_%g_%s' % (deltaoricenters[ig],k),x) for k,x in [('mean',v.mean()),('sem',se[ig]),('n',len(v)),('p',stats.wilcoxon(v)[1])]]
save_legend_stats(rows,os.path.join(figdir,'legend_stats.csv'))

#%% #####################################################################################################
# (3b) COVARIANCE VS DELTA RF IN SPONTANEOUS ACTIVITY (SP)
# #######################################################################################################

#%% Load the SP sessions computed in 07a:
sessions    = load_pickles('SPsession_')
nSessions   = len(sessions)
print('%d SP sessions loaded from %s' % (nSessions,resultdir))

#%% Covariance (first FA mode removed per area) as a function of delta RF, per area pair:
# corr_type   = 'noise_cov'
corr_type   = 'trace_corr'
[_,_,_,bin_dist_mean_ses,bin_dist_count_ses,binsdRF,_,_,_,_,_] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,
                        binresolution=binresolution,normalize=False,absolute=False,
                        shufflefield=None,r2_thr=0.1,tuned_thr=0.025)
                        # ,tuned_thr=tuned_thr

fig = plot_corr_radial_tuning_areas_sessions(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,
                                             areapairs,layerpairs,projpairs,min_counts=min_counts)
my_savefig(fig,figdir,'RadialTuning_areas_SP_%s_mean_sessions' % (corr_type))

fig = plot_corr_radial_tuning_areas(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,areapairs,layerpairs,projpairs)
my_savefig(fig,figdir,'RadialTuning_ExponentialFits_areas_SP_%s_mean' % (corr_type))

#%% Test per area pair: covariance near (delta RF < 20 deg) vs far (30-50 deg):
bin_dist_data_ses = bin_dist_mean_ses.copy()
bin_dist_data_ses[bin_dist_count_ses<min_counts] = np.nan
near,far    = binsdRF<20,(binsdRF>=30) & (binsdRF<50)
for iap,areapair in enumerate(areapairs):
    yv   = bin_dist_data_ses[:,:,iap,0,0]
    diff = np.nanmean(yv[:,near],axis=1) - np.nanmean(yv[:,far],axis=1)
    diff = diff[~np.isnan(diff)]
    if len(diff)>=5:
        print('SP %s: covariance near - far delta RF = %.4f +- %.4f (n=%d sessions), Wilcoxon p=%.2g' % (
              areapair,np.mean(diff),np.std(diff)/np.sqrt(len(diff)),len(diff),stats.wilcoxon(diff)[1]))

#%% Delta RF dependence per difference in preferred orientation, preferred orientation taken from GR
# (SP sessions with a GR session (not GN) of the same neurons, matched on cell_id):
sessions_GRmatch = [set_delta_pref(ses,gr_celldata[ses.session_id]) for ses in sessions if ses.session_id in gr_celldata]
print('%d of %d SP sessions have GR preferred orientations' % (len(sessions_GRmatch),nSessions))
binsdRF,bin_dist_deltaori_SP = bin_deltarf_by_deltaori(sessions_GRmatch,deltaorigroups,corr_type,rf_type,
                                                       binresolution,min_counts,tuned_thr=0.025,r2_thr=0.1)

#%% Plot and test: SP
neardiff_SP = plot_and_test_deltarf_by_deltaori(bin_dist_deltaori_SP,binsdRF,'SP','Covariance (SP)')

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

#%% TODO (analysis plan 9.2.3, Fig. 6): per-stimulus DT*PC prediction of noise correlations (05c/05d) for
# V1-PM pairs (and AL/RSP pairs); needs the 05c computation run on dataset A_3_all instead of A_2_V1only.
