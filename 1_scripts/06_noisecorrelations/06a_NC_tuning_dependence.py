"""
Tuning-dependent noise correlations in grating sessions (dataset A): noise correlation as a
function of the difference in preferred orientation for untuned and tuned neurons, within and
across areas, noise correlation as a function of signal correlation and joint population
coupling (product of the two neurons' population coupling), the OSI distribution (plan 6.4.1), and
tuning dependence split by co-tuning and co-coupling (plan 6.4.2).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import binned_statistic,binned_statistic_2d

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.corr_lib import *
from sharedgain.utils.pair_lib import filter_2d_areapair
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('06a_NC_tuning_dependence','out')

#%% Load dataset A (grating sessions; tuning metrics and population coupling already in celldata):
# dataset_name = 'dataset_A_3_all'
dataset_name = 'dataset_A_2_V1only'
# dataset_name = 'dataset_A_1_exampleses'
data        = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),dataset_name + '.npz'),allow_pickle=True)
sessions    = data['sessions']
nSessions   = len(sessions)

oris        = np.sort(sessions[0].trialdata['Orientation'].unique())

#%% ########################## Compute signal and noise correlations: ###################################
# signal correlation: split-half; noise correlation: computed per orientation, then averaged
sessions    = compute_signal_noise_correlation(sessions,filter_stationary=False,uppertriangular=False)

#%% #########################################################################################
# Noise correlations as a function of the difference in preferred direction, for all neurons and
# for the bottom and top tuned neurons (tuning_var percentiles), per area pair

# areapairs   = ['V1-V1','PM-PM','V1-PM']
extremefrac = 15
binedges    = np.arange(0,360+22.5,22.5)-22.5/2
tunelabels  = ['All','Untuned','Tuned']
data        = np.full((nSessions,len(oris),len(tunelabels)),np.nan)

for ises in range(nSessions):
    celldata    = sessions[ises].celldata
    sessions[ises].delta_pref = np.abs(np.subtract.outer(celldata['pref_ori'].values,celldata['pref_ori'].values))

    idx_unt     = celldata['tuning_var']<np.percentile(celldata['tuning_var'],extremefrac)
    idx_tune    = celldata['tuning_var']>np.percentile(celldata['tuning_var'],100-extremefrac)
    tunefilters = [np.ones((len(celldata),len(celldata)),dtype=bool),
                   np.outer(idx_unt,idx_unt),
                   np.outer(idx_tune,idx_tune)]

    nanfilter   = np.all((~np.isnan(sessions[ises].noise_corr),~np.isnan(sessions[ises].delta_pref)),axis=0)

    # for iap,areapair in enumerate(areapairs):
        # areafilter      = filter_2d_areapair(sessions[ises],areapair)
    for itune,tunefilter in enumerate(tunefilters):
        cellfilter  = np.all((tunefilter,nanfilter),axis=0)
        if np.sum(cellfilter)>0:
            data[ises,:,itune] = binned_statistic(x=sessions[ises].delta_pref[cellfilter].flatten(),
                                        values=sessions[ises].noise_corr[cellfilter].flatten(),
                                        statistic='mean',bins=binedges)[0]

#%% Untuned vs tuned neurons (V1-V1):
clrs    = ['black','blue','green']
iap     = 0

fig,ax = plt.subplots(1,1,figsize=(4.5*cm,4*cm))
handles = []
for itune in [0,1,2]:
    handles.append(shaded_error(ax=ax,x=oris,y=np.roll(data[:,:,itune],8,axis=1),center='mean',error='std',color=clrs[itune]))
ax.set_xlabel(r'$\Delta$ pref. ori')
ax.set_ylabel('noise correlation')
ax.set_ylim([0,my_ceil(np.nanmax(data[:,:,:]),2)])
ax.legend(handles,tunelabels[1:],frameon=False,loc='upper right')
sns.despine(trim=False,top=True,right=True,offset=3)
ax.set_xticks(oris[::2],(oris[::2]-180).astype(int),rotation=45)
ax.set_xlim([0,360])
plt.tight_layout()
my_savefig(fig, figdir, 'NC_deltaOri_V1_tuningperc_%dsessions' % (nSessions))

# #%% Within and across area tuning-dependent noise correlations (tuned neurons):
# clrs_areapairs = get_clr_area_pairs(areapairs)
# itune   = 2

# fig,ax = plt.subplots(1,1,figsize=(4.5*cm,4*cm))
# handles  = []
# for iap,areapair in enumerate(areapairs):
#     handles.append(shaded_error(ax=ax,x=oris,y=np.roll(data[:,iap,:,itune],8,axis=1),center='mean',error='sem',color=clrs_areapairs[iap]))
# ax.set_xlabel(r'$\Delta$ pref. ori')
# ax.set_ylabel('noise correlation')
# ax.set_ylim([0.0,my_ceil(np.nanmax(data[:,:,:,itune]),3)])
# ax_nticks(ax,4)
# ax.legend(handles,areapairs,frameon=False,loc='upper right')
# sns.despine(trim=False,top=True,right=True,offset=3)
# ax.set_xticks(oris[::2],(oris[::2]-180).astype(int),rotation=45)
# ax.set_xlim([0,360])
# plt.tight_layout()
# my_savefig(fig, figdir, 'NC_deltaOri_areapairs_%dsessions' % nSessions)

#%% #########################################################################################
# Noise correlation as a function of signal correlation and joint coupling (pop_coupling_i * pop_coupling_j)

for ises,ses in enumerate(sessions):
    sessions[ises].joint_coupling = np.outer(ses.celldata['pop_coupling'].values,ses.celldata['pop_coupling'].values)

#%% Example session: scatter of noise correlation vs joint coupling and vs signal correlation (tuned pairs)
ises        = 0
tunethr     = 0.5
subsample   = 100
idx_N       = np.outer(sessions[ises].celldata['OSI']>tunethr,sessions[ises].celldata['OSI']>tunethr)

fig,axes = plt.subplots(1,2,figsize=(15.2*cm,7.6*cm))
ax = axes[0]
ax.scatter(sessions[ises].joint_coupling[idx_N].flatten()[::subsample],sessions[ises].noise_corr[idx_N].flatten()[::subsample],c='k',s=1)
ax.set_xlabel('Joint coupling')
ax.set_ylabel('Noise correlation')
ax = axes[1]
ax.scatter(sessions[ises].sig_corr[idx_N].flatten()[::subsample],sessions[ises].noise_corr[idx_N].flatten()[::subsample],c='k',s=1)
ax.set_xlabel('Signal correlation')
ax.set_ylabel('Noise correlation')
sns.despine(fig=fig, top=True, right=True,offset=3)
plt.tight_layout()

#%% 2D binned map: mean noise correlation per (signal correlation, joint coupling) bin, per area pair
x,y         = [np.linspace(-1,1,20),np.linspace(-0.15,0.5,20)] #x: signal correlation, y: joint coupling
X,Y         = np.meshgrid(y,x)

data2d      = np.full((nSessions,len(x)-1,len(y)-1),np.nan)
for ises in range(nSessions):
    tunefilter  = np.outer(sessions[ises].celldata['OSI']>tunethr,sessions[ises].celldata['OSI']>tunethr)
    nanfilter   = np.all((~np.isnan(sessions[ises].sig_corr),
                          ~np.isnan(sessions[ises].joint_coupling),
                          ~np.isnan(sessions[ises].noise_corr)),axis=0)
    cellfilter  = np.all((tunefilter,nanfilter),axis=0)
    if np.sum(cellfilter)>0:
        data2d[ises,:,:] = binned_statistic_2d(sessions[ises].sig_corr[cellfilter].flatten(),
                                                    sessions[ises].joint_coupling[cellfilter].flatten(),
                                                    sessions[ises].noise_corr[cellfilter].flatten(),
                                                    statistic='mean', bins=[x,y])[0]

#%%
cmaplim = 0.5
fig,axes = plt.subplots(1,figsize=(7.6*cm,7.6*cm))
ax = axes
pcm = ax.pcolor(X,Y,np.nanmean(data2d[:,:,:],axis=0),vmin=-cmaplim,vmax=cmaplim,cmap='bwr')
ax.set_facecolor('gray')
if iap==0:
    ax.set_ylabel('Signal correlation')
ax.set_xlabel('Joint coupling')
# ax.set_title('%s' % areapair)
ax.axhline(0,c='k',lw=0.25,ls='--')
ax.axvline(0,c='k',lw=0.25,ls='--')
# if iap==nAreaPairs-1:
cb_ax = fig.add_axes([0.98, 0.5, 0.01, 0.3])
cb = fig.colorbar(pcm, cax=cb_ax, shrink=0.5)
cb.ax.tick_params(labelsize=7)
sns.despine(fig=fig, top=True, right=True,offset=3)
fig.tight_layout()
# my_savefig(fig,figdir,'GR_Signal_Coupling_NC_Areapairs_%dsessions' % (nSessions))

#%% OSI distribution (analysis plan 6.4.1): skewed, with few strongly tuned neurons
celldata_all = pd.concat([ses.celldata for ses in sessions]).reset_index(drop=True)
fig,axes = plt.subplots(1,2,figsize=(10*cm,4.5*cm))
for ax,metric in zip(axes,['OSI','gOSI']):
    vals = celldata_all[metric].dropna().to_numpy()
    ax.hist(vals,bins=np.arange(0,1.0001,0.025),color='grey',density=True)
    ax.axvline(np.median(vals),color='k',ls='--',lw=0.75)
    ax.set_xlabel(metric)
    ax.set_title('median %.2f, skew %.2f' % (np.median(vals),stats.skew(vals)),fontsize=7)
    print('%s: median %.3f, skewness %.2f, fraction > 0.5: %.3f (n=%d neurons)' % (
          metric,np.median(vals),stats.skew(vals),np.mean(vals>0.5),len(vals)))
axes[0].set_ylabel('Density')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'OSI_distribution_%dsessions' % nSessions)

#%% Tuning dependence only for co-tuned AND co-coupled pairs (analysis plan 6.4.2)
# Per session, neurons are tuned / untuned (top / bottom tercile of tuning_var) and coupled / uncoupled
# (top / bottom tercile of pop_coupling). Pairs where both neurons are in the same tuning and coupling
# class form four groups. Noise correlation is binned by the difference in preferred orientation
# (0-90 deg, direction ignored). Prediction: tuning dependence only for co-tuned, co-coupled pairs.
grouplabels     = ['Tuned, coupled','Tuned, uncoupled','Untuned, coupled','Untuned, uncoupled']
dori_bins       = np.arange(0,90+22.5,22.5)
dori_binedges   = np.append(dori_bins-11.25,90+11.25)
data_groups     = np.full((nSessions,len(grouplabels),len(dori_bins)),np.nan)
min_pairs       = 20

for ises,ses in enumerate(sessions):
    celldata    = ses.celldata
    dori        = np.abs(np.subtract.outer(celldata['pref_ori'].values,celldata['pref_ori'].values))
    dori        = np.abs(np.mod(dori+90,180)-90)    #orientation difference 0-90 deg
    tv,pc       = celldata['tuning_var'].values,celldata['pop_coupling'].values
    tuned       = tv>np.nanpercentile(tv,200/3)
    untuned     = tv<np.nanpercentile(tv,100/3)
    coupled     = pc>np.nanpercentile(pc,200/3)
    uncoupled   = pc<np.nanpercentile(pc,100/3)
    nanfilter   = ~np.isnan(ses.noise_corr) & ~np.eye(len(celldata),dtype=bool)
    for igroup,(tfilt,cfilt) in enumerate([(tuned,coupled),(tuned,uncoupled),(untuned,coupled),(untuned,uncoupled)]):
        nfilt       = tfilt & cfilt
        pairfilter  = np.outer(nfilt,nfilt) & nanfilter
        if np.sum(pairfilter)==0:
            continue
        binmean     = binned_statistic(dori[pairfilter],ses.noise_corr[pairfilter],statistic='mean',bins=dori_binedges)[0]
        bincount    = binned_statistic(dori[pairfilter],ses.noise_corr[pairfilter],statistic='count',bins=dori_binedges)[0]
        binmean[bincount<min_pairs] = np.nan
        data_groups[ises,igroup,:] = binmean

#Tuning modulation of noise correlation: NC(co-tuned, 0 deg) - NC(orthogonal, 90 deg), per session:
tunemod = data_groups[:,:,0] - data_groups[:,:,-1]

#%% Plot the four groups:
clrs_groups = ['#D55E00','#E69F00','#0072B2','#56B4E9']
fig,axes = plt.subplots(1,2,figsize=(12*cm,5*cm),gridspec_kw={'width_ratios':[1.4,1]})
ax = axes[0]
handles = []
for igroup in range(len(grouplabels)):
    handles.append(shaded_error(ax=ax,x=dori_bins,y=data_groups[:,igroup,:],center='mean',error='sem',color=clrs_groups[igroup]))
ax.set_xlabel(r'$\Delta$ pref. ori (deg)')
ax.set_ylabel('Noise correlation')
ax.set_xticks(dori_bins[::2])
ax.legend(handles,grouplabels,frameon=False,fontsize=6,loc='upper right')

ax = axes[1]
for igroup in range(len(grouplabels)):
    vals = tunemod[:,igroup]
    ax.scatter(np.full(nSessions,igroup)+np.random.uniform(-0.1,0.1,nSessions),vals,s=4,color=clrs_groups[igroup],alpha=0.6)
    ax.errorbar(igroup,np.nanmean(vals),yerr=np.nanstd(vals)/np.sqrt(np.sum(~np.isnan(vals))),color='k',marker='o',ms=3)
    vals = vals[~np.isnan(vals)]
    if len(vals)>=5:
        p = stats.wilcoxon(vals)[1]
        ax.text(igroup,np.nanmax(tunemod)*1.1,'%s' % ('***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'),ha='center',fontsize=6)
        print('%s: NC(0) - NC(90) = %.4f +- %.4f (mean +- sem, n=%d sessions), Wilcoxon p=%.2g' % (
              grouplabels[igroup],np.mean(vals),np.std(vals)/np.sqrt(len(vals)),len(vals),p))
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xticks(range(len(grouplabels)))
ax.set_xticklabels(grouplabels,rotation=45,ha='right',fontsize=6)
ax.set_ylabel(r'NC(0$^\circ$) - NC(90$^\circ$)')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NC_deltaOri_tuned_coupled_groups_%dsessions' % nSessions)

#Is tuning modulation larger for co-tuned coupled than co-tuned uncoupled pairs?
ok = ~np.isnan(tunemod[:,0]) & ~np.isnan(tunemod[:,1])
print('Tuned coupled vs tuned uncoupled: Wilcoxon signed-rank p=%.2g (n=%d sessions)' % (stats.wilcoxon(tunemod[ok,0],tunemod[ok,1])[1],np.sum(ok)))
