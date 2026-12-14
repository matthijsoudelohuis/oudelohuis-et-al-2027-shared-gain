"""
Tuning-dependent noise correlations in grating sessions (dataset A): noise correlation as a
function of the difference in preferred orientation for untuned and tuned neurons, within and
across areas, and noise correlation as a function of signal correlation and joint population
coupling (product of the two neurons' population coupling).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic,binned_statistic_2d

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.corr_lib import *
from sharedgain.utils.pair_lib import filter_2d_areapair
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('06a_NC_tuning_dependence','out')

#%% Load dataset A (grating sessions; tuning metrics and population coupling already in celldata):
dataset_name = 'dataset_A_3_all'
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

areapairs   = ['V1-V1','PM-PM','V1-PM']
extremefrac = 15
binedges    = np.arange(0,360+22.5,22.5)-22.5/2
tunelabels  = ['All','Untuned','Tuned']
data        = np.full((nSessions,len(areapairs),len(oris),len(tunelabels)),np.nan)

for ises in range(nSessions):
    celldata    = sessions[ises].celldata
    sessions[ises].delta_pref = np.abs(np.subtract.outer(celldata['pref_ori'].values,celldata['pref_ori'].values))

    idx_unt     = celldata['tuning_var']<np.percentile(celldata['tuning_var'],extremefrac)
    idx_tune    = celldata['tuning_var']>np.percentile(celldata['tuning_var'],100-extremefrac)
    tunefilters = [np.ones((len(celldata),len(celldata)),dtype=bool),
                   np.outer(idx_unt,idx_unt),
                   np.outer(idx_tune,idx_tune)]

    nanfilter   = np.all((~np.isnan(sessions[ises].noise_corr),~np.isnan(sessions[ises].delta_pref)),axis=0)

    for iap,areapair in enumerate(areapairs):
        areafilter      = filter_2d_areapair(sessions[ises],areapair)
        for itune,tunefilter in enumerate(tunefilters):
            cellfilter  = np.all((areafilter,tunefilter,nanfilter),axis=0)
            if np.sum(cellfilter)>0:
                data[ises,iap,:,itune] = binned_statistic(x=sessions[ises].delta_pref[cellfilter].flatten(),
                                            values=sessions[ises].noise_corr[cellfilter].flatten(),
                                            statistic='mean',bins=binedges)[0]

#%% Untuned vs tuned neurons (V1-V1):
clrs    = ['black','blue','green']
iap     = 0

fig,ax = plt.subplots(1,1,figsize=(4.5*cm,4*cm))
handles = []
for itune in [1,2]:
    handles.append(shaded_error(ax=ax,x=oris,y=np.roll(data[:,iap,:,itune],8,axis=1),center='mean',error='std',color=clrs[itune]))
ax.set_xlabel(r'$\Delta$ pref. ori')
ax.set_ylabel('noise correlation')
ax.set_ylim([0,my_ceil(np.nanmax(data[:,iap,:,:]),2)])
ax.legend(handles,tunelabels[1:],frameon=False,loc='upper right')
sns.despine(trim=False,top=True,right=True,offset=3)
ax.set_xticks(oris[::2],(oris[::2]-180).astype(int),rotation=45)
ax.set_xlim([0,360])
plt.tight_layout()
my_savefig(fig, figdir, 'NC_deltaOri_%s_tuningperc_%dsessions' % (areapairs[iap],nSessions))

#%% Within and across area tuning-dependent noise correlations (tuned neurons):
clrs_areapairs = get_clr_area_pairs(areapairs)
itune   = 2

fig,ax = plt.subplots(1,1,figsize=(4.5*cm,4*cm))
handles  = []
for iap,areapair in enumerate(areapairs):
    handles.append(shaded_error(ax=ax,x=oris,y=np.roll(data[:,iap,:,itune],8,axis=1),center='mean',error='sem',color=clrs_areapairs[iap]))
ax.set_xlabel(r'$\Delta$ pref. ori')
ax.set_ylabel('noise correlation')
ax.set_ylim([0.0,my_ceil(np.nanmax(data[:,:,:,itune]),3)])
ax_nticks(ax,4)
ax.legend(handles,areapairs,frameon=False,loc='upper right')
sns.despine(trim=False,top=True,right=True,offset=3)
ax.set_xticks(oris[::2],(oris[::2]-180).astype(int),rotation=45)
ax.set_xlim([0,360])
plt.tight_layout()
my_savefig(fig, figdir, 'NC_deltaOri_areapairs_%dsessions' % nSessions)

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
nAreaPairs  = len(areapairs)
x,y         = [np.linspace(-1,1,20),np.linspace(-0.15,0.5,20)] #x: signal correlation, y: joint coupling
X,Y         = np.meshgrid(y,x)

data2d      = np.full((nSessions,nAreaPairs,len(x)-1,len(y)-1),np.nan)
for ises in range(nSessions):
    tunefilter  = np.outer(sessions[ises].celldata['OSI']>tunethr,sessions[ises].celldata['OSI']>tunethr)
    nanfilter   = np.all((~np.isnan(sessions[ises].sig_corr),
                          ~np.isnan(sessions[ises].joint_coupling),
                          ~np.isnan(sessions[ises].noise_corr)),axis=0)
    for iap,areapair in enumerate(areapairs):
        areafilter  = filter_2d_areapair(sessions[ises],areapair)
        cellfilter  = np.all((areafilter,tunefilter,nanfilter),axis=0)
        if np.sum(cellfilter)>0:
            data2d[ises,iap,:,:] = binned_statistic_2d(sessions[ises].sig_corr[cellfilter].flatten(),
                                                       sessions[ises].joint_coupling[cellfilter].flatten(),
                                                       sessions[ises].noise_corr[cellfilter].flatten(),
                                                       statistic='mean', bins=[x,y])[0]

#%%
cmaplim = 0.5
fig,axes = plt.subplots(1,nAreaPairs,figsize=(nAreaPairs*7.6*cm,7.6*cm))
for iap,areapair in enumerate(areapairs):
    ax = axes[iap]
    pcm = ax.pcolor(X,Y,np.nanmean(data2d[:,iap,:,:],axis=0),vmin=-cmaplim,vmax=cmaplim,cmap='bwr')
    ax.set_facecolor('gray')
    if iap==0:
        ax.set_ylabel('Signal correlation')
    ax.set_xlabel('Joint coupling')
    ax.set_title('%s' % areapair)
    ax.axhline(0,c='k',lw=0.25,ls='--')
    ax.axvline(0,c='k',lw=0.25,ls='--')
    if iap==nAreaPairs-1:
        cb_ax = fig.add_axes([0.98, 0.5, 0.01, 0.3])
        cb = fig.colorbar(pcm, cax=cb_ax, shrink=0.5)
        cb.ax.tick_params(labelsize=7)
sns.despine(fig=fig, top=True, right=True,offset=3)
fig.tight_layout()
my_savefig(fig,figdir,'GR_Signal_Coupling_NC_Areapairs_%dsessions' % (nSessions))

#%% TODO (analysis plan 6.4.2): tuned noise correlations only for co-tuned AND co-coupled pairs
# Split pairs by joint tuning (both tuned / not) and joint coupling (both coupled / not) and show the
# noise correlation vs delta pref. ori curves for each of the four groups. Prediction: tuning dependence
# only for pairs that are both tuned and both population-coupled.

