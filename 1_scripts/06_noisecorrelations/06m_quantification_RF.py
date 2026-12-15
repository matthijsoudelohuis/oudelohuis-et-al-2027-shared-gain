"""
Quantifies receptive fields across V1 and PM in GR/GN sessions (supporting the delta-RF analyses
in 06f/06g): fraction of neurons with a receptive field, retinotopic maps, the distribution of
receptive-field distances per area pair, RF scatter relative to neuropil, and RF size.
"""

#%% ###################################################
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statannotations.Annotator import Annotator

from sharedgain.loaddata.session_info import filter_sessions
from sharedgain.utils.rf_lib import *
from sharedgain.utils.pair_lib import compute_pairwise_anatomical_distance, compute_pairwise_delta_rf
from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('06j_quantification_RF','out')

#%% Load all GR and GN sessions with receptive fields in V1 and PM:
sessions,nSessions = filter_sessions(protocols = ['GR','GN'],session_rf=True,filter_areas=['V1','PM'])

r2_thr = 0.1 #R2 of the 2D gaussian fit

#%% Interpolation of receptive fields:
sessions = compute_pairwise_anatomical_distance(sessions)

sessions = smooth_rf(sessions,r2_thr=r2_thr,radius=50,rf_type='Fneu',mincellsFneu=5)
sessions = exclude_outlier_rf(sessions)
sessions = replace_smooth_with_Fsig(sessions)

#%% Fraction of receptive fields per session:
for rf_type in ['F','Fneu','Fsmooth']:
    [fig,rf_frac] = plot_RF_frac(sessions,rf_type=rf_type,r2_thr=r2_thr)
    my_savefig(fig,figdir,'RF_fraction_%s' % rf_type)

#%% Retinotopic mapping within V1 and PM:
rf_type = 'Fsmooth'
for ises in range(nSessions):
    fig = plot_rf_plane(sessions[ises].celldata,r2_thr=r2_thr,rf_type=rf_type)
    my_savefig(fig,figdir,'V1_PM_plane_%s_%s' % (sessions[ises].session_id,rf_type))
    plt.close(fig)

#%% Locations of receptive fields on the screen:
rf_type = 'F'
for ises in range(nSessions):
    fig = plot_rf_screen(sessions[ises].celldata,r2_thr=r2_thr,rf_type=rf_type)
    my_savefig(fig,figdir,'RF_gauss_screen_%s_%s' % (sessions[ises].session_id,rf_type))
    plt.close(fig)

#%% Distribution of delta receptive fields per area pair, each session one line:
sessions    = compute_pairwise_delta_rf(sessions,rf_type='F')
areapairs   = ['V1-V1','PM-PM','V1-PM']
fig = plot_delta_rf_across_sessions(sessions,areapairs,r2_thr=r2_thr,rf_type='F')
my_savefig(fig,figdir,'DeltaRF_Areapairs_%dsessions' % nSessions)

#%% RF scatter of individual neurons relative to the neuropil RF:
celldata    = pd.concat([ses.celldata for ses in sessions]).reset_index(drop=True)
celldata    = celldata.drop_duplicates(subset='cell_id', keep="first") #remove cells recorded in multiple protocols
celldata    = celldata[~np.isnan(celldata['rf_az_Fneu'])]

r2data      = celldata['rf_r2_F']
dev_az      = np.abs(celldata['rf_az_F'] - celldata['rf_az_Fneu'])
dev_el      = np.abs(celldata['rf_el_F'] - celldata['rf_el_Fneu'])
dev_rf      = np.sqrt(dev_az**2 + dev_el**2)

areas       = ['V1','PM']
clrs_areas  = get_clr_areas(areas)
spat_dims   = {'az':dev_az,'el':dev_el,'rf':dev_rf}
thrs        = [25,50]

fig,axes   = plt.subplots(2,3,figsize=(25.4*cm,17.8*cm))
for iarea,area in enumerate(areas):
    idx = celldata['roi_name'] == area
    for ispat_dim,(spat_dim,dev) in enumerate(spat_dims.items()):
        ax = axes[iarea,ispat_dim]
        ax.scatter(r2data[idx],dev[idx],s=3,alpha=0.2,color=clrs_areas[iarea])
        ax.set_ylim([0,100])
        if spat_dim == 'rf':
            ax.axhline(y=thrs[iarea],color='black',linewidth=1,linestyle='--')
        ax.set_title(area + ' ' + spat_dim)
        ax.set_xlabel('RF fit R2')
        ax.set_ylabel('RF scatter (deg)')
plt.tight_layout()
my_savefig(fig,figdir,'RF_scatter_vs_r2')

#%% Distance of individual cell RFs from neuropil RF:
fig,axes = plt.subplots(1,4,figsize=(20.3*cm,5.1*cm))
for iarea,area in enumerate(areas):
    idx = celldata['roi_name']==area
    for idim,dim in enumerate(['az','el']):
        ax = axes[iarea*2+idim]
        ax.hist(celldata['rf_%s_F' % dim][idx] - celldata['rf_%s_Fneu' % dim][idx],
                bins=np.arange(-200,200,step=5),density=True,color=clrs_areas[iarea])
        ax.set_title('%s - %s' % (area,{'az':'Azimuth','el':'Elevation'}[dim]))
plt.suptitle('RF Scatter vs Neuropil')
plt.tight_layout()
my_savefig(fig,figdir,'RF_jitter_hist')

#%% RF scatter as a function of the R2 threshold:
r2_thrs     = np.arange(0,0.8,0.05)
jitterdata  = np.full((2,2,len(r2_thrs)),np.nan)
for ithr,thr in enumerate(r2_thrs):
    for iarea,area in enumerate(areas):
        idx = np.logical_and(celldata['roi_name']==area,r2data>thr)
        jitterdata[0,iarea,ithr] = np.nanmedian(dev_az[idx])
        jitterdata[1,iarea,ithr] = np.nanmedian(dev_el[idx])

fig,axes = plt.subplots(1,2,figsize=(20.3*cm,7.6*cm))
for idim,dimlabel in enumerate(['Azimuth','Elevation']):
    ax = axes[idim]
    for iarea,area in enumerate(areas):
        ax.plot(r2_thrs,jitterdata[idim,iarea,:],linewidth=2,color=clrs_areas[iarea],label=area)
    ax.set_xlabel('R2 threshold')
    ax.set_ylabel('RF jitter (median, deg)')
    ax.set_ylim([0,50])
    ax.axvline(r2_thr,color='k',linestyle='--')
    ax.set_title(dimlabel)
axes[0].legend(frameon=False)
plt.tight_layout()
my_savefig(fig,figdir,'RF_jitter_vs_r2thr')

#%% RF size difference between V1 and PM:
for ses in sessions:
    ses.celldata['rf_size'] = np.abs(ses.celldata['rf_sx_Fgauss'] * ses.celldata['rf_sy_Fgauss'])
celldata    = pd.concat([ses.celldata for ses in sessions]).reset_index(drop=True)
celldata    = celldata.drop_duplicates(subset='cell_id', keep="first")
celldata_rf = celldata[celldata['rf_r2_Fgauss'] > 0.2]

fig,ax   = plt.subplots(1,2,figsize=(15.2*cm,7.6*cm))
sns.boxplot(data=celldata_rf,x="roi_name",y="rf_sx_Fgauss",palette=clrs_areas,ax=ax[0],order=areas,showfliers=False)
sns.boxplot(data=celldata_rf,x="roi_name",y="rf_sy_Fgauss",palette=clrs_areas,ax=ax[1],order=areas,showfliers=False)
ax[0].set_ylabel('RF size\n(azimuth)')
ax[1].set_ylabel('RF size\n(elevation)')
for a in ax:
    a.set_xlabel('area')
    a.set_ylim([0,50])
plt.tight_layout()
my_savefig(fig,figdir,'V1_PM_rf_xysize_boxplot')

for area in areas:
    idx = celldata_rf['roi_name'] == area
    print('Median RF size for %s: azimuth %.2f deg, elevation %.2f deg, area %.2f sq. deg' % (area,
          np.median(celldata_rf.loc[idx,'rf_sx_Fgauss']),np.median(celldata_rf.loc[idx,'rf_sy_Fgauss']),
          np.median(celldata_rf.loc[idx,'rf_size'])))

#%% RF area (squared degrees) with statistical test:
fig,ax   = plt.subplots(1,1,figsize=(7.6*cm,7.6*cm))
sns.boxplot(data=celldata_rf,x="roi_name",y="rf_size",palette=clrs_areas,ax=ax,order=areas,showfliers=False)
annotator = Annotator(ax, [('V1','PM')], data=celldata_rf, x="roi_name", y="rf_size", order=areas)
annotator.configure(test='Mann-Whitney', text_format='star', loc='inside')
annotator.apply_and_annotate()
ax.set_xlabel('area')
ax.set_ylabel('RF size\n(squared degrees)')
ax.set_ylim([0,1000])
plt.tight_layout()
my_savefig(fig,figdir,'V1_PM_rf_size_boxplot')

