# -*- coding: utf-8 -*-
"""
This script analyzes noise correlations in a multi-area calcium imaging
dataset with labeled projection neurons. The visual stimuli are oriented gratings.
Matthijs Oude Lohuis, 2023, Champalimaud Center
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from scipy.stats import zscore
from sklearn.cross_decomposition import CCA

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.CCAlib import *
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('09b_CCA_interarea','out')
#%% 
#        #####     #    ######     ######     #    #######    #    
#       #     #   # #   #     #    #     #   # #      #      # #   
#       #     #  #   #  #     #    #     #  #   #     #     #   #  
#       #     # #     # #     #    #     # #     #    #    #     # 
#       #     # ####### #     #    #     # #######    #    ####### 
#       #     # #     # #     #    #     # #     #    #    #     # 
#######  #####  #     # ######     ######  #     #    #    #     # 


#%% Load an example session: 
data = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_B_1_exampleses' + '.npz'),allow_pickle=True)
sessions = data['sessions']

#%% Load all sessions:
data = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_B_2_all' + '.npz'),allow_pickle=True)
sessions = data['sessions']

#%%
 #     #    #       #     #  #####
 #     #   ##       #     # #     #
 #     #  # #       #     #       #
 #     #    #       #     #  #####
  #   #     #        #   #  #
   # #      #         # #   #
    #     #####        #    #######

#%% MCCA of V1 and V2 in dataset B (overwrites sessions/areas/ses/oris from above):
data = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_B_2_all' + '.npz'),allow_pickle=True)
sessions = data['sessions']

#%%
areas       = ['V1','V2']

ises        = 1
ses         = sessions[ises]

prePCA      = 50
Xs          = []
pcas        = [] #per-area prePCA (None if no prePCA), kept to map the gain axis into MCCA space
idx_N_area  = {area: np.array(ses.celldata['roi_name'] == area) for area in areas} #same neurons for MCCA and gain axis
for iarea,area in enumerate(areas):
    idx_N           = idx_N_area[area]

    X               = ses.respmat[idx_N,:].T
    X               = zscore(X,axis=0)  #Z score activity for each neuron

    pca             = None
    if prePCA:
        pca         = PCA(n_components=np.min([prePCA,X.shape[1]]))
        X           = pca.fit_transform(X)

    Xs.append(X)
    pcas.append(pca)

#%% Multi views: regularized MCCA (sharedgain.utils.CCAlib.mcca, as above)
reglam = 0.5 # regularization value of .5 for each view
cca_scores,cca_weights,canon_corrs = mcca(Xs,n_components=3,reg=reglam)

print('Canonical correlations (mean across area pairs, in-sample): %s' % np.round(canon_corrs,3))

#%% Gain axis per area in MCCA space: uniform gain, i.e. all neurons equally active
# For each area, take the population patterns in which every (z-scored) neuron has the same activity,
# equal to the lowest and highest population rate of the session, and map them through the same
# transformations as the data (prePCA, centering as in mcca, MCCA weights). The segment between the
# two points is that area's gain axis; it passes through the data mean (rate 0).
gain_segs   = [] #per area: 2 x 3 (start = lowest rate, end = highest rate) in MCCA space
gain_axes   = [] #per area: unit direction of the segment (rate increasing)
for iarea,area in enumerate(areas):
    poprate_z   = np.nanmean(zscore(ses.respmat[idx_N_area[area],:],axis=1),axis=0)
    g           = np.outer(np.percentile(poprate_z,[0,100]),np.ones(np.sum(idx_N_area[area])))
    if pcas[iarea] is not None:
        g       = pcas[iarea].transform(g)
    g           = (g - np.nanmean(Xs[iarea],axis=0)) @ cca_weights[iarea] #same centering as in mcca
    gain_segs.append(g)
    gain_axes.append((g[1]-g[0]) / np.linalg.norm(g[1]-g[0]))
    print('%s: gain axis (uniform gain) = %s' % (area,np.round(gain_axes[-1],2)))

#common gain axis for the camera view: average of the per-area unit axes
gain_axis   = np.mean(gain_axes,axis=0)
gain_axis   /= np.linalg.norm(gain_axis)
print('Angle between the V1 and V2 gain axes: %.1f deg' % np.degrees(np.arccos(np.clip(gain_axes[0] @ gain_axes[1],-1,1))))

#MCCA component signs are arbitrary: flip components such that the population rate increases along
#each of them (a reflection, the geometry is unchanged).
comp_signs  = np.where(gain_axis<0,-1,1)
cca_scores  = cca_scores * comp_signs
gain_segs   = [s * comp_signs for s in gain_segs]
gain_axes   = [g * comp_signs for g in gain_axes]
gain_axis   = gain_axis * comp_signs

#common axis limits for all areas (pooled scores), so one camera view fits all panels:
lims        = np.percentile(np.concatenate(cca_scores,axis=0),[1,99],axis=0).T #3 x 2

#%% 3D plot of the MCCA projections, rotated so that the gain axis (rate increasing) points upward
from mpl_toolkits.mplot3d import proj3d

def screen_angle(ax,vec):
    """Angle (deg) on screen of 3D data vector `vec` drawn from the center of the axes box."""
    c   = np.mean(lims,axis=1)
    x,y,_ = proj3d.proj_transform(*np.stack([c,c+vec]).T,ax.get_proj())
    return np.degrees(np.arctan2(y[1]-y[0],x[1]-x[0]))

def view_gain_up(ax,vec,tilt=25,elev0=25,azim0=55):
    """Set elev/azim/roll so that `vec` points straight up on screen (cone opening upward, rate
    increasing upward). The camera looks down onto the cone opening from `tilt` degrees (default 25)
    above the plane perpendicular to `vec`; the direction around `vec` is chosen as close as possible
    to the default view (elev0,azim0)."""
    aspect  = np.array(ax.get_box_aspect())
    g       = vec / np.diff(lims,axis=1).squeeze() * aspect #direction in (normalized) box coordinates
    g       /= np.linalg.norm(g)
    e0,a0   = np.radians([elev0,azim0])
    c0      = np.array([np.cos(e0)*np.cos(a0),np.cos(e0)*np.sin(a0),np.sin(e0)])
    u       = c0 - (c0 @ g) * g          #default camera direction, made perpendicular to the gain axis
    u       /= np.linalg.norm(u)
    cam     = np.cos(np.radians(tilt))*u + np.sin(np.radians(tilt))*g
    elev    = np.degrees(np.arcsin(cam[2]))
    azim    = np.degrees(np.arctan2(cam[1],cam[0]))
    #roll: rotate the image so the projected gain axis is vertical (try both signs, keep the right one)
    ax.view_init(elev=elev,azim=azim,roll=0)
    a       = screen_angle(ax,vec)
    for roll in [a-90,90-a]:
        ax.view_init(elev=elev,azim=azim,roll=roll)
        if abs(screen_angle(ax,vec)-90) < 1:
            break
    return elev,azim,roll

#%% 
ori         = ses.trialdata['Orientation']
oris        = np.sort(pd.Series.unique(ori))
ori_ind     = [np.argwhere(np.array(ori) == iori)[:, 0] for iori in oris]

pal         = sns.color_palette('husl', len(oris))

nviews = np.shape(cca_scores)[0]
fig = plt.figure(figsize=panel_figsize(nviews,1))

for iarea,area in enumerate(areas):
    ccaproj     = cca_scores[iarea]

    ax          = fig.add_subplot(1, nviews, iarea+1, projection='3d')

    # plot orientation separately with diff colors
    for t, t_type in enumerate(oris):
        # get all data points for this ori along first PC or projection pairs
        x = ccaproj.T[0, ori_ind[t]]
        y = ccaproj.T[1, ori_ind[t]]  # and the second
        z = ccaproj.T[2, ori_ind[t]]  # and the third
        # each trial is one dot
        ax.scatter(x, y, z, color=pal[t], s=6, alpha=0.6)

    #gain axis of this area (uniform gain, from lowest to highest population rate):
    seg     = gain_segs[iarea]
    ax.plot(seg[:,0],seg[:,1],seg[:,2],color='k',linewidth=1)

    ax.set_xlabel('CCA 1')  # give labels to axes
    ax.set_ylabel('CCA 2')
    ax.set_zlabel('CCA 3')

    ax.set_title(area,fontsize=10)
    nticks = 5
    ax.grid(True)
    ax.set_facecolor('white')
    ax.set_xticks(np.linspace(*lims[0],nticks))
    ax.set_yticks(np.linspace(*lims[1],nticks))
    ax.set_zticks(np.linspace(*lims[2],nticks))

    ax.set_xlim(lims[0])
    ax.set_ylim(lims[1])
    ax.set_zlim(lims[2])

    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])

    # Get rid of colored axes planes, remove fill
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    # Now set color to white (or whatever is "invisible")
    ax.xaxis.pane.set_edgecolor('w')
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')

    #view: the average gain axis of both areas points upward (same view for all areas, common limits)
    elev,azim,roll = view_gain_up(ax,gain_axis)
    print('%s view: elev %.1f, azim %.1f, roll %.1f; mean gain axis on screen at %.1f deg, %s gain axis at %.1f deg (90 = up)'
          % (area,elev,azim,roll,screen_angle(ax,gain_axis),area,screen_angle(ax,gain_axes[iarea])))

plt.tight_layout()
my_savefig(fig,figdir,'GR_MCCA_V1V2_%s' % (ses.session_id))
