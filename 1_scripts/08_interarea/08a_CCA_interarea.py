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

from sharedgain.loaddata.session_info import filter_sessions
from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.explorefigs import *
from sharedgain.utils.CCAlib import *
from sharedgain.utils.corr_lib import *
from sharedgain.utils.tuning import compute_tuning_wrapper
from sharedgain.utils.regress_lib import *
from sharedgain.utils.gain_lib import *
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('08a_CCA_interarea','out')

#%% Load all sessions:
data = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_3_all' + '.npz'),allow_pickle=True)
sessions = data['sessions']

#%% Select the example session from dataset A3:
session_id  = 'LPE12223_2024_06_10'
ises        = [ses.session_id for ses in sessions].index(session_id)
ses         = sessions[ises]

areas       = ['V1','PM','AL']
clrs_areas  = get_clr_areas(areas)

#same neurons for the PCA and the MCCA figures: tuned neurons in each area
min_tuning_var = 0.025
idx_N_area  = {area: np.all((ses.celldata['roi_name']==area,
                             ses.celldata['tuning_var']>min_tuning_var),axis=0) for area in areas}
print('%s: number of tuned neurons per area: %s' % (session_id,{a: int(np.sum(i)) for a,i in idx_N_area.items()}))

#orientation of each trial and colors (same color for opposite directions):
ori         = ses.trialdata['Orientation']
oris        = np.sort(pd.Series.unique(ori))
ori_ind     = [np.argwhere(np.array(ori) == iori)[:, 0] for iori in oris]
pal         = np.tile(sns.color_palette('husl', int(len(oris)/2)), (2, 1))

#%% Mean population rate per area for 100 trials, one row per area:
ntrials_show = 100
nskip        = 100 #exclude the first trials (activity transient at session start)

#population rate per area (mean across all neurons in the area):
poprate_areas = np.stack([np.nanmean(ses.respmat[ses.celldata['roi_name']==area,:],axis=0) for area in areas])

#choose the window of 100 consecutive trials (after the first 100) with the most variance,
#summed over areas (each area's rate normalized by its own std so no area dominates):
poprate_norm = poprate_areas / np.std(poprate_areas,axis=1,keepdims=True)
win_var      = np.array([np.sum(np.var(poprate_norm[:,s:s+ntrials_show],axis=1))
                         for s in range(nskip,poprate_areas.shape[1]-ntrials_show+1)])
start        = nskip + np.argmax(win_var)
trials_show  = np.arange(start,start+ntrials_show)
print('Showing trials %d-%d (window with most pop. rate variance after the first %d trials)' % (trials_show[0]+1,trials_show[-1]+1,nskip))

#same y-span for every row, so one y scale bar holds for all areas:
yspan    = np.max(np.ptp(poprate_areas[:,trials_show],axis=1)) * 1.05
ybar     = float('%.1g' % (yspan/3))
xbar     = 10 #trials

fig,axes = plt.subplots(len(areas),1,figsize=(8*cm,5*cm),sharex=True)
for iarea,area in enumerate(areas):
    ax      = axes[iarea]
    y       = poprate_areas[iarea,trials_show]
    ax.plot(trials_show+1,y,color=clrs_areas[iarea],linewidth=0.75)
    ymin    = np.min(y) - (yspan - np.ptp(y))/2
    ax.set_ylim([ymin,ymin+yspan])
    ax.text(trials_show[0]-2,np.mean(y),area,color=clrs_areas[iarea],ha='right',va='center',fontsize=7)
    ax.axis('off')

#scale bars at the bottom right: x = 10 trials, y = ybar (a.u., same for all rows)
ax  = axes[-1]
x1  = trials_show[-1]+3                 #right end of the x bar = position of the y bar
y0  = ax.get_ylim()[0]
ax.plot([x1-xbar,x1],[y0,y0],color='k',linewidth=1,clip_on=False)
ax.plot([x1,x1],[y0,y0+ybar],color='k',linewidth=1,clip_on=False)
ax.text(x1-xbar/2,y0-0.06*yspan,'%d trials' % xbar,ha='center',va='top',fontsize=6)
ax.text(x1+0.8,y0+ybar/2,'%g a.u.' % ybar,ha='left',va='center',fontsize=6)
axes[-1].set_xlim([trials_show[0]-12,trials_show[-1]+12])
plt.tight_layout()
my_savefig(fig,figdir,'Poprate_%dtrials_V1PMAL_%s' % (ntrials_show,session_id))

#%% 3D PCA of single-trial responses for each area separately (geometry before alignment):
nviews = len(areas)
fig = plt.figure(figsize=(nviews*10.2*cm,15.2*cm))

for iarea,area in enumerate(areas):
    respmat_zsc = zscore(ses.respmat[idx_N_area[area],:],axis=1) #z-score each neuron across trials
    pcaproj     = PCA(n_components=3).fit_transform(respmat_zsc.T) #trials x 3

    ax          = fig.add_subplot(1, nviews, iarea+1, projection='3d')

    # plot orientation separately with diff colors, each trial is one dot
    for t, t_type in enumerate(oris):
        x = pcaproj[ori_ind[t],0]
        y = pcaproj[ori_ind[t],1]
        z = pcaproj[ori_ind[t],2]
        ax.scatter(x, y, z, color=pal[t], s=6, alpha=0.6)
    ax.set_xlabel('PC 1')
    ax.set_ylabel('PC 2')
    ax.set_zlabel('PC 3')

    ax.set_title(area)
    nticks = 5
    ax.grid(True)
    ax.set_facecolor('white')
    ax.set_xticks(np.linspace(np.percentile(pcaproj[:,0],1),np.percentile(pcaproj[:,0],99),nticks))
    ax.set_yticks(np.linspace(np.percentile(pcaproj[:,1],1),np.percentile(pcaproj[:,1],99),nticks))
    ax.set_zticks(np.linspace(np.percentile(pcaproj[:,2],1),np.percentile(pcaproj[:,2],99),nticks))

    ax.set_xlim(np.percentile(pcaproj[:,0],[1,99]))
    ax.set_ylim(np.percentile(pcaproj[:,1],[1,99]))
    ax.set_zlim(np.percentile(pcaproj[:,2],[1,99]))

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

    ax.view_init(elev=25, azim=55)

plt.tight_layout()
my_savefig(fig,figdir,'GR_PCA_3D_V1PMAL_%s' % (session_id))


#%% 
 #####   #####     #    
#     # #     #   # #   
#       #        #   #  
#       #       #     # 
#       #       ####### 
#     # #     # #     # 
 #####   #####  #     # 

#%% CCA between V1 and PM for the selected session (ises, ori, oris, ori_ind, pal defined above)
prePCA      = 200

idx_V1      = sessions[ises].celldata['roi_name']=='V1'
idx_PM      = sessions[ises].celldata['roi_name']=='PM'

## Split data into area 1 and area 2:
X               = sessions[ises].respmat[idx_V1,:].T
Y               = sessions[ises].respmat[idx_PM,:].T

X               = zscore(X,axis=0)  #Z score activity for each neuron
Y               = zscore(Y,axis=0)

if prePCA:
    pca         = PCA(n_components=prePCA)
    X           = pca.fit_transform(X)
    Y           = pca.fit_transform(Y)

model = CCA(n_components = 3,scale = False, max_iter = 1000)

Xp,Yp = model.fit_transform(X,Y)

# fig,ax = plt.subplots(1,2,figsize=(8,6))
fig = plt.figure(figsize=(20.3*cm,15.2*cm))

for iarea, (area,ccaproj) in enumerate(zip(['V1','PM'],[Xp,Yp])):

    ax = fig.add_subplot(1, 2, iarea+1, projection='3d')

    # plot orientation separately with diff colors
    for t, t_type in enumerate(oris):
        # get all data points for this ori along first PC or projection pairs
        x = ccaproj.T[0, ori_ind[t]]
        y = ccaproj.T[1, ori_ind[t]]  # and the second
        z = ccaproj.T[2, ori_ind[t]]  # and the second
        # each trial is one dot
        # ax.scatter(x, y, z, color=pal[t], s=sizes[ori_ind[t]]*6, alpha=0.8)
        ax.scatter(x, y, z, color=pal[t], s=2, alpha=0.8)
    # if plotgainaxis:
        # ax.plot(Xg[0,:],Xg[1,:],Xg[2,:],color='k',linewidth=1)
    ax.set_xlabel('CCA 1')  # give labels to axes
    ax.set_ylabel('CCA 2')
    ax.set_zlabel('CCA 3')

    ax.set_title(area)
    nticks = 5
    ax.grid(True)
    ax.set_facecolor('white')
    ax.set_xticks(np.linspace(np.percentile(ccaproj[:,0],1),np.percentile(ccaproj[:,0],99),nticks))
    ax.set_yticks(np.linspace(np.percentile(ccaproj[:,1],1),np.percentile(ccaproj[:,1],99),nticks))
    ax.set_zticks(np.linspace(np.percentile(ccaproj[:,2],1),np.percentile(ccaproj[:,2],99),nticks))
    
    ax.set_xlim(np.percentile(ccaproj[:,0],[1,99]))
    ax.set_ylim(np.percentile(ccaproj[:,1],[1,99]))
    ax.set_zlim(np.percentile(ccaproj[:,2],[1,99]))
    # ax.locator_params(axis='x', nbins=4)
    # ax.locator_params(axis='y', nbins=4)
    # ax.locator_params(axis='z', nbins=4)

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
    # ax.view_init(elev=30, azim=-15, roll=45)
# plt.tight_layout()
my_savefig(fig,figdir,'CCA_GR_V1PM_3D_%s' % sessions[ises].sessiondata['session_id'][0])


#%% Fit population gain model (selected session):
orientations       = sessions[ises].trialdata['Orientation']
data                = sessions[ises].respmat
prefori             = sessions[ises].celldata['pref_ori']
data_hat_poprate    = pop_rate_gain_model(data, orientations)

datasets            = (data,data_hat_poprate)
fig = plot_respmat(orientations, datasets, ['original','pop rate gain'],prefori)

#%% CCA between V1 and PM within a single orientation (selected session): relation between the
# main communication mode and the mean activity (pop. rate) of each area
prePCA      = True
iori        = 1
idx_ori     = np.array(ori) == oris[iori] #own name: ori_ind (per-orientation indices) is used below

idx_V1      = sessions[ises].celldata['roi_name']=='V1'
idx_PM      = sessions[ises].celldata['roi_name']=='PM'

## Split data into area 1 and area 2:
X               = sessions[ises].respmat[idx_V1,:].T
Y               = sessions[ises].respmat[idx_PM,:].T

X = X[idx_ori,:]
Y = Y[idx_ori,:]

X               = zscore(X,axis=0)  #Z score activity for each neuron
Y               = zscore(Y,axis=0)

meanX = np.nanmean(X,axis=1)
meanY = np.nanmean(Y,axis=1)

model = CCA(n_components = 3,scale = False, max_iter = 1000)

if prePCA:
    pca         = PCA(n_components=25)
    X           = pca.fit_transform(X)
    Y           = pca.fit_transform(Y)

Xp,Yp = model.fit_transform(X,Y)

fig,axes = plt.subplots(1,2,figsize=(7*cm,3.5*cm))

ax = axes[0]

ax.scatter(meanX,meanY,color='k',s=6,alpha=0.6)
ax.set_xlabel('Mean V1 activity')
ax.set_ylabel('Mean PM activity')

ax = axes[1]
ax.scatter(meanX,Xp[:,0],color='b',s=6,alpha=0.6)
ax.scatter(meanY,Yp[:,0],color='r',s=6,alpha=0.6)
ax.set_xlabel('Mean activity')
ax.set_ylabel('Main communication mode\n (CCA 1 projection)')
ax.set_xlim([my_floor(np.percentile(np.concatenate((meanX,meanY)),0),1),np.percentile(np.concatenate((meanX,meanY)),99)])
ax.set_ylim([my_floor(np.percentile(np.concatenate((Xp[:,0],Yp[:,0])),0),0),
             my_ceil(np.percentile(np.concatenate((Xp[:,0],Yp[:,0])),99),0)])
ax.legend(['V1','PM'],frameon=False,fontsize=6)
my_legend_strip(ax)
sns.despine(fig=fig, top=True, right=True, offset=2,trim=False)
plt.tight_layout()
my_savefig(fig,figdir,'CCA__MeanPop_Corr_V1PM_%s' % sessions[ises].session_id)

#%%

 #####   #####     #       #     #    #      ######  #     #       #    #       
#     # #     #   # #      #     #   ##      #     # ##   ##      # #   #       
#       #        #   #     #     #  # #      #     # # # # #     #   #  #       
#       #       #     #    #     #    #      ######  #  #  #    #     # #       
#       #       #######     #   #     #      #       #     #    ####### #       
#     # #     # #     #      # #      #      #       #     #    #     # #       
 #####   #####  #     #       #     #####    #       #     #    #     # ####### 


#%% Multiset CCA (MCCA) of V1, PM and AL: same session and same (tuned) neurons as the PCA figure
prePCA      = 200
Xs          = []
for iarea,area in enumerate(areas):
    X               = ses.respmat[idx_N_area[area],:].T
    X               = zscore(X,axis=0)  #Z score activity for each neuron

    if prePCA:
        pca         = PCA(n_components=np.min([prePCA,X.shape[1]]))
        X           = pca.fit_transform(X)

    Xs.append(X)

#%% Multi views: regularized MCCA (sharedgain.utils.CCAlib.mcca; mvlearn's MCCA is incompatible
# with scikit-learn >= 1.6). Rotates each area's activity into a common coordinate frame.
reglam = 0.5 # regularization value of .5 for each view
cca_scores,cca_weights,canon_corrs = mcca(Xs,n_components=3,reg=reglam)

print('Canonical correlations (mean across area pairs, in-sample): %s' % np.round(canon_corrs,3))

#%% Gain axis in MCCA space: the direction that maps onto the population rate fluctuations
# Regress each area's population rate (mean z-scored response of the same tuned neurons) on its
# 3 MCCA components. The areas share one aligned space, so average the (unit) axes over areas.
gain_axes   = []
for iarea,area in enumerate(areas):
    poprate_z   = np.nanmean(zscore(ses.respmat[idx_N_area[area],:],axis=1),axis=0)
    S           = cca_scores[iarea] - np.mean(cca_scores[iarea],axis=0)
    b           = np.linalg.lstsq(S,poprate_z - np.mean(poprate_z),rcond=None)[0]
    r2          = 1 - np.var(poprate_z - np.mean(poprate_z) - S @ b) / np.var(poprate_z)
    gain_axes.append(b / np.linalg.norm(b))
    print('%s: pop. rate explained by the 3 MCCA components R2 = %.2f, gain axis = %s' % (area,r2,np.round(gain_axes[-1],2)))
gain_axis   = np.mean(gain_axes,axis=0)
gain_axis   /= np.linalg.norm(gain_axis)

#MCCA component signs are arbitrary: flip components such that the population rate increases along
#each of them (a reflection, the geometry is unchanged). The gain axis then points to +CCA3, so the
#camera looks at the cone from above.
comp_signs  = np.where(gain_axis<0,-1,1)
cca_scores  = cca_scores * comp_signs
gain_axes   = [g * comp_signs for g in gain_axes]
gain_axis   = gain_axis * comp_signs
print('Cosine similarity of the per-area gain axes with the mean axis: %s' % np.round([g @ gain_axis for g in gain_axes],3))

#common axis limits for all areas (pooled scores), so one camera view fits all panels:
lims        = np.percentile(np.concatenate(cca_scores,axis=0),[1,99],axis=0).T #3 x 2

#%% 3D plot of the MCCA projections, same layout as the PCA figure above, rotated so that the
# gain axis (rate increasing) points upward on screen
from mpl_toolkits.mplot3d import proj3d

def screen_angle(ax,vec):
    """Angle (deg) on screen of 3D data vector `vec` drawn from the center of the axes box."""
    c   = np.mean(lims,axis=1)
    x,y,_ = proj3d.proj_transform(*np.stack([c,c+vec]).T,ax.get_proj())
    return np.degrees(np.arctan2(y[1]-y[0],x[1]-x[0]))

def view_gain_up(ax,vec,tilt=20,elev0=25,azim0=55):
    """Set elev/azim/roll so that `vec` points straight up on screen. The camera looks at the box
    from a direction `tilt` degrees above the plane perpendicular to `vec` (onto the cone opening),
    chosen as close as possible to the default view (elev0,azim0)."""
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

nviews = np.shape(cca_scores)[0]
fig = plt.figure(figsize=(nviews*10.2*cm,15.2*cm))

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

    #gain axis: line through the mean of the scores, spanning the 1-99th pct of the projections on it
    center  = np.mean(ccaproj,axis=0)
    proj_g  = (ccaproj - center) @ gain_axis
    seg     = center + np.outer(np.percentile(proj_g,[1,99]),gain_axis)
    ax.plot(seg[:,0],seg[:,1],seg[:,2],color='k',linewidth=1)

    ax.set_xlabel('CCA 1')  # give labels to axes
    ax.set_ylabel('CCA 2')
    ax.set_zlabel('CCA 3')

    ax.set_title(area)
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

    #view: gain axis points upward (same view for all areas, common limits)
    elev,azim,roll = view_gain_up(ax,gain_axis)
    print('%s view: elev %.1f, azim %.1f, roll %.1f; gain axis on screen at %.1f deg (90 = up)'
          % (area,elev,azim,roll,screen_angle(ax,gain_axis)))

plt.tight_layout()
my_savefig(fig,figdir,'GR_MCCA_V1PMAL_%s' % (ses.session_id))


#%% 

#%% Load an example session: 
data = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_1_exampleses' + '.npz'),allow_pickle=True)
for key in data.keys():
    exec(key+'=data[key]')
sessions = data['sessions']

#%% How are neurons are coupled to the population rate of different areas:
areas = np.array(['V1', 'PM','AL'])
nareas = len(areas)

for ises,ses in enumerate(sessions):
    resp        = zscore(ses.respmat,axis=1)
    N           = len(ses.celldata)
    for iarea,area in enumerate(areas):
        idx_N = np.where(ses.celldata['roi_name']==area)[0]
        poprate = np.nanmean(resp[idx_N,:],axis=0)

        for iN in range(N): #correlate the activity to the population average of that area (minus itself if from that area)
            if iN in idx_N:
                ses.celldata.loc[iN,'pop_coupling_%s' % area]  = np.corrcoef(resp[iN,:],np.mean(resp[np.setdiff1d(idx_N,iN),:], axis=0))[0,1]
            else:
                ses.celldata.loc[iN,'pop_coupling_%s' % area]  = np.corrcoef(resp[iN,:],poprate)[0,1]

#%% Concatenate data:
celldata = pd.concat([ses.celldata for ses in sessions]).reset_index(drop=True)

#%% Make a scatter plot of the population coupling to each areas mean activity
varslist = ['pop_coupling_'+area for area in areas]
# pairplot = sns.pairplot(celldata, vars=varslist,markers='.',diag_kws={'alpha': 0.5})
pairplot = sns.pairplot(celldata, vars=varslist,markers='.',plot_kws={'s': 1},hue='roi_name')
pairplot.figure.set_size_inches(9*cm, 9*cm)

my_savefig(fig=pairplot.figure, figdir=figdir, filename='cross_correlation_%s'  % ses.session_id)

#%%
corrmat = celldata[varslist].corr()
fig, ax = plt.subplots(figsize=(6*cm, 6*cm))
sns.heatmap(
    corrmat,
    annot=True,
    vmin=-1,
    vmax=1,
    center=0,
    cmap='coolwarm',
    square=True,
    ax=ax,
    cbar_kws={"shrink": 0.5}
)
ax.set_title('Correlation of pop. coupling')
fig.tight_layout()
my_savefig(fig=fig,figdir=figdir,filename='crossarea_corr_popcoupling_%s' % ses.session_id)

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

prePCA      = 500
Xs          = []
for iarea,area in enumerate(areas):
    idx_N           = ses.celldata['roi_name'] == area

    X               = ses.respmat[idx_N,:].T
    X               = zscore(X,axis=0)  #Z score activity for each neuron

    if prePCA:
        pca         = PCA(n_components=np.min([prePCA,X.shape[1]]))
        X           = pca.fit_transform(X)

    Xs.append(X)

#%% Multi views: regularized MCCA (sharedgain.utils.CCAlib.mcca, as above)
reglam = 0.5 # regularization value of .5 for each view
cca_scores,cca_weights,canon_corrs = mcca(Xs,n_components=3,reg=reglam)

print('Canonical correlations (mean across area pairs, in-sample): %s' % np.round(canon_corrs,3))

#%%
ori         = ses.trialdata['Orientation']
oris        = np.sort(pd.Series.unique(ori))
ori_ind     = [np.argwhere(np.array(ori) == iori)[:, 0] for iori in oris]

pal         = sns.color_palette('husl', len(oris))

nviews = np.shape(cca_scores)[0]
fig = plt.figure(figsize=(nviews*4,6))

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
    ax.set_xlabel('CCA 1')  # give labels to axes
    ax.set_ylabel('CCA 2')
    ax.set_zlabel('CCA 3')

    ax.set_title(area,fontsize=15)
    nticks = 5
    ax.grid(True)
    ax.set_facecolor('white')
    ax.set_xticks(np.linspace(np.percentile(ccaproj[:,0],1),np.percentile(ccaproj[:,0],99),nticks))
    ax.set_yticks(np.linspace(np.percentile(ccaproj[:,1],1),np.percentile(ccaproj[:,1],99),nticks))
    ax.set_zticks(np.linspace(np.percentile(ccaproj[:,2],1),np.percentile(ccaproj[:,2],99),nticks))

    ax.set_xlim(np.percentile(ccaproj[:,0],[1,99]))
    ax.set_ylim(np.percentile(ccaproj[:,1],[1,99]))
    ax.set_zlim(np.percentile(ccaproj[:,2],[1,99]))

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

plt.tight_layout()
my_savefig(fig,figdir,'GR_MCCA_V1V2_%s' % (ses.session_id))
