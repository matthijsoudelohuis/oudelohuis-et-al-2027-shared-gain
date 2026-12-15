"""
CCA between mouse V1 and monkey V1 example sessions, with trials paired across species by
orientation and population rate. Shows the 3D CCA projections with the gain axis pointing upward
and the cross-validated canonical correlation for components 1-20.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import proj3d
from scipy.stats import zscore
from sklearn.cross_decomposition import CCA

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.CCAlib import *
from sharedgain.utils.gain_lib import *
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('09c_CCA_interspecies','out')

#%% Load example sessions from both species:
data = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_1_exampleses' + '.npz'),allow_pickle=True)
sessions_mouseV1 = data['sessions']

data = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_B_1_exampleses' + '.npz'),allow_pickle=True)
sessions_monkeyV1 = data['sessions']


#%% 
 #####  ######  #######  #####   #####      #####  ######  #######  #####  ### #######  #####  
#     # #     # #     # #     # #     #    #     # #     # #       #     #  #  #       #     # 
#       #     # #     # #       #          #       #     # #       #        #  #       #       
#       ######  #     #  #####   #####      #####  ######  #####   #        #  #####    #####  
#       #   #   #     #       #       #          # #       #       #        #  #             # 
#     # #    #  #     # #     # #     #    #     # #       #       #     #  #  #       #     # 
 #####  #     # #######  #####   #####      #####  #       #######  #####  ### #######  #####  

 #####   #####     #    
#     # #     #   # #   
#       #        #   #  
#       #       #     # 
#       #       ####### 
#     # #     # #     # 
 #####   #####  #     # 

#%% For the monkey dataset:
# stim: stimulus presented on each trial, 400 trials. Stimulus IDs are: 0 - blank screen; 1 - 0º
# drifting grating; 2 - 22.5º drifting grating; 3 - 45º drifting grating; 4 - 67.5º drifting
# grating; 5 - 90º drifting grating; 6 - 112.5º drifting grating; 7 - 135º drifting
# grating; 8 - 157.5º drifting grating. (blank trials are not in the dataset)

#For the mouse dataset: 16 orientations (0, 22.5, 45, 67.5, 90, 112.5, 135, 157.5,
# 180, 202.5, 225, 247.5, 270, 292.5, 315, 337.5) x 200 trials

#%% Align the trials of both species: same orientations, same number of trials per orientation
ses_mouse       = sessions_mouseV1[0]
ses_monkey      = sessions_monkeyV1[0]

#mouse: 16 drifting directions -> 8 orientations (direction modulo 180 deg)
ori_mouse       = np.mod(np.array(ses_mouse.trialdata['Orientation']),180)
ori_monkey      = np.mod(np.array(ses_monkey.trialdata['Orientation']),180)
oris            = np.intersect1d(ori_mouse,ori_monkey)

#V1 population activity (trials x neurons), z-scored per neuron:
X               = zscore(ses_mouse.respmat[np.array(ses_mouse.celldata['roi_name']=='V1'),:].T,axis=0)
Y               = zscore(ses_monkey.respmat[np.array(ses_monkey.celldata['roi_name']=='V1'),:].T,axis=0)

#same number of trials per orientation in both species (subsample if needed):
nrep            = np.min([np.sum(o==ori) for o in [ori_mouse,ori_monkey] for ori in oris])
idx_T_mouse     = np.concatenate([np.random.choice(np.where(ori_mouse==ori)[0],nrep,replace=False) for ori in oris])
idx_T_monkey    = np.concatenate([np.random.choice(np.where(ori_monkey==ori)[0],nrep,replace=False) for ori in oris])
X,ori_mouse     = X[idx_T_mouse,:],ori_mouse[idx_T_mouse]
Y,ori_monkey    = Y[idx_T_monkey,:],ori_monkey[idx_T_monkey]
print('%d orientations x %d trials; mouse V1 %d neurons, monkey V1 %d neurons' % (len(oris),nrep,X.shape[1],Y.shape[1]))

#%% Pair the trials across species: sort by orientation, and within orientation by population rate
sortmethod      = 'origain' # 'random', 'ori', 'gain' or 'origain'

poprate_mouse   = np.nanmean(X,axis=1) #mean z-scored activity across neurons
poprate_monkey  = np.nanmean(Y,axis=1)
if sortmethod == 'random':
    sort1 = np.random.permutation(X.shape[0])
    sort2 = np.random.permutation(Y.shape[0])
elif sortmethod == 'ori':
    sort1 = np.argsort(ori_mouse,kind='stable')
    sort2 = np.argsort(ori_monkey,kind='stable')
elif sortmethod == 'gain':
    sort1 = np.argsort(poprate_mouse)
    sort2 = np.argsort(poprate_monkey)
elif sortmethod == 'origain':
    sort1 = np.lexsort((poprate_mouse,ori_mouse))[::-1]
    sort2 = np.lexsort((poprate_monkey,ori_monkey))[::-1]

X,Y                 = X[sort1,:],Y[sort2,:]
ori_mouse           = ori_mouse[sort1]
ori_monkey          = ori_monkey[sort2]
poprate_mouse       = poprate_mouse[sort1]
poprate_monkey      = poprate_monkey[sort2]
if sortmethod in ['ori','origain']:
    assert np.all(ori_mouse==ori_monkey), 'paired trials should have the same orientation'

#%% CCA between mouse and monkey V1 (3 components for the 3D plot):
prePCA          = 50
pcas            = [PCA(n_components=np.min([prePCA,X.shape[1],Y.shape[1]])) for _ in range(2)]
Xpca            = pcas[0].fit_transform(X)
Ypca            = pcas[1].fit_transform(Y)

model_CCA       = CCA(n_components=3,scale=False,max_iter=1000)
Xp,Yp           = model_CCA.fit_transform(Xpca,Ypca)
print('In-sample canonical correlations: %s' % np.round([np.corrcoef(Xp[:,i],Yp[:,i])[0,1] for i in range(3)],3))

#%% Gain axis per species in CCA space: uniform gain, i.e. all neurons equally active
# Population patterns in which every (z-scored) neuron has the same activity, equal to the lowest and
# highest population rate, mapped through the same transformations as the data (prePCA, CCA).
gain_segs       = []
for ispecies,(data,poprate) in enumerate(zip([X,Y],[poprate_mouse,poprate_monkey])):
    g           = np.outer(np.percentile(poprate,[0,100]),np.ones(data.shape[1]))
    g           = pcas[ispecies].transform(g)
    if ispecies==0:
        g       = model_CCA.transform(g)
    else:
        g       = model_CCA.transform(np.zeros((2,Xpca.shape[1])),g)[1]
    gain_segs.append(g)
gain_axes       = [(s[1]-s[0]) / np.linalg.norm(s[1]-s[0]) for s in gain_segs]

#common gain axis for the camera view: average of the per-species unit axes
gain_axis       = np.mean(gain_axes,axis=0)
gain_axis       /= np.linalg.norm(gain_axis)
print('Angle between the mouse and monkey gain axes: %.1f deg' % np.degrees(np.arccos(np.clip(gain_axes[0] @ gain_axes[1],-1,1))))

#CCA component signs are arbitrary (per pair): flip pairs such that the population rate increases
#along each component (flipping x and y together keeps the canonical correlation).
comp_signs      = np.where(gain_axis<0,-1,1)
Xp,Yp           = Xp * comp_signs, Yp * comp_signs
gain_segs       = [s * comp_signs for s in gain_segs]
gain_axes       = [g * comp_signs for g in gain_axes]
gain_axis       = gain_axis * comp_signs

#common axis limits for both species (pooled scores), so one camera view fits both panels:
lims            = np.percentile(np.concatenate((Xp,Yp),axis=0),[1,99],axis=0).T #3 x 2

#%% 3D plot of the CCA projections, rotated so that the gain axis (rate increasing) points upward

pal             = sns.color_palette('husl', len(oris))

fig = plt.figure(figsize=panel_figsize(2,1))
axes = []
for ispecies,(plottitle,ccaproj,ori) in enumerate(zip(['V1-Mouse','V1-Monkey'],[Xp,Yp],[ori_mouse,ori_monkey])):
    ax = fig.add_subplot(1, 2, ispecies+1, projection='3d')
    axes.append(ax)

    # plot orientation separately with diff colors, each trial is one dot
    for t, t_type in enumerate(oris):
        idx = ori==t_type
        ax.scatter(ccaproj[idx,0], ccaproj[idx,1], ccaproj[idx,2], color=pal[t], s=1, alpha=0.8)

    #gain axis of this species (uniform gain, from lowest to highest population rate):
    seg     = gain_segs[ispecies]
    ax.plot(seg[:,0],seg[:,1],seg[:,2],color='k',linewidth=1)

    ax.set_title(plottitle,fontsize=10)
    ax.set_xlim(lims[0])
    ax.set_ylim(lims[1])
    ax.set_zlim(lims[2])
    #equal scaling of the three CCA axes (box sides proportional to their data ranges), so one scale
    #bar length holds for all three axes:
    ax.set_box_aspect(np.ptp(lims,axis=1))
    ax.set_axis_off() #no axis lines, ticks, grid or panes: the common scale bar replaces them

    #view: the average gain axis of both species points upward (same view for both panels)
    elev,azim,roll = view_gain_up(ax,gain_axis)
    print('%s view: elev %.1f, azim %.1f, roll %.1f; own gain axis on screen at %.1f deg (90 = up)'
          % (plottitle,elev,azim,roll,screen_angle(ax,gain_axes[ispecies])))

fig.subplots_adjust(left=0,right=1,bottom=0,top=0.92,wspace=0) #3D panels: no tight_layout (clips titles)

#Common 3D scale bar in between the two panels: an invisible 3D axes of the same size, limits, box
#aspect and view as the data panels, centered between them, so its bars have the same on-screen scale.
pos0,pos1   = axes[0].get_position(),axes[1].get_position()
axbar       = fig.add_axes([(pos0.x0+pos1.x0)/2,pos0.y0,pos0.width,pos0.height],projection='3d')
axbar.set_xlim(lims[0])
axbar.set_ylim(lims[1])
axbar.set_zlim(lims[2])
axbar.set_box_aspect(np.ptp(lims,axis=1))
axbar.set_axis_off()
axbar.patch.set_alpha(0)
axbar.view_init(elev=elev,azim=azim,roll=roll)

barlen      = float('%.1g' % (0.15*np.min(np.ptp(lims,axis=1)))) #round length, 15% of the shortest side
origin      = np.mean(lims,axis=1) - barlen/2 #bars centered in the box
for idim in range(3):
    end         = origin.copy()
    end[idim]  += barlen
    axbar.plot(*np.column_stack((origin,end)),color='k',linewidth=1)
    labelpos        = origin.copy()
    labelpos[idim] += 1.5*barlen #label just beyond the end of the bar
    axbar.text(*labelpos,'CCA %d' % (idim+1),fontsize=6,ha='center',va='center')
#bar length, centered on screen below the lowest point of the scale bar (incl. its labels):
pts         = np.vstack([origin]+[origin+1.5*barlen*np.eye(3)[idim] for idim in range(3)])
xs,ys,_     = proj3d.proj_transform(pts[:,0],pts[:,1],pts[:,2],axbar.get_proj())
axbar.text2D(xs[0],np.min(ys),'\n\n%g a.u.' % barlen,fontsize=6,ha='center',va='top',transform=axbar.transData)

my_savefig(fig,figdir,'CCA_GR_AcrossSpecies_%ssort_V1_%s_with_%s' % (sortmethod,ses_mouse.session_id,ses_monkey.session_id))

# #%% Cross-validated canonical correlation (test data) as a function of CCA component:
# # Same number of neurons from both species (subsampled to the smaller population, resampled),
# # prePCA to params['prePCA_dim'], k-fold cross-validation over the (paired) trials.
# n_components    = 20

# corr_test,corr_train = CCA_subsample(X,Y,resamples=params['nmodelfits'],kFold=params['kfold'],
#                                      prePCA=params['prePCA_dim'],n_components=n_components)

# fig,ax = plt.subplots(1,1,figsize=(7.6*cm,6.3*cm))
# ax.plot(np.arange(1,n_components+1),corr_test,color='k',marker='o',markersize=3,linewidth=1,label='test')
# ax.plot(np.arange(1,n_components+1),corr_train,color='grey',linestyle='--',linewidth=1,label='train')
# ax.axhline(0,color='grey',linewidth=0.5,linestyle=':')
# ax.set_xticks([1,5,10,15,20])
# ax.set_xlabel('CCA component')
# ax.set_ylabel('Canonical correlation')
# ax.set_title('Mouse V1 - Monkey V1 (%s sort)' % sortmethod)
# ax.legend(frameon=False)
# sns.despine(fig=fig, top=True, right=True, offset=3)
# plt.tight_layout()
# my_savefig(fig,figdir,'CCA_testcorr_components_AcrossSpecies_%ssort_V1_%s_with_%s' % (sortmethod,ses_mouse.session_id,ses_monkey.session_id))

#%%
