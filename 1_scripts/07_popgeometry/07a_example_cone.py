"""
Population geometry of an example grating session: 3D PCA of single-trial V1 responses,
showing the cone formed by population rate fluctuations around the orientation ring, colored by
orientation and by population rate.
"""

#%% Import libs:
import os
import itertools
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
from scipy.stats import zscore
from sklearn.decomposition import PCA

from sharedgain.utils.plot_lib import * #sns, matplotlib, cm, my_savefig, ax_3d_makeup, figure style
from sharedgain.paths import pipeline_dir
from sharedgain.utils.params import params
from sharedgain.utils.gain_lib import fitAffine_GR_singleneuron_full, fitAffine_GR_singleneuron_split

figdir = pipeline_dir('07a_example_cone','out')

#%% Load an example session: 
data = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_1_exampleses' + '.npz'),allow_pickle=True)
sessions = data['sessions']

#%% 
ises = 0
ses = sessions[0]

idx_N = np.all((
                ses.celldata['roi_name']=='V1',
                ses.celldata['tuning_var']>0.025
                ),axis=0)
ori = ses.trialdata['Orientation']
oris = np.sort(pd.Series.unique(ses.trialdata['Orientation']))

ori_ind = [np.argwhere(np.array(ori) == iori)[:, 0] for iori in oris]

pal = sns.color_palette('husl', len(oris))
pal = np.tile(sns.color_palette('husl', 8), (2, 1))
minperc = 5
maxperc = 95
poprate = np.nanmean(zscore(ses.respmat, axis=1), axis=0)
sizes = (poprate- np.percentile(poprate, minperc)) / \
    (np.percentile(poprate, maxperc) -
        np.percentile(poprate, minperc))

plotgainaxis = True

fig = plt.figure(figsize=[15.2*cm,15.2*cm])
# fig,axes = plt.figure(1, len(areas), figsize=[len(areas)*3, 3])
# 
respmat_zsc = zscore(ses.respmat[idx_N, :], axis=1)
# construct PCA object with specified number of components
pca = PCA(n_components=3)
# fit pca to response matrix (n_samples by n_features)
Xp = pca.fit_transform(respmat_zsc.T).T
# dimensionality is now reduced from N by K to ncomp by K
ax = fig.add_subplot(111, projection='3d')

if plotgainaxis:
    # gain_weights        = np.array([np.corrcoef(poprate,respmat_zsc[n,:])[0,1] for n in range(respmat_zsc.shape[0])])
    # g = np.outer([0,10],gain_weights)
    g = np.outer(np.percentile(poprate,[0,100]),np.ones(np.sum(idx_N)))
    Xg = pca.transform(g).T

# plot orientation separately with diff colors
for t, t_type in enumerate(oris):
    # get all data points for this ori along first PC or projection pairs
    x = Xp[0, ori_ind[t]]
    y = Xp[1, ori_ind[t]]  # and the second
    z = Xp[2, ori_ind[t]]  # and the second
    # each trial is one dot
    clrs = pal[t]
    xpop = poprate[ori_ind[t]]
    xpop -= np.min(xpop)
    xpop /= np.max(xpop)
    xpop = 1 - xpop

    clrs = np.tile(xpop[:,np.newaxis],3) * np.tile(pal[t][np.newaxis,:],(len(ori_ind[t]),1))

    ax.scatter(x, y, z, c=clrs, s=sizes[ori_ind[t]]*5, alpha=0.5)
    # ax.scatter(x, y, z, color=pal[t], s=sizes[ori_ind[t]]*6, alpha=0.4)

if plotgainaxis:
    ax.plot(Xg[0,:],Xg[1,:],Xg[2,:],color='k',linewidth=2)

ax.set_xlim(np.percentile(Xp[0,:],[1,99.5]))
ax.set_ylim(np.percentile(Xp[1,:],[1,99.5]))
ax.set_zlim(np.percentile(Xp[2,:],[1,99.5]))
lims = np.array([ax.get_xlim(),ax.get_ylim(),ax.get_zlim()]) #3 x 2

#equal scaling of the three PCs (box sides proportional to their data ranges), so one scale bar
#length holds for all three axes:
ax.set_box_aspect(np.ptp(lims,axis=1))
ax.view_init(elev=-18, azim=25, roll=25)
ax.set_axis_off() #no axis lines, labels, ticks, grid or panes

#3D scale bar: three orthogonal bars (PC1, PC2, PC3) of equal length from the corner of the axes box
#that appears in the lower right of the current view, pointing into the box:
corners     = np.array(list(itertools.product(*lims)))
xs,ys,_     = proj3d.proj_transform(corners[:,0],corners[:,1],corners[:,2],ax.get_proj())
origin      = corners[np.argmax(xs - ys)] #lower right on screen: large x, small y
barlen      = float('%.1g' % (0.15*np.min(np.ptp(lims,axis=1)))) #round length, 15% of the shortest side
for idim in range(3):
    sign        = 1 if origin[idim]==lims[idim,0] else -1 #point into the box
    end         = origin.copy()
    end[idim]  += sign*barlen
    ax.plot(*np.column_stack((origin,end)),color='k',linewidth=1)
    labelpos        = end.copy()
    labelpos[idim] += sign*0.5*barlen #label just beyond the end of the bar
    ax.text(*labelpos,'PC%d' % (idim+1),fontsize=6,ha='center',va='center')
ax.text(*origin,'\n%g a.u.' % barlen,fontsize=6,ha='right',va='top') #bar length, just below the bar corner

plt.tight_layout()
my_savefig(fig,figdir,'Example_Cone_3D_V1_%s' % ses.session_id)
# fig.savefig(os.path.join(figdir,'Example_Cone_3D_V1_%s' % ses.sessiondata['session_id'][0] + '.png'), format = 'png')


#%% Make a 3D cone where coloring is based on population rate: 
ses = ses
colormap = "magma"

########### PCA on trial-averaged responses ############
######### plot result as scatter by orientation ########
idx_N = np.all((ses.celldata['roi_name']=='V1',
                ses.celldata['tuning_var']>0.025
                ),axis=0)

oris = np.mod(ses.trialdata['Orientation'],180)
uoris = np.sort(np.unique(oris))
noris = len(uoris)

fig = plt.figure(figsize=[10.2*cm,10.2*cm])

# zscore for each neuron across trial responses
respmat_zsc = zscore(ses.respmat[idx_N, :], axis=1)
poprate             = np.nanmean(respmat_zsc,axis=0)

plotgainaxis = True

# construct PCA object with specified number of components
pca = PCA(n_components=3)
# fit pca to response matrix (n_samples by n_features)
Xp = pca.fit_transform(respmat_zsc.T).T
# dimensionality is now reduced from N by K to ncomp by K

if plotgainaxis:
    gain_weights        = np.array([np.corrcoef(poprate,respmat_zsc[n,:])[0,1] for n in range(respmat_zsc.shape[0])])
    gain_trials         = poprate - np.nanmean(respmat_zsc,axis=None)
    # g = np.outer(np.percentile(gain_trials,[0,100]),gain_weights)
    g = np.outer([0,10],gain_weights)
    # g = np.outer(np.percentile(gain_trials,[0,100])*np.percentile(poprate,[0,100]),gain_weights)
    Xg = pca.transform(g).T

ax = fig.add_subplot(111, projection='3d')

c = np.clip(poprate,np.percentile(poprate,1),np.percentile(poprate,99))
c = c-np.min(c)
c = c/np.max(c)
cmap = matplotlib.cm.get_cmap(colormap)
g = np.squeeze(cmap([c]))

ax.scatter(Xp[0,:], Xp[1,:], Xp[2,:], c=g , s=1, alpha=0.7)

nPopRateBins = 10

binedges_poprate    = np.percentile(poprate,np.linspace(1,99,nPopRateBins+1))
c = np.mean(np.column_stack((binedges_poprate[:-1],binedges_poprate[1:])),axis=1)
c = c-np.min(c)
c = c/np.max(c)
g = cmap(c)

for iPopRateBin in range(nPopRateBins):
    meandata = np.empty([len(uoris),3])

    for iori,ori in enumerate(uoris):
        idx_T = np.all((oris == ori,
                    poprate>binedges_poprate[iPopRateBin],
                    poprate<=binedges_poprate[iPopRateBin+1]),axis=0)
        meandata[iori,:] = np.mean(Xp[:,idx_T],axis=1)
    meandata = np.concatenate((meandata,meandata[:1,:]),axis=0)
    
    ax.plot(meandata[:,0],meandata[:,1],meandata[:,2],
            color=g[iPopRateBin],linewidth=2)

ax.set_xlim(np.percentile(Xp[0,:],[1,99.5]))
ax.set_ylim(np.percentile(Xp[1,:],[1,99.5]))
ax.set_zlim(np.percentile(Xp[2,:],[1,99.5]))

# if plotgainaxis:
    # ax.plot(Xg[0,:],Xg[1,:],Xg[2,:],color='k',linewidth=1)
ax.set_xlabel('PC 1')  # give labels to axes
ax.set_ylabel('PC 2')
ax.set_zlabel('PC 3')
ax.set_xticklabels([])
ax.set_yticklabels([])
ax.set_zticklabels([])

ax.grid(False)
ax.set_facecolor('white')
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])

axes = fig.get_axes()
ax.view_init(elev=-15, azim=25, roll=15)
# ax.set_title(plottitle)
nticks = 5
ax.grid(True)
ax.set_facecolor('white')
ax.set_xticks(np.linspace(np.percentile(Xp[0,:],1),np.percentile(Xp[0],99),nticks))
ax.set_yticks(np.linspace(np.percentile(Xp[1],1),np.percentile(Xp[1],99),nticks))
ax.set_zticks(np.linspace(np.percentile(Xp[2],1),np.percentile(Xp[2],99),nticks))

# Get rid of colored axes planes, remove fill
ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False

# Now set color to white (or whatever is "invisible")
ax.xaxis.pane.set_edgecolor('w')
ax.yaxis.pane.set_edgecolor('w')
ax.zaxis.pane.set_edgecolor('w')

print('Variance Explained by first 3 components: %2.2f' %
        (pca.explained_variance_ratio_.cumsum()[2]))
my_savefig(fig,figdir,'Example_Cone_3D_PopRate_%s' % ses.session_id)
