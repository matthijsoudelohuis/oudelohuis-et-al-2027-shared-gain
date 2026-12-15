"""
What is needed for the cone geometry: PCA for differently coupled neurons, for neurons
with multiplicative vs additive modulation, for trials with little or much variance, and for
trials without locomotion.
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

figdir = pipeline_dir('07b_cone_requirements','out')

#%% Load an example session: 
data = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_1_exampleses' + '.npz'),allow_pickle=True)
sessions = data['sessions']
ises = 0

#%% PCA for differently coupled neurons: 
nPopCouplingBins        = 5
binedges_pop_coupling    = np.percentile(sessions[ises].celldata['pop_coupling'],np.linspace(0,100,nPopCouplingBins+1))

ses = sessions[ises]

fig = plt.figure(figsize=panel_figsize(nPopCouplingBins,1))
for iPopCouplingBin in range(nPopCouplingBins):
    ax = fig.add_subplot(1, nPopCouplingBins, iPopCouplingBin+1, projection='3d')
    idx_N = np.all((
                        ses.celldata['roi_name']=='V1',
                        sessions[ises].celldata['pop_coupling']>binedges_pop_coupling[iPopCouplingBin],
                        sessions[ises].celldata['pop_coupling']<=binedges_pop_coupling[iPopCouplingBin+1]),axis=0)
    
    ########### PCA on trial-averaged responses ############
    ######### plot result as scatter by orientation ########
    ori         = ses.trialdata['Orientation']
    oris        = np.sort(pd.Series.unique(ses.trialdata['Orientation']))

    ori_ind     = [np.argwhere(np.array(ori) == iori)[:, 0] for iori in oris]

    # pal         = sns.color_palette('husl', len(oris))
    pal         = np.tile(sns.color_palette('husl', 8), (2, 1))

    respmat_zsc = zscore(ses.respmat[idx_N, :], axis=1)

    # construct PCA object with specified number of components
    pca = PCA(n_components=3)
    # fit pca to response matrix (n_samples by n_features)
    Xp = pca.fit_transform(respmat_zsc.T).T
    # dimensionality is now reduced from N by K to ncomp by K

    # plot orientation separately with diff colors
    for t, t_type in enumerate(oris):
        # get all data points for this ori along first PC or projection pairs
        x = Xp[0, ori_ind[t]]
        y = Xp[1, ori_ind[t]]  # and the second
        z = Xp[2, ori_ind[t]]  # and the second
        # each trial is one dot
        ax.scatter(x, y, z, color=pal[t], s=0.3, alpha=0.7)
    ax.set_title('PopCoupling %s' % (params['popcoupling_bins_labels'][iPopCouplingBin]))
    
    ax_3d_makeup(ax,Xp.T)
# my_savefig(fig,figdir,'Cone_High_Low_PopCoupling_%s' % (sessions[ises].session_id))


#%% Fit affine model:
sessions = fitAffine_GR_singleneuron_full(sessions,recompute_poprate=False)
sessions = fitAffine_GR_singleneuron_split(sessions,recompute_poprate=False)

#%% Get good unmodulated cells, multiplicative and additively modulated neurons: 
N           = len(sessions[ises].celldata)
idx_N       = np.zeros((N,3)).astype(bool)
perc        = 25
# tuned_thr = 0.025
OSI_thr     = np.percentile(sessions[ises].celldata['gOSI'],50)
idx_N[:,0] = np.all((
                        # sessions[ises].celldata['roi_name']=='V1',
                        sessions[ises].celldata['pop_coupling']<np.percentile(sessions[ises].celldata['pop_coupling'],perc),
                        # sessions[ises].celldata['tuning_var']>tuned_thr,
                        sessions[ises].celldata['gOSI']>OSI_thr,
                        # sessions[ises].celldata['Affine_Mult']<np.percentile(sessions[ises].celldata['Affine_Mult'],perc),
                        # sessions[ises].celldata['Affine_Add']<np.percentile(sessions[ises].celldata['Affine_Add'],perc),
                        ),axis=0)
idx_N[:,1] = np.all((
                        # sessions[ises].celldata['roi_name']=='V1',
                        sessions[ises].celldata['pop_coupling']>np.percentile(sessions[ises].celldata['pop_coupling'],100-perc),
                        # sessions[ises].celldata['tuning_var']>tuned_thr,
                        sessions[ises].celldata['gOSI']>OSI_thr,
                        # sessions[ises].celldata['aff_alpha_grsplit']<np.percentile(sessions[ises].celldata['aff_alpha_grsplit'],perc),
                        sessions[ises].celldata['aff_beta_grsplit']>np.percentile(sessions[ises].celldata['aff_beta_grsplit'],100-perc),
                        ),axis=0)
idx_N[:,2] = np.all((
                        # sessions[ises].celldata['roi_name']=='V1',
                        sessions[ises].celldata['pop_coupling']>np.percentile(sessions[ises].celldata['pop_coupling'],100-perc),
                        # sessions[ises].celldata['tuning_var']>tuned_thr,
                        sessions[ises].celldata['gOSI']>OSI_thr,
                        sessions[ises].celldata['aff_alpha_grsplit']>np.percentile(sessions[ises].celldata['aff_alpha_grsplit'],100-perc),
                        # sessions[ises].celldata['aff_beta_grsplit']<np.percentile(sessions[ises].celldata['aff_beta_grsplit'],perc),
                        ),axis=0)

labels = ['soloists','add. choristers','mult. choristers']

fig = plt.figure(figsize=panel_figsize(3,1))
for iBin in range(3):
    ax = fig.add_subplot(1, 3, iBin+1, projection='3d')
    
    ########### PCA on trial-averaged responses ############
    ######### plot result as scatter by orientation ########
    ori         = sessions[ises].trialdata['Orientation']
    oris        = np.sort(pd.Series.unique(sessions[ises].trialdata['Orientation']))

    ori_ind     = [np.argwhere(np.array(ori) == iori)[:, 0] for iori in oris]

    pal         = sns.color_palette('husl', len(oris))
    pal         = np.tile(sns.color_palette('husl', 8), (2, 1))

    respmat_zsc = zscore(sessions[ises].respmat[idx_N[:,iBin], :], axis=1)

    # construct PCA object with specified number of components
    pca = PCA(n_components=3)
    # fit pca to response matrix (n_samples by n_features)
    Xp = pca.fit_transform(respmat_zsc.T).T
    # dimensionality is now reduced from N by K to ncomp by K

    # plot orientation separately with diff colors
    for t, t_type in enumerate(oris):
        # get all data points for this ori along first PC or projection pairs
        x = Xp[0, ori_ind[t]]
        y = Xp[1, ori_ind[t]]  # and the second
        z = Xp[2, ori_ind[t]]  # and the second
        # each trial is one dot
        ax.scatter(x, y, z, color=pal[t], s=0.3, alpha=0.7)
    ax.set_title('%s (n=%d)' % (labels[iBin],np.sum(idx_N[:,iBin])))
    ax_3d_makeup(ax,Xp.T)
my_savefig(fig,figdir,'Cone_Affine_Pops_%s' % (sessions[ises].session_id))

#%% PCA for different subsets of trials with little or a lot of variance: 
nPopRateVarianceBins    = 2

idx_N   = np.all((
                    ses.celldata['roi_name']=='V1',
                    ses.celldata['tuning_var']>0.025,
                    # ses.celldata['gOSI']>0.3,
                    ),axis=0)

ses                 = sessions[ises]
data                = zscore(sessions[ises].respmat[idx_N,:].T, axis=0)
poprate             = np.nanmean(data,axis=1)
nTrials             = 750

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
ax.hist(poprate,bins=np.arange(-0.5,1,0.02),density=False,alpha=0.3)
pexp = 1e25
p = pexp**-np.abs(poprate) #sample according to how close the activity is to zero
p = p/np.sum(p) #normalize
idx_T_low = np.random.choice(np.arange(len(poprate)),size=nTrials,replace=False,p=p)
ax.hist(poprate[idx_T_low],bins=np.arange(-0.5,1,0.02),density=False,alpha=0.3)
p = np.abs(poprate)/np.sum(np.abs(poprate)) #sample according to how far the activity is different from zero
idx_T_high = np.random.choice(np.arange(len(poprate)),size=nTrials,replace=False,p=p)

ax.hist(poprate[idx_T_high],bins=np.arange(-0.5,1,0.02),density=False,alpha=0.3)
ax.set_ylabel('Trial Count')
ax.set_xlabel('Z-scored population activity')
ax.legend(['All','Low Variance','High Variance'],frameon=False,
          loc='upper right',title='Trials')
idx_T_both = np.column_stack((idx_T_low,idx_T_high))
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'Hist_High_Low_PopRateVariance_%s' % (sessions[ises].session_id))

#%% Show PCA for different subsets of trials with little or a lot of variance:
fig = plt.figure(figsize=panel_figsize(nPopRateVarianceBins,1))
for iPopRateVarianceBin in range(nPopRateVarianceBins):
    ax = fig.add_subplot(1, nPopRateVarianceBins, iPopRateVarianceBin+1, projection='3d')
    
    idx_T = idx_T_both[:,iPopRateVarianceBin]

    ########### PCA on trial-averaged responses ############
    ######### plot result as scatter by orientation ########
    ori         = ses.trialdata['Orientation'][idx_T]
    oris        = np.sort(pd.Series.unique(ses.trialdata['Orientation'][idx_T]))

    ori_ind     = [np.argwhere(np.array(ori) == iori)[:, 0] for iori in oris]

    pal         = sns.color_palette('husl', len(oris))
    pal         = np.tile(sns.color_palette('husl', 8), (2, 1))

    respmat_zsc = zscore(ses.respmat[np.ix_(idx_N, idx_T)], axis=1)

    # construct PCA object with specified number of components
    pca = PCA(n_components=3)
    # fit pca to response matrix (n_samples by n_features)
    Xp = pca.fit_transform(respmat_zsc.T).T
    # dimensionality is now reduced from N by K to ncomp by K

    # plot orientation separately with diff colors
    for t, t_type in enumerate(oris):
        # get all data points for this ori along first PC or projection pairs
        x = Xp[0, ori_ind[t]]
        y = Xp[1, ori_ind[t]]  # and the second
        z = Xp[2, ori_ind[t]]  # and the second
        # each trial is one dot
        ax.scatter(x, y, z, color=pal[t], s=0.6, alpha=0.7)
    
    ax_3d_makeup(ax,Xp.T)
    ax.set_title('Low rate variance' if iPopRateVarianceBin==0 else 'High rate variance')
my_savefig(fig,figdir,'Cone_High_Low_Variance%s' % (sessions[ises].session_id))


#%% PCA for trials without locomotion:
nBins        = 5
binedges    = np.percentile(sessions[ises].celldata['OSI'],np.linspace(0,100,nBins+1))
tunefield = 'gOSI'
binedges    = np.percentile(sessions[ises].celldata[tunefield],np.linspace(0,100,nBins+1))

ses = sessions[ises]

fig = plt.figure(figsize=panel_figsize(nBins,1))
for ibin in range(nBins):
    ax = fig.add_subplot(1, nBins, ibin+1, projection='3d')
    idx_N = np.all((
                        ses.celldata['roi_name']=='V1',
                        sessions[ises].celldata[tunefield]>binedges[ibin],
                        sessions[ises].celldata[tunefield]<=binedges[ibin+1]),axis=0)
    
    ########### PCA on trial-averaged responses ############
    ######### plot result as scatter by orientation ########
    ori         = ses.trialdata['Orientation']
    oris        = np.sort(pd.Series.unique(ses.trialdata['Orientation']))

    ori_ind     = [np.argwhere(np.array(ori) == iori)[:, 0] for iori in oris]

    pal         = sns.color_palette('husl', len(oris))
    pal         = np.tile(sns.color_palette('husl', 8), (2, 1))

    respmat_zsc = zscore(ses.respmat[idx_N, :], axis=1)

    # construct PCA object with specified number of components
    pca = PCA(n_components=3)
    # fit pca to response matrix (n_samples by n_features)
    Xp = pca.fit_transform(respmat_zsc.T).T
    # dimensionality is now reduced from N by K to ncomp by K

    # plot orientation separately with diff colors
    for t, t_type in enumerate(oris):
        # get all data points for this ori along first PC or projection pairs
        x = Xp[0, ori_ind[t]]
        y = Xp[1, ori_ind[t]]  # and the second
        z = Xp[2, ori_ind[t]]  # and the second
        # each trial is one dot
        ax.scatter(x, y, z, color=pal[t], s=0.3, alpha=0.7)
    
    ax_3d_makeup(ax,Xp.T)
my_savefig(fig,figdir,'Cone_High_Low_Tuning_%s' % (sessions[ises].session_id))


#%% PCA for trials without locomotion:
fig = plt.figure(figsize=panel_figsize())
ax = fig.add_subplot(1, 1, 1, projection='3d')
idx_N   = np.all((
                    ses.celldata['roi_name']=='V1',
                    # ses.celldata['tuning_var']>0.02,
                    # sessions[ises].celldata['pop_coupling']>binedges_pop_coupling[iPopCouplingBin]
                    ),axis=0)

idx_T = sessions[ises].respmat_runspeed<0.5   
# idx_T = sessions[ises].respmat_runspeed>0.5   

########### PCA on trial-averaged responses ############
######### plot result as scatter by orientation ########
ori         = ses.trialdata['Orientation'][idx_T]
oris        = np.sort(pd.Series.unique(ses.trialdata['Orientation'][idx_T]))

ori_ind     = [np.argwhere(np.array(ori) == iori)[:, 0] for iori in oris]

pal         = sns.color_palette('husl', len(oris))
pal         = np.tile(sns.color_palette('husl', 8), (2, 1))

respmat_zsc = zscore(ses.respmat[np.ix_(idx_N, idx_T)], axis=1)

# construct PCA object with specified number of components
pca = PCA(n_components=3)
# fit pca to response matrix (n_samples by n_features)
Xp = pca.fit_transform(respmat_zsc.T).T
# dimensionality is now reduced from N by K to ncomp by K

# plot orientation separately with diff colors
for t, t_type in enumerate(oris):
    # get all data points for this ori along first PC or projection pairs
    x = Xp[0, ori_ind[t]]
    y = Xp[1, ori_ind[t]]  # and the second
    z = Xp[2, ori_ind[t]]  # and the second
    # each trial is one dot
    ax.scatter(x, y, z, color=pal[t], s=0.6, alpha=0.7)

ax_3d_makeup(ax,Xp.T)
ax.set_title('No locomotion')
my_savefig(fig,figdir,'Cone_NoLocomotion_%s' % (sessions[ises].session_id))



