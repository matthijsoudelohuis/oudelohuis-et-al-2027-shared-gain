# -*- coding: utf-8 -*-
"""
This script analyzes noise correlations in a multi-area calcium imaging
dataset with labeled projection neurons. The visual stimuli are oriented gratings.
Matthijs Oude Lohuis, 2023, Champalimaud Center

From Humphries (2023) ArXiv:
# When we eliminate (many) higher dimensions as noise, we inevitably run the risk
# of removing elements of neural activity that could be crucial for understanding 
# the coding or computation of the neural population. For example, population
# activity projected into a low dimensional space is unlikely to contain a meaningful 
# contribution from any “soloist” neurons [Okun et al. 2015] as by definition their activity
# is independent from the majority. Recent modelling work [Sweeney & Clopath 2020] suggests 
# that in visual cortex such soloist neurons are those with the least variable stimulus
# responses, and thus by eliminating them dimension reduction would potentially eliminate 
# the most consistent response to a given stimulus.

"""

#%% ###################################################
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from scipy.stats import zscore
from sklearn.cross_decomposition import CCA

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
# from sharedgain.utils.explorefigs import *
from sharedgain.utils.CCAlib import *
# from sharedgain.utils.corr_lib import *
# from sharedgain.utils.regress_lib import *
# from sharedgain.utils.gain_lib import *
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('08c_PCA_CCA_PopCoupling','out')

#%% Load all sessions:
data = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_3_all' + '.npz'),allow_pickle=True)
sessions = data['sessions']

#%% Select the example session from dataset A3:
session_id  = 'LPE12223_2024_06_10'
ises        = [ses.session_id for ses in sessions].index(session_id)
ses         = sessions[ises]
nSessions    = len(sessions)

######   #####     #        #####  ####### #     # ######  #       ### #     #  #####  
#     # #     #   # #      #     # #     # #     # #     # #        #  ##    # #     # 
#     # #        #   #     #       #     # #     # #     # #        #  # #   # #       
######  #       #     #    #       #     # #     # ######  #        #  #  #  # #  #### 
#       #       #######    #       #     # #     # #       #        #  #   # # #     # 
#       #     # #     #    #     # #     # #     # #       #        #  #    ## #     # 
#        #####  #     #     #####  #######  #####  #       ####### ### #     #  #####  

#%% Are the PCA weights higher for coupled or uncoupled neuron?
n_components        = 20

areas               = np.array(['V1', 'PM'])
nareas              = len(areas)
weights_PCA         = np.full((nareas,params['nsampleneurons'],n_components,nSessions,params['nStim']),np.nan)
popcoupling_PCA     = np.full((nareas,params['nsampleneurons'],nSessions,params['nStim']),np.nan)

#%% 
model_PCA       = PCA(n_components=n_components)

for ises,ses in enumerate(sessions):    # iterate over sessions
    for iarea,area in enumerate(areas):
        idx_area               = np.where(np.all((ses.celldata['roi_name']==area,
                                        ),axis=0))[0]
        # print(len(idx_area))
        if len(idx_area)>params['nsampleneurons']:
            
            idx_area_sub       = np.random.choice(idx_area,params['nsampleneurons'],replace=False)
        
            for istim,stim in enumerate(np.unique(ses.trialdata['stimCond'])): # loop over orientations 
            # for istim,stim in tqdm(enumerate(np.unique(ses.trialdata['stimCond'])),total=params['nStim'],desc='Fitting CCA model'):    # iterate over sessions
                idx_T               = ses.trialdata['stimCond']==stim
                # idx_T               = ses.trialdata['stimCond']>-1

                X                   = sessions[ises].respmat[np.ix_(idx_area_sub,idx_T)].T
                
                X                   = zscore(X,axis=0)  #Z score activity for each neuron

                # Fit CCA MODEL:
                model_PCA.fit(X)

                weights_PCA[iarea,:,:,ises,istim]   = model_PCA.components_.T

                popcoupling_PCA[iarea,:,ises,istim] = ses.celldata.loc[idx_area_sub,'pop_coupling']

#%% 
weight_popcouple_corr = np.empty((nareas,n_components,nSessions,params['nStim']))
for ises in range(nSessions):
    for iarea in range(nareas):
        for istim in range(params['nStim']):
            for icomp in range(n_components):
                weight_popcouple_corr[iarea,icomp,ises,istim] = np.corrcoef(weights_PCA[iarea,:,icomp,ises,istim],popcoupling_PCA[iarea,:,ises,istim])[0,1]

#%% Show correlation between weights and pop. coupling
#Test whether lower dimensional components are more correlated with higher pop. coupling. 
dimthr = 4
fig,ax = plt.subplots(1,1,figsize=(6*cm,6*cm))
ax.errorbar(range(n_components),np.nanmean(weight_popcouple_corr,axis=(0,2,3)),
            np.nanstd(weight_popcouple_corr,axis=(0,2,3)),# / np.sqrt(nSessions),
            fmt='o',markersize=3,color='k')
# ax.plot(range(n_components),np.nanmean(weight_popcouple_corr,axis=(0,2,3)))
ax.set_xlabel('PC dimension')
ax.set_ylabel('Correlation\n(PC weights - pop. coupling)')
ax.set_xticks(np.arange(0,n_components+5,5),np.arange(0,n_components+5,5)+1)
testdata = np.nanmean(weight_popcouple_corr,axis=(0,3))

# [ttest,pval] = ttest_1samp(testdata[:dimthr,:].flatten(),0,nan_policy='omit')
# add_stat_annotation(ax, 0, dimthr, 0.8, pval, h=0.0, color='red')

# [ttest,pval] = ttest_1samp(testdata[dimthr:,:].flatten(),0,nan_policy='omit')
# add_stat_annotation(ax, dimthr, n_components, -0.15, pval, h=0.0, color='blue')

ax.axhline(y=0, color='k', linestyle='--', linewidth=1)
sns.despine(fig=fig, top=True, right=True, offset=3)
my_savefig(fig,figdir,'Corr_PopCoupling_PCA_weights_%dsessions' % nSessions)

#%% Is dimensionality different for soloists and choristers
n_components        = 20

areas               = np.array(['V1', 'PM'])
nareas              = len(areas)
PCA_ev              = np.full((nareas,params['npopcoupling_bins'],n_components,nSessions,params['nStim']),np.nan)
PCA_dim             = np.full((nareas,params['npopcoupling_bins'],nSessions,params['nStim']),np.nan)
# weights_PCA         = np.full((nareas,params['nsampleneurons'],n_components,nSessions,params['nStim']),np.nan)
# popcoupling_PCA     = np.full((nareas,params['nsampleneurons'],nSessions,params['nStim']),np.nan)
dim_metric          = 'Participation Ratio'

#%% 
model_PCA       = PCA(n_components=n_components)

for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Fitting PCA model'):
# for ises,ses in enumerate(sessions):    # iterate over sessions
    binedges_popcoupling   = np.percentile(ses.celldata['pop_coupling'],np.linspace(0,100,params['npopcoupling_bins']+1))
    for iarea,area in enumerate(areas):
        for ibin in range(params['npopcoupling_bins']):
            idx_N               = np.where(np.all((ses.celldata['roi_name']==area,
                                        ses.celldata['pop_coupling']>=binedges_popcoupling[ibin],
                                        ses.celldata['pop_coupling']<binedges_popcoupling[ibin+1],	
                                        ),axis=0))[0]

            if len(idx_N)>params['nsampleneurons']:
                
                idx_N_sub       = np.random.choice(idx_N,params['nsampleneurons'],replace=False)
                idx_T               = ses.trialdata['stimCond']>-1
                X                   = sessions[ises].respmat[np.ix_(idx_N_sub,idx_T)].T
                
                X                   = zscore(X,axis=0)  #Z score activity for each neuron

                # Fit CCA MODEL:
                model_PCA.fit(X)

                # PCA_ev[iarea,ibin,:,ises,istim]   = model_PCA.explained_variance_ratio_
                PCA_ev[iarea,ibin,:,ises,istim]   = np.cumsum(model_PCA.explained_variance_ratio_)
                # weights_PCA[iarea,:,:,ises,istim]   = model_PCA.components_.T
                
                PCA_dim[iarea,ibin,ises,istim]      = (np.sum(model_PCA.explained_variance_) ** 2) / np.sum(model_PCA.explained_variance_ ** 2)
                # PCA_dim[iarea,ibin,ises,istim]      = estimate_dimensionality(X,method='pca_ev')

#%% 
clrs_popcoupling    = get_clr_popcoupling_bins(params['npopcoupling_bins'])

fig,axes = plt.subplots(1,2,figsize=(15.2*cm,6.3*cm),sharey=True,sharex=True)
for iarea,area in enumerate(areas):
    ax = axes[iarea]
    handles = []
    for ibin in range(params['npopcoupling_bins']):
        handles.append(shaded_error(x=np.arange(n_components),y=np.nanmean(PCA_ev[iarea,ibin,:,:,:],axis=(2)).T,ax=ax,color=clrs_popcoupling[ibin]))
    ax.set_title(area,fontsize=12)
    if iarea==0: 
        ax.legend(handles,['0-20%','20-40%','40-60%','60-80%','80-100%'],
                    reverse=True,fontsize=7,frameon=False,title='pop. coupling', loc='lower right')
ax_nticks(ax,5)
ax.set_xticks(np.arange(0,n_components+5,5),np.arange(0,n_components+5,5)+1)
ax.set_xlabel('PCA Dimension')
axes[0].set_ylabel('Explained Variance')
sns.despine(fig=fig, top=True, right=True, offset=3)
my_savefig(fig,figdir,'PCA_ev_PopCoupling_%dsessions' % nSessions)

#%% 
fig,axes = plt.subplots(1,2,figsize=(6*cm,4*cm),sharey=True,sharex=True)
for iarea,area in enumerate(areas):
    ax = axes[iarea]
    ax.plot(np.arange(params['npopcoupling_bins']),np.nanmean(PCA_dim[iarea,:,:,:],axis=(1,2)),color='k',
            linewidth=1)
    ax.scatter(np.arange(params['npopcoupling_bins']),np.nanmean(PCA_dim[iarea,:,:,:],axis=(1,2)),
               c=clrs_popcoupling,s=50)
    ax.set_xticks(np.arange(0,params['npopcoupling_bins']))
    # ax.set_xticks(np.arange(0,params['npopcoupling_bins']),['0-20%','20-40%','40-60%','60-80%','80-100%'])
    ax.set_ylim([0,np.nanmax(np.nanmean(PCA_dim[iarea,:,:,:],axis=(1,2))*1.2)])
    ax.set_xlabel('population coupling bin')
    ax.set_title(area,fontsize=12)
    if iarea==0:
        ax.set_ylabel('dimensionality\n(%s)' % dim_metric)
sns.despine(fig=fig, top=True, right=True, offset=3)
my_savefig(fig,figdir,'PCA_dim_PopCoupling_%dsessions' % nSessions)


#%% 
 #####   #####     #       #     # ####### ###  #####  #     # #######  #####  
#     # #     #   # #      #  #  # #        #  #     # #     #    #    #     # 
#       #        #   #     #  #  # #        #  #       #     #    #    #       
#       #       #     #    #  #  # #####    #  #  #### #######    #     #####  
#       #       #######    #  #  # #        #  #     # #     #    #          # 
#     # #     # #     #    #  #  # #        #  #     # #     #    #    #     # 
 #####   #####  #     #     ## ##  ####### ###  #####  #     #    #     #####  

#%% Are the weights higher for coupled or uncoupled neuron?
n_components        = 10
params['nmodelfits'] = 5
params['nsampleneurons'] = 50
areas               = np.array(['V1', 'PM'])
weights_CCA         = np.full((len(areas),params['nsampleneurons'],n_components,nSessions,params['nStim'],params['nmodelfits']),np.nan)
popcoupling_CCA     = np.full((len(areas),params['nsampleneurons'],nSessions,params['nStim'],params['nmodelfits']),np.nan)

#%% Fit:
model_CCA           = CCA(n_components=n_components,scale = False, max_iter = 1000)

for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Fitting CCA model'):    # iterate over sessions
    idx_areax           = np.where(np.all((ses.celldata['roi_name']==areas[0],
                                    ),axis=0))[0]
    idx_areay           = np.where(np.all((ses.celldata['roi_name']==areas[1],
                                ),axis=0))[0]
    
    #only fit if both areas have more neurons than are subsampled:
    if len(idx_areax)<=params['nsampleneurons'] or len(idx_areay)<=params['nsampleneurons']:
        print('Skipping %s: %s %d, %s %d neurons (need > %d)' % (ses.session_id,areas[0],len(idx_areax),
                                                                 areas[1],len(idx_areay),params['nsampleneurons']))
        continue

    #warn if few samples (trials per stimulus) per feature (subsampled neurons per area):
    ntrials_stim        = ses.trialdata['stimCond'].value_counts().min()
    ratio               = ntrials_stim / params['nsampleneurons']
    if ratio < 4:
        print('Warning %s: samples/features = %d trials / %d neurons = %.1f (< 4), CCA may overfit' % (
            ses.session_id,ntrials_stim,params['nsampleneurons'],ratio))

    for imf in range(params['nmodelfits']):

        idx_areax_sub       = np.random.choice(idx_areax,params['nsampleneurons'],replace=False)
        idx_areay_sub       = np.random.choice(idx_areay,params['nsampleneurons'],replace=False)
       
        # for istim,stim in enumerate(np.unique(ses.trialdata['stimCond'])): # loop over orientations 
        for istim,stim in enumerate(np.unique(ses.trialdata['stimCond'][0])): # loop over orientations 
        # for istim,stim in tqdm(enumerate(np.unique(ses.trialdata['stimCond'])),total=params['nStim'],desc='Fitting CCA model'):    # iterate over sessions
            idx_T               = ses.trialdata['stimCond']==stim
        
            X                   = sessions[ises].respmat[np.ix_(idx_areax_sub,idx_T)].T
            Y                   = sessions[ises].respmat[np.ix_(idx_areay_sub,idx_T)].T
            
            X                   = zscore(X,axis=0)  #Z score activity for each neuron
            Y                   = zscore(Y,axis=0)

            # Fit CCA MODEL:
            model_CCA.fit(X,Y)

            # The sign of each canonical pair is arbitrary: flip pairs (x and y together, which keeps
            # their correlation) so that the projection onto the component correlates positively
            # with the population rate (mean z-scored activity of all neurons in both areas):
            poprate             = np.nanmean(zscore(ses.respmat[np.ix_(np.concatenate((idx_areax,idx_areay)),idx_T)],axis=1),axis=0)
            Xc,Yc               = model_CCA.transform(X,Y)
            r_pop               = [np.corrcoef(Xc[:,icomp],poprate)[0,1] + np.corrcoef(Yc[:,icomp],poprate)[0,1]
                                   for icomp in range(n_components)]
            comp_signs          = np.where(np.array(r_pop)<0,-1,1)

            weights_CCA[0,:,:,ises,istim,imf]   = model_CCA.x_loadings_ * comp_signs
            weights_CCA[1,:,:,ises,istim,imf]   = model_CCA.y_loadings_ * comp_signs

            popcoupling_CCA[0,:,ises,istim,imf] = ses.celldata.loc[idx_areax_sub,'pop_coupling']
            popcoupling_CCA[1,:,ises,istim,imf] = ses.celldata.loc[idx_areay_sub,'pop_coupling']

#%% 
n_components_toplot = 5
fig,axes = plt.subplots(1,n_components_toplot,figsize=(n_components_toplot*3*cm,3*cm),sharey=True,sharex=True)
for icomponent in range(n_components_toplot):
    ax = axes[icomponent]
    for iarea in range(len(areas)):
        for istim in range(params['nStim']):
            for imf in range(params['nmodelfits']):
                ax.scatter(popcoupling_CCA[iarea,:,ises,istim,imf],weights_CCA[iarea,:,icomponent,ises,istim,imf],
                   s=8,marker='.',color='k',alpha=0.25)
    ax.set_title('Component %d' % icomponent)
    ax.set_xlabel('Pop coupling')
    if icomponent==0: 
        ax.set_ylabel('CCA Weight')
sns.despine(fig=fig, top=True, right=True, offset=3)
my_savefig(fig,figdir,'Corr_PopCoupling_CCA_weights_Scatter_%dsessions' % nSessions)

#%% 
corrmat = np.full((len(areas),n_components,nSessions,params['nStim'],params['nmodelfits']),np.nan)
for icomp in range(n_components):
    for iarea in range(len(areas)):
        for ises in range(nSessions):
            for istim in range(params['nStim']):
                for imf in range(params['nmodelfits']):
                    corrmat[iarea,icomp,ises,istim,imf] = np.corrcoef(popcoupling_CCA[iarea,:,ises,istim,imf],
                            weights_CCA[iarea,:,icomp,ises,istim,imf])[0,1]

#%% 
fig,axes = plt.subplots(1,1,figsize=(5*cm,5*cm),sharey=True,sharex=True)
clrs_areas = get_clr_areas(areas)
ax = axes
handles = []
for iarea in range(len(areas)):
    # shaded_error(x=np.arange(n_components),y=np.nanmean(corrmat[iarea,:,:,:,:],axis=(1,2,3)),ax=ax)
    handles.append(shaded_error(x=np.arange(n_components),y=np.reshape(corrmat[iarea,:,:,:,:],(n_components,-1)).T,
                 error='std',color=clrs_areas[iarea],ax=ax))
    ax.axhline(y=0, color='k', linestyle='--', linewidth=1)
    ax.set_ylim([-0.3,1])
    ax.set_xlabel('CCA Dimension')
    ax.set_ylabel('Correlation')
    ax_nticks(ax,5)
    ax.set_xticks(np.arange(0,n_components+5,5),np.arange(0,n_components+5,5)+1)
ax.legend(handles,areas,loc='upper right')
my_legend_strip(ax)
ax.set_title('Correlation between \npop. coupling and CCA weights')
sns.despine(fig=fig, top=True, right=True, offset=3)
my_savefig(fig,figdir,'Corr_PopCoupling_CCA_weights_%dsessions' % nSessions)

#%% 
 #####   #####     #       ######  ####### ######   #####  
#     # #     #   # #      #     # #     # #     # #     # 
#       #        #   #     #     # #     # #     # #       
#       #       #     #    ######  #     # ######   #####  
#       #       #######    #       #     # #             # 
#     # #     # #     #    #       #     # #       #     # 
 #####   #####  #     #    #       ####### #        #####  

#%% 

#%% Are the CCA correlations higher for choristers or soloists across areas?
n_components        = 20
areas               = np.array(['V1', 'PM'])
CCA_corrtest        = np.full((params['npopcoupling_bins'],n_components,nSessions,params['nStim']),np.nan)

#%% Fit:
for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Fitting CCA model'):    # iterate over sessions
    binedges_popcoupling   = np.percentile(ses.celldata['pop_coupling'],np.linspace(0,100,params['npopcoupling_bins']+1))

    for ibin in range(params['npopcoupling_bins']):
        idx_areax           = np.where(np.all((ses.celldata['roi_name']==areas[0],
                                        ses.celldata['pop_coupling']>binedges_popcoupling[ibin],
                                        ses.celldata['pop_coupling']<binedges_popcoupling[ibin+1],
                                        ),axis=0))[0]
        idx_areay           = np.where(np.all((ses.celldata['roi_name']==areas[1],
                                        ses.celldata['pop_coupling']>binedges_popcoupling[ibin],
                                        ses.celldata['pop_coupling']<binedges_popcoupling[ibin+1],
                                        ),axis=0))[0]
            
        if len(idx_areax)>params['nsampleneurons'] and len(idx_areay)>params['nsampleneurons']:
            # for istim,stim in tqdm(enumerate(np.unique(ses.trialdata['stimCond'])),total=params['nStim'],desc='Fitting CCA model'):    # iterate over sessions
            # for istim,stim in enumerate(np.unique(ses.trialdata['stimCond'])): # loop over orientations
            for istim,stim in enumerate(np.unique(ses.trialdata['stimCond'][0])): # loop over orientations
                idx_T               = ses.trialdata['stimCond']==stim
            
                X                   = sessions[ises].respmat[np.ix_(idx_areax,idx_T)].T
                Y                   = sessions[ises].respmat[np.ix_(idx_areay,idx_T)].T

                X                   = zscore(X,axis=0)  #Z score activity for each neuron
                Y                   = zscore(Y,axis=0)
               
                [g,_] = CCA_subsample(X,Y,nN=params['nsampleneurons'],resamples=params['nmodelfits'],kFold=params['kfold'],prePCA=params['prePCA_dim'],
                    n_components=np.min([n_components,params['nsampleneurons']]))
                CCA_corrtest[ibin,:,ises,istim] = g

#%%
clrs_couplingbins = get_clr_popcoupling_bins(params['npopcoupling_bins'])
fig, axes = plt.subplots(1,1,figsize=(4.5*cm,4.5*cm))

ax = axes
handles = []
# for iapl, arealabelpair in enumerate(ncouplingpairs):
for icpl in range(params['npopcoupling_bins']):
    # ax.plot(np.arange(n_components),np.nanmean(CCA_corrtest[iapl,:,:,:],axis=(1,2)),
            # color=clrs_arealabelpairs[iapl],linewidth=2)
    iapldata = CCA_corrtest[icpl,:,:,:].reshape(n_components,-1)
    handles.append(shaded_error(x=np.arange(n_components),
                                y=iapldata.T,
                                # error='sem',color='k',alpha=0.3,ax=ax))
                                error='sem',color=clrs_couplingbins[icpl],alpha=0.3,ax=ax))
ax.set_xticks(np.arange(0,n_components+5,5))
ax.set_xticklabels(np.arange(0,n_components+5,5)+1)
ax.set_ylim([0,my_ceil(np.nanmax(np.nanmean(CCA_corrtest,axis=(2,3))),1)])
ax.set_yticks([0,ax.get_ylim()[1]/2,ax.get_ylim()[1]])
ax.set_xlabel('dimension')
ax.set_ylabel('canonical correlation')
ax.legend(handles,params['popcoupling_bins_labels'],loc='upper right',
          reverse=True,frameon=False,title='pop. coupling')
sns.despine(top=True,right=True,offset=3,trim=True)
my_savefig(fig,figdir,'CCA_V1PM_PopCoupling_BothAreas_testcorr_%dsessions' % (nSessions))

#%% Are the CCA correlations higher for choristers or soloists to random population of neurons in the other area?
n_components        = 20
areas               = np.array(['V1', 'PM'])
nareas              = len(areas)
CCA_corrtest        = np.full((params['npopcoupling_bins'],nareas,n_components,nSessions,params['nStim']),np.nan)

#%% Fit:
for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Fitting CCA model'):    # iterate over sessions
    binedges_popcoupling   = np.percentile(ses.celldata['pop_coupling'],np.linspace(0,100,params['npopcoupling_bins']+1))
    for iarea in range(nareas):
        for ibin in range(params['npopcoupling_bins']):
            idx_areax           = np.where(np.all((ses.celldata['roi_name']==areas[iarea],
                                            ses.celldata['pop_coupling']>binedges_popcoupling[ibin],
                                            ses.celldata['pop_coupling']<binedges_popcoupling[ibin+1],
                                            ),axis=0))[0]
            idx_areay           = np.where(np.all((ses.celldata['roi_name']==areas[1-iarea],
                                            # ses.celldata['pop_coupling']>binedges_popcoupling[ibin],
                                            # ses.celldata['pop_coupling']<binedges_popcoupling[ibin+1],
                                            ),axis=0))[0]
                
            if len(idx_areax)>params['nsampleneurons'] and len(idx_areay)>params['nsampleneurons']:
                # for istim,stim in enumerate(np.unique(ses.trialdata['stimCond'])): # loop over orientations
                for istim,stim in enumerate(np.unique(ses.trialdata['stimCond'][0])): # loop over orientations
                    idx_T               = ses.trialdata['stimCond']==stim
                
                    X                   = sessions[ises].respmat[np.ix_(idx_areax,idx_T)].T
                    Y                   = sessions[ises].respmat[np.ix_(idx_areay,idx_T)].T
                    
                    X                   = zscore(X,axis=0)  #Z score activity for each neuron
                    Y                   = zscore(Y,axis=0)
                
                    [g,_] = CCA_subsample(X,Y,nN=params['nsampleneurons'],resamples=params['nmodelfits'],kFold=params['kfold'],prePCA=params['prePCA_dim'],
                        n_components=np.min([n_components,params['nsampleneurons']]))
                    CCA_corrtest[ibin,iarea,:,ises,istim] = g

#%%
clrs_couplingbins = get_clr_popcoupling_bins(params['npopcoupling_bins'])
fig, axes = plt.subplots(1,2,figsize=(7*cm,3.5*cm))

handles = []
for iarea in range(nareas):
    ax = axes[iarea]
    for icpl in range(params['npopcoupling_bins']):
        # ax.plot(np.arange(n_components),np.nanmean(CCA_corrtest[iapl,:,:,:],axis=(1,2)),
                # color=clrs_arealabelpairs[iapl],linewidth=2)
        iapldata = CCA_corrtest[icpl,iarea,:,:,:].reshape(n_components,-1)
        handles.append(shaded_error(x=np.arange(n_components),
                                    y=iapldata.T,
                                    # error='sem',color='k',alpha=0.3,ax=ax))
                                    error='sem',color=clrs_couplingbins[icpl],alpha=0.3,ax=ax))
    ax.set_xticks(np.arange(0,n_components+5,5))
    ax.set_xticklabels(np.arange(0,n_components+5,5)+1)
    ax.set_ylim([0,my_ceil(np.nanmax(np.nanmean(CCA_corrtest,axis=(1,3,4))),1)])
    ax.set_yticks([0,ax.get_ylim()[1]/2,ax.get_ylim()[1]])
    ax.set_xlabel('CCA Dimension')
    if iarea==0:
        ax.set_ylabel('Correlation')
    ax.set_title('%s-%s' % (areas[iarea],areas[1-iarea]))
    ax.legend(handles,params['popcoupling_bins_labels'],loc='upper right',reverse=True,frameon=True,title='Pop. coupling in %s' % areas[iarea])
plt.tight_layout()
sns.despine(top=True,right=True,offset=3,trim=True)
my_savefig(fig,figdir,'CCA_V1PM_PopCoupling_OneArea_testcorr_%dsessions' % (nSessions))

#%% Are the CCA correlations higher for choristers or soloists across areas?
# If you shuffle the trials, but sort them by population rate, does it still work?
n_components        = 20
areas               = np.array(['V1', 'PM'])
orders              = np.array(['original','sorted by population rate','shuffled']) #last dim: original, sorted, shuffled
CCA_corrtest        = np.full((params['npopcoupling_bins'],n_components,nSessions,params['nStim'],len(orders)),np.nan)

#%% Fit:
for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Fitting CCA model'):    # iterate over sessions
    binedges_popcoupling   = np.percentile(ses.celldata['pop_coupling'],np.linspace(0,100,params['npopcoupling_bins']+1))
    
    #identify the population activity in the two areas for all trials by taking the mean z-scored activity
    poprate_areax         = np.nanmean(zscore(ses.respmat,axis=1)[np.all((ses.celldata['roi_name']==areas[0],
                                        ),axis=0),:],axis=0)
    poprate_areay         = np.nanmean(zscore(ses.respmat,axis=1)[np.all((ses.celldata['roi_name']==areas[1],
                                        ),axis=0),:],axis=0)
    #Now loop over the population coupling bins and compute CCA between differently coupled neurons
    for ibin in range(params['npopcoupling_bins']):
        idx_areax           = np.where(np.all((ses.celldata['roi_name']==areas[0],
                                        ses.celldata['pop_coupling']>binedges_popcoupling[ibin],
                                        ses.celldata['pop_coupling']<binedges_popcoupling[ibin+1],
                                        ),axis=0))[0]
        idx_areay           = np.where(np.all((ses.celldata['roi_name']==areas[1],
                                        ses.celldata['pop_coupling']>binedges_popcoupling[ibin],
                                        ses.celldata['pop_coupling']<binedges_popcoupling[ibin+1],
                                        ),axis=0))[0]
        
        if len(idx_areax)>params['nsampleneurons'] and len(idx_areay)>params['nsampleneurons']:
            # for istim,stim in tqdm(enumerate(np.unique(ses.trialdata['stimCond'])),total=params['nStim'],desc='Fitting CCA model'):    # iterate over sessions
            # for istim,stim in enumerate(np.unique(ses.trialdata['stimCond'])): # loop over orientations
            for istim,stim in enumerate(np.unique(ses.trialdata['stimCond'][0])): # loop over orientations
                idx_T               = ses.trialdata['stimCond']==stim
            
                X                   = sessions[ises].respmat[np.ix_(idx_areax,idx_T)].T
                Y                   = sessions[ises].respmat[np.ix_(idx_areay,idx_T)].T
                
                [CCA_corrtest[ibin,:,ises,istim,0],_] = CCA_subsample(X,Y,nN=params['nsampleneurons'],resamples=params['nmodelfits'],kFold=params['kfold'],prePCA=params['prePCA_dim'],
                    n_components=np.min([n_components,params['nsampleneurons']]))
                
                X = X[np.argsort(poprate_areax[idx_T]),:]
                Y = Y[np.argsort(poprate_areay[idx_T]),:]
                [CCA_corrtest[ibin,:,ises,istim,1],_] = CCA_subsample(X,Y,nN=params['nsampleneurons'],resamples=params['nmodelfits'],kFold=params['kfold'],prePCA=params['prePCA_dim'],
                    n_components=np.min([n_components,params['nsampleneurons']]))

                np.random.shuffle(Y)
                [CCA_corrtest[ibin,:,ises,istim,2],_] = CCA_subsample(X,Y,nN=params['nsampleneurons'],resamples=params['nmodelfits'],kFold=params['kfold'],prePCA=params['prePCA_dim'],
                    n_components=np.min([n_components,params['nsampleneurons']]))
                
#%% Make the figure: 
clrs_couplingbins = get_clr_popcoupling_bins(params['npopcoupling_bins'])
fig, axes = plt.subplots(1,3,figsize=(9*cm,4*cm))
for iorder,order in enumerate(orders):
    ax = axes[iorder]
    handles = []

    for icpl in range(params['npopcoupling_bins']):
        iapldata = CCA_corrtest[icpl,:,:,:,iorder].reshape(n_components,-1)
        handles.append(shaded_error(x=np.arange(n_components),y=iapldata.T,
                                    error='sem',color=clrs_couplingbins[icpl],alpha=0.3,ax=ax))
    ax.set_xticks(np.arange(0,n_components+5,5))
    ax.set_xticklabels(np.arange(0,n_components+5,5)+1)
    ax.set_ylim([-0.05,my_ceil(np.nanmax(np.nanmean(CCA_corrtest,axis=(2,3))),1)])
    ax.set_yticks([0,ax.get_ylim()[1]/2,ax.get_ylim()[1]])
    ax.set_xlabel('CCA Dimension')
    ax.set_ylabel('Correlation')
    ax.set_title(order)
    if iorder==len(orders)-1:
        ax.legend(handles,params['popcoupling_bins_labels'],loc='upper right',reverse=True,frameon=True,title='pop. coupling')
plt.tight_layout()
sns.despine(top=True,right=True,offset=3,trim=True)
my_savefig(fig,figdir,'CCA_V1PM_PopCoupling_BothAreas_rateordered_%dsessions' % (nSessions))
