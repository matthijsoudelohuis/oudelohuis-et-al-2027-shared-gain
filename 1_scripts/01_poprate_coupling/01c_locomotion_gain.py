"""
Compares gain modulation by locomotion with modulation by the population rate:
population rate in still vs running trials, and grating tuning curves of tuned neurons for
still vs running and for low vs high population rate (still trials only). Also: population rate
vs behavioral variables (running, video ME, pupil) in an example session, and tuning curves per
population-rate quantile split by coupling and tuning quantile.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sharedgain.loaddata.session_info import filter_sessions
from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.corr_lib import *
from sharedgain.utils.tuning import *
from sharedgain.utils.gain_lib import *
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('01c_locomotion_gain','out')

#%% Load a dataset:
dataset_name = 'dataset_A_1_exampleses'
# dataset_name = 'dataset_A_3_all'
# dataset_name = 'dataset_B_1_exampleses'
# dataset_name = 'dataset_B_2_all'

data = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),dataset_name + '.npz'),allow_pickle=True)
sessions = data['sessions']
nSessions = len(sessions)

#%% Running speed thresholds for still / moving trials (see sharedgain/utils/params.py):
thr_still   = params['thr_still']   #max running speed for still trials
thr_moving  = params['thr_moving']  #min running speed for moving trials

#%% Histogram of the population rate in still vs running trials (pooled across sessions):
poprate_still, poprate_moving = [], []
for ises in range(nSessions):
    #population rate per trial: mean response across all neurons (not z-scored):
    poprate_ses = np.nanmean(sessions[ises].respmat,axis=0)
    runspeed    = np.asarray(sessions[ises].respmat_runspeed)
    poprate_still.append(poprate_ses[runspeed<thr_still])
    poprate_moving.append(poprate_ses[runspeed>thr_moving])
poprate_still   = np.concatenate(poprate_still)
poprate_moving  = np.concatenate(poprate_moving)

bins = np.linspace(np.nanpercentile(np.concatenate((poprate_still,poprate_moving)),0.5),
                   np.nanpercentile(np.concatenate((poprate_still,poprate_moving)),99.5),40)
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
ax.hist(poprate_still,bins=bins,density=True,histtype='stepfilled',color='black',alpha=0.4,edgecolor='none',
        label='Still (n=%d)' % len(poprate_still))
ax.hist(poprate_moving,bins=bins,density=True,histtype='stepfilled',color='red',alpha=0.4,edgecolor='none',
        label='Running (n=%d)' % len(poprate_moving))
ax.legend(frameon=False,fontsize=6,loc='upper right',
          bbox_to_anchor=(1,1),borderaxespad=0,handlelength=0,handletextpad=0)
my_legend_strip(ax)
ax.set_xlabel('Pop. rate (a.u.)')
ax.set_ylabel('Density')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'Poprate_hist_still_vs_running_%dsessions' % nSessions)

#%% ############################### Show response with and without running #################
celldata = pd.concat([sessions[ises].celldata for ises in range(nSessions)]).reset_index(drop=True)

nOris       = 16
nCells      = len(celldata)
mean_resp_speedsplit = np.empty((nCells,nOris,2))

for ises in range(nSessions):
    [N,K]           = np.shape(sessions[ises].respmat) #get dimensions of response matrix

    idx_trials_still    = sessions[ises].respmat_runspeed<thr_still
    idx_trials_moving   = sessions[ises].respmat_runspeed>thr_moving

    # compute meanresp
    oris            = np.sort(sessions[ises].trialdata['Orientation'].unique())
    ori_counts      = sessions[ises].trialdata.groupby(['Orientation'])['Orientation'].count().to_numpy()
    assert(len(ori_counts) == 16 or len(ori_counts) == 8)

    meanresp    = np.empty([N,len(oris),2])
    meanresp_nogain  = np.empty([N,len(oris),2])
    for i,ori in enumerate(oris):
        meanresp[:,i,0] = np.nanmean(sessions[ises].respmat[:,np.logical_and(sessions[ises].trialdata['Orientation']==ori,idx_trials_still)],axis=1)
        meanresp[:,i,1] = np.nanmean(sessions[ises].respmat[:,np.logical_and(sessions[ises].trialdata['Orientation']==ori,idx_trials_moving)],axis=1)
        
    prefori                     = np.argmax(meanresp[:,:,0],axis=1)
    # prefori                     = np.argmax(np.mean(meanresp,axis=2),axis=1)

    meanresp_pref          = meanresp.copy()
    for n in range(N):
        meanresp_pref[n,:,0] = np.roll(meanresp[n,:,0],-prefori[n])
        meanresp_pref[n,:,1] = np.roll(meanresp[n,:,1],-prefori[n])

    # normalize by peak response during still trials
    tempmin,tempmax = meanresp_pref[:,:,0].min(axis=1,keepdims=True),meanresp_pref[:,:,0].max(axis=1,keepdims=True)
    meanresp_pref[:,:,0] = (meanresp_pref[:,:,0] - tempmin) / (tempmax - tempmin)
    meanresp_pref[:,:,1] = (meanresp_pref[:,:,1] - tempmin) / (tempmax - tempmin)

    # meanresp_pref
    idx_ses = np.isin(celldata['session_id'],sessions[ises].celldata['session_id'])
    mean_resp_speedsplit[idx_ses,:,:] = meanresp_pref

#%% ########### Make the figure: still vs running, all tuned neurons pooled ######################
idx_neurons = celldata['tuning_var']>0.05

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
handles = []
handles.append(shaded_error(ax=ax,x=oris,y=mean_resp_speedsplit[idx_neurons,:,0],center='mean',error='sem',color='black',linewidth=0.5))
handles.append(shaded_error(ax=ax,x=oris,y=mean_resp_speedsplit[idx_neurons,:,1],center='mean',error='sem',color='red',linewidth=0.5))
ax.legend(handles=handles,labels=['Still','Running'],frameon=False,loc='upper right',fontsize=6,
          bbox_to_anchor=(1,1),borderaxespad=0,handlelength=0,handletextpad=0)
my_legend_strip(ax)
ax.set_xlabel(u'Δ Pref. ori. (deg)')
ax.set_ylabel('Norm. response')
ax.set_xticks(np.arange(0,360,90))
sns.despine(fig=fig, top=True, right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'RunningModulation_%dneurons_%dsessions' % (np.sum(idx_neurons),nSessions))

#%% Grating tuning in still trials, separated by the 25% lowest/highest population rate
celldata = pd.concat([sessions[ises].celldata for ises in range(nSessions)]).reset_index(drop=True)

nCells = len(celldata)
mean_resp_popsplit_still = np.full((nCells,nOris,2),np.nan)

for ises in range(nSessions):
    respmat = sessions[ises].respmat
    trialdata = sessions[ises].trialdata
    N, K = np.shape(respmat)

    # Use the population rate (mean response across all neurons, not z-scored) to rank trials.
    poprate = np.nanmean(respmat,axis=0)

    # Keep only trials without locomotion, then split exactly 25% low/high.
    idx_still = np.asarray(sessions[ises].respmat_runspeed < thr_still)
    still_trials = np.where(idx_still)[0]
    n_split = int(np.floor(0.25 * len(still_trials)))

    meanresp = np.full((N,len(oris),2),np.nan)
    if n_split > 0:
        still_poprate = poprate[still_trials]
        order = np.argsort(still_poprate)
        idx_low = still_trials[order[:n_split]]
        idx_high = still_trials[order[-n_split:]]

        for iori,ori in enumerate(oris):
            idx_ori = trialdata['Orientation'].to_numpy() == ori
            meanresp[:,iori,0] = np.nanmean(respmat[:,np.logical_and(idx_ori,idx_still) & np.isin(np.arange(K),idx_low)],axis=1)
            meanresp[:,iori,1] = np.nanmean(respmat[:,np.logical_and(idx_ori,idx_still) & np.isin(np.arange(K),idx_high)],axis=1)

        prefori = np.argmax(np.nanmean(meanresp,axis=2),axis=1)
        meanresp_pref = meanresp.copy()
        for iN in range(N):
            meanresp_pref[iN,:,0] = np.roll(meanresp[iN,:,0],-prefori[iN])
            meanresp_pref[iN,:,1] = np.roll(meanresp[iN,:,1],-prefori[iN])

        tempmin = np.nanmin(meanresp_pref[:,:,0],axis=1,keepdims=True)
        tempmax = np.nanmax(meanresp_pref[:,:,0],axis=1,keepdims=True)
        denom = tempmax - tempmin
        meanresp_pref[:,:,0] = (meanresp_pref[:,:,0] - tempmin) / np.where(denom==0,np.nan,denom)
        meanresp_pref[:,:,1] = (meanresp_pref[:,:,1] - tempmin) / np.where(denom==0,np.nan,denom)

        idx_ses = np.isin(celldata['session_id'],sessions[ises].celldata['session_id'])
        mean_resp_popsplit_still[idx_ses,:,:] = meanresp_pref

#%% Make the figure: low vs high pop. rate (still trials only), all tuned neurons pooled
idx_neurons = celldata['tuning_var']>0.05

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
handles = []
handles.append(shaded_error(ax=ax,x=oris,y=mean_resp_popsplit_still[idx_neurons,:,0],center='mean',error='sem',color='black',linewidth=0.5))
handles.append(shaded_error(ax=ax,x=oris,y=mean_resp_popsplit_still[idx_neurons,:,1],center='mean',error='sem',color='red',linewidth=0.5))
ax.legend(handles=handles,labels=['Low pop. rate','High pop. rate'],frameon=False,loc='upper right',fontsize=6,
          bbox_to_anchor=(1,1),borderaxespad=0,handlelength=0,handletextpad=0)
my_legend_strip(ax)
ax.set_xlabel(u'Δ Pref. ori. (deg)')
ax.set_ylabel('Norm. response')
ax.set_xticks(np.arange(0,360,90))
ax.set_title('Still trials only',fontsize=7)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'PopulationRateTuningStill_%dneurons_%dsessions' % (np.sum(idx_neurons),nSessions))

#%% Population rate and behavior across trials (example session):
from scipy.stats import zscore as zscore_scipy
ises        = 0
ses         = sessions[ises]
clrs_areas  = get_clr_areas(['V1','PM'])
behav_vars  = {'pop. rate V1':  np.nanmean(ses.respmat[ses.celldata['roi_name']=='V1',:],axis=0),
               'pop. rate PM':  np.nanmean(ses.respmat[ses.celldata['roi_name']=='PM',:],axis=0),
               'video ME':      ses.respmat_videome,
               'runspeed':      ses.respmat_runspeed,
               'pupil area':    ses.respmat_pupilarea}
behav_clrs  = [clrs_areas[0],clrs_areas[1],'k','#E69F00','#56B4E9']

fig,axes = plt.subplots(2,1,figsize=panel_figsize(1,2))
for ax,lw,xlim in zip(axes,[0.25,1],[[0,len(ses.trialdata)],[500,650]]):
    for (label,var),clr in zip(behav_vars.items(),behav_clrs):
        ax.plot(zscore_scipy(var,nan_policy='omit'),color=clr,linewidth=lw,label=label)
    ax.set_xlim(xlim)
    ax.set_ylim([-1.5,5])
    ax.set_xlabel('Trials')
    ax.set_ylabel('Z-score')
axes[0].legend(frameon=False,loc='upper right',fontsize=7,ncol=5)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'Rate_behavior_across_trials_%s' % ses.session_id)

#%% Correlations between population rate and behavioral variables (example session):
df = pd.DataFrame({k:zscore_scipy(v,nan_policy='omit') for k,v in behav_vars.items()})

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
sns.heatmap(df.corr(),ax=ax,cmap='RdBu_r',center=0,vmin=-1,vmax=1,
            cbar_kws={'shrink': 0.5, 'ticks': [-1,0,1]})
plt.xticks(rotation=45,fontsize=8)
plt.yticks(rotation=0,fontsize=8)
plt.tight_layout()
my_savefig(fig,figdir,'Corrmat_rate_behavior_%s' % ses.session_id)

#%% Tuning curves (aligned to preferred direction) per quantile of population rate,
# split by quantile of population coupling (columns) and of tuning strength (rows):
npopratequantiles       = 5
npopcouplingquantiles   = 5
ntuningquantiles        = 5
oris                    = np.arange(0,360,22.5)
noris                   = len(oris)
data                    = np.full((nSessions,npopratequantiles,npopcouplingquantiles,ntuningquantiles,noris),np.nan)
tuning_metric           = 'tuning_var'
for ises,ses in enumerate(sessions):
    resp                    = zscore_scipy(ses.respmat.T,axis=0)
    N                       = np.shape(resp)[1]
    poprate                 = np.mean(resp, axis=1)
    popcoupling             = np.array([np.corrcoef(resp[:,i],poprate)[0,1] for i in range(N)])
    pref_ori                = np.array(ses.celldata['pref_ori']/22.5).astype(int)

    popratequantiles        = np.percentile(poprate,range(0,101,100//npopratequantiles))
    popcouplingquantiles    = np.percentile(popcoupling,range(0,101,100//npopcouplingquantiles))
    tuningquantiles         = np.percentile(ses.celldata[tuning_metric],range(0,101,100//ntuningquantiles))

    for iqrpopcoupling in range(npopcouplingquantiles):
        for iqrtuning in range(ntuningquantiles):
            idx_N     = np.where(np.all((popcoupling>popcouplingquantiles[iqrpopcoupling],
                                popcoupling<=popcouplingquantiles[iqrpopcoupling+1],
                                ses.celldata[tuning_metric]>tuningquantiles[iqrtuning],
                                ses.celldata[tuning_metric]<=tuningquantiles[iqrtuning+1]),axis=0))[0]
            for iqrpoprate in range(npopratequantiles):
                tunedresp = np.empty((noris,len(idx_N)))
                for iori,ori in enumerate(oris):
                    idx_T = np.all((poprate>popratequantiles[iqrpoprate],
                                    poprate<=popratequantiles[iqrpoprate+1],
                                    ses.trialdata['Orientation']==ori),axis=0)
                    tunedresp[iori,:] = np.nanmean(resp[np.ix_(idx_T,idx_N)],axis=0)

                for iN,iNeuron in enumerate(idx_N): #align to preferred direction
                    tunedresp[:,iN] = np.roll(tunedresp[:,iN],-pref_ori[iNeuron])

                data[ises,iqrpoprate,iqrpopcoupling,iqrtuning,:] = np.nanmean(tunedresp,axis=1)

#%% Plot the tuning curves per population rate quantile:
clrs_poprate = get_clr_poprate_bins(npopratequantiles)
fig, axes = plt.subplots(ntuningquantiles,npopcouplingquantiles,figsize=panel_figsize(npopcouplingquantiles,ntuningquantiles),sharey=True,sharex=True)
for iqrpopcoupling in range(npopcouplingquantiles):
    for iqrtuning in range(ntuningquantiles):
        ax = axes[iqrtuning,iqrpopcoupling]
        for iqrpoprate in range(npopratequantiles):
            ax.plot(oris,np.nanmean(data[:,iqrpoprate,iqrpopcoupling,iqrtuning,:],axis=0),color=clrs_poprate[iqrpoprate],lw=2)
        ax.axhline(0,color='k',ls='--',lw=1)
        if iqrtuning==0:
            ax.set_title('Coupling quantile %d' % (iqrpopcoupling+1),fontsize=10)
        if iqrpopcoupling==0:
            ax.set_ylabel('Tuning quantile %d\nZ-scored response' % (iqrtuning+1))
        if iqrtuning==ntuningquantiles-1:
            ax.set_xlabel(u'Δ Pref. ori. (deg)')
            ax.set_xticks(oris[::4])
sns.despine(top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig, figdir, 'GainResponse_prefOri_coupling_tuning_quantiles_%dsessions' % nSessions)


#%%


# #%% Fit gain coefficient for each neuron and compare labeled and unlabeled neurons:
# N = len(celldata)
# data_gainregress = np.full((N,3),np.nan)
# for iN in tqdm(range(N),total=N,desc='Fitting gain for each neuron'):
#     b = linregress(mean_resp_speedsplit[iN,:,0],mean_resp_speedsplit[iN,:,1])
#     data_gainregress[iN,:] = b[:3]

# #%% Show some neurons
# nbyn = 3
# # neuronsel = np.random.choice(np.where(celldata['tuning_var']>0.05)[0],size=25,replace=False)
# neuronsel = np.random.choice(np.where(data_gainregress[:,2]>0.75)[0],size=nbyn**2,replace=False)
# fig, axes = plt.subplots(nbyn,nbyn,figsize=(nbyn*1.5,nbyn*1.5),sharex=True,sharey=True)
# for iN,N in enumerate(neuronsel):
#     ax = axes[iN//nbyn,iN%nbyn]
#     ax.plot(mean_resp_speedsplit[N,:,0],mean_resp_speedsplit[N,:,1],'.',color='black',alpha=0.8)
#     ax.plot([0,3],[0,3],'grey',ls='--',linewidth=1)
#     xvals = np.arange(-1,3,0.1)
#     yvals = data_gainregress[N,0]*xvals + data_gainregress[N,1]
#     ax.plot(xvals,yvals,linewidth=0.3,color='blue')
# ax.set_xlim([-0.25,3])
# ax.set_ylim([-0.25,3])
# ax.set_xticks([0,3])
# ax.set_yticks([0,3])
# axes[nbyn//2,0].set_ylabel('Running (Norm. Response)')
# axes[nbyn-1,nbyn//2].set_xlabel('Still (Norm. Response)')
# sns.despine(fig=fig, top=True, right=True,offset=3)
# fig.suptitle('Gain Modulation - Individual neurons')
# fig.savefig(os.path.join(figdir,'Gain_ExampleNeurons' + str(nSessions) + 'sessions.png'), 
#             bbox_inches='tight',format = 'png')

# #%%
# arealabels          = ['V1unl','V1lab','PMunl','PMlab']
# clrs_arealabels     = get_clr_area_labeled(arealabels)
# minrvalue           = 0.2
# mintuningvar        = 0.0

# df                  = pd.DataFrame(np.c_[data_gainregress, celldata[['arealabel', 'session_id']]], columns=['slope', 'intercept', 'rvalue', 'arealabel', 'session_id'])

# idx_N               = np.all((celldata['tuning_var']>mintuningvar,
#                     np.isin(celldata['arealabel'],arealabels),
#                         data_gainregress[:,2]>minrvalue),axis=0)

# df = df[idx_N]

# # Convert categorical variables to categorical type
# df['arealabel'] = df['arealabel'].astype('category')
# df['session_id'] = df['session_id'].astype('category')
# df['slope'] = pd.to_numeric(df['slope'], errors='coerce')
# df['intercept'] = pd.to_numeric(df['intercept'], errors='coerce')
# df['rvalue'] = pd.to_numeric(df['rvalue'], errors='coerce')

# testpairs   = [('V1unl','V1lab'),
#              ('PMunl','PMlab'),
#              ('V1unl','PMunl')]
# fig,axes = plt.subplots(1,2,figsize=(6,4))
# for ivar,var in enumerate(['slope','intercept']):
#     ax = axes[ivar]
#     sns.violinplot(data=df,x='arealabel',y=var,ax=ax,palette=clrs_arealabels,order=arealabels,hueorder=arealabels,inner=None)

#     for ial,arealabel in enumerate(arealabels):
#         xdata = df[var][df['arealabel']==arealabel]

#         # # sns.violinplot(x=[ial] * len(xdata),y=xdata,ax=ax,color=clrs_arealabels[ial],inner=None,position=ial)
#         # sns.violinplot(x=ial,y=xdata,ax=ax,color=clrs_arealabels[ial],inner=None)
#         median = np.median(xdata)
#         q25    = np.percentile(xdata,25)
#         q75    = np.percentile(xdata,75)
#         ax.plot([ial,ial],[q25,q75],linestyle='-',color='k',alpha=0.5)
#         ax.plot([ial],[median],marker='o',color='k',alpha=0.5)
#     if ivar==0:
#         ax.axhline(1,color='k',ls='--',alpha=0.5)
#     if ivar==1:
#         ax.axhline(0,color='k',ls='--',alpha=0.5)
#     ax.set_title(var)
#     ax.set_xticks(np.arange(4),arealabels,fontsize=8,rotation=45)
#     ax.set_ylim([-1,np.percentile(df[var],98)])
#     ax.set_ylabel('')

#     for itp,(area1,area2) in enumerate(testpairs):
#         xdata = df[var][df['arealabel'].isin([area1,area2])]
#         t,p = stats.ttest_ind(xdata[df['arealabel']==area1],xdata[df['arealabel']==area2])
#         area1_loc = arealabels.index(area1)
#         area2_loc = arealabels.index(area2)
#         add_stat_annotation(ax, area1_loc, area2_loc, np.percentile(df[var],95)+itp*0.25, p, h=0.25, 
#                             size = 12,color='k')

# plt.tight_layout()
# sns.despine(fig=fig, top=True, right=True, offset=3,trim=True)
# my_savefig(fig,figdir,'GainPopulation_V1PM_LabUnl_' + str(nSessions) + 'sessions',formats=['png'])


# #%% Is the gain modulation fully mediated by increase in population rate: 
# # Show mean affine modulation for solists and choristers: 
# nbins                   = 5
# binedges_popcoupling    = np.percentile(celldata['pop_coupling'],np.linspace(0,100,nbins+1))
# clrs_popcoupling        = sns.color_palette('magma',nbins)

# handles = np.empty(nbins,dtype=object)
# fig, ax = plt.subplots(1,1,figsize=(4,3.5))
# for ibin in range(len(binedges_popcoupling)-1):
#     idx_N = np.all((celldata['pop_coupling']>binedges_popcoupling[ibin],
#                   celldata['pop_coupling']<binedges_popcoupling[ibin+1]),axis=0)
    
#     # ax = axes[iN//nbyn,iN%nbyn]
#     xdata = np.mean(mean_resp_speedsplit[idx_N,:,0],axis=0)
#     ydata = np.mean(mean_resp_speedsplit[idx_N,:,1],axis=0)
#     ax.plot(xdata,ydata,'.',color=clrs_popcoupling[ibin],alpha=0.8)
#     ax.plot([-1,13],[-1,13],'grey',ls='--',linewidth=1)
#     b = linregress(xdata,ydata)
#     # data_gainregress[iN,:] = b[:3]
#     # yvals = data_gainregress[N,0]*xvals + data_gainregress[N,1]

#     xvals = np.arange(-1,1.5,0.1)
#     yvals = b[0]*xvals + b[1]
#     handles[ibin] = ax.plot(xvals,yvals,linewidth=0.75,color=clrs_popcoupling[ibin])[0]
# ax.set_xticks(np.arange(5))
# ax.set_yticks(np.arange(5))
# ax.set_xlim([-0.25,4])
# ax.set_ylim([-0.25,4])
# ax.set_xlabel('Still (Norm. Response)')
# ax.set_ylabel('Running (Norm. Response)')
# ax.legend(handles,['0-20%','20-40%','40-60%','60-80%','80-100%'],
# # ax.legend(['0-10%','10-20%','20-30%','30-40%','40-50%','50-60%','60-70%','70-80%','80-90%','90-100%'],
#                     reverse=True,fontsize=9,frameon=False,title='pop. coupling',bbox_to_anchor=(1.05,1), loc='upper left')

# sns.despine(fig=fig, top=True, right=True,offset=3,trim=True)
# fig.suptitle('Gain Modulation - Soloists vs Choristers')
# my_savefig(fig,figdir,'AffineModulation_Locomotion' + str(nSessions),formats = ['png'])

# # fig.savefig(os.path.join(figdir,'Gain_ExampleNeurons' + str(nSessions) + 'sessions.png'), 
# #             bbox_inches='tight',format = 'png')

# # from sharedgain.utils.pair_lib import value_matching

# #%% ############################### Show response with and without running #################

# celldata = pd.concat([sessions[ises].celldata for ises in range(nSessions)]).reset_index(drop=True)

# thr_still   = 0.5 #max running speed for still trials
# thr_moving  = 1   #min running speed for moving trials

# nOris       = 16
# nCells      = len(celldata)
# mean_resp_speedsplit_ratebalanced = np.empty((nCells,nOris,2))

# for ises in range(nSessions):
#     [N,K]           = np.shape(sessions[ises].respmat) #get dimensions of response matrix
    
#     idx_N           = sessions[ises].celldata['roi_name'] == 'V1'
#     resp            = zscore(sessions[ises].respmat[idx_N,:].T,axis=0)
#     poprate         = np.mean(resp, axis=1)

#     # idx_N = sessions[ises].celldata['roi_name'] == 'V1'
#     # resp                = zscore(sessions[ises].respmat.T,axis=0)
#     # poprate             = np.mean(resp, axis=1)
    
#     idx_trials_still    = sessions[ises].respmat_runspeed<thr_still
#     idx_trials_moving   = sessions[ises].respmat_runspeed>thr_moving
#     idx                 = np.concatenate((np.where(idx_trials_still)[0],np.where(idx_trials_moving)[0]))
#     group               = np.concatenate((np.zeros(np.sum(idx_trials_still)),np.ones(np.sum(idx_trials_moving))))
#     values              = np.concatenate((poprate[idx_trials_still],poprate[idx_trials_moving]))
#     idx_subsampled      = value_matching(idx,group,values,bins=50,showFig=True)
    
#     idx_trials_still[np.setdiff1d(np.arange(K),idx_subsampled)] = False
#     idx_trials_moving[np.setdiff1d(np.arange(K),idx_subsampled)] = False

#     meanresp    = np.empty([N,len(oris),2])
#     meanresp_nogain  = np.empty([N,len(oris),2])
#     for i,ori in enumerate(oris):
#         meanresp[:,i,0] = np.nanmean(sessions[ises].respmat[:,np.logical_and(sessions[ises].trialdata['Orientation']==ori,idx_trials_still)],axis=1)
#         meanresp[:,i,1] = np.nanmean(sessions[ises].respmat[:,np.logical_and(sessions[ises].trialdata['Orientation']==ori,idx_trials_moving)],axis=1)
#         # meanresp[:,i,0] = np.nanmean(sessions[ises].respmat[:,np.logical_and(sessions[ises].trialdata['Orientation']==ori,idx_trials_still)],axis=1)
#         # meanresp[:,i,1] = np.nanmean(sessions[ises].respmat[:,np.logical_and(sessions[ises].trialdata['Orientation']==ori,idx_trials_moving)],axis=1)
        
#     prefori                     = np.argmax(meanresp[:,:,0],axis=1)
#     # prefori                     = np.argmax(np.mean(meanresp,axis=2),axis=1)
#     meanresp_pref               = meanresp.copy()
#     for n in range(N):
#         meanresp_pref[n,:,0] = np.roll(meanresp[n,:,0],-prefori[n])
#         meanresp_pref[n,:,1] = np.roll(meanresp[n,:,1],-prefori[n])

#     # normalize by peak response during still trials
#     tempmin,tempmax = meanresp_pref[:,:,0].min(axis=1,keepdims=True),meanresp_pref[:,:,0].max(axis=1,keepdims=True)
#     meanresp_pref[:,:,0] = (meanresp_pref[:,:,0] - tempmin) / (tempmax - tempmin)
#     meanresp_pref[:,:,1] = (meanresp_pref[:,:,1] - tempmin) / (tempmax - tempmin)

#     # meanresp_pref
#     idx_ses = np.isin(celldata['session_id'],sessions[ises].celldata['session_id'])
#     mean_resp_speedsplit_ratebalanced[idx_ses,:,:] = meanresp_pref

# #%% Is the gain modulation fully mediated by increase in population rate: 
# # Show mean affine modulation for solists and choristers: 
# nbins                   = 5
# binedges_popcoupling    = np.percentile(celldata['pop_coupling'],np.linspace(0,100,nbins+1))
# clrs_popcoupling        = sns.color_palette('magma',nbins)

# handles = np.empty(nbins,dtype=object)
# fig, ax = plt.subplots(1,1,figsize=(4,3.5))
# for ibin in range(len(binedges_popcoupling)-1):
#     idx_N = np.all((celldata['pop_coupling']>binedges_popcoupling[ibin],
#                   celldata['pop_coupling']<binedges_popcoupling[ibin+1]),axis=0)
    
#     # ax = axes[iN//nbyn,iN%nbyn]
#     xdata = np.mean(mean_resp_speedsplit_ratebalanced[idx_N,:,0],axis=0)
#     ydata = np.mean(mean_resp_speedsplit_ratebalanced[idx_N,:,1],axis=0)
#     ax.plot(xdata,ydata,'.',color=clrs_popcoupling[ibin],alpha=0.8)
#     ax.plot([-1,13],[-1,13],'grey',ls='--',linewidth=1)
#     b = linregress(xdata,ydata)
#     # data_gainregress[iN,:] = b[:3]
#     # yvals = data_gainregress[N,0]*xvals + data_gainregress[N,1]

#     xvals = np.arange(-1,1.5,0.1)
#     yvals = b[0]*xvals + b[1]
#     handles[ibin] = ax.plot(xvals,yvals,linewidth=0.75,color=clrs_popcoupling[ibin])[0]
# ax.set_xticks(np.arange(5))
# ax.set_yticks(np.arange(5))
# ax.set_xlim([-0.25,4])
# ax.set_ylim([-0.25,4])
# ax.set_xlabel('Still (Norm. Response)')
# ax.set_ylabel('Running (Norm. Response)')
# ax.legend(handles,['0-20%','20-40%','40-60%','60-80%','80-100%'],
# # ax.legend(['0-10%','10-20%','20-30%','30-40%','40-50%','50-60%','60-70%','70-80%','80-90%','90-100%'],
#                     reverse=True,fontsize=9,frameon=False,title='pop. coupling',bbox_to_anchor=(1.05,1), loc='upper left')

# sns.despine(fig=fig, top=True, right=True,offset=3,trim=True)
# fig.suptitle('Gain Modulation - Soloists vs Choristers')
# my_savefig(fig,figdir,'AffineModulation_Locomotion_BalanceRate' + str(nSessions),formats = ['png'])

# #%% 
# idx_N = np.all((celldata['roi_name']=='V1',
#                   celldata['noise_level']<20),axis=0)

# xdata = np.mean(mean_resp_speedsplit[idx_N,:,0],axis=0)
# ydata = np.mean(mean_resp_speedsplit[idx_N,:,1],axis=0)
# b0 = linregress(xdata,ydata)

# xdata = np.mean(mean_resp_speedsplit_ratebalanced[idx_N,:,0],axis=0)
# ydata = np.mean(mean_resp_speedsplit_ratebalanced[idx_N,:,1],axis=0)
# b1 = linregress(xdata,ydata)

# print('By controlling for population activity, the locomotion gain modulation is reduced from:\n\
#       Slope(original): %1.3f\nSlope(rate balanced): %1.3f\n\
#       Offset(original): %1.3f\nOffset(rate balanced): %1.3f\n'
#       % (b0[0],b1[0],b0[1],b1[1]))

# #%% 

# #%% is affine modulation only present if a neuron is responsive / tuned: 

# celldata = pd.concat([sessions[ises].celldata for ises in range(nSessions)]).reset_index(drop=True)

# celldata['gain_slope']      = data_gainregress[:,0]
# celldata['gain_intercept']  = data_gainregress[:,1]
# celldata['gain_rvalue']     = data_gainregress[:,2]

# # df = celldata[celldata['gain_rvalue']>0.1]
# df = celldata[celldata['noise_level']<20]

# fig,axes = plt.subplots(1,3,figsize=(9,3),sharex=True)
# # xfield = 'tuning_var'
# xfield = 'gOSI'

# ax = axes[0]
# # sns.scatterplot(data=df,x=xfield,y='gain_slope',ax=ax,marker='.',color='black',alpha=0.1)
# sns.regplot(data=df,x=xfield,y='gain_slope',ax=ax,marker='o',color='black',
#             scatter_kws={'s': 1, 'alpha':0.1,'facecolor': 'w'},robust=True,ci=None)
# ax.set_ylim([0,np.nanpercentile(df['gain_slope'],97)])
# ax.axhline(1,ls='--',color='red',alpha=0.5)

# ax = axes[1]
# sns.regplot(data=df,x=xfield,y='gain_intercept',ax=ax,marker='o',color='black',
#             scatter_kws={'s': 1, 'alpha':0.1,'facecolor': 'w'},robust=True,ci=None)
# # sns.scatterplot(data=df,x=xfield,y='gain_intercept',ax=ax,marker='.',color='black',alpha=0.1)
# ax.set_ylim(np.nanpercentile(df['gain_intercept'],[1,97]))
# ax.axhline(0,ls='--',color='red',alpha=0.5)

# ax = axes[2]
# sns.regplot(data=df,x=xfield,y='gain_rvalue',ax=ax,marker='o',color='black',
#             scatter_kws={'s': 1, 'alpha':0.1,'facecolor': 'w'},logx=True,ci=None)
#             # scatter_kws={'s': 1, 'alpha':0.1,'facecolor': 'w'},lowess=True,ci=None)
# # sns.scatterplot(data=df,x=xfield,y='gain_rvalue',ax=ax,marker='.',color='black',alpha=0.1)
# ax.set_ylim([0,1])

# ax.set_xlim([0,1])
# ax.set_xticks([0,0.5,1])

# sns.despine(fig=fig, top=True, right=True, offset=3,trim=True)
# plt.tight_layout()
# my_savefig(fig,figdir,'GainModulation_vs_Tuning_%s_%dsessions' % (xfield,nSessions) ,formats=['png'])

# #%% Subtracting gain removes tuned gain modulation in mean response:
# redcells            = np.unique(celldata['redcell'])
# redcell_labels      = ['Unl','Lab']
# areas               = ['V1','PM']
# clrs_areas          = get_clr_areas(areas)

# fig,axes = plt.subplots(1,2,figsize=(5,2.5),sharex=True,sharey=True)
# for imodel,model in enumerate(['orig','nogain']):
#     ax = axes[imodel]
#     idx_neurons = celldata['tuning_var']>0.05
#     handles = []
#     handles.append(shaded_error(ax=ax,x=oris,y=mean_resp_speedsplit[idx_neurons,:,0,imodel],center='mean',error='sem',color='black'))
#     handles.append(shaded_error(ax=ax,x=oris,y=mean_resp_speedsplit[idx_neurons,:,1,imodel],center='mean',error='sem',color='red'))
#     if imodel==1:
#         ax.legend(handles=handles,labels=['Still','Running'],fontsize=9,frameon=False,loc='upper right')
#     ax.set_xlabel(u'Δ Pref Ori')
#     ax.set_xticks(oris[::2],oris[::2],rotation=45)
#     ax.set_ylabel('Normalized Response')
#     ax.set_title(model)
#     ax.set_ylim([-0.6,3])
#     ax.axhline(0,ls='--',color='grey')
# plt.tight_layout()
# fig.savefig(os.path.join(figdir,'SharedGain','RunningMod_Gainsub_' + str(nSessions) + 'sessions.png'), format = 'png')

