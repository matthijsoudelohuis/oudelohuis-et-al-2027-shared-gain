"""
Population rate and population coupling in grating sessions: activity-triggered
population rate (stPR) per neuron, an example excerpt of slow population rate fluctuations,
the distribution of the population rate, and the distribution of population coupling per session.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore

from sharedgain.loaddata.session_info import filter_sessions
from sharedgain.utils.tuning import *
from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.explorefigs import *
from sharedgain.utils.gain_lib import *
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('01a_stPR_popcoupling','out')

#%% Load an example session: 
session_list        = np.array(['LPE12223_2024_06_10']) #GR
sessions,nSessions   = filter_sessions(protocols = 'GR',only_session_id=session_list)

#%%  Load data properly:        
for ises in range(nSessions):
    # sessions[ises].load_data(load_behaviordata=False, load_calciumdata=True,load_videodata=False,
                            #  calciumversion=params['calciumversion'])
    sessions[ises].load_respmat(load_behaviordata=True, load_calciumdata=True,load_videodata=True,
                                calciumversion=params['calciumversion'],keepraw=True)
    # sessions[ises].load_tensor(load_calciumdata=True,calciumversion=params['calciumversion'],keepraw=True)
    # sessions[ises].calciumdata = sessions[ises].calciumdata / sessions[ises].celldata['meanF'].to_numpy()[None,:]

#%% Add how neurons are coupled to the population rate: 
sessions = compute_pop_coupling(sessions,version=params['popcoupling_version'])

#%% Activity triggered population rate: 
# I have a data matrix X of  size T by N, timepoints by neurons. This data matrix describes the activity
#  of neurons over time and has mostly zero entries of when the activity was zero and entries
#  that are positive, the moments of calcium transients. I am itnerested in the the population
#  activity at the moments that each neuron becomes active. I want to make therefore a 
# 'activity-triggered population rate' metric for each neuron. This is the average popuation
#  rate of all the other neurons at the moment neuron i turns from inactive to active (>0 activity). 
# This code implements this efficiently. For all neurons N, binarize the activity and 
# take only the moments of transitioning into activity. 
# Then take the mean poprate at these moments. 

# Preferences
t_pre = 5
t_post = 5

# The number of samples in a chunk
nsamples = int((t_pre+t_post) * sessions[0].sessiondata['fs'][0])
samples_pre = int(t_pre * sessions[0].sessiondata['fs'][0])
t_axis = np.linspace(-t_pre,t_post,nsamples)

# Create a vector from 0 up to nsamples
sample_idx = np.arange(nsamples)

N = len(sessions[0].celldata)
stPR = np.full((N,nsamples),np.nan)

calciumdata = sessions[0].calciumdata.to_numpy()

# poprate = np.mean(zscore(calciumdata,axis=0), axis=1)
poprate = np.mean(calciumdata,axis=1)

# Binarize the activity
X_bin_onset = (calciumdata > 0).astype(int)

# Find the moments of transitioning into activity
# X_bin_onset = np.diff(X_bin_onset, axis=0, append=0) == 1

for iN in tqdm(range(N),total=N,desc='Computing activity triggered population rate'):
    t_events = np.where(X_bin_onset[:,iN])[0]
    t_events = np.clip(t_events, samples_pre+1, len(X_bin_onset)-samples_pre-1)

    # Calculate the index of the first sample for each chunk
    # Require integers, because it will be used for indexing
    # start_idx = ((t_events - t_pre) * sessions[0].sessiondata['fs'][0]).astype(int)
    # start_idx = ((t_events - t_pre) * sessions[0].sessiondata['fs'][0]).astype(int)
    start_idx = t_events - samples_pre

    # Use broadcasting to create an array with indices
    # Each row contains consecutive indices for each chunk
    idx = start_idx[:, None] + sample_idx[None, :]

    # Get all the chunks using fancy indexing
    signal_chunks = poprate[idx]

    # Calculate the average like you did earlier
    stPR[iN,:] = signal_chunks.mean(axis=0)

#%% 
fig,ax = plt.subplots(1,1,figsize=panel_figsize())

for i in range(10):
    ax.plot(t_axis,stPR[i,:],linewidth=0.5,alpha=0.5)

ax.set_xlabel('Time (s)')
ax.set_ylabel('Pop. rate (a.u.)')
ax.set_title('Activity triggered population rate')

sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'stPR_examples_%s' % sessions[0].session_id)

#%% 
# sessions[ises].celldata['stPR'] = stPR[:,np.where(t_axis>=0)[0][0]]
sessions[ises].celldata['stPR'] = np.nanmean(stPR[:,np.where((t_axis>=-.25) & (t_axis<=.25))[0]],axis=1)

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
ax.scatter(sessions[ises].celldata['stPR'],sessions[ises].celldata['pop_coupling'],c='k',s=.5)
sns.despine(fig=fig,top=True,right=True,offset=3)
ax.set_xlabel('Activity triggered pop rate')
ax.set_ylabel('Population coupling')
ax.text(0.05,0.9,'r=%.2f' % np.corrcoef(sessions[ises].celldata['stPR'],
                                        sessions[ises].celldata['pop_coupling'])[0,1],transform=ax.transAxes)
ax.set_title('stPR vs pop coupling')
my_savefig(fig,figdir,'stPR_vs_popcoupling_%s' % sessions[ises].session_id)

#%% 
# poprate = np.mean(sessions[0].calciumdata.apply(zscore), axis=1)
poprate = np.mean(sessions[0].calciumdata, axis=1)
popratequantiles = np.quantile(poprate,np.arange(0,1.1,1/params['npoprate_bins']))
poprate_label    = 'Pop. rate (a.u.)' #mean activity (params['calciumversion']) across neurons, not z-scored
poprate_lim      = (np.min(poprate),np.percentile(poprate,99.5)) #clip the long tail of rare high values
print('Pop. rate range: min %.3g, 99.5 pct %.3g, max %.3g' % (np.min(poprate),np.percentile(poprate,99.5),np.max(poprate)))

#%% Example excerpt of the population rate: 30 s window with the largest slow fluctuations
t_window    = 30 #seconds
t_skip      = 60 #seconds, do not take the excerpt from the first minute of the session
fs          = sessions[0].sessiondata['fs'][0]
nwin        = int(t_window * fs)
ts_F        = sessions[0].ts_F.to_numpy() if hasattr(sessions[0].ts_F,'to_numpy') else np.asarray(sessions[0].ts_F)
poprate_np  = np.asarray(poprate)

#smooth the population rate with a boxcar of one trial period (stim + ITI), so the stimulus cycle averages out:
t_trial         = np.median(np.diff(sessions[0].trialdata['tOnset']))
nsmooth         = int(round(t_trial * fs))
poprate_smooth  = np.array(pd.Series(poprate_np).rolling(nsmooth,center=True,min_periods=1).mean()) #np.array: writable copy (pandas 3 .to_numpy() is read-only)

#std of the smoothed population rate in a sliding 30 s window, take the window with the largest std,
#only considering windows that start after the first minute:
rolling_std = np.array(pd.Series(poprate_smooth).rolling(nwin).std()) #value at index i = window ending at i
win_start_t = np.full(len(ts_F),np.nan)
win_start_t[nwin-1:] = ts_F[:len(ts_F)-nwin+1]
rolling_std[~(win_start_t >= ts_F[0] + t_skip)] = np.nan
idx_end     = np.nanargmax(rolling_std)
idx_win     = np.arange(idx_end-nwin+1,idx_end+1)
t_win       = ts_F[idx_win] - ts_F[idx_win[0]]
print('Excerpt starts at %.1f s into the session (trial period %.2f s)' % (ts_F[idx_win[0]]-ts_F[0],t_trial))

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
ax.plot(t_win,poprate_np[idx_win],color='grey',linewidth=0.5,alpha=0.6)    #raw
ax.plot(t_win,poprate_smooth[idx_win],color='k',linewidth=1)                #smoothed over one trial period
ax.axis('off')

#scale bars: x = 5 s, y = rounded to a 'nice' value ~quarter of the plotted range
xbar        = 5
yrange      = np.ptp(poprate_np[idx_win])
ybar        = float('%.1g' % (yrange/4))
x0          = t_win[0] - 1
y0          = np.min(poprate_np[idx_win])
ax.plot([x0,x0+xbar],[y0,y0],color='k',linewidth=1,clip_on=False)
ax.plot([x0,x0],[y0,y0+ybar],color='k',linewidth=1,clip_on=False)
ax.text(x0+xbar/2,y0-0.04*yrange,'%d s' % xbar,ha='center',va='top',fontsize=7)
ax.text(x0-0.3,y0+ybar/2,'%g a.u.' % ybar,ha='right',va='center',fontsize=7)

my_savefig(fig,figdir,'Poprate_excerpt_%ds_%s' % (t_window,sessions[0].session_id))

#%% Histogram of the population rate (100 bins)
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
ax.hist(poprate_np,bins=100,range=poprate_lim,color='k',edgecolor='none')
ax.set_xlabel(poprate_label)
ax.set_ylabel('Count')
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'Poprate_histogram_%s' % sessions[0].session_id)

#%%
clrs_popcoupling = get_clr_popcoupling_bins(params['npopcoupling_bins'])
binwidth = (poprate_lim[1]-poprate_lim[0])/100

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
for iqrpopcoupling in range(len(clrs_popcoupling)):
    # sns.histplot(poprate[(poprate>popratequantiles[iqrpopcoupling]],edgecolor='none',color=clrs_popcoupling[iqrpopcoupling],
    #              bins=np.arange(-0.5,1,binwidth),ax=ax,fill=True)
    sns.histplot(poprate,edgecolor='none',color=clrs_popcoupling[iqrpopcoupling],
                #  bins=np.arange(popratequantiles[iqrpopcoupling]-binwidth/2,popratequantiles[iqrpopcoupling+1]+binwidth/2,binwidth),ax=ax,fill=True)
                 bins=np.arange(popratequantiles[iqrpopcoupling],popratequantiles[iqrpopcoupling+1]+binwidth/2,binwidth),ax=ax,fill=True)
                #  bins=np.arange(popratequantiles[iqrpopcoupling],popratequantiles[iqrpopcoupling+1],bins=20),ax=ax,fill=True)

plt.xlabel(poprate_label)
plt.ylabel('Count')
plt.xlim(poprate_lim)
ax_nticks(ax,4)
sns.despine(fig=fig,trim=True,top=True,right=True,offset=3)
ax.legend(['low','','mid','','high'],
                    reverse=True,fontsize=7,frameon=False,title='pop. rate bins',bbox_to_anchor=(0.7,1), loc='upper left')

my_savefig(fig,figdir,'Poprate_quantiles_%s' % sessions[0].session_id)

#%% Load dataset A3 (all GR sessions, all areas):
dataset_name = 'dataset_A_3_all'
data = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),dataset_name + '.npz'),allow_pickle=True)
sessions_A3 = data['sessions']

#%% Histogram of population coupling, one line per session:
bins_pc     = np.linspace(-0.2,0.7,46) #covers >99% of cells in dataset A3 (0.5-99.5 pct: -0.10 to 0.61)
bincenters  = (bins_pc[:-1] + bins_pc[1:])/2
clrs_ses    = sns.color_palette('viridis',len(sessions_A3))

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
for ises,ses in enumerate(sessions_A3):
    counts,_ = np.histogram(ses.celldata['pop_coupling'].dropna(),bins=bins_pc,density=True)
    ax.plot(bincenters,counts,color=clrs_ses[ises],linewidth=0.5)
ax.set_xlabel('Population coupling')
ax.set_ylabel('Density')
ax.set_title('%d sessions' % len(sessions_A3),fontsize=7)
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'Popcoupling_histogram_persession_%s' % dataset_name)


# #%% 
# #Construct tensor: 3D 'matrix' of N neurons by K trials by T time bins
# t_pre = 0
# t_post = 2

# ## Construct trial response matrix:  N neurons by K trials
# [sessions[ises].tensor,sessions[ises].t_axis]         = compute_tensor(sessions[ises].calciumdata, sessions[ises].ts_F, sessions[ises].trialdata['tOnset'], 
#                             t_pre, t_post, method='nearby')

# #subtract average response from tensor for each trial type: 
# trial_ori       = sessions[ises].trialdata['Orientation']
# oris            = np.sort(trial_ori.unique())
# tensor_res      = sessions[ises].tensor.copy()

# for i,ori in enumerate(oris):
#     idx = np.where(trial_ori==ori)[0]
#     tensor_res[:,idx,:] -= np.nanmean(tensor_res[:,trial_ori==ori,:],axis=1,keepdims=True)
