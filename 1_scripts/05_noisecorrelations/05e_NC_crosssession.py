"""
Cross-session noise correlations: neurons from two different sessions (no possible synaptic
interaction) are paired trial by trial after sorting the trials by orientation and, within
orientation, by population rate. Tuning-dependent noise correlations between V1 neurons of different
sessions show that shared gain alone can produce them. Done for an example and all session pairs,
with a control where the within-orientation trial order is shuffled instead of sorted.
"""

#%% ###################################################
import os
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations
from tqdm import tqdm
from scipy import stats
from scipy.stats import binned_statistic,zscore

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.tuning import mean_resp_gr
from sharedgain.utils.params import params
from sharedgain.figlib import save_legend_stats
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('05e_NC_crosssession','out')

#%% Load dataset A (grating sessions, V1 neurons only):
data        = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_2_V1only.npz'),allow_pickle=True)
sessions    = data['sessions']
nSessions   = len(sessions)
alloris     = np.sort(sessions[0].trialdata['Orientation'].unique())
tuned_prct  = 200/3     #neurons above this tuning_var percentile (top tercile) are 'tuned'
rng         = np.random.default_rng(0)

#%% Functions
def prepare_session(ses):
    """Residual responses (mean per orientation subtracted), population rate, preferred direction and
    tuned neurons of one session."""
    resp_meanori,respmat_res = mean_resp_gr(ses)
    tv                      = ses.celldata['tuning_var'].to_numpy()
    return dict(res     = respmat_res,
                oris    = ses.trialdata['Orientation'].to_numpy(),
                poprate = np.nanmean(zscore(ses.respmat,axis=1),axis=0),
                prefori = alloris[np.argmax(resp_meanori,axis=1)],
                tuned   = tv > np.percentile(tv,tuned_prct))

def matched_trials(prep1,prep2,order='poprate'):
    """Trial indices in each session such that trial t has the same orientation in both sessions and,
    within orientation, the same population-rate rank (order='poprate') or a random order ('shuffle').
    Per orientation the smaller trial count of the two sessions is used, taking trials at evenly spaced
    ranks of the session with more trials."""
    idx1,idx2 = [],[]
    for ori in alloris:
        t1,t2   = np.where(prep1['oris']==ori)[0],np.where(prep2['oris']==ori)[0]
        n       = min(len(t1),len(t2))
        sel     = []
        for t,prep in [(t1,prep1),(t2,prep2)]:
            if order=='poprate':
                t = t[np.argsort(prep['poprate'][t])]
            elif order=='shuffle':
                t = rng.permutation(t)
            sel.append(t[np.round(np.linspace(0,len(t)-1,n)).astype(int)])
        idx1.append(sel[0])
        idx2.append(sel[1])
    return np.concatenate(idx1),np.concatenate(idx2)

def crosssession_nc(prep1,prep2,order='poprate'):
    """Noise correlation between all tuned neurons of session 1 and all tuned neurons of session 2, over
    the matched trials, with the difference in preferred direction (0-337.5 deg) for each pair."""
    idx1,idx2   = matched_trials(prep1,prep2,order=order)
    X1          = zscore(prep1['res'][np.ix_(prep1['tuned'],idx1)],axis=1)
    X2          = zscore(prep2['res'][np.ix_(prep2['tuned'],idx2)],axis=1)
    nc          = (X1 @ X2.T) / X1.shape[1]  #Pearson correlation between neurons of different sessions
    dpref       = np.abs(np.subtract.outer(prep1['prefori'][prep1['tuned']],prep2['prefori'][prep2['tuned']]))
    return nc,dpref

#%% Prepare all sessions:
preps = [prepare_session(ses) for ses in tqdm(sessions,desc='Preparing sessions')]

#%% Example pair of sessions: noise correlation vs difference in preferred direction
idx_ses_1,idx_ses_2 = 3,6
ses1,ses2   = sessions[idx_ses_1],sessions[idx_ses_2]
binedges    = np.arange(0,360+22.5,22.5)-22.5/2

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
for order,clr,label in [('poprate','#D55E00','sorted by pop. rate'),('shuffle','grey','shuffled')]:
    nc,dpref    = crosssession_nc(preps[idx_ses_1],preps[idx_ses_2],order=order)
    curve       = binned_statistic(dpref.flatten(),nc.flatten(),statistic='mean',bins=binedges)[0]
    ax.plot(alloris,curve,color=clr,lw=2,label=label)
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xlabel(r'$\Delta$ Pref. Ori')
ax.set_ylabel('Noise Correlation')
ax.set_title('Noise correlations between V1 neurons from different \nsessions when sorted along population rate',fontsize=8)
ax.legend(frameon=False,fontsize=7)
ax_nticks(ax,3)
sns.despine(top=True,right=True,offset=3)
ax.set_xticks(alloris[::2],alloris[::2].astype(int),rotation=45)
plt.tight_layout()
my_savefig(fig, figdir, 'NC_deltaOri_V1-V1_diffses_%s_%s' % (ses1.session_id,ses2.session_id))

#%% All pairs of sessions, sorted by population rate vs shuffled within orientation:
# orientation difference 0-90 deg (direction ignored)
dori_bins       = np.arange(0,90+22.5,22.5)
dori_binedges   = np.append(dori_bins-11.25,90+11.25)
orders          = ['poprate','shuffle']
sespairs        = list(combinations(range(nSessions),2))
data_pairs      = np.full((len(sespairs),len(orders),len(dori_bins)),np.nan)

for ip,(i1,i2) in enumerate(tqdm(sespairs,desc='Session pairs')):
    for io,order in enumerate(orders):
        nc,dpref    = crosssession_nc(preps[i1],preps[i2],order=order)
        dori        = np.abs(np.mod(dpref+90,180)-90)
        data_pairs[ip,io,:] = binned_statistic(dori.flatten(),nc.flatten(),statistic='mean',bins=dori_binedges)[0]

tunemod = data_pairs[:,:,0] - data_pairs[:,:,-1]    #NC(0 deg) - NC(90 deg) per session pair
for io,order in enumerate(orders):
    print('%s: mean NC %.4f, NC(0)-NC(90) = %.4f +- %.4f (mean +- sem, n=%d session pairs), Wilcoxon vs 0 p=%.2g' % (
          order,np.nanmean(data_pairs[:,io,:]),np.nanmean(tunemod[:,io]),
          np.nanstd(tunemod[:,io])/np.sqrt(len(sespairs)),len(sespairs),stats.wilcoxon(tunemod[:,io])[1]))
print('Sorted vs shuffled tuning modulation: Wilcoxon signed-rank p=%.2g' % stats.wilcoxon(tunemod[:,0],tunemod[:,1])[1])

#%% Plot all session pairs:
clrs_orders = ['#D55E00','grey']
labels      = ['Sorted by pop. rate','Shuffled within ori.']
fig,axes = plt.subplots(1,2,figsize=panel_figsize(2,1),gridspec_kw={'width_ratios':[1.4,1]})
ax = axes[0]
handles = []
for io in range(len(orders)):
    handles.append(shaded_error(ax=ax,x=dori_bins,y=data_pairs[:,io,:],center='mean',error='sem',color=clrs_orders[io]))
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xlabel(r'$\Delta$ pref. ori (deg)')
ax.set_ylabel('Noise correlation\n(neurons from different sessions)')
ax.set_xticks(dori_bins[::2])
ax.legend(handles,labels,frameon=False,fontsize=6)

ax = axes[1]
for ip in range(len(sespairs)):
    ax.plot([0,1],tunemod[ip,:],color='grey',lw=0.3,alpha=0.5)
for io in range(len(orders)):
    ax.errorbar(io,np.nanmean(tunemod[:,io]),yerr=np.nanstd(tunemod[:,io])/np.sqrt(len(sespairs)),
                color=clrs_orders[io],marker='o',ms=4)
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xticks([0,1])
ax.set_xticklabels(['Sorted','Shuffled'])
ax.set_xlim([-0.5,1.5])
ax.set_ylabel(r'NC(0$^\circ$) - NC(90$^\circ$)')
ax.set_title('%d session pairs, p=%.1g' % (len(sespairs),stats.wilcoxon(tunemod[:,0],tunemod[:,1])[1]),fontsize=7)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig, figdir, 'NC_deltaOri_V1-V1_diffses_allpairs_%dsessions' % nSessions)

#%% Fig 4h and S4h: statistics with the session as the unit. The session pairs share 12 sessions, so they are not
# independent: average over the partners of each session. Reference: pairs within a session, same tuned neurons.
# The figure ranks the trials by the population rate P of the non-tuned neurons only, so that no neuron contributes to
# the rate it is sorted by. Ranking by the rate of all neurons, as above, inflates the effect (0.090 vs 0.054).
data_within     = np.full((nSessions,len(dori_bins)),np.nan)
for ises,prep in enumerate(preps):
    X           = zscore(prep['res'][prep['tuned']],axis=1)
    nc          = X @ X.T / X.shape[1]
    pref        = prep['prefori'][prep['tuned']]
    dori        = np.abs(np.mod(np.abs(np.subtract.outer(pref,pref))+90,180)-90)
    iu          = np.triu_indices(len(nc),k=1)
    data_within[ises] = binned_statistic(dori[iu],nc[iu],statistic='mean',bins=dori_binedges)[0]

preps_out       = [dict(prep,poprate=np.nanmean(zscore(ses.respmat,axis=1)[~prep['tuned']],axis=0)) for ses,prep in zip(sessions,preps)]
data_out        = np.full((len(sespairs),len(dori_bins)),np.nan)
for ip,(i1,i2) in enumerate(tqdm(sespairs,desc='Session pairs, P from non-tuned neurons')):
    nc,dpref    = crosssession_nc(preps_out[i1],preps_out[i2],order='poprate')
    dori        = np.abs(np.mod(dpref+90,180)-90)
    data_out[ip] = binned_statistic(dori.flatten(),nc.flatten(),statistic='mean',bins=dori_binedges)[0]

persession      = lambda x: np.stack([x[[ises in sp for sp in sespairs]].mean(axis=0) for ises in range(nSessions)])
curves          = {'within':data_within,'sorted':persession(data_out),'shuffled':persession(data_pairs[:,1]),'sorted_allP':persession(data_pairs[:,0])}
legend_rows     = [('A2_V1','cross_n_pairs',len(sespairs)),('A2_V1','cross_n_sessions',nSessions)]
tunemod_out     = np.column_stack([data_out[:,0]-data_out[:,-1],tunemod[:,1]])     #session pairs x (sorted, shuffled)
mod             = {key:c[:,0]-c[:,-1] for key,c in curves.items()}
for key,m in mod.items():
    p           = stats.wilcoxon(m)[1]
    print('%-18s NC(0) %.4f, NC(90) %.4f, difference %.4f +- %.4f, Wilcoxon p=%.2g (n=%d sessions), positive in %d' % (
          key,curves[key][:,0].mean(),curves[key][:,-1].mean(),m.mean(),m.std(ddof=1)/np.sqrt(nSessions),p,nSessions,np.sum(m>0)))
    legend_rows += [('A2_V1','cross_%s_mean'%key,m.mean()),('A2_V1','cross_%s_sem'%key,m.std(ddof=1)/np.sqrt(nSessions)),('A2_V1','cross_%s_p'%key,p)]
p               = stats.wilcoxon(mod['sorted'],mod['shuffled'])[1]
legend_rows    += [('A2_V1','cross_sorted_vs_shuffled_p',p),('A2_V1','cross_npairs_positive',np.sum(tunemod_out[:,0]>0))]
print('sorted vs shuffled p=%.2g; sorted > 0 in %d of %d session pairs' % (p,np.sum(tunemod_out[:,0]>0),len(sespairs)))
save_legend_stats(legend_rows,os.path.join(figdir,'legend_stats.csv'))

#%% Fig 4h:
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
h = [shaded_error(ax=ax,x=dori_bins,y=curves[key],center='mean',error='sem',color=c,linewidth=1) for key,c in [('within','k'),('sorted','#D55E00'),('shuffled','grey')]]
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xlabel(r'$\Delta$ pref. orientation (deg)'); ax.set_ylabel('Noise correlation'); ax.set_xticks([0,45,90])
ax.set_ylim(top=ax.get_ylim()[1]*1.35)
ax.legend(h,['Same session','Different sessions, sorted by P','Different sessions, shuffled'],loc='upper right',fontsize=4.5,handlelength=1)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NC_deltaOri_crosssession_vs_within')

#%% Fig S4h: tuning dependence for every pair of sessions
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
ax.plot([0,1],tunemod_out.T,color='grey',lw=0.3,alpha=0.5)
for io,key in enumerate(['sorted','shuffled']):
    ax.errorbar(io,tunemod_out[:,io].mean(),yerr=mod[key].std(ddof=1)/np.sqrt(nSessions),color=clrs_orders[io],marker='o',ms=3,lw=1,zorder=3)
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xticks([0,1]); ax.set_xticklabels(['Sorted by P','Shuffled']); ax.set_xlim([-0.4,1.4]); ax.set_ylabel(r'NC(0$^\circ$) - NC(90$^\circ$)')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NC_crosssession_tuningmod_perpair')
