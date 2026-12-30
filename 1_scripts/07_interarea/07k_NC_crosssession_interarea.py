"""
Tuning dependence of noise correlations within and across areas (Fig 6e), and what a shared population rate can produce.
Cross-session noise correlations between areas (Fig S6c): the V1-PM version of 05e (Fig 4h): V1 neurons of one session are
paired with PM neurons of another session, which cannot interact. Trials are matched by stimulus and, within stimulus, by
the rank of the population rate P. Tuning-dependent noise correlations then show what a shared P can produce without any
communication between the areas. Control: random trial order within stimulus. Reference: V1-PM pairs of the same session.
Trials are ranked by P of the non-tuned neurons of the same area, so no analyzed neuron contributes to its own sorting.
Noise correlations are correlations of the residuals pooled over stimuli (as in 05e), for which a linear transfer function
predicts no tuning dependence; 07b uses the average of per-stimulus correlations.
"""

#%% ###################################################
import os
import numpy as np
import matplotlib.pyplot as plt
from itertools import permutations
from scipy.stats import binned_statistic,zscore,wilcoxon

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.tuning import mean_resp_gr
from sharedgain.figlib import save_legend_stats
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('07k_NC_crosssession_interarea','out')

#%% Load the grating sessions with all areas (dataset A_3):
sessions    = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_3_all.npz'),allow_pickle=True)['sessions']
nSessions   = len(sessions)
alloris     = np.sort(sessions[0].trialdata['Orientation'].unique())
tuned_prct  = 200/3     #neurons above this tuning_var percentile of their area (top tercile) are 'tuned', as in 05e
dori_bins   = np.arange(0,90+22.5,22.5)
dori_edges  = np.append(dori_bins-11.25,90+11.25)
rng         = np.random.default_rng(0)

#%% Functions
def prepare(ses,area):
    """Residual responses and preferred direction of the tuned neurons, and P of the non-tuned neurons, of one area."""
    resp_meanori,res = mean_resp_gr(ses)
    ia          = ses.celldata['roi_name'].to_numpy()==area
    tv          = ses.celldata['tuning_var'].to_numpy()
    tuned       = ia & (tv>np.percentile(tv[ia],tuned_prct))
    return dict(res=res[tuned],pref=alloris[np.argmax(resp_meanori[tuned],axis=1)],oris=ses.trialdata['Orientation'].to_numpy(),
                P=np.mean(zscore(ses.respmat[ia & ~tuned],axis=1),axis=0))

def matched_trials(p1,p2,order):
    """Trials with the same stimulus and, within stimulus, the same rank of P ('sorted') or a random order ('shuffled').
    The smaller trial count per stimulus is used, at evenly spaced ranks of the session with more trials (as in 05e)."""
    idx         = [[],[]]
    for ori in alloris:
        t           = [np.where(p['oris']==ori)[0] for p in (p1,p2)]
        n           = min(len(t[0]),len(t[1]))
        for i,p in enumerate((p1,p2)):
            ti          = t[i][np.argsort(p['P'][t[i]])] if order=='sorted' else rng.permutation(t[i])
            idx[i].append(ti[np.round(np.linspace(0,len(ti)-1,n)).astype(int)])
    return np.concatenate(idx[0]),np.concatenate(idx[1])

def nc_curve(p1,p2,idx1,idx2):
    """Mean noise correlation of all pairs per difference in preferred orientation, without self-pairs."""
    nc          = zscore(p1['res'][:,idx1],axis=1)@zscore(p2['res'][:,idx2],axis=1).T/len(idx1)
    dori        = np.abs(np.mod(np.subtract.outer(p1['pref'],p2['pref'])+90,180)-90)
    ok          = ~np.eye(len(nc),dtype=bool) if p1 is p2 else np.ones(nc.shape,dtype=bool)
    return binned_statistic(dori[ok],nc[ok],statistic='mean',bins=dori_edges)[0]

#%% V1 of one session with PM of every other session, and of the same session:
V1,PM       = [[prepare(ses,a) for ses in sessions] for a in ('V1','PM')]
sespairs    = list(permutations(range(nSessions),2))    #(session of the V1 neurons, session of the PM neurons)
data        = {order:np.array([nc_curve(V1[i],PM[j],*matched_trials(V1[i],PM[j],order)) for i,j in sespairs]) for order in ('sorted','shuffled')}

#The session is the unit: average over all pairs that a session is part of
curves      = {key:np.stack([d[[ises in sp for sp in sespairs]].mean(axis=0) for ises in range(nSessions)]) for key,d in data.items()}
def same_session(preps1,preps2): return np.array([nc_curve(a,b,*[np.arange(len(a['oris']))]*2) for a,b in zip(preps1,preps2)])
curves['within'] = same_session(V1,PM)
curves['V1-V1'],curves['PM-PM'] = same_session(V1,V1),same_session(PM,PM)

#%% Statistics: noise correlation of co-tuned minus orthogonal pairs
mod         = {key:c[:,0]-c[:,-1] for key,c in curves.items()}
modpair     = data['sorted'][:,0]-data['sorted'][:,-1]
rows        = [('n_pairs',len(sespairs)),('n_sessions',nSessions),('npairs_positive',np.sum(modpair>0)),('sorted_vs_shuffled_p',wilcoxon(mod['sorted'],mod['shuffled'])[1]),
               ('n_tuned_V1',sum(len(p['pref']) for p in V1)),('n_tuned_PM',sum(len(p['pref']) for p in PM))]
for key,m in mod.items():
    rows       += [(key+'_mean',m.mean()),(key+'_sem',m.std(ddof=1)/np.sqrt(nSessions)),(key+'_p',wilcoxon(m)[1])]
    print('%-9s NC(0) %.4f, NC(90) %.4f, difference %.4f +- %.4f, p=%.2g, positive in %d of %d sessions' % (
          key,curves[key][:,0].mean(),curves[key][:,-1].mean(),m.mean(),m.std(ddof=1)/np.sqrt(nSessions),wilcoxon(m)[1],np.sum(m>0),nSessions))
save_legend_stats([('A3_cross',k,v) for k,v in rows],os.path.join(figdir,'legend_stats.csv'))

#%% Fig 6e: pairs of the same session, within and across areas
fig,ax      = plt.subplots(figsize=panel_figsize())
for i,(key,label,color) in enumerate(zip(('V1-V1','PM-PM','within'),('V1–V1','PM–PM','V1–PM'),(*get_clr_areas(['V1','PM']),'k'))):
    shaded_error(ax=ax,x=dori_bins,y=curves[key],center='mean',error='sem',color=color)
    ax.text(0.95,0.98-0.09*i,label,color=color,transform=ax.transAxes,fontsize=6,ha='right',va='top')
ax.set_xticks([0,45,90]); ax.set_xlim([0,90]); ax.set_ylim([0,None])
ax.set_xlabel(u'Δ pref. orientation (deg)'); ax.set_ylabel('Noise correlation')
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'NC_deltaOri_tuned_areapairs')

#%% Fig S6c, same layout as Fig 4h:
fig,ax      = plt.subplots(figsize=panel_figsize())
h           = [shaded_error(ax=ax,x=dori_bins,y=curves[key],center='mean',error='sem',color=c,linewidth=1) for key,c in (('within','k'),('sorted','#D55E00'),('shuffled','grey'))]
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xlabel(u'Δ pref. orientation (deg)'); ax.set_ylabel('Noise correlation, V1–PM'); ax.set_xticks([0,45,90])
ax.set_ylim(top=ax.get_ylim()[1]*1.35)
ax.legend(h,['Same session','Different sessions, sorted by P','Different sessions, shuffled'],loc='upper right',fontsize=4.5,handlelength=1,frameon=False)
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'NC_deltaOri_crosssession_V1PM')
