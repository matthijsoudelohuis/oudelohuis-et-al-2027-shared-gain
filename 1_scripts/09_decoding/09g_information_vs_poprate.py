"""
Information of single neurons about grating direction as a function of the population rate P and of population coupling
(Fig 8h-k, Fig S8; test of the predictions in 09f). Linear Fisher information between neighbouring directions, per bin of P:
    d'^2 = (m2 - m1)^2 / s2 ,  s2 = mean variance of the two directions, measured in the same bin of P,
corrected for the limited number of trials: E[d'^2_measured] = nu/(nu-2) * (d'^2 + 1/n1 + 1/n2), nu = n1+n2-2. The noise is
measured at each P and not derived from the mean (the calcium variance grows about as mean^2, see 09f and 03n).

P for each half of the neurons is the mean z-scored activity of the other half, so that private noise of a neuron cannot
sort its own trials; averaged over random splits. Trials are binned by P within direction (same number per bin).
Controls: P shuffled within direction (no effect of P), directions shuffled within each P bin (information 0, tests the bias
correction), and coupling quintiles matched for number of neurons and mean rate (as in 06f).
Tests are across sessions, except for the negatively coupled neurons (few per session), which are tested over neurons.
Datasets: A_2 (mouse V1, calcium) and D (macaque V1, spike counts; 3 sessions, so tests are over units).
"""

#%% ###################################################
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore,wilcoxon,rankdata,spearmanr

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.figlib import save_legend_stats
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('09g_information_vs_poprate','out')
datasets    = {'A2_V1':'dataset_A_2_V1only','D':'dataset_D_2_all'}

#%% Parameters
nP          = 5         #quantile bins of P within direction
ncoup       = 5         #population-coupling quintiles
nsplits     = 5         #random splits of the neurons
min_neurons = 10        #per quintile and session, after matching (as in 06f)
min_neg     = 5         #negatively coupled neurons per session
clrs_q      = get_clr_popcoupling_bins(ncoup+1)[:ncoup]     #without the lightest color
conds       = ('data','shuffleP','shufflestim')

#%% Functions
def bin_within(p,sid,S):
    """Quantile bin of p within each stimulus."""
    q           = np.empty(len(p),int)
    for k in range(S):
        i       = np.where(sid==k)[0]
        q[i]    = np.argsort(np.argsort(p[i]))*nP//len(i)
    return q

def information(R,R2,sid,q,S):
    """Per neuron and P bin, mean over neighbouring stimuli: d'^2, squared response difference, variance, mean response."""
    W           = np.zeros((R.shape[1],S*nP)); W[np.arange(len(sid)),sid*nP+q] = 1
    n           = W.sum(0)
    m           = R@W/n
    v           = np.maximum(R2@W/n-m**2,0)*n/(n-1)
    v[v<1e-10*R2.mean(1,keepdims=True)] = 0                         #silent in this bin (rounding error)
    m,v,n       = m.reshape(-1,S,nP),v.reshape(-1,S,nP),n.reshape(S,nP)
    m2,v2,n2    = [np.roll(x,-1,axis=-2) for x in (m,v,n)]          #next direction (circular)
    s2,nu       = (v+v2)/2,n+n2-2
    dp2         = np.where(s2>0,(m2-m)**2/np.where(s2>0,s2,1)*(nu-2)/nu-(1/n+1/n2),0)      #0 if silent for both
    sig         = (m2-m)**2-v/n-v2/n2
    return np.stack([x.mean(1) for x in (dp2,sig,s2,m)],-1)         #neurons x P bins x 4

def match_rate(group,lograte,rng):
    """Subsample neurons so that all groups have the same number of neurons per bin of mean rate (as in 06f)."""
    rb          = np.digitize(lograte,np.quantile(lograte,np.linspace(0,1,6)[1:-1]))
    keep        = [[] for _ in range(ncoup)]
    for b in range(5):
        members = [np.where((group==g)&(rb==b))[0] for g in range(ncoup)]
        nmin    = min(len(x) for x in members)
        for g in range(ncoup): keep[g].extend(rng.permutation(members[g])[:nmin])
    return [np.array(k,int) for k in keep]

def signed_rank(x,y=None):
    d           = np.asarray(x,float)-(0 if y is None else np.asarray(y,float)); d = d[np.isfinite(d)]
    return wilcoxon(d).pvalue if len(d)>4 else np.nan

rel         = lambda y: (y[...,-1]-y[...,0])/y.mean(-1)             #highest minus lowest bin, relative to the mean over bins

#%% Compute per session
def analyze_session(ses,seed):
    rng         = np.random.default_rng(seed)
    use         = ses.respmat.std(axis=1)>0
    R           = ses.respmat[use].astype(float); R = R/R.std(axis=1,keepdims=True)
    ori         = ses.trialdata['Orientation'].to_numpy(); u,sid = np.unique(ori,return_inverse=True); S = len(u)
    N,K         = R.shape
    Z,R2        = zscore(R,axis=1),R**2
    out         = {c:np.zeros((N,nP,4)) for c in conds}; Pbin = np.zeros(nP)
    for _ in range(nsplits):
        half    = rng.permutation(N)%2
        for h in (0,1):
            me  = half==h
            P   = zscore(Z[~me].mean(axis=0))
            q   = bin_within(P,sid,S)
            Pbin+= np.array([P[q==b].mean() for b in range(nP)])/(2*nsplits)
            out['data'][me]         += information(R[me],R2[me],sid,q,S)/nsplits
            out['shuffleP'][me]     += information(R[me],R2[me],sid,bin_within(rng.random(K),sid,S),S)/nsplits
            ss  = sid.copy()
            for b in range(nP):
                i = np.where(q==b)[0]; ss[i] = sid[rng.permutation(i)]
            out['shufflestim'][me]  += information(R[me],R2[me],ss,q,S)/nsplits
    cd          = ses.celldata[use]
    pc          = cd['pop_coupling'].to_numpy(float)
    pc          = np.where(np.isfinite(pc),pc,np.nanmedian(pc))
    cq          = np.minimum((rankdata(pc,method='ordinal')-1)*ncoup//N,ncoup-1)
    #Negatively coupled: negative correlation with P (leave-one-out) in both halves of the trials
    tot         = Z.sum(axis=0)
    odd         = np.arange(K)%2==0
    cc          = np.stack([[np.corrcoef(Z[i,t],(tot-Z[i])[t])[0,1] for i in range(N)] for t in (odd,~odd)])
    return dict(out,P=Pbin,pc=pc,cq=cq,neg=np.all(cc<0,axis=0),match=match_rate(cq,np.log(ses.respmat[use].mean(axis=1)+1e-9),rng),
                N=N,K=K,S=S,step=u[1]-u[0],id=str(ses.session_id),ntr=np.bincount(sid).min()//nP)

res         = {}
for tag,fname in datasets.items():
    sessions = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),fname+'.npz'),allow_pickle=True)['sessions']
    res[tag] = [analyze_session(s,i) for i,s in enumerate(sessions)]
    print('%s: %d sessions, %d neurons' % (tag,len(sessions),sum(x['N'] for x in res[tag])))

#%% Summaries per session: information versus P for all neurons, per quintile, matched quintiles
stats       = []
summ        = {}
for tag,L in res.items():
    add     = lambda key,val: stats.append((tag,key,val))
    s       = {}
    s['P']  = np.array([x['P'] for x in L])
    for c in conds: s['all_'+c] = np.array([x[c][:,:,0].mean(0) for x in L])
    s['q']  = np.array([[x['data'][x['cq']==g][:,:,0].mean(0) for g in range(ncoup)] for x in L])          #session x quintile x P
    s['qm'] = np.array([[x['data'][x['match'][g]][:,:,0].mean(0) if len(x['match'][g])>=min_neurons else np.full(nP,np.nan)
                         for g in range(ncoup)] for x in L])
    #squared response difference and variance per neuron, both divided by the variance of the neuron averaged over P bins:
    def normed(x,k): return x['data'][:,:,k]/x['data'][:,:,2].mean(1,keepdims=True)
    for k,key in ((1,'sig'),(2,'var')):
        s[key] = np.array([[normed(x,k)[x['cq']==g].mean(0) for g in range(ncoup)] for x in L])
    summ[tag] = s
    add('n_neurons',sum(x['N'] for x in L)); add('n_sessions',len(L)); add('n_animals',len({x['id'].split('_')[0] for x in L}))
    add('n_trials_min',min(x['K'] for x in L)); add('n_trials_max',max(x['K'] for x in L)); add('n_stim',L[0]['S']); add('step',L[0]['step'])
    add('n_Pbins',nP); add('trials_bin_min',min(x['ntr'] for x in L)); add('trials_bin_max',max(x['ntr'] for x in L)); add('nsplits',nsplits)
    ratio   = s['all_data'][:,-1]/s['all_data'][:,0]
    for nm,v in zip(('median','q1','q3'),np.percentile(ratio,[50,25,75])): add('ratio_all_'+nm,v)
    add('ratio_all_p',signed_rank(s['all_data'][:,-1],s['all_data'][:,0])); add('ratio_all_n_up',np.sum(ratio>1))
    add('shuffleP_ratio',np.median(s['all_shuffleP'][:,-1]/s['all_shuffleP'][:,0])); add('shuffleP_p',signed_rank(s['all_shuffleP'][:,-1],s['all_shuffleP'][:,0]))
    add('shufflestim_frac',np.mean(s['all_shufflestim'])/np.mean(s['all_data']))
    add('shufflestim_low',np.mean(s['all_shufflestim'][:,0])/np.mean(s['all_data'][:,0])); add('shufflestim_high',np.mean(s['all_shufflestim'][:,-1])/np.mean(s['all_data'][:,-1]))
    for nm,y in (('q',s['q']),('qm',s['qm'])):
        g   = rel(y); ok = np.isfinite(g).all(1)
        add(nm+'_n',ok.sum())
        if ok.sum()<2: continue
        for j in range(ncoup):
            add('%s%d_mean'%(nm,j+1),g[ok,j].mean()); add('%s%d_sem'%(nm,j+1),g[ok,j].std(ddof=1)/np.sqrt(ok.sum())); add('%s%d_p'%(nm,j+1),signed_rank(g[ok,j]))
            add('%s%d_ratio'%(nm,j+1),np.median(y[ok,j,-1]/y[ok,j,0]))
        rho = [spearmanr(range(ncoup),r)[0] for r in g[ok]]
        add(nm+'_trend_rho',np.median(rho)); add(nm+'_trend_p',signed_rank(rho)); add(nm+'_5v1_p',signed_rank(g[ok,-1],g[ok,0]))
    lr      = {k:np.log2(s[k][:,:,-1]/s[k][:,:,0]) for k in ('sig','var')}
    s['lr'] = lr
    for j in range(ncoup):
        for k in lr: add('%s%d_ratio'%(k,j+1),2**np.nanmedian(lr[k][:,j]))
        add('sigvar%d_p'%(j+1),signed_rank(lr['sig'][:,j],lr['var'][:,j]))
    #Tests over neurons (needed for D, 3 sessions): change in d'^2, all neurons and correlation of the change with coupling
    dI      = np.concatenate([x['data'][:,-1,0]-x['data'][:,0,0] for x in L]); pc = np.concatenate([x['pc'] for x in L])
    cq      = np.concatenate([x['cq'] for x in L]); s['dI'] = [dI[cq==g] for g in range(ncoup)]
    for g in range(ncoup): add('unit_dI%d_mean'%(g+1),s['dI'][g].mean()); add('unit_dI%d_sem'%(g+1),s['dI'][g].std(ddof=1)/np.sqrt(len(s['dI'][g]))); add('unit_dI%d_p'%(g+1),signed_rank(s['dI'][g]))
    add('unit_dI_p',signed_rank(dI)); add('unit_frac_up',np.mean(dI>0))
    r_,p_   = spearmanr(pc,dI); add('unit_dI_pc_rho',r_); add('unit_dI_pc_p',p_)
    #Negatively coupled neurons:
    neg     = np.concatenate([x['neg'] for x in L]); In = np.concatenate([x['data'][:,:,0] for x in L])
    mr      = np.concatenate([x['data'][:,:,3] for x in L]); sess = np.concatenate([np.full(x['N'],i) for i,x in enumerate(L)])
    add('neg_n',neg.sum()); add('neg_frac',neg.mean())
    if neg.sum()>=min_neg:
        s['neg'] = np.array([In[neg&(sess==i)].mean(0) if (neg&(sess==i)).sum()>=min_neg else np.full(nP,np.nan) for i in range(len(L))])
        ok  = np.isfinite(s['neg'][:,0]); s['neg_neurons'] = In[neg]
        add('neg_nses_all',len(np.unique(sess[neg]))); add('neg_low_sem',In[neg,0].std(ddof=1)/np.sqrt(neg.sum())); add('neg_high_sem',In[neg,-1].std(ddof=1)/np.sqrt(neg.sum()))
        rng = np.random.default_rng(0)      #hierarchical bootstrap: sessions, then neurons
        ids = np.unique(sess[neg]); bs = []
        for _ in range(2000):
            pick = np.concatenate([rng.choice(np.where(neg&(sess==i))[0],(neg&(sess==i)).sum()) for i in rng.choice(ids,len(ids))])
            bs.append(In[pick,-1].mean()-In[pick,0].mean())
        add('neg_low',In[neg,0].mean()); add('neg_high',In[neg,-1].mean()); add('neg_p_neurons',signed_rank(In[neg,-1]-In[neg,0]))
        add('neg_ci_lo',np.percentile(bs,2.5)); add('neg_ci_hi',np.percentile(bs,97.5))
        add('neg_nses',ok.sum()); add('neg_nneur_ses',np.sum([(neg&(sess==i)).sum() for i in np.where(ok)[0]])); add('neg_p_ses',signed_rank(s['neg'][ok,-1],s['neg'][ok,0]))
        add('neg_rate_ratio',np.median(mr[neg,-1]/np.maximum(mr[neg,0],1e-9)))
save_legend_stats(stats,os.path.join(figdir,'legend_stats.csv'))
for t,k,v in stats: print('%-6s %-18s %.4g' % (t,k,v))

#%% Panels
def mean_sem(ax,x,y,**kw):
    n       = np.isfinite(y).sum(0)
    ax.errorbar(x,np.nanmean(y,0),np.nanstd(y,0,ddof=1)/np.sqrt(n),elinewidth=0.6,capsize=0,**kw)

def plot_info_vs_P(tag):
    """Information versus P per coupling quintile, relative to the mean over P bins of each quintile and session."""
    s       = summ[tag]; fig,ax = plt.subplots(1,1,figsize=panel_figsize()); x = s['P'].mean(0)
    sh      = s['all_shuffleP']; ax.plot(x,(sh/sh.mean(1,keepdims=True)).mean(0),color='0.6',ls='--',lw=1)
    for g in range(ncoup):
        y   = s['q'][:,g]; mean_sem(ax,x,y/y.mean(1,keepdims=True),color=clrs_q[g],lw=1,marker='o',ms=2)
        ax.text(0.04,0.98-0.075*(ncoup-1-g),('Q%d' % (g+1))+{0:' (soloists)',4:' (choristers)'}.get(g,''),color=clrs_q[g],fontsize=5,transform=ax.transAxes,va='top')
    ax.text(0.98,0.04,'P shuffled',color='0.5',fontsize=5,transform=ax.transAxes,ha='right')
    ax.set_xlabel('Population rate (z-score)'); ax.set_ylabel('Information per neuron\n(relative to mean over P)')
    ax.set_ylim(0.4,1.7); sns.despine(fig=fig); plt.tight_layout()
    my_savefig(fig,figdir,'Info_vs_poprate_coupling_%s' % tag)

def plot_boost(tag):
    """Change in information, highest minus lowest P bin, per coupling quintile matched for number and mean rate."""
    g       = rel(summ[tag]['qm']); g = g[np.isfinite(g).all(1)]
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize()); x = np.arange(1,ncoup+1)
    ax.plot(x,g.T,color='0.75',lw=0.5); ax.axhline(0,color='k',lw=0.5,ls=':')
    mean_sem(ax,x,g,color='k',lw=1.25,marker='o',ms=3)
    ax.set_xticks(x); ax.set_xlabel('Population coupling (quintile)'); ax.set_ylabel('Information gain, high − low P\n(relative to mean over P)')
    sns.despine(fig=fig); plt.tight_layout()
    my_savefig(fig,figdir,'Info_gain_vs_coupling_%s' % tag)

def plot_slope_noise(tag):
    """Increase of the squared response difference and of the variance with P."""
    lr      = summ[tag]['lr']; fig,ax = plt.subplots(1,1,figsize=panel_figsize()); x = np.arange(1,ncoup+1)
    for k,c,lab,y in (('sig','#D55E00','squared tuning slope',0.98),('var','#7F7F7F','response variance',0.90)):
        mean_sem(ax,x,lr[k],color=c,lw=1.25,marker='o',ms=3); ax.text(0.04,y,lab,color=c,fontsize=5,transform=ax.transAxes,va='top')
    t       = np.arange(0,np.ceil(ax.get_ylim()[1])+1); ax.set_yticks(t); ax.set_yticklabels(['%d' % 2**i for i in t]); ax.axhline(0,color='k',lw=0.5,ls=':')
    ax.set_xticks(x); ax.set_xlabel('Population coupling (quintile)'); ax.set_ylabel('Ratio high / low P')
    sns.despine(fig=fig); plt.tight_layout()
    my_savefig(fig,figdir,'Info_slope_vs_noise_%s' % tag)

def plot_negative(tag):
    """Information versus P for negatively coupled neurons, mean and s.e.m. over neurons."""
    s       = summ[tag]; y = s['neg_neurons']; x = s['P'].mean(0)
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize())
    mean_sem(ax,x,y,color='#0072B2',lw=1.25,marker='o',ms=3)
    ax.set_title('Negatively coupled',fontsize=6,color='#0072B2')
    ax.set_xlabel('Population rate (z-score)'); ax.set_ylabel("Information per neuron (d'$^2$)"); ax.set_ylim(0,None)
    sns.despine(fig=fig); plt.tight_layout()
    my_savefig(fig,figdir,'Info_vs_poprate_negative_%s' % tag)

def plot_unit_gain(tag):
    """Change in information (highest minus lowest P bin) per coupling quintile, mean and s.e.m. over neurons."""
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize()); x = np.arange(1,ncoup+1)
    for g,y in enumerate(summ[tag]['dI']):
        ax.errorbar(x[g],y.mean(),y.std(ddof=1)/np.sqrt(len(y)),color=clrs_q[g],marker='o',ms=3,elinewidth=0.8)
    ax.axhline(0,color='k',lw=0.5,ls=':'); ax.set_xticks(x); ax.set_xlabel('Population coupling (quintile)')
    ax.set_ylabel("Information gain per unit,\nhigh − low P (d'$^2$)"); sns.despine(fig=fig); plt.tight_layout()
    my_savefig(fig,figdir,'Info_gain_units_vs_coupling_%s' % tag)

for tag in res:
    plot_unit_gain(tag); plot_info_vs_P(tag); plot_slope_noise(tag)
    if np.isfinite(summ[tag]['qm']).all(axis=(1,2)).sum()>1: plot_boost(tag)
    if 'neg' in summ[tag] and np.isfinite(summ[tag]['neg'][:,0]).sum()>2: plot_negative(tag)
