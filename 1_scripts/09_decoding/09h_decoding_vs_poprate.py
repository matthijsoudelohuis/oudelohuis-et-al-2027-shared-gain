"""
Decoding of grating orientation from small populations as a function of the population rate P, with and without noise
correlations (Fig 8l-n; population-level test of 09f, panel g). Within each quantile bin of P (binned within direction, same
number of trials per direction and bin) a linear classifier is trained and tested by cross-validation on
    data                responses as measured
    trials shuffled     trials permuted within direction and P bin, separately for each neuron: same tuning and variance at each
                        P, no noise correlations; used for training and testing
    P shuffled          trials assigned to P bins at random (control: no effect of P)
P is the mean z-scored activity of all neurons that are NOT decoded, so noise of the decoded neurons cannot sort the trials.

Classifier: linear discriminant analysis on all directions, neurons scaled by their noise s.d., noise covariance shrunk
towards the identity (C_shrunk = lam*I + (1-lam)*C); a trial counts as correct if the orientation is right (opposite directions are the same
orientation). lam is chosen per session, condition and population type as the value with the best accuracy (mean over P bins) in one
half of the random populations and applied to the other half, and vice versa. (Ledoit-Wolf is not used: for these sparse
responses it shrinks completely, i.e. ignores the correlations.) lam = 1 is a decoder that ignores correlations ('diag').
Populations: random neurons, and one population per quintile of population coupling, matched for number and mean rate.
"""

#%% ###################################################
import os
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore,wilcoxon,rankdata,spearmanr
from joblib import Parallel,delayed

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.figlib import save_legend_stats
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('09h_decoding_vs_poprate','out')
datasets    = {'A2_V1':('dataset_A_2_V1only',50),'D':('dataset_D_2_all',10)}   #file, number of decoded neurons (10 in D: near ceiling with more)

#%% Parameters
nP          = 5         #quantile bins of P within direction (as in 09g)
ncoup       = 5         #population-coupling quintiles
nrep        = 40        #random populations (and shuffles) per session
nfolds      = 5
min_rest    = 40        #neurons left to measure P
n_jobs      = 4
conds       = ('data','shuffled','shuffleP')
lams        = (0.05,0.1,0.2,0.35,0.5,0.7,0.85,1)      #shrinkage, 1 = diagonal covariance
decs        = ('full','diag')
clrs_q      = get_clr_popcoupling_bins(ncoup+1)[:ncoup]

#%% Functions
def bin_within(p,sid,S):
    """Quantile bin of p within each stimulus."""
    q           = np.empty(len(p),int)
    for k in range(S):
        i       = np.where(sid==k)[0]
        q[i]    = np.argsort(np.argsort(p[i]))*nP//len(i)
    return q

def folds_within(sid,S,rng):
    fo          = np.empty(len(sid),int)
    for k in range(S):
        i       = rng.permutation(np.where(sid==k)[0]); fo[i] = np.arange(len(i))%nfolds
    return fo

def decode(X,y,S,fo):
    """Cross-validated fraction of trials (trials x neurons) with the right orientation, per shrinkage value."""
    correct     = np.zeros(len(lams))
    for f in range(nfolds):
        tr,te   = fo!=f,fo==f
        Y       = np.eye(S)[y[tr]]
        M       = Y.T@X[tr]/Y.sum(0)[:,None]
        E       = X[tr]-M[y[tr]]
        n,p     = E.shape; n -= S
        sd      = np.sqrt((E**2).sum(0)/n); sd = np.where(sd>0,sd,np.inf)      #silent neurons get weight 0
        E,m,x   = E/sd,M/sd,X[te]/sd
        C       = E.T@E/n
        for id,lam in enumerate(lams):
            cov = lam*np.eye(p)+(1-lam)*C
            w   = np.linalg.solve(cov,m.T)
            pr  = np.argmax(x@w-0.5*np.sum(m.T*w,axis=0),axis=1)
            correct[id] += np.sum(pr%(S//2)==y[te]%(S//2))
    return correct/len(y)

def match_rate(group,lograte,rng):
    """Subsample neurons so that all groups have the same number of neurons per bin of mean rate (as in 06f)."""
    rb          = np.digitize(lograte,np.quantile(lograte,np.linspace(0,1,6)[1:-1]))
    keep        = [[] for _ in range(ncoup)]
    for b in range(5):
        members = [np.where((group==g)&(rb==b))[0] for g in range(ncoup)]
        nmin    = min(len(x) for x in members)
        for g in range(ncoup): keep[g].extend(rng.permutation(members[g])[:nmin])
    return [np.array(k,int) for k in keep]

def one_repeat(Z,sid,S,cq,lograte,ndec,seed):
    """One random draw of populations: accuracy (population x condition x P bin x shrinkage) and mean P per bin."""
    rng         = np.random.default_rng(seed)
    N,K         = Z.shape
    pops        = [rng.choice(N,ndec,replace=False)]
    mt          = match_rate(cq,lograte,rng)
    pops       += [rng.choice(m,ndec,replace=False) if len(m)>=ndec else None for m in mt]
    acc         = np.full((1+ncoup,len(conds),nP,len(lams)),np.nan); Pb = np.zeros(nP)
    tot         = Z.sum(axis=0)
    for ip,pop in enumerate(pops):
        if pop is None: continue
        X       = Z[pop].T
        P       = zscore(tot-X.sum(axis=1))
        q       = bin_within(P,sid,S)
        if ip==0: Pb = np.array([P[q==b].mean() for b in range(nP)])
        for ic,c in enumerate(conds):
            if ip>0 and c=='shuffleP': continue
            qq  = bin_within(rng.random(K),sid,S) if c=='shuffleP' else q
            for b in range(nP):
                t   = np.where(qq==b)[0]; x,y = X[t].copy(),sid[t]
                if c=='shuffled':
                    for k in range(S):
                        i       = np.where(y==k)[0]
                        x[i]    = np.take_along_axis(x[i],np.argsort(rng.random((len(i),ndec)),axis=0),axis=0)
                acc[ip,ic,b] = decode(x,y,S,folds_within(y,S,rng))
    return acc,Pb,min(len(m) for m in mt)

def choose_lam(acc):
    """acc: repeat x population x condition x P bin x shrinkage -> population x condition x P bin x (full, diag)."""
    out         = np.stack([acc.mean(0)[...,-1]]*2,axis=-1); best = np.full(acc.shape[1:3],np.nan)
    h           = np.arange(len(acc))%2
    for types in ([0],list(range(1,acc.shape[1]))):                 #random populations; all quintiles together
        for ic in range(acc.shape[2]):
            if not np.isfinite(acc[:,types,ic]).all(): continue
            r   = []
            for f in (0,1):
                il  = np.argmax(acc[h!=f][:,types,ic].mean((0,1,2))); r.append((acc[h==f][:,:,ic][:,types][...,il].mean(0),lams[il]))
            out[types,ic,:,0] = (r[0][0]+r[1][0])/2; best[types,ic] = (r[0][1]+r[1][1])/2
    return out,best

def signed_rank(x,y=None):
    d           = np.asarray(x,float)-(0 if y is None else np.asarray(y,float)); d = d[np.isfinite(d)]
    return wilcoxon(d).pvalue if len(d)>4 else np.nan

#%% Check of the decoder: independent noise, so shuffling has no effect; noise along the signal, so shuffling helps
rng         = np.random.default_rng(1)
S_,p_,n_    = 8,30,400
y_          = np.repeat(np.arange(S_),n_//S_*4); M_ = rng.normal(0,0.35,(S_//2,p_)); M_ = np.vstack([M_,M_])
def shuffle_check(X):
    Xs = X.copy()
    for k in range(S_):
        i = np.where(y_==k)[0]
        for j in range(p_): Xs[i,j] = X[rng.permutation(i),j]
    fo = folds_within(y_,S_,rng); return decode(Xs,y_,S_,fo)-decode(X,y_,S_,fo)
eps         = rng.normal(size=(len(y_),p_))
d_ind       = shuffle_check(M_[y_]+eps); d_lim = shuffle_check(M_[y_]+eps+rng.normal(0,1.5,(len(y_),2))@(M_[:2]-M_[2:4]))
d_ind,d_lim = [np.array([x.max(),x[-1]]) for x in (d_ind,d_lim)]
print('Decoder check, shuffled - data: independent noise',np.round(d_ind,3),', noise along the signal',np.round(d_lim,3))
assert np.all(np.abs(d_ind)<0.04) and np.all(d_lim>0.04)

#%% Compute (repeats in parallel)
res         = {}
for tag,(fname,ndec) in datasets.items():
    sessions = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),fname+'.npz'),allow_pickle=True)['sessions']
    res[tag] = []
    for ises,ses in enumerate(sessions):
        use     = ses.respmat.std(axis=1)>0; N = use.sum()
        if N<ndec+min_rest: print('%s: %d neurons, skipped' % (ses.session_id,N)); continue
        t0      = time.time()
        Z       = zscore(ses.respmat[use].astype(float),axis=1)
        u,sid   = np.unique(ses.trialdata['Orientation'].to_numpy(),return_inverse=True)
        pc      = ses.celldata['pop_coupling'].to_numpy(float)[use]; pc = np.where(np.isfinite(pc),pc,np.nanmedian(pc))
        cq      = np.minimum((rankdata(pc,method='ordinal')-1)*ncoup//N,ncoup-1)
        lr      = np.log(ses.respmat[use].mean(axis=1)+1e-9)
        out     = Parallel(n_jobs=n_jobs)(delayed(one_repeat)(Z,sid,len(u),cq,lr,ndec,1000*ises+r) for r in range(nrep))
        acc,lam = choose_lam(np.array([o[0] for o in out]))
        res[tag].append(dict(acc=acc,lam=lam,curve=np.mean([o[0][0] for o in out],axis=(0)).mean(1),P=np.mean([o[1] for o in out],axis=0),N=N,K=len(sid),S=len(u),
                             step=u[1]-u[0],id=str(ses.session_id),ntr=np.bincount(sid).min()//nP,nm=np.mean([o[2] for o in out])))
        print('%s: %d neurons, %.0f per matched quintile, %.0f s, accuracy low/high P %s' % (ses.session_id,N,res[tag][-1]['nm'],
              time.time()-t0,'%s lam %s' % (np.round(acc[0,:,[0,-1],0].T,3).tolist(),np.round(lam[0],2))),flush=True)
        if os.environ.get('TEST_ONE'): break

#%% Statistics
stats       = []
for tag,L in res.items():
    add     = lambda key,val: stats.append((tag,key,val))
    def dist(key,x):
        x = x[np.isfinite(x)]
        add(key+'_mean',x.mean()); add(key+'_sem',x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.nan); add(key+'_p',signed_rank(x)); add(key+'_n',len(x)); add(key+'_n_up',np.sum(x>0))
    A       = np.array([x['acc'] for x in L])           #session x population x condition x P bin x decoder
    add('n_sessions',len(L)); add('n_neurons',sum(x['N'] for x in L)); add('n_animals',len({x['id'].split('_')[0] for x in L}))
    add('n_trials_min',min(x['K'] for x in L)); add('n_trials_max',max(x['K'] for x in L)); add('ndec',datasets[tag][1]); add('n_stim',L[0]['S'])
    add('nP',nP); add('nrep',nrep); add('nfolds',nfolds); add('chance',2/L[0]['S']); add('trials_bin_min',min(x['ntr'] for x in L)); add('trials_bin_max',max(x['ntr'] for x in L))
    for id,dec in enumerate(decs):
        a   = A[:,0,:,:,id]
        for ic,c in enumerate(conds):
            for b,nm in ((0,'low'),(-1,'high')): add('%s_%s_%s_mean'%(dec,c,nm),a[:,ic,b].mean()); add('%s_%s_%s_sem'%(dec,c,nm),a[:,ic,b].std(ddof=1)/np.sqrt(len(L)) if len(L)>1 else np.nan)
            dist('%s_%s_gain'%(dec,c),a[:,ic,-1]-a[:,ic,0])
        dist(dec+'_gain_shuffled_minus_data',(a[:,1,-1]-a[:,1,0])-(a[:,0,-1]-a[:,0,0]))
        dist(dec+'_shuffle_effect',(a[:,1]-a[:,0]).mean(1))
        for b in range(nP): dist('%s_shuffle_effect_bin%d'%(dec,b+1),a[:,1,b]-a[:,0,b])
        g   = A[:,1:,:2,-1,id]-A[:,1:,:2,0,id]; ok = np.isfinite(g).all((1,2)); add(dec+'_coup_nses',ok.sum())
        if ok.sum()>1:
            for ic,c in enumerate(conds[:2]):
                for j in range(ncoup): dist('%s_coup_%s_q%d'%(dec,c,j+1),g[ok,j,ic])
                add('%s_coup_%s_5v1_p'%(dec,c),signed_rank(g[ok,-1,ic],g[ok,0,ic]))
                rho = [spearmanr(range(ncoup),r)[0] for r in g[ok,:,ic]]; add('%s_coup_%s_trend_rho'%(dec,c),np.median(rho)); add('%s_coup_%s_trend_p'%(dec,c),signed_rank(rho))
    dist('cov_use_data',(A[:,0,0,:,0]-A[:,0,0,:,1]).mean(1)); dist('cov_use_shuffled',(A[:,0,1,:,0]-A[:,0,1,:,1]).mean(1))
    for ic,c in enumerate(conds): add('lam_'+c,np.median([x['lam'][0,ic] for x in L]))
    curve   = np.mean([x['curve'] for x in L],axis=0)
    for ic,c in enumerate(conds[:2]): print(tag,c,'accuracy per shrinkage',dict(zip(lams,np.round(curve[ic],4).tolist())))
if not os.environ.get('TEST_ONE'): save_legend_stats(stats,os.path.join(figdir,'legend_stats.csv'))

#%% Panels
def mean_sem(ax,x,y,**kw):
    ax.errorbar(x,y.mean(0),y.std(0,ddof=1)/np.sqrt(len(y)),elinewidth=0.6,capsize=0,**kw)

def plot_accuracy(tag):
    """Decoding accuracy versus P: data, trials shuffled within P bin, and P shuffled."""
    a       = np.array([x['acc'][0,:,:,0] for x in res[tag]])*100; x = np.mean([x['P'] for x in res[tag]],axis=0)
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize())
    for ic,(lab,c,ls) in enumerate((('data','k','-'),('trials shuffled\n(no noise correlations)','#D55E00','--'),('P shuffled','0.6',':'))):
        mean_sem(ax,x,a[:,ic],color=c,ls=ls,lw=1.25,marker='o',ms=2.5,label=lab)
    lo,hi   = ax.get_ylim(); ax.set_ylim(lo,hi+0.45*(hi-lo))
    h,l     = ax.get_legend_handles_labels(); ax.legend([k[0] for k in h],l,loc='upper left',handlelength=1.8,borderpad=0)
    ax.set_xlabel('Population rate (z-score)'); ax.set_ylabel('Orientation decoding (% correct)')
    sns.despine(fig=fig); plt.tight_layout(); my_savefig(fig,figdir,'Decoding_vs_poprate_%s' % tag)

def plot_gain(tag):
    """Gain in accuracy (highest minus lowest P bin) with and without noise correlations, one line per session."""
    a       = np.array([x['acc'][0,:,:,0] for x in res[tag]])*100; g = a[:,:,-1]-a[:,:,0]
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize())
    ax.plot([0,1],g[:,:2].T,color='0.75',lw=0.5); ax.plot(np.full(len(g),2),g[:,2],'o',color='0.75',ms=1.5)
    for i,c in enumerate(('k','#D55E00','0.5')): mean_sem(ax,[i],g[:,[i]],color=c,marker='o',ms=4)
    ax.axhline(0,color='k',lw=0.5,ls=':'); ax.set_xlim(-0.4,2.4); ax.set_xticks([0,1,2]); ax.set_xticklabels(['data','trials\nshuffled','P\nshuffled'])
    ax.set_ylabel('Decoding gain, high − low P\n(% points)'); sns.despine(fig=fig); plt.tight_layout()
    my_savefig(fig,figdir,'Decoding_gain_shuffle_%s' % tag)

def plot_gain_coupling(tag):
    """Gain in accuracy per coupling quintile."""
    A       = np.array([x['acc'][1:,:2,:,0] for x in res[tag]])*100; g = A[...,-1]-A[...,0]; g = g[np.isfinite(g).all((1,2))]
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize()); x = np.arange(1,ncoup+1)
    ax.plot(x,g[:,:,0].T,color='0.75',lw=0.5)
    for ic,(c,ls,lab) in enumerate((('k','-','data'),('#D55E00','--','trials shuffled'))): mean_sem(ax,x,g[:,:,ic],color=c,ls=ls,lw=1.25,marker='o',ms=3); ax.text(0.04,0.98-0.08*ic,lab,color=c,fontsize=5,transform=ax.transAxes,va='top')
    ax.axhline(0,color='k',lw=0.5,ls=':'); ax.set_xticks(x); ax.set_xlabel('Population coupling (quintile)'); ax.set_ylabel('Decoding gain, high − low P\n(% points)')
    sns.despine(fig=fig); plt.tight_layout(); my_savefig(fig,figdir,'Decoding_gain_vs_coupling_%s' % tag)

if not os.environ.get('TEST_ONE'):
    for tag in res: plot_accuracy(tag); plot_gain(tag)
    plot_gain_coupling('A2_V1')
