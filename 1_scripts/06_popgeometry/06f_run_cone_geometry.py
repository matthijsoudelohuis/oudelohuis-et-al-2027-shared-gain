"""
Computation for the shape of the cone (Fig 5d, e, g-i, S5; macaque: 7f, S7j, k): size of the orientation ring and position along the
population-rate axis per bin of the population rate P, for the data and for cross-validated models of each neuron.
Geometry is measured without PCA, in the space of all (z-scored) neurons:
    axial position a(q) = mean response over neurons and stimuli in P bin q
    ring size      s(q) = projection of the ring in bin q (stimulus means minus their average) on a template ring
Noise cannot create a cone here: trials are sorted by P of one half of the neurons and the geometry is measured in the
other half (private noise of the measured neurons would otherwise scale with their mean response and inflate the ring in
high-P trials), and the template comes from the trials that are not used for s(q).
Models are fitted on one half of the trials and predict the other half from the measured P:
    affine family: r = alpha*F*P + beta*P + F (Affine), without beta (Multiplicative)
    TF family:     r = f(theta_k + gamma*P + b), fits of 05c (mouse) or fitted here with nonlin_lib (macaque)
Because all neurons share P, every model that is linear in P has a ring size that is a straight line of the axial
position (cylinder or cone). Curvature needs a response that is nonlinear in P.
Saves one .npz per session in store/, analyzed in 06g. Run 05c first. Runtime ~2 min; ~30 s once the macaque TF fits are in store/.
"""

#%% ###################################################
import os
import time
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import zscore,rankdata

from sharedgain.utils.nonlin_lib import NL_CONFIGS,fit_nl_models
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

resultdir   = pipeline_dir('06f_run_cone_geometry','store')
fitdir      = pipeline_dir('05c_run_NC_perstim_prediction','store')
datadir     = pipeline_dir('00a_create_datasets','store')

#%% Parameters:
binedges    = np.append(np.arange(0,0.91,0.1),[0.95,1])    #P quantiles within stimulus; the top decile is split in two
nB          = len(binedges)-1
ncondbins   = 5         #P bins for subsets of neurons or trials (fewer trials)
ncoup       = 5         #population-coupling quintiles
min_neurons = 10        #per quintile, after matching
nsplits     = {'A2_V1':5,'D':20}    #random halves of the neurons (more for the small macaque populations)
seed        = 0
n_jobs      = 4
tf_names    = ['Linear','Softplus','Sigmoid']
model_names = ['Data','Shuffled P','Multiplicative','Affine'] + tf_names
nl          = {c[0]:(i,c[1],c[2]) for i,c in enumerate(NL_CONFIGS)}

#%% Functions:
def bin_P(p,sid,S,edges):
    """Quantile bin of P within each stimulus, so all bins have the same stimuli."""
    q       = np.empty(len(p),dtype=int)
    for k in range(S):
        idx     = np.where(sid==k)[0]
        q[idx]  = np.searchsorted(edges[1:-1],(rankdata(p[idx],method='ordinal')-0.5)/len(idx),side='right')
    return q

def bin_weights(sid,q,S,Q):
    """Trials x (bins*stimuli) matrix that averages trials per bin and stimulus."""
    W       = np.zeros((len(sid),Q*S))
    W[np.arange(len(sid)),q*S+sid] = 1
    return W/W.sum(axis=0,keepdims=True)

def ring(m):
    """Stimulus means (neurons x stimuli) minus their average over stimuli."""
    return m-m.mean(axis=-1,keepdims=True)

def ring_axis(Z,W,T,S):
    """Axial position and ring size (projection on template T, per neuron and stimulus; z^2) per P bin."""
    m       = (Z@W).reshape(len(Z),-1,S)        #neurons x bins x stimuli
    return m.mean(axis=(0,2)),np.einsum('nqk,nk->q',ring(m),T)/T.size

def fit_affine(Z,P,F,tr,use_beta):
    """Per-neuron least squares on training trials, prediction for all trials."""
    X       = np.stack([F,F*P,np.ones_like(P)]+([P] if use_beta else []),axis=2)
    if not use_beta: X = X[:,:,:2]      #purely multiplicative: r = F*(c + alpha*P)
    XX      = np.einsum('nti,ntj->nij',X[:,tr],X[:,tr])
    w       = np.linalg.solve(XX+1e-9*np.eye(X.shape[2]),np.einsum('nti,nt->ni',X[:,tr],Z[:,tr])[...,None])[...,0]
    return np.einsum('nti,ni->nt',X,w)

def match_rate(group,lograte,rng):
    """Subsample neurons so that all coupling groups have the same number of neurons per bin of mean rate."""
    edges   = np.quantile(lograte,np.linspace(0,1,6)[1:-1])
    rb      = np.digitize(lograte,edges)
    keep    = []
    for b in range(5):
        members = [np.where((group==g)&(rb==b))[0] for g in range(ncoup)]
        n       = min(len(x) for x in members)
        keep.append(np.stack([rng.permutation(x)[:n] for x in members]))
    return np.concatenate(keep,axis=1)          #groups x neurons

def fit_unit(r,p,sid,fold):
    """TF fits of one unit per training half (macaque; no 05c output)."""
    S       = sid.max()+1
    cfg     = [c for c in NL_CONFIGS if c[0] in tf_names]
    v,g,sh  = np.full((2,len(NL_CONFIGS),S),np.nan),np.full((2,len(NL_CONFIGS)),np.nan),np.full((2,len(NL_CONFIGS),1),np.nan)
    for fo in range(2):
        tr      = fold==fo
        for name,res in fit_nl_models(r[tr],sid[tr],p[tr],configs=cfg).items():
            j       = nl[name][0]
            v[fo,j],g[fo,j] = res['theta']+res['b'],res['gamma']
            sh[fo,j,:len(res['nl_par'])] = res['nl_par']
    return v,g,sh

def normalize_session(d):
    """Responses scaled to [0,1] per neuron (as in 05c), z-scored responses, P_-i and stimulus index."""
    resp        = d['resp'].astype(float)
    Z           = zscore(resp,axis=1)
    P           = d['P'].astype(float)
    miss        = np.any(np.isnan(P),axis=1)
    if np.any(miss): P[miss] = ((Z.sum(axis=0)[None]-Z)/(len(Z)-1))[miss]
    rmin,rmax   = resp.min(axis=1,keepdims=True),resp.max(axis=1,keepdims=True)
    sid         = np.searchsorted(np.unique(d['ori']),d['ori'])
    return resp,(resp-rmin)/(rmax-rmin),Z,P,sid

def run_tf_fits(d,pool):
    """Fit all units of a macaque session in parallel; saved in store/ and reused (delete the file to refit)."""
    file        = os.path.join(resultdir,'TFfits_cv_%s.npz' % d['session_id'])
    if os.path.exists(file): return
    _,R,_,P,sid = normalize_session(d)
    rng         = np.random.default_rng(seed)
    fold        = np.empty(len(sid),dtype=int)
    for k in range(sid.max()+1):
        idx     = rng.permutation(np.where(sid==k)[0]); fold[idx] = np.arange(len(idx))%2
    v,g,sh      = zip(*pool(delayed(fit_unit)(R[i],P[i],sid,fold) for i in range(len(R))))
    np.savez(file,fold=fold,tf_v=np.stack(v),tf_gamma=np.stack(g),tf_nlpar=np.stack(sh))

def analyze_session(d,tag):
    t0          = time.time()
    rng         = np.random.default_rng(seed)
    resp,R,Z,P,sid = normalize_session(d)      #P is P_-i per neuron, same definition as 05c
    N,K         = resp.shape
    S           = sid.max()+1
    mu,sd       = R.mean(axis=1,keepdims=True),R.std(axis=1,keepdims=True)
    if tag=='A2_V1':
        file    = os.path.join(fitdir,'TFfits_cv_%s.npz' % d['session_id'])
        if not os.path.exists(file):
            raise FileNotFoundError('%s not found: run 05c_run_NC_perstim_prediction.py first' % file)
        fit     = dict(np.load(file,allow_pickle=True))
        assert np.array_equal(fit['cell_id'],d['cell_id']),'cells in 05c output do not match the session'
    else:
        fit     = dict(np.load(os.path.join(resultdir,'TFfits_cv_%s.npz' % d['session_id'])))
    fold        = fit['fold']

    pc          = np.nan_to_num(d['pop_coupling'].astype(float),nan=np.nanmedian(d['pop_coupling']))
    cq          = np.minimum((rankdata(pc,method='ordinal')-1)*ncoup//N,ncoup-1)
    tq          = np.minimum((rankdata(d['gOSI'],method='ordinal')-1)*3//N,2)
    lograte     = np.log(np.maximum(resp.mean(axis=1),1e-9))
    still       = d['run']<params['thr_still'] if d['run'] is not None else np.zeros(K,dtype=bool)
    cedges      = np.linspace(0,1,ncondbins+1)
    conds       = ['All','Untuned','Tuned','Uncoupled','Coupled','Low P variance','High P variance','Stationary']

    ax,rg       = {m:[] for m in model_names},{m:[] for m in model_names}
    coup,coup_m,cond,n_match,P_bin = [],[],[],[],[]
    for fo in range(2):
        tr,te   = fold==fo,fold!=fo
        s_te    = sid[te]
        W_tr    = bin_weights(sid[tr],np.zeros(tr.sum(),dtype=int),S,1)
        F       = (R[:,tr]@W_tr)[:,sid]
        pred    = {'Data':R,'Multiplicative':fit_affine(R,P,F,tr,False),'Affine':fit_affine(R,P,F,tr,True)}
        for name in tf_names:
            j,f,ns  = nl[name]
            u       = fit['tf_v'][:,fo,j][:,sid] + fit['tf_gamma'][:,fo,j][:,None]*P
            pred[name] = f(u,*[fit['tf_nlpar'][:,fo,j,i][:,None] for i in range(ns)])
        pred    = {m:((x-mu)/sd)[:,te] for m,x in pred.items()}
        Zte     = pred['Data']
        Tall    = ring(Z[:,tr]@W_tr)            #template ring from the training trials
        for _ in range(nsplits[tag]):
            perm    = rng.permutation(N)
            for A,B in ((perm[:N//2],perm[N//2:]),(perm[N//2:],perm[:N//2])):
                pA      = zscore(Z[A].mean(axis=0))[te]     #s.d. units of this session
                W       = bin_weights(s_te,bin_P(pA,s_te,S,binedges),S,nB)
                P_bin.append((pA@W).reshape(nB,S).mean(axis=1))    #mean P per bin
                W_sh    = bin_weights(s_te,bin_P(rng.random(len(pA)),s_te,S,binedges),S,nB)
                ref     = ring_axis(Zte[B],W,Tall[B],S)[1].mean()       #ring size in the data, averaged over bins = 1
                for m in model_names:
                    a,s     = ring_axis(pred['Data' if m=='Shuffled P' else m][B],W_sh if m=='Shuffled P' else W,Tall[B],S)
                    ax[m].append(a); rg[m].append(s/ref)
                #Ring growth per coupling quintile, all neurons and matched for number and mean rate:
                def growth(idx):
                    if len(idx)<min_neurons: return np.nan
                    s   = ring_axis(Zte[idx],Wc,Tall[idx],S)[1]
                    return (s[-1]-s[0])/s.mean() if s.mean()>0 else np.nan
                Wc      = bin_weights(s_te,bin_P(pA,s_te,S,cedges),S,ncondbins)
                coup.append([growth(B[cq[B]==g]) for g in range(ncoup)])
                mt      = match_rate(cq[B],lograte[B],rng)
                n_match.append(mt.shape[1])
                coup_m.append([growth(B[mt[g]]) for g in range(ncoup)])
                #Conditions for a cone: absolute ring growth (z^2 per neuron and stimulus) in subsets of neurons/trials
                rk      = np.empty(len(pA))
                for k in range(S):
                    idx = s_te==k; rk[idx] = (rankdata(pA[idx],method='ordinal')-0.5)/idx.sum()
                central = np.abs(rk-0.5)<0.25
                allT,allN = np.ones(len(pA),dtype=bool),np.ones(len(B),dtype=bool)
                row     = []
                for nmask,tmask in ((allN,allT),(tq[B]==0,allT),(tq[B]==2,allT),(cq[B]==0,allT),(cq[B]==ncoup-1,allT),
                                    (allN,central),(allN,~central),(allN,still[te])):
                    if nmask.sum()<5 or np.bincount(s_te[tmask],minlength=S).min()<ncondbins:
                        row.append(np.nan); continue
                    idx = B[nmask]
                    Wt  = bin_weights(s_te[tmask],bin_P(pA[tmask],s_te[tmask],S,cedges),S,ncondbins)
                    s   = ring_axis(Zte[idx][:,tmask],Wt,Tall[idx],S)[1]
                    row.append(s[-1]-s[0])
                cond.append(row)
    def avg(x):         #mean over splits; NaN if most splits are missing
        x = np.array(x,dtype=float)
        return np.where(np.mean(np.isnan(x),axis=0)>0.5,np.nan,np.nansum(x,axis=0)/np.maximum(np.sum(~np.isnan(x),axis=0),1))
    np.savez(os.path.join(resultdir,'cone_%s_%s.npz' % (tag,d['session_id'])),model_names=np.array(model_names),binedges=binedges,P_bin=avg(P_bin),
             axial=np.array([avg(ax[m]) for m in model_names]),ring=np.array([avg(rg[m]) for m in model_names]),
             growth_coupling=avg(coup),growth_coupling_matched=avg(coup_m),n_matched=np.mean(n_match),
             cond_names=np.array(conds),cond_growth=avg(cond),animal_id=d['animal_id'],session_id=d['session_id'],
             n_neurons=N,n_trials=K,n_stim=S,frac_still=still.mean())
    return '%s %s: %d neurons, %.0f s' % (tag,d['session_id'],N,time.time()-t0)

#%% Run all sessions:
if __name__ == '__main__':
    jobs        = []
    for tag,name in (('A2_V1','dataset_A_2_V1only'),('D','dataset_D_2_all')):
        for ses in np.load(os.path.join(datadir,name+'.npz'),allow_pickle=True)['sessions']:
            cd      = ses.celldata
            jobs.append((dict(resp=np.asarray(ses.respmat),P=np.asarray(ses.popratemat),ori=ses.trialdata['Orientation'].to_numpy(),
                        run=np.asarray(ses.respmat_runspeed) if tag=='A2_V1' else None,
                        cell_id=cd['cell_id'].to_numpy().astype(str) if 'cell_id' in cd else None,
                        pop_coupling=cd['pop_coupling'].to_numpy(),gOSI=cd['gOSI'].to_numpy(),
                        session_id=ses.session_id,animal_id=ses.animal_id),tag))
    with Parallel(n_jobs=n_jobs) as pool:
        for d,tag in jobs:
            if tag=='D': run_tf_fits(d,pool)
    jobs.sort(key=lambda j:-j[0]['resp'].size*nsplits[j[1]])    #largest first
    for msg in Parallel(n_jobs=n_jobs,return_as='generator_unordered')(delayed(analyze_session)(*j) for j in jobs):
        print(msg,flush=True)
