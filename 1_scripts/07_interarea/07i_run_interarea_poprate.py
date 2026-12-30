"""
Long-running computation for Fig 6, S6 and the macaque V1-V2 panels of Fig 7 and S7: how much of the variability shared between areas is population rate P, and which
neurons carry it. Mouse V1-PM (dataset A_3; AL and RSP where recorded) and macaque V1-V2 (dataset B: (1)-(4) and (6)). Per session:
 (1) correlation of P between areas (also with behaviour removed), and of trial-to-trial changes in P
 (2) coupling of each neuron to P of its own and of the other area, on separate trial halves; also in the epochs in which
     P of the areas is least and most correlated
 (3) cross-area noise covariance that is left after removing P, behaviour or both
 (4) canonical correlations (CCA) before and after removing P; correlation of each dimension with P
 (5) canonical correlations per quintile of population coupling; the first also matched for mean response, after removing P,
     and for strongly coupled neurons with matched coupling but a more or less convex dependence on P
 (6) ring size of one area with trials sorted by P of the other area
 (7) per-stimulus noise covariance of V1-PM pairs predicted from the transfer-function (TF) fits of 05c
Conventions: responses are z-scored per neuron, "residuals" have the stimulus means removed. Everything that is fitted
(slopes on P, CCA weights, coupling, TFs) comes from training trials and is evaluated on held-out trials; P that is removed
or correlated with a CCA dimension comes from other neurons than those analyzed.
Saves one .npz per session in store/, analyzed in 07j. Run 05c first (V1 and PM fits). Runtime ~1.5 min.
"""

#%% ###################################################
import os
import time
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import rankdata

from sharedgain.utils.nonlin_lib import NL_CONFIGS
from sharedgain.paths import pipeline_dir

resultdir   = pipeline_dir('07i_run_interarea_poprate','store')
fitdir      = pipeline_dir('05c_run_NC_perstim_prediction','store')
datadir     = pipeline_dir('00a_create_datasets','store')

#%% Parameters:
seed        = 0
n_jobs      = 4
min_area    = 40            #neurons, for AL and RSP
blocklen    = 100           #trials per epoch
nPbins      = 10            #P bins for the ring size, quantiles within stimulus
n_cca       = {'A3':200,'B':50}     #neurons per area for the CCA, at most 60% of the neurons of the area
npc         = 25            #principal components per area before the CCA (50 or 100 give the same result)
ndim        = 5             #canonical dimensions
nfold       = 5
nsub        = {'A3':3,'B':10}       #random subsamples of neurons (more for the small macaque populations)
ncoup       = 5             #coupling quintiles
n_group     = 30            #neurons per quintile and area
min_group   = 15            #same, after matching
npc_group   = 15
nsub_group  = 4
max_pairs   = 50000         #random pairs per session and area pair
nl_names    = [c[0] for c in NL_CONFIGS]
areapairs   = ['V1-PM','V1-V1','PM-PM']
pred_names  = nl_names + ['Free slope','Ceiling']
cov_names   = ['P','P per stimulus','Behaviour','Behaviour + P','Shuffled P']

#%% Functions:
def zsc(x):
    x       = x-x.mean(axis=1,keepdims=True)
    sd      = x.std(axis=1,keepdims=True)
    return x/np.where(sd>0,sd,1)

def center_stim(X,sid):
    X       = X.copy()
    for k in np.unique(sid): X[:,sid==k] -= X[:,sid==k].mean(axis=1,keepdims=True)
    return X

def corr(a,b):
    return np.corrcoef(a,b)[0,1]

def regress_out(X,Q,sid,tr,perstim):
    """Remove regressors Q (regressors x trials) from X, with slopes fitted on the training trials tr, one slope per
    neuron or one per neuron and stimulus."""
    out     = X.copy()
    for g in ([sid==k for k in np.unique(sid)] if perstim else [np.ones(len(sid),dtype=bool)]):
        a       = g & tr
        q,x     = Q[:,a],X[:,a]
        mq,mx   = q.mean(axis=1,keepdims=True),x.mean(axis=1,keepdims=True)
        qc      = q-mq
        w       = np.linalg.solve(qc@qc.T+1e-9*len(qc.T)*np.eye(len(qc)),qc@(x-mx).T).T
        out[:,g] = X[:,g]-mx-w@(Q[:,g]-mq)
    return out

def cov_norm(X,Y,te,rng):
    """Squared norm of the covariance between two populations on the test trials. Product of the estimates from two
    halves of these trials, so that estimation noise does not add to it."""
    half    = rng.permutation(np.where(te)[0])
    C       = []
    for t in (half[::2],half[1::2]):
        x,y     = X[:,t],Y[:,t]
        C.append((x-x.mean(axis=1,keepdims=True))@(y-y.mean(axis=1,keepdims=True)).T/len(t))
    return np.sum(C[0]*C[1])

def cca_cv(X,Y,tr,te,npc,k):
    """CCA fitted on training trials (whitened principal components, then SVD). Returns the projections of all trials
    (k x trials, per area) and the canonical correlations on the test trials."""
    def whiten(A):
        A       = A-A[:,tr].mean(axis=1,keepdims=True)
        U,s,_   = np.linalg.svd(A[:,tr],full_matrices=False)
        n       = min(npc,len(s))
        return (U[:,:n]/s[:n]).T@A
    x,y     = whiten(X),whiten(Y)
    U,_,Vt  = np.linalg.svd(x[:,tr]@y[:,tr].T)
    a,b     = (U.T@x)[:k],(Vt@y)[:k]
    return a,b,np.array([corr(a[i,te],b[i,te]) for i in range(k)])

def coupling_own(E,ix,t):
    """Correlation of each neuron with the mean of the other neurons of its area, on trials t."""
    e       = E[ix][:,t]
    return np.mean(zsc(e)*zsc((e.sum(axis=0)-e)/(len(ix)-1)),axis=1)

def coupling_other(E,ix,P,t):
    return np.mean(zsc(E[ix][:,t])*zsc(P[None,t]),axis=1)

def half_trials(sid,rng,nfolds=2):
    """Random folds with equal numbers of trials per stimulus."""
    fold    = np.empty(len(sid),dtype=int)
    for k in np.unique(sid):
        idx     = rng.permutation(np.where(sid==k)[0])
        fold[idx] = np.arange(len(idx))%nfolds
    return fold

def ring_by_other_P(Z,P,sid,rng):
    """Ring size (stimulus means minus their average, projected on a template ring from the other half of the trials)
    per bin of P of another area; mean over bins = 1. Also the mean P per bin."""
    S       = sid.max()+1
    q       = np.empty(len(P),dtype=int)
    for k in range(S):
        idx     = np.where(sid==k)[0]
        q[idx]  = (rankdata(P[idx],method='ordinal')-1)*nPbins//len(idx)
    half    = half_trials(sid,rng)
    ring    = lambda sel: (lambda m: m-m.mean(axis=1,keepdims=True))(np.stack([Z[:,sel&(sid==k)].mean(axis=1) for k in range(S)],axis=1))
    size    = np.zeros(nPbins)
    for h in range(2):
        T       = ring(half==h)
        size   += [np.sum(ring((half!=h)&(q==i))*T) for i in range(nPbins)]
    return size/size.mean(),np.array([P[q==i].mean() for i in range(nPbins)])

def group_cca(E,I,groups,tr,te,Q=None,sid=None,k=1):
    """Canonical correlations (k dimensions; a number if k=1) between one group of V1 and one of PM neurons."""
    X,Y     = E[groups[0]],E[groups[1]]
    if Q is not None: X,Y = regress_out(X,Q,sid,tr,True),regress_out(Y,Q,sid,tr,True)
    cc      = cca_cv(X,Y,tr,te,npc_group,k)[2]
    return cc if k>1 else cc[0]

def coupling_groups(E,I,logr,sid,rng):
    """Canonical correlations per coupling quintile, CC1 per quintile matched for mean response or with P removed, and for the top and bottom tercile split by
    convexity. Quintiles from coupling within the own area on training trials; CC1 on test trials."""
    nT      = E.shape[1]
    q_all,q_match,q_noP,conv = [],[],[],[]
    n_match = []
    for isub in range(nsub_group):
        fold    = half_trials(sid,rng,3)
        for fo in range(3):
            tr,te   = fold!=fo,fold==fo
            C       = [coupling_own(E,ix,tr) for ix in I]
            quint   = [(rankdata(c,method='ordinal')-1).astype(int)*ncoup//len(c) for c in C]
            sel     = [[rng.permutation(ix[qu==q])[:n_group] for ix,qu in zip(I,quint)] for q in range(ncoup)]
            if min(len(g) for s in sel for g in s)==n_group:
                q_all.append([group_cca(E,I,s,tr,te,k=ndim) for s in sel])
                row     = []
                for s in sel:
                    rest    = [np.setdiff1d(ix,g) for ix,g in zip(I,s)]     #P without the neurons of the CCA
                    P       = zsc(np.stack([E[r].mean(axis=0) for r in rest])).mean(axis=0,keepdims=True)
                    row.append(group_cca(E,I,s,tr,te,P,sid))
                q_noP.append(row)
            #same number of neurons per mean-response bin in every quintile:
            sm      = [[] for q in range(ncoup)]
            for ix,qu,lr in zip(I,quint,logr):
                rb      = np.digitize(lr,np.quantile(lr,[0.2,0.4,0.6,0.8]))
                nb      = [min(np.sum((qu==q)&(rb==b)) for q in range(ncoup)) for b in range(5)]
                for q in range(ncoup):
                    sm[q].append(rng.permutation(np.concatenate([rng.permutation(ix[(qu==q)&(rb==b)])[:nb[b]] for b in range(5)]))[:n_group].astype(int))
            if min(len(g) for s in sm for g in s)>=min_group:
                q_match.append([group_cca(E,I,s,tr,te) for s in sm])
                n_match.append(np.mean([len(g) for g in sm[0]]))
            #Convexity: correlation with P^2 orthogonal to P. Neighbours in the coupling ranking form pairs that are split.
            grp     = {}
            for j,ix in enumerate(I):
                e       = E[ix][:,tr]
                P       = zsc((e.sum(axis=0)-e)/(len(ix)-1))
                P2      = zsc(P**2-1-np.mean(P**3,axis=1,keepdims=True)*P)
                cv      = np.mean(zsc(e)*P2,axis=1)
                order   = np.argsort(-C[j]); n3 = len(order)//3
                for top,r in ((1,order[:n3]),(0,order[-n3:])):
                    pr      = r[:len(r)//2*2].reshape(-1,2)
                    hi      = np.argmax(cv[pr],axis=1)
                    grp[top,1,j] = ix[pr[np.arange(len(pr)),hi]]
                    grp[top,0,j] = ix[pr[np.arange(len(pr)),1-hi]]
            n       = min(n_group,min(len(g) for g in grp.values()))
            if n>=min_group:
                conv.append([group_cca(E,I,[rng.permutation(grp[top,hi,j])[:n] for j in range(2)],tr,te) for top in (1,0) for hi in (1,0)])
    mean    = lambda x,n: np.mean(x,axis=0) if len(x) else np.full(n,np.nan)
    return dict(q_all=mean(q_all,(ncoup,ndim)),q_match=mean(q_match,ncoup),q_noP=mean(q_noP,ncoup),conv=mean(conv,4),
                n_group=n_group,n_match=np.mean(n_match) if n_match else np.nan)

def tf_prediction(d,E,sid,rng):
    """Correlation of the measured per-stimulus noise covariance (test half) with its prediction from the training half:
    Cov_ij(k) = h_i(k)*h_j(k)*rho(k), h = gamma*f'*sd(P|k) the P-driven s.d. of neuron i and rho the correlation of P between the
    two areas. Linear TF: f' = 1, i.e. coupling only. 'Free slope': slope on P per neuron and stimulus, without
    assuming a TF. 'Ceiling': square root of the split-half reliability of the covariance, the correlation of a
    perfect prediction. Returned over all pairs x stimuli, and within pairs across stimuli (pair means removed)."""
    fits    = {}
    for a,f in (('V1','TFfits_cv_%s.npz'),('PM','TFfits_cv_PM_%s.npz')):
        file    = os.path.join(fitdir,f % d['session_id'])
        if not os.path.exists(file):
            raise FileNotFoundError('%s not found: run 05c_run_NC_perstim_prediction.py first' % file)
        fits[a] = dict(np.load(file))
        ia      = d['area']==a
        assert np.array_equal(fits[a]['cell_id'],d['cell_id'][ia]) and list(fits[a]['nl_names'])==nl_names, 'fits do not match %s' % a
    fold    = fits['V1']['fold']
    assert np.array_equal(fold,fits['PM']['fold']), 'V1 and PM fits use different trial halves'
    S       = sid.max()+1
    H,Zr,Pa = {},{},{}
    for a in fits:
        ia      = d['area']==a
        R       = d['R'][ia]
        rng_r   = R.max(axis=1)-R.min(axis=1)
        Zr[a]   = zsc(R); Pa[a] = E[ia].mean(axis=0)
        P       = d['P'][ia]
        h       = np.empty((2,len(nl_names)+1,len(R),S))        #fold x TF (last: free slope) x neurons x stimuli
        for fo in range(2):
            sdt     = R[:,fold==fo].std(axis=1)
            for k in range(S):
                t       = (fold==fo)&(sid==k)
                p       = P[:,t]-P[:,t].mean(axis=1,keepdims=True); sdp = p.std(axis=1)
                h[fo,:-1,:,k] = (fits[a]['tf_gamma'][:,fo]*fits[a]['tf_fprime'][:,fo,:,k]*(rng_r*sdp/sdt)[:,None]).T
                z       = Zr[a][:,t]
                h[fo,-1,:,k] = np.mean(p*(z-z.mean(axis=1,keepdims=True)),axis=1)/sdp
        H[a]    = h
    out     = np.full((len(areapairs),len(pred_names),2),np.nan)
    within  = lambda x: x-x.mean(axis=1,keepdims=True)
    for ip,pair in enumerate(areapairs):
        a,b     = pair.split('-')
        i       = rng.integers(len(Zr[a]),size=max_pairs); j = rng.integers(len(Zr[b]),size=max_pairs)
        if a==b: i,j = i[i!=j],j[i!=j]
        i,j     = np.unique(np.stack([np.minimum(i,j),np.maximum(i,j)]) if a==b else np.stack([i,j]),axis=1)
        C       = np.empty((2,len(i),S)); rho = np.ones((2,S))
        for fo in range(2):
            for k in range(S):
                t       = (fold==fo)&(sid==k)
                x,y     = Zr[a][:,t],Zr[b][:,t]
                C[fo,:,k] = np.einsum('ij,ij->i',(x-x.mean(axis=1,keepdims=True))[i],(y-y.mean(axis=1,keepdims=True))[j])/t.sum()
                if a!=b: rho[fo,k] = corr(Pa[a][t],Pa[b][t])
        res     = np.full((2,len(pred_names),2),np.nan)
        for fo in range(2):
            te      = C[1-fo]
            for m in range(len(nl_names)+1):
                pr      = H[a][fo,m][i]*H[b][fo,m][j]*rho[fo]
                ok      = np.all(np.isfinite(pr),axis=1)
                res[fo,m] = corr(pr[ok].ravel(),te[ok].ravel()),corr(within(pr[ok]).ravel(),within(te[ok]).ravel())
        rel     = np.array([corr(C[0].ravel(),C[1].ravel()),corr(within(C[0]).ravel(),within(C[1]).ravel())])
        out[ip] = np.mean(res,axis=0)
        out[ip,-1] = np.sqrt(np.maximum(rel,0))
    return out

def run_session(d,tag):
    t0          = time.time()
    rng         = np.random.default_rng(seed)
    sid,area    = d['sid'],d['area']
    T           = len(sid)
    names       = ('V1','PM') if tag=='A3' else ('V1','V2')
    I           = [np.where(area==a)[0] for a in names]
    Z           = zsc(d['R'])
    E           = zsc(center_stim(Z,sid))
    alltr       = np.ones(T,dtype=bool)
    r           = dict(session_id=d['session_id'],animal_id=d['animal_id'],n1=len(I[0]),n2=len(I[1]),n_trials=T,n_stim=sid.max()+1)

    #--- (1) Correlation of P between areas:
    P           = np.stack([E[ix].mean(axis=0) for ix in I])
    r['P_raw']  = corr(Z[I[0]].mean(axis=0),Z[I[1]].mean(axis=0))
    r['P_corr'] = corr(*P)
    r['P_diff'] = corr(*np.diff(P,axis=1))
    if tag=='A3':
        beh         = zsc(center_stim(zsc(d['beh']),sid))
        r['P_beh']  = corr(*regress_out(P,beh,sid,alltr,False))
        for a in ('AL','RSP'):
            ia          = np.where(area==a)[0]
            ok          = len(ia)>=min_area
            r['P_V1_'+a],r['P_PM_'+a] = [corr(p,E[ia].mean(axis=0)) if ok else np.nan for p in P]

    #--- (2) Coupling to P of the own and the other area:
    h           = half_trials(sid,rng)==0
    r['c_own_own'] = [corr(coupling_own(E,ix,h),coupling_own(E,ix,~h)) for ix in I]            #reliability
    r['c_own_other'] = [corr(coupling_own(E,I[j],h),coupling_other(E,I[j],P[1-j],~h)) for j in range(2)]
    for j in range(2):
        r['coup_own%d' % (j+1)],r['coup_other%d' % (j+1)] = coupling_own(E,I[j],h),coupling_other(E,I[j],P[1-j],~h)
    nb          = T//blocklen
    rb          = np.array([corr(*P[:,b*blocklen:(b+1)*blocklen]) for b in range(nb)])
    order       = np.argsort(rb); n4 = max(nb//4,4)
    r['c_epoch'],r['P_epoch'] = [],[]
    for bs in (order[:n4],order[-n4:]):         #lowest, highest correlation of P
        t           = np.isin(np.arange(T)//blocklen,bs)
        r['P_epoch'].append(rb[bs].mean())
        r['c_epoch'].append(np.mean([corr(coupling_own(E,I[j],t),coupling_other(E,I[j],P[1-j],t)) for j in range(2)]))

    #--- (3) Cross-area covariance left after removing P (from the other half of the neurons), behaviour, or both:
    left        = []
    for isub in range(nsub[tag]):
        (a1,b1),(a2,b2) = [np.array_split(rng.permutation(ix),2) for ix in I]
        X,Y         = E[a1],E[a2]
        p           = zsc(np.stack([E[b1].mean(axis=0),E[b2].mean(axis=0)])).mean(axis=0,keepdims=True)
        pshuf       = p.copy()
        for k in np.unique(sid): pshuf[:,sid==k] = p[:,rng.permutation(np.where(sid==k)[0])]
        half        = half_trials(sid,rng)
        for fo in range(2):
            tr,te       = half==fo,half!=fo
            s           = rng.integers(1<<31)
            norm        = lambda Q,ps: cov_norm(X,Y,te,np.random.default_rng(s)) if Q is None else \
                          cov_norm(regress_out(X,Q,sid,tr,ps),regress_out(Y,Q,sid,tr,ps),te,np.random.default_rng(s))
            base        = norm(None,False)
            left.append([norm(p,False)/base,norm(p,True)/base]+([norm(beh,False)/base,norm(np.vstack([beh,p]),False)/base] if tag=='A3'
                         else [np.nan]*2)+[norm(pshuf,False)/base])
    r['cov_left'] = np.mean(left,axis=0)

    #--- (4) CCA between areas:
    m           = [min(n_cca[tag],int(0.6*len(ix))) for ix in I]
    cc,ccP,ccS,rP = [],[],[],[]
    for isub in range(nsub[tag]):
        (a1,b1),(a2,b2) = [np.split(rng.permutation(ix),[k]) for ix,k in zip(I,m)]
        p           = zsc(np.stack([E[b1].mean(axis=0),E[b2].mean(axis=0)])).mean(axis=0,keepdims=True)
        perm        = np.arange(T)
        for k in np.unique(sid): perm[sid==k] = rng.permutation(np.where(sid==k)[0])
        fold        = half_trials(sid,rng,nfold)
        for fo in range(nfold):
            tr,te       = fold!=fo,fold==fo
            a,b,v       = cca_cv(E[a1],E[a2],tr,te,npc,ndim); cc.append(v)
            rP.append([np.mean([abs(corr(x[i,te],p[0,te])) for x in (a,b)]) for i in range(ndim)])
            ccP.append(cca_cv(regress_out(E[a1],p,sid,tr,True),regress_out(E[a2],p,sid,tr,True),tr,te,npc,ndim)[2])
            ccS.append(cca_cv(E[a1],E[a2][:,perm],tr,te,npc,ndim)[2])
    r['cca'],r['cca_noP'],r['cca_shuf'],r['cca_rP'] = [np.mean(x,axis=0) for x in (cc,ccP,ccS,rP)]
    r['n_cca']  = m

    if tag=='A3':
        #--- (5) Coupling groups:
        r.update(coupling_groups(E,I,[np.log(d['R'][ix].mean(axis=1)+1e-9) for ix in I],sid,rng))
    #--- (6) Ring size, trials sorted by P of the other area:
    Pz          = zsc(np.stack([Z[ix].mean(axis=0) for ix in I]))
    for j,a in enumerate(names):
        r['ring_'+a],r['ringP_'+a] = ring_by_other_P(Z[I[j]],Pz[1-j],sid,rng)
    if tag=='A3':
        ia          = np.where(area=='AL')[0]
        r['ring_AL'] = ring_by_other_P(Z[ia],Pz[0],sid,rng)[0] if len(ia)>=min_area else np.full(nPbins,np.nan)
        #--- (7) TF prediction of the covariance:
        r['tf_pred'] = tf_prediction(d,E,sid,rng)
    r.update(areapairs=areapairs,pred_names=pred_names,cov_names=cov_names)
    np.savez(os.path.join(resultdir,'interarea_%s_%s.npz' % (tag,d['session_id'])),**r)
    print('%s %s: %d and %d neurons, %d trials, %.0f s' % (tag,d['session_id'],len(I[0]),len(I[1]),T,time.time()-t0),flush=True)

def session_dict(ses,tag):
    """Plain arrays of one session, so the workers do not need the Session object."""
    ori     = ses.trialdata['Orientation'].to_numpy()
    d       = dict(session_id=ses.session_id,animal_id=ses.animal_id,R=np.array(ses.respmat,dtype=float),area=ses.celldata['roi_name'].to_numpy().astype(str),
                   sid=np.searchsorted(np.unique(ori),ori))
    if tag=='A3':
        beh     = np.vstack([ses.respmat_runspeed,ses.respmat_videome,ses.respmat_videopc]).astype(float)
        assert np.all(np.isfinite(beh)), 'NaN in behaviour'
        d.update(beh=beh,P=np.array(ses.popratemat,dtype=float),cell_id=ses.celldata['cell_id'].to_numpy().astype(str))
    return d

#%% Run all sessions, large ones first:
if __name__ == '__main__':
    jobs        = []
    for tag,name in (('A3','dataset_A_3_all'),('B','dataset_B_2_all')):
        sessions    = np.load(os.path.join(datadir,name + '.npz'),allow_pickle=True)['sessions']
        jobs       += [(session_dict(ses,tag),tag) for ses in sessions]
    jobs.sort(key=lambda x:-x[0]['R'].size)
    Parallel(n_jobs=n_jobs,batch_size=1)(delayed(run_session)(d,tag) for d,tag in jobs)
