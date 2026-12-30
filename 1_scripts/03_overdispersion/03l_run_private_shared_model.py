"""
Shared plus private noise model (analysis plan 5.2; Charles et al. 2018, Neural Comput 30:1012, with a shared term),
computation for 03m. Per unit in the spiking dataset D (macaque V1, spike counts):
    r ~ Poisson(f(theta_k + gamma*P + sigma*z)),  z ~ N(0,1) private to each unit and trial,
P = leave-one-out mean z-scored rate of the other units (as in 03c). TFs: exponential (Goris et al. 2014 lognormal
gain plus the shared term) and soft-rectified power law f(u) = exp(c) * softplus(u)^p. The marginal likelihood over
z is computed by Gauss-Hermite quadrature (21 nodes). Models: full, shared only (sigma = 0), private only
(gamma = 0), compared by 2-fold cross-validated log-likelihood (odd/even trials per stimulus). From the full model
fitted on all trials, the model FF per stimulus splits into FF = 1 + private + shared, with
    private = mean_t Var_z(lambda) / mean,   shared = Var_t E_z(lambda) / mean,   FF | P = 1 + private.
Also the measured FF and FF | P (P-decile bins, as in 03c). Runtime ~33 min for D (306 units, 8 cores).
"""

#%% ###################################################
import os
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from joblib import Parallel, delayed

from sharedgain.paths import pipeline_dir

resultdir   = pipeline_dir('03l_run_private_shared_model','store')

#Datasets: name -> (file, factor converting respmat to spike counts). B (899) and E can be added.
datasets    = {'Macaque V1 (D)': ('dataset_D_2_all',1)}

#%% Functions
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(21)     #probabilists' Hermite: integral over N(0,1)
gh_w       = gh_w/gh_w.sum()
nq         = 10         #P quantile bins for the measured FF | P, as in 03c

def softplus(u):
    return np.where(u>30,u,np.log1p(np.exp(np.minimum(u,30))))

def rate(params,tf,stim_ids,P,nstim):
    """lambda for all trials x quadrature nodes."""
    th  = params[:nstim]; g = params[nstim]; s = np.abs(params[nstim+1])
    u   = th[stim_ids][:,None] + g*P[:,None] + s*gh_x[None,:]
    if tf=='exp':
        return np.exp(np.clip(u,-30,10))
    c,p = params[nstim+2], np.abs(params[nstim+3])+0.05
    return np.exp(c)*softplus(u)**p + 1e-6

def nll(params,tf,r,stim_ids,P,nstim,fix):
    params = params.copy()
    if 'g' in fix: params[nstim]   = 0.0
    if 's' in fix: params[nstim+1] = 0.0
    lam  = rate(params,tf,stim_ids,P,nstim)
    logp = r[:,None]*np.log(lam) - lam - gammaln(r+1)[:,None]
    m    = logp.max(1,keepdims=True)
    ll   = m[:,0] + np.log(np.sum(gh_w[None,:]*np.exp(logp-m),1))
    return -np.sum(ll)

def fit(tf,r,stim_ids,P,nstim,fix):
    mk  = np.array([r[stim_ids==k].mean() for k in range(nstim)]) + 0.05
    if tf=='exp':
        p0 = np.concatenate([np.log(mk),[0.2,0.3]])
    else:   #start near a rectified square: rate = softplus(u)^2, scale 1
        p0 = np.concatenate([np.sqrt(mk),[0.2*np.sqrt(mk.mean()),0.3*np.sqrt(mk.mean()),0.0,1.95]])
    best = None
    for p_init in [p0]:
        opt = minimize(nll,p_init,args=(tf,r,stim_ids,P,nstim,fix),method='L-BFGS-B',options={'maxiter':2000})
        if best is None or opt.fun<best.fun: best = opt
    x = best.x.copy()
    if 'g' in fix: x[nstim]   = 0.0
    if 's' in fix: x[nstim+1] = 0.0
    return x

def ff_decomposition(params,tf,stim_ids,P,nstim):
    lam  = rate(params,tf,stim_ids,P,nstim)
    El   = lam @ gh_w; El2 = (lam**2) @ gh_w; Vz = El2 - El**2
    priv = []; shar = []
    for k in range(nstim):
        i   = stim_ids==k
        m   = El[i].mean()
        priv.append(Vz[i].mean()/m); shar.append(El[i].var()/m)
    return np.mean(priv), np.mean(shar)

def binned_ff(r,P,stim_ids,nstim):
    ff = []; ffc = []
    for k in range(nstim):
        i     = stim_ids==k; rk,pk = r[i],P[i]
        if rk.mean()<=0: continue
        q     = np.argsort(np.argsort(pk))*nq//len(pk)
        vb    = np.mean([rk[q==b].var(ddof=1) for b in range(nq)])
        ff.append(rk.var(ddof=1)/rk.mean()); ffc.append(vb/rk.mean())
    return np.mean(ff), np.mean(ffc)

def fit_unit(r,stim_ids,P):
    nstim = stim_ids.max()+1
    rank  = np.zeros(len(r),dtype=int)
    for k in range(nstim):
        idx = np.where(stim_ids==k)[0]; rank[idx] = np.arange(len(idx))
    folds = rank%2
    out   = {}
    out['ff_data'],out['ffP_data'] = binned_ff(r,P,stim_ids,nstim)
    for tf in ['exp','pow']:
        for mod,fix in [('full',''),('shared','s'),('private','g')]:
            ll = 0.0
            for fold in [0,1]:
                tr,te = folds!=fold, folds==fold
                x  = fit(tf,r[tr],stim_ids[tr],P[tr],nstim,fix)
                ll -= nll(x,tf,r[te],stim_ids[te],P[te],nstim,fix)
            out['ll_%s_%s' % (tf,mod)] = ll/len(r)
        x = fit(tf,r,stim_ids,P,nstim,'')    #full model on all trials for the parameters and the decomposition
        out['gamma_%s' % tf] = x[nstim]; out['sigma_%s' % tf] = np.abs(x[nstim+1])
        if tf=='pow': out['p_pow'] = np.abs(x[nstim+3])+0.05
        out['priv_%s' % tf],out['shar_%s' % tf] = ff_decomposition(x,tf,stim_ids,P,nstim)
    return out

#%% Fit all units:
for dname,(fname,countfactor) in datasets.items():
    t0       = time.time()
    sessions = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),fname + '.npz'),allow_pickle=True)['sessions']
    res      = []
    for ses in sessions:
        R           = np.round(ses.respmat.astype(float)*countfactor)
        N           = R.shape[0]
        Z           = (R-R.mean(1,keepdims=True))/(R.std(1,keepdims=True)+1e-12)
        P           = (Z.sum(0,keepdims=True)-Z)/(N-1)
        ori         = ses.trialdata['Orientation'].to_numpy()
        stim_ids    = np.searchsorted(np.unique(ori),ori)
        out         = Parallel(n_jobs=-1)(delayed(fit_unit)(R[i],stim_ids,P[i]) for i in range(N))
        df          = pd.DataFrame(out)
        df['dataset']       = dname
        df['session_id']    = ses.session_id
        df['pop_coupling']  = ses.celldata['pop_coupling'].to_numpy()
        df['meanresp']      = R.mean(1)
        res.append(df)
        print('%s %s: %d units, %.0f s' % (dname,ses.session_id,N,time.time()-t0),flush=True)
    res = pd.concat(res).reset_index(drop=True)
    res.to_pickle(os.path.join(resultdir,'private_shared_%s.pkl' % fname.replace('dataset_','')))
    print('%s: saved %d units (%.0f s)' % (dname,len(res),time.time()-t0))
