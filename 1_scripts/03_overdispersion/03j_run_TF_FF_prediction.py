"""
Predict each unit's Fano factor from its fitted gamma and transfer function (issue 03-03, analysis plan 5.4),
computation for 03k. Spiking datasets (B, D; E when available). Per unit and TF family of nonlin_lib.NL_CONFIGS:
Poisson maximum-likelihood fit (least squares for calcium, A_2) of lambda = r_min + (r_max - r_min) * f(theta_k + gamma*P + b) on all trials
(least-squares start, as in 03e), P = leave-one-out mean z-scored rate of the other units (as in 03c).
Per unit x stimulus k it stores the measured mean, variance, FF and FF | P (P-decile bins, as in 03c), and two
model predictions:
  exact     FF_pred = 1 + Var_t(lambda) / E_t(lambda) over the stimulus' trials (law of total variance for a
            Poisson count given P; the model has no other variability)
  gamma2    FF_lin = 1 + (r_range f'(u_k) gamma)^2 Var_k(P) / lambda(u_k), u_k = theta_k + gamma*mean_k(P) + b
            (the first-order formula FF ~ 1 + f'^2 gamma^2 sigma_P^2 / f)
The variance across stimuli is never fitted: with one gamma per unit, how the P-driven variance changes with the
stimulus is set by the TF shape alone.
"""

#%% ###################################################
import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from joblib import Parallel, delayed
from scipy.optimize import minimize

from sharedgain.utils.nonlin_lib import NL_CONFIGS, fit_nl_models
from sharedgain.paths import pipeline_dir

resultdir   = pipeline_dir('03j_run_TF_FF_prediction','store')

#Datasets: name -> (file, factor converting respmat to spike counts or None for calcium, random units per session
#or None for all). For now a subset of D and of mouse V1 (A_2; runtime < 10 min); B (899) and E can be added.
#Calcium (deconvolved, not Poisson): least-squares fit only, and only the P-driven variance is compared (the
#predicted FF assumes Poisson counts).
datasets    = {'Macaque V1 (D)':       ('dataset_D_2_all',1,40),
               'Mouse V1 (Ca2+)':      ('dataset_A_2_V1only',None,50)}
rng         = np.random.default_rng(0)
nl_names    = [c[0] for c in NL_CONFIGS]
nq          = 10        #P quantile bins for the measured FF | P, as in 03c
eps         = 1e-3      #rate floor (spikes) for the Poisson likelihood
du          = 1e-4      #step for the numerical derivative f'(u)

#%% Functions
def zscore_rows(X):
    return (X - X.mean(1,keepdims=True)) / (X.std(1,keepdims=True) + 1e-12)

def tf_out(params,cfg,u):
    name,f,n_shape,_,_ = cfg
    nst = len(params) - 2 - n_shape
    return f(u,*params[nst+2:nst+2+n_shape]) if n_shape else f(u)

def predict(params,cfg,stim_ids,P,rmin,rrange):
    nst = len(params) - 2 - cfg[2]
    u   = params[:nst][stim_ids] + params[nst]*P + params[nst+1]
    return rmin + rrange*tf_out(params,cfg,u)

def fit_poisson(r,stim_ids,P,cfg,p0,rmin,rrange):
    """Poisson maximum likelihood fit of one TF family, initialised at the least-squares solution."""
    bounds  = [(None,None)]*(len(p0)-cfg[2]) + cfg[4]
    def nll(params):
        lam = np.maximum(predict(params,cfg,stim_ids,P,rmin,rrange),eps)
        return np.sum(lam - r*np.log(lam)) / len(r)
    opt = minimize(nll,p0,method='L-BFGS-B',bounds=bounds,options={'maxiter':3000})
    return (opt.x,opt.fun) if np.isfinite(opt.fun) else (p0,np.nan)

def measured_stats(r,P,stim_ids,nstim):
    """Per stimulus: mean, variance, pooled variance within P-decile bins, mean and variance of P."""
    out = []
    for k in range(nstim):
        i       = stim_ids==k
        rk,pk   = r[i],P[i]
        q       = np.argsort(np.argsort(pk))*nq//len(pk)
        vcond   = np.mean([rk[q==b].var(ddof=1) for b in range(nq)])
        out.append((rk.mean(),rk.var(ddof=1),vcond,pk.mean(),pk.var(ddof=1)))
    return np.array(out)

def fit_unit(r,stim_ids,P,poisson=True):
    """Poisson (spike counts) or least-squares (calcium) fits of all TF families (one unit), with measured and
    predicted variability per stimulus. loss: Poisson negative log-likelihood per trial, or 1 - R2."""
    nstim   = stim_ids.max()+1
    ms      = measured_stats(r,P,stim_ids,nstim)
    rmin    = r.min()
    rrange  = max(r.max()-rmin,1.0) if poisson else max(r.max()-rmin,1e-9)
    floor   = eps if poisson else -np.inf
    res_g   = fit_nl_models((r-rmin)/rrange,stim_ids,P)
    rows    = []
    pars    = {}
    for cfg in NL_CONFIGS:
        name = cfg[0]
        rg   = res_g[name]
        if rg['theta'] is None:
            continue
        p0          = np.concatenate([rg['theta'],[rg['gamma'],rg['b']],rg['nl_par']])
        if poisson:
            pp,loss = fit_poisson(r,stim_ids,P,cfg,p0,rmin,rrange)
        else:
            pp,loss = p0,1-rg['r2']
        pars[name]  = dict(params=pp,rmin=rmin,rrange=rrange,loss=loss)
        gamma,b     = pp[nstim],pp[nstim+1]
        lam         = np.maximum(predict(pp,cfg,stim_ids,P,rmin,rrange),floor)
        for k in range(nstim):
            i       = stim_ids==k
            lk      = lam[i]
            uk      = pp[k] + gamma*ms[k,3] + b
            fprime  = rrange*(tf_out(pp,cfg,uk+du)-tf_out(pp,cfg,uk-du))/(2*du)
            lam_k   = max(rmin + rrange*tf_out(pp,cfg,uk),floor)
            rows.append(dict(tf=name,stim=k,mean=ms[k,0],var=ms[k,1],var_condP=ms[k,2],varP=ms[k,4],
                             lam_mean=lk.mean(),lam_var=lk.var(),fprime=fprime,gamma=gamma,
                             var_lin=(fprime*gamma)**2*ms[k,4],
                             ff_pred=1+lk.var()/lk.mean() if poisson else np.nan,
                             ff_lin=1+(fprime*gamma)**2*ms[k,4]/lam_k if poisson else np.nan))
    return rows,pars

#%% Fit all units:
for dname,(fname,countfactor,nmax_units) in datasets.items():
    fpath = os.path.join(pipeline_dir('00a_create_datasets','store'),fname + '.npz')
    if not os.path.exists(fpath):
        print('%s: %s not found, skipped' % (dname,fpath))
        continue
    t0       = time.time()
    sessions = np.load(fpath,allow_pickle=True)['sessions']
    results  = []
    params   = []
    for ses in sessions:
        R           = ses.respmat.astype(float) if countfactor is None else np.round(ses.respmat.astype(float)*countfactor)
        N           = R.shape[0]
        Z           = zscore_rows(R)
        P_all       = (Z.sum(0,keepdims=True) - Z) / (N-1)
        ori         = ses.trialdata['Orientation'].to_numpy()
        stim_ids    = np.searchsorted(np.unique(ori),ori)
        idx         = np.arange(N) if nmax_units is None or nmax_units>=N else np.sort(rng.choice(N,nmax_units,replace=False))
        fits        = Parallel(n_jobs=-1)(delayed(fit_unit)(R[i],stim_ids,P_all[i],countfactor is not None)
                                          for i in tqdm(idx,desc='%s %s' % (dname,ses.session_id)))
        for i,(rows,pars) in zip(idx,fits):
            df                  = pd.DataFrame(rows)
            df['dataset']       = dname
            df['session_id']    = ses.session_id
            df['unit']          = '%s_%d' % (ses.session_id,i)
            df['pop_coupling']  = ses.celldata['pop_coupling'].iloc[i]
            df['gOSI']          = ses.celldata['gOSI'].iloc[i]
            results.append(df)
            for name,pr in pars.items():
                params.append(dict(dataset=dname,session_id=ses.session_id,unit='%s_%d' % (ses.session_id,i),tf=name,**pr))
    results = pd.concat(results).reset_index(drop=True)
    tag     = fname.replace('dataset_','')
    results.to_pickle(os.path.join(resultdir,'TF_FF_prediction_%s.pkl' % tag))
    pd.DataFrame(params).to_pickle(os.path.join(resultdir,'TF_params_%s.pkl' % tag))
    print('%s: saved %d units (%.0f s)' % (dname,results['unit'].nunique(),time.time()-t0))
