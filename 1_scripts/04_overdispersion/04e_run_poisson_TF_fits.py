"""
Poisson-likelihood variant of the transfer-function fit (analysis plan 5.4), computation for 04f. For each
neuron in the spiking datasets (B, D, E): r ~ Poisson(lambda), lambda = r_min + (r_max-r_min)*f(theta_k +
gamma*P + b) for each TF family of nonlin_lib.NL_CONFIGS, fitted by least squares (as in the Gaussian fits,
fit_nl_models) and by Poisson maximum likelihood, 2-fold cross-validated (odd/even trials per stimulus);
held-out Poisson deviance and R2, relative to a stimulus-only model.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from joblib import Parallel, delayed
from scipy.optimize import minimize

from sharedgain.utils.nonlin_lib import NL_CONFIGS, fit_nl_models
from sharedgain.paths import pipeline_dir

resultdir = pipeline_dir('04e_run_poisson_TF_fits','store')

datasets = {'Macaque V1/V2 (B)':    ('dataset_B_2_all',899),
            'Macaque V1 (D)':       ('dataset_D_2_all',1),
            'Mouse Neuropixels (E)':('dataset_E_1_exampleses',1)}
nl_names = [c[0] for c in NL_CONFIGS]
eps      = 1e-3     #rate floor (spikes) for the Poisson likelihood

def load_dataset(fname,countfactor):
    sessions = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),fname + '.npz'),allow_pickle=True)['sessions']
    for ses in sessions:
        ses.respmat = np.round(ses.respmat*countfactor)
    return sessions

#%% Functions
def poisson_deviance(r,lam):
    lam = np.maximum(lam,eps)
    with np.errstate(divide='ignore',invalid='ignore'):
        t = np.where(r>0,r*np.log(r/lam),0.0)
    return 2*np.sum(t-(r-lam))

def predict(params,cfg,stim_ids,P,rmin,rrange):
    name,f,n_shape,_,_ = cfg
    nst = len(params) - 2 - n_shape
    u   = params[:nst][stim_ids] + params[nst]*P + params[nst+1]
    out = f(u,*params[nst+2:nst+2+n_shape]) if n_shape else f(u)
    return rmin + rrange*out

def fit_poisson(r,stim_ids,P,cfg,p0,rmin,rrange):
    """Poisson maximum likelihood fit of one TF family, initialised at the least-squares solution."""
    name,f,n_shape,_,bnds_shape = cfg
    nst     = len(p0) - 2 - n_shape
    bounds  = [(None,None)]*(nst+2) + bnds_shape
    def nll(params):
        lam = np.maximum(predict(params,cfg,stim_ids,P,rmin,rrange),eps)
        return np.sum(lam - r*np.log(lam)) / len(r)
    opt = minimize(nll,p0,method='L-BFGS-B',bounds=bounds,options={'maxiter':3000})
    return opt.x if np.isfinite(opt.fun) else p0

def fit_neuron(r,stim_ids,P):
    """2-fold cross-validated Gaussian (least squares) and Poisson fits for all TF families (one neuron).
    Returns held-out Poisson deviance and SSE per family and fit type, and for the stimulus-only model."""
    nstim   = stim_ids.max()+1
    rank    = np.zeros(len(r),dtype=int)
    for k in range(nstim):
        idx = np.where(stim_ids==k)[0]
        rank[idx] = np.arange(len(idx))
    folds   = rank % 2
    out     = {'dev_stim':0.0,'sse_stim':0.0,'dev_null':0.0,'sse_null':0.0}
    for name in nl_names:
        for fit in ['gauss','poisson']:
            out['dev_%s_%s' % (fit,name)] = 0.0
            out['sse_%s_%s' % (fit,name)] = 0.0
    out['gamma_poisson_Exp'] = []
    for fold in [0,1]:
        tr,te   = folds!=fold, folds==fold
        rtr     = r[tr]
        rmin,rmax = rtr.min(),rtr.max()
        rrange  = max(rmax-rmin,1.0)
        #stimulus-only and null models:
        m_stim  = np.array([rtr[stim_ids[tr]==k].mean() for k in range(nstim)])
        out['dev_stim'] += poisson_deviance(r[te],m_stim[stim_ids[te]])
        out['sse_stim'] += np.sum((r[te]-m_stim[stim_ids[te]])**2)
        out['dev_null'] += poisson_deviance(r[te],np.full(te.sum(),rtr.mean()))
        out['sse_null'] += np.sum((r[te]-rtr.mean())**2)
        #least-squares fits on normalised responses (as fit_nl_models), then Poisson refit:
        res_g   = fit_nl_models((rtr-rmin)/rrange,stim_ids[tr],P[tr])
        for cfg in NL_CONFIGS:
            name = cfg[0]
            rg   = res_g[name]
            if rg['theta'] is None:
                for fit in ['gauss','poisson']:
                    out['dev_%s_%s' % (fit,name)] = np.nan
                continue
            p_g  = np.concatenate([rg['theta'],[rg['gamma'],rg['b']],rg['nl_par']])
            p_p  = fit_poisson(rtr,stim_ids[tr],P[tr],cfg,p_g,rmin,rrange)
            for fit,pp in [('gauss',p_g),('poisson',p_p)]:
                lam = predict(pp,cfg,stim_ids[te],P[te],rmin,rrange)
                out['dev_%s_%s' % (fit,name)] += poisson_deviance(r[te],lam)
                out['sse_%s_%s' % (fit,name)] += np.sum((r[te]-lam)**2)
            if name=='Exp':
                out['gamma_poisson_Exp'].append(p_p[nstim])
    out['gamma_poisson_Exp'] = np.mean(out['gamma_poisson_Exp'])
    return out

#%% Fit all neurons:
for dname,(fname,countfactor) in datasets.items():
    sessions = load_dataset(fname,countfactor)
    results  = []
    for ses in sessions:
        ori         = ses.trialdata['Orientation'].to_numpy()
        stim_ids    = np.searchsorted(np.unique(ori),ori)
        N           = ses.respmat.shape[0]
        fits        = Parallel(n_jobs=-1)(delayed(fit_neuron)(ses.respmat[i].astype(float),stim_ids,ses.popratemat[i])
                                          for i in tqdm(range(N),desc='%s %s' % (dname,ses.session_id)))
        df          = pd.DataFrame(fits)
        df['dataset']       = dname
        df['session_id']    = ses.session_id
        df['pop_coupling']  = ses.celldata['pop_coupling'].to_numpy()
        df['meanresp']      = ses.respmat.mean(1)
        results.append(df)
    results = pd.concat(results).reset_index(drop=True)
    results.to_pickle(os.path.join(resultdir,'poisson_TF_fits_%s.pkl' % fname.replace('dataset_','')))
    print('%s: saved %d neurons' % (dname,len(results)))
