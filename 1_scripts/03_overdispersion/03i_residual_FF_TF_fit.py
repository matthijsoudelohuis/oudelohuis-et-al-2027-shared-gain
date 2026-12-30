"""
Residual variability after subtracting a fitted transfer function (analysis plan 5.2, item 2): a model-based
alternative to binning trials by the population rate P. Test on a subset of the data: one macaque V1 session
(dataset D, all units, Fano factor) and one mouse V1 session (dataset A_2, random subset of neurons, CV).

Per neuron, the trial-to-trial variability within a stimulus is measured around different predictions of the
response:
  stim      stimulus mean only (the unconditional FF / CV)
  binP      mean within P-decile bins, per stimulus (the conditional FF of 03c)
  linP      linear additive model theta_k + gamma*P + b (one gamma for all stimuli)
  <TF>      r = r_min + (r_max - r_min) * f(theta_k + gamma*P + b) for the TF families Softplus, Sigmoid and
            Exp (Poisson maximum likelihood for spike counts, least squares for calcium)
  linP_k    linear in P per stimulus (theta_k + gamma_k*P), a flexible reference
Variability = mean squared residual within a stimulus / stimulus mean (FF) or its square root / mean (CV),
averaged over stimuli. 2-fold cross-validated (odd/even trials per stimulus): predictions fitted on one half,
residuals measured on the other, so models with many parameters (10 bins x stimuli) have no in-sample advantage.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed
from scipy.optimize import minimize

from sharedgain.utils.nonlin_lib import NL_CONFIGS, fit_nl_models
from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('03i_residual_FF_TF_fit','out')
tf_names    = ['Softplus','Sigmoid','Exp']
tf_configs  = [c for c in NL_CONFIGS if c[0] in tf_names]
nq          = 10        #P quantile bins, as in 03c
eps         = 1e-3      #rate floor (spikes) for the Poisson likelihood
rng         = np.random.default_rng(0)

#Test subset: dataset -> (file, count factor or None for calcium, session index, max number of neurons)
subsets     = {'Macaque V1 (D)':  ('dataset_D_2_all',1,0,None),
               'Mouse V1 (Ca2+)': ('dataset_A_2_V1only',None,0,300)}

#%% Functions
def zscore_rows(X):
    return (X - X.mean(1,keepdims=True)) / (X.std(1,keepdims=True) + 1e-12)

def predict_tf(params,cfg,stim_ids,P,rmin,rrange):
    name,f,n_shape,_,_ = cfg
    nst = len(params) - 2 - n_shape
    u   = params[:nst][stim_ids] + params[nst]*P + params[nst+1]
    out = f(u,*params[nst+2:nst+2+n_shape]) if n_shape else f(u)
    return rmin + rrange*out

def fit_poisson(r,stim_ids,P,cfg,p0,rmin,rrange):
    """Poisson maximum likelihood fit of one TF family, initialised at the least-squares solution."""
    name,f,n_shape,_,bnds_shape = cfg
    bounds  = [(None,None)]*(len(p0)-n_shape) + bnds_shape
    def nll(params):
        lam = np.maximum(predict_tf(params,cfg,stim_ids,P,rmin,rrange),eps)
        return np.sum(lam - r*np.log(lam)) / len(r)
    opt = minimize(nll,p0,method='L-BFGS-B',bounds=bounds,options={'maxiter':3000})
    return opt.x if np.isfinite(opt.fun) else p0

def lstsq_predict(Xtr,ytr,Xte):
    w = np.linalg.lstsq(Xtr,ytr,rcond=None)[0]
    return Xte @ w

def predictions(r,stim_ids,P,tr,te,poisson):
    """Held-out predictions (trials te) of all models, fitted on trials tr. Returns dict name -> prediction."""
    nstim   = stim_ids.max()+1
    S       = (stim_ids[:,None]==np.arange(nstim)[None,:]).astype(float)
    pred    = {}
    m_stim  = np.array([r[tr][stim_ids[tr]==k].mean() for k in range(nstim)])
    pred['stim'] = m_stim[stim_ids[te]]
    #P-decile bins per stimulus, edges and bin means from the training trials:
    pb      = np.zeros(te.sum())
    for k in range(nstim):
        itr,ite = tr & (stim_ids==k), te & (stim_ids==k)
        edges   = np.quantile(P[itr],np.linspace(0,1,nq+1))[1:-1]
        btr,bte = np.searchsorted(edges,P[itr]), np.searchsorted(edges,P[ite])
        mb      = np.array([r[itr][btr==b].mean() if np.any(btr==b) else m_stim[k] for b in range(nq)])
        pb[(stim_ids[te]==k)] = mb[bte]
    pred['binP'] = pb
    X       = np.column_stack([S,P])
    pred['linP']   = lstsq_predict(X[tr],r[tr],X[te])
    Xk      = np.column_stack([S,S*P[:,None]])
    pred['linP_k'] = lstsq_predict(Xk[tr],r[tr],Xk[te])
    #transfer-function fits (least squares on normalised responses, Poisson refit for spike counts):
    rtr     = r[tr]
    rmin    = rtr.min()
    rrange  = max(rtr.max()-rmin,1.0) if poisson else max(rtr.max()-rmin,1e-9)
    res_g   = fit_nl_models((rtr-rmin)/rrange,stim_ids[tr],P[tr],configs=tf_configs)
    for cfg in tf_configs:
        rg = res_g[cfg[0]]
        if rg['theta'] is None:
            pred[cfg[0]] = np.full(te.sum(),np.nan); continue
        pp = np.concatenate([rg['theta'],[rg['gamma'],rg['b']],rg['nl_par']])
        if poisson:
            pp = fit_poisson(rtr,stim_ids[tr],P[tr],cfg,pp,rmin,rrange)
        pred[cfg[0]] = predict_tf(pp,cfg,stim_ids[te],P[te],rmin,rrange)
    return pred

def residual_variability(r,stim_ids,P,poisson):
    """2-fold cross-validated FF and CV of the residuals around each model's prediction (one neuron)."""
    nstim   = stim_ids.max()+1
    rank    = np.zeros(len(r),dtype=int)
    for k in range(nstim):
        idx = np.where(stim_ids==k)[0]
        rank[idx] = np.arange(len(idx))
    folds   = rank % 2
    msr     = {}            #mean squared residual per model, stimulus (summed over folds)
    for fold in [0,1]:
        tr,te   = folds!=fold, folds==fold
        pred    = predictions(r,stim_ids,P,tr,te,poisson)
        for name,p in pred.items():
            res2 = (r[te]-p)**2
            msr.setdefault(name,np.zeros(nstim))
            msr[name] += np.array([res2[stim_ids[te]==k].mean() for k in range(nstim)])/2
    mk      = np.array([r[stim_ids==k].mean() for k in range(nstim)])
    ok      = mk>0
    out     = {}
    for name,m in msr.items():
        out['ff_%s' % name] = np.mean(m[ok]/mk[ok])
        out['cv_%s' % name] = np.mean(np.sqrt(m[ok])/mk[ok])
    return out

#%% Compute for the test subsets:
import time
results = []
for dname,(fname,countfactor,ises,nmax) in subsets.items():
    t0      = time.time()
    ses     = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),fname + '.npz'),allow_pickle=True)['sessions'][ises]
    R       = ses.respmat.astype(float)
    if countfactor is not None:
        R   = np.round(R*countfactor)
    N       = R.shape[0]
    Z       = zscore_rows(R)
    P_all   = (Z.sum(0,keepdims=True) - Z) / (N-1)      #leave-one-out P from all other neurons, as in 03c
    ori     = ses.trialdata['Orientation'].to_numpy()
    stim_ids= np.searchsorted(np.unique(ori),ori)
    idx     = np.arange(N) if nmax is None or nmax>=N else np.sort(rng.choice(N,nmax,replace=False))
    out     = Parallel(n_jobs=-1)(delayed(residual_variability)(R[i],stim_ids,P_all[i],countfactor is not None) for i in idx)
    df      = pd.DataFrame(out)
    df['dataset']       = dname
    df['session_id']    = ses.session_id
    df['pop_coupling']  = ses.celldata['pop_coupling'].to_numpy()[idx]
    df['meanresp']      = R[idx].mean(1)
    results.append(df)
    print('%s, %s: %d of %d neurons, %d trials, %.0f s' % (dname,ses.session_id,len(idx),N,R.shape[1],time.time()-t0))
results = pd.concat(results).reset_index(drop=True)

#%% Summary: median variability per model, and reduction relative to the stimulus-only model, per coupling tercile
models  = ['stim','binP','linP'] + tf_names + ['linP_k']
metric  = {'Macaque V1 (D)':'ff','Mouse V1 (Ca2+)':'cv'}
for dname,df in results.groupby('dataset'):
    m       = metric[dname]
    df      = df.copy()
    df['tercile'] = pd.qcut(df['pop_coupling'],3,labels=['low','mid','high'])
    print('\n%s (%s, cross-validated, n = %d):' % (dname,m.upper(),len(df)))
    print('%-9s %7s %8s %8s %8s %8s %12s' % ('model','median','red.all','red.low','red.mid','red.high','<binP (frac)'))
    for mod in models:
        red     = 1 - df['%s_%s' % (m,mod)]/df['%s_stim' % m]
        rt      = red.groupby(df['tercile'],observed=True).median()
        better  = np.mean(df['%s_%s' % (m,mod)] < df['%s_binP' % m])
        print('%-9s %7.3f %7.1f%% %7.1f%% %7.1f%% %7.1f%% %12.2f' % (mod,df['%s_%s' % (m,mod)].median(),100*red.median(),
              100*rt['low'],100*rt['mid'],100*rt['high'],better))

#%% Figure: reduction relative to the stimulus-only model per model, median per coupling tercile
fig,axes = plt.subplots(1,2,figsize=panel_figsize(2,1))
for ax,(dname,df) in zip(axes,results.groupby('dataset',sort=False)):
    m       = metric[dname]
    terc    = pd.qcut(df['pop_coupling'],3,labels=['low','mid','high'])
    for it,t in enumerate(['low','mid','high']):
        sel = terc==t
        y   = [100*np.median(1 - df.loc[sel,'%s_%s' % (m,mod)]/df.loc[sel,'%s_stim' % m]) for mod in models[1:]]
        ax.plot(np.arange(len(y)),y,'o-',ms=3,lw=1,color=sns.color_palette('colorblind')[[9,7,3][it]],label='%s PC' % t.capitalize())
    ax.axhline(0,color='k',lw=0.5,ls=':')
    ax.set_xticks(np.arange(len(models)-1))
    ax.set_xticklabels(['bin P','lin P'] + tf_names + ['lin P$_k$'],rotation=45,ha='right',fontsize=6)
    ax.set_ylabel('%s reduction (%%, held-out)' % m.upper())
    ax.set_title(dname,fontsize=7)
    sns.despine(ax=ax,top=True,right=True,offset=3)
axes[1].legend(frameon=False,fontsize=6,loc='lower right')
plt.tight_layout()
my_savefig(fig,figdir,'ResidualVariability_models_testsubset')
