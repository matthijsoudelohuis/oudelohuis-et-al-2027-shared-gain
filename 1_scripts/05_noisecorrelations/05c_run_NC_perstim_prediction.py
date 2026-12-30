"""
Long-running computation for the per-stimulus noise-correlation prediction (analysis plan 6.2-6.3):
two-fold cross-validated transfer-function fits r = f(theta_k + gamma*P + b) for every TF family in NL_CONFIGS,
per V1 neuron and grating session. Trials are split in two random halves within each orientation. Everything a
prediction needs (gamma, TF derivative at each orientation, mean response, s.d., Var(P)) is estimated on one half
(train), so that 05d can test it against the noise correlations of the other half (test), and vice versa.
Saves one small .npz per session to 2_pipeline/05c_run_NC_perstim_prediction/store (fits and trial folds; the
noise correlations themselves are fast and are computed in 05d). PM neurons of the same sessions (dataset A_3) are fitted
in the same way, with the same trial halves, for the prediction across areas (07i): files TFfits_cv_PM_<session>.npz.
Macaque V1 (spike counts; datasets D and B) for the same test in 08d: files TFfits_cv_D_<session>.npz, TFfits_cv_B_<session>.npz.
"""

#%% ###################################################
import os
import time
import numpy as np
from scipy.optimize import minimize
from scipy.stats import zscore
from joblib import Parallel, delayed

from sharedgain.utils.nonlin_lib import NL_CONFIGS
from sharedgain.paths import pipeline_dir

resultdir = pipeline_dir('05c_run_NC_perstim_prediction','store')

#%% Parameters:
datasets    = [('dataset_A_2_V1only','V1','TFfits_cv_%s.npz'),     #dataset, area, output file
               ('dataset_A_3_all','PM','TFfits_cv_PM_%s.npz'),
               ('dataset_D_2_all','V1','TFfits_cv_D_%s.npz'),
               ('dataset_B_2_all','V1','TFfits_cv_B_%s.npz')]
nfolds      = 2
seed        = 0     #seed of the trial split
n_jobs      = 4     #parallel TF fits over neurons (half of the cores; the run is resumable)
overwrite   = False #False: skip sessions that are already in the store (resume an interrupted run)

nl_names    = [c[0] for c in NL_CONFIGS]
max_shape   = max(c[2] for c in NL_CONFIGS) #max number of TF shape parameters

#%% Derivatives of the NL_CONFIGS functions with respect to the input u and the shape parameter. Analytic, for a
# fast fit; checked below against numerical derivatives of the NL_CONFIGS functions, so they cannot diverge from them.
def sig(x):
    return 1/(1+np.exp(-np.clip(x,-500,500)))

def d_linear(u):
    return np.ones_like(u), None
def d_relu(u):
    return (u>0).astype(float), None
def d_softplus(u,beta):
    b       = np.abs(beta)+1e-4
    s       = sig(b*u)
    return s, np.where(b*u>30,0,(u*s - np.logaddexp(0,b*u)/b)/b)
def d_exp(u):
    return np.where(u>0,np.exp(np.minimum(u,10)),0)*(u<10), None
def d_powerlaw(u,p):
    p       = np.abs(p)+1e-4
    up      = np.maximum(u,1e-12)
    r       = up**p
    return np.where(u>0,p*r/up,0), np.where(u>0,r*np.log(up),0)
def d_sigmoid(u,a):
    s       = sig(5*u)
    return 5*np.abs(a)*s*(1-s), s
DERIVS = {'Linear':d_linear,'ReLU':d_relu,'Softplus':d_softplus,'Exp':d_exp,'Power-law (p=2)':d_powerlaw,'Sigmoid':d_sigmoid}

u_test,h = np.linspace(-2.03,2.01,200),1e-6
for name,f,n_shape,p0,_ in NL_CONFIGS:
    for sh in ([[]] if n_shape==0 else [[p0[0]],[0.6*p0[0]]]):
        du,ds = DERIVS[name](u_test,*sh)
        assert np.allclose(du,(f(u_test+h,*sh)-f(u_test-h,*sh))/(2*h),atol=1e-3), 'df/du wrong: %s' % name
        if n_shape:
            assert np.allclose(ds,(f(u_test,sh[0]+h)-f(u_test,sh[0]-h))/(2*h),atol=1e-3), 'df/dshape wrong: %s' % name

#%% Fit of one neuron:
def fit_tf(resp,sid,P,S,name,f,p0_shape,bnds_shape,p_ls,m_k):
    """Least-squares fit of r = f(v_k + gamma*P), v_k = theta_k + b (only the sum is identifiable).
    Returns v_k, gamma, shape, mse. The sigmoid has local minima in its amplitude, so it is started from the
    linear solution and from the inverse of the TF at two amplitudes; the best training fit is kept."""
    n,dfun      = len(resp),DERIVS[name]
    def loss(q):
        u       = q[:S][sid] + q[S]*P
        e       = f(u,*q[S+1:]) - resp
        du,ds   = dfun(u,*q[S+1:])
        g       = 2*e*du/n
        grad    = np.concatenate([np.bincount(sid,g,minlength=S),[g@P],[] if ds is None else [2*(e@ds)/n]])
        return e@e/n,grad
    starts      = [np.concatenate([p_ls,p0_shape])]
    if name=='Sigmoid':
        gm      = p_ls[S]
        for a in [max(1.5*m_k.max(),0.05),50.0]:
            y   = np.clip(m_k/a,1e-5,0.95)
            v   = np.log(y/(1-y))/5
            dv  = np.mean(5*a*y*(1-y))
            starts.append(np.concatenate([v,[np.clip(gm/max(dv,1e-3),-1,1)],[a]]))
    best        = None
    for x0 in starts:
        opt     = minimize(loss,x0,jac=True,method='L-BFGS-B',bounds=[(None,None)]*(S+1)+bnds_shape,
                           options={'maxiter':1000,'ftol':1e-10,'gtol':1e-7})
        if best is None or opt.fun<best.fun:
            best = opt
    return best.x[:S],best.x[S],best.x[S+1:],best.fun

def fit_neuron(resp,stim_ids,P,fold,S):
    """All TF families and folds for one neuron. Fold f is the training half with index f; r2_test is on the rest."""
    nNL         = len(NL_CONFIGS)
    out         = dict(r2_train=np.full((nfolds,nNL),np.nan),r2_test=np.full((nfolds,nNL),np.nan),
                       gamma=np.full((nfolds,nNL),np.nan),nlpar=np.full((nfolds,nNL,max_shape),np.nan),
                       v=np.full((nfolds,nNL,S),np.nan),fprime=np.full((nfolds,nNL,S),np.nan))
    for fo in range(nfolds):
        tr,te   = fold==fo,fold!=fo
        r,s,p   = resp[tr],stim_ids[tr],P[tr]
        cnt     = np.bincount(s,minlength=S)
        m_k,P_k = np.bincount(s,r,minlength=S)/cnt,np.bincount(s,p,minlength=S)/cnt
        pc      = p-P_k[s]
        g_ls    = (pc@r)/(pc@pc)                            #least-squares solution of the linear model
        p_ls    = np.append(m_k-g_ls*P_k,g_ls)
        for inl,(name,f,n_shape,p0,bnds) in enumerate(NL_CONFIGS):
            if name=='Linear':
                v,g,sh  = p_ls[:S],g_ls,[]
                mse     = np.mean((r-v[s]-g*p)**2)
            else:
                v,g,sh,mse = fit_tf(r,s,p,S,name,f,p0,bnds,p_ls,m_k)
            pred_te     = f(v[stim_ids[te]]+g*P[te],*sh)
            out['r2_train'][fo,inl]     = 1-mse/r.var()
            out['r2_test'][fo,inl]      = 1-np.mean((resp[te]-pred_te)**2)/resp[te].var()
            out['gamma'][fo,inl]        = g
            out['nlpar'][fo,inl,:n_shape] = sh
            out['v'][fo,inl]            = v
            out['fprime'][fo,inl]       = DERIVS[name](v+g*P_k,*sh)[0]  #at the mean input per orientation
    return out

#%% Load dataset A (grating sessions) and fit per session:
if __name__ == '__main__':
    for dataset_name,area,filename in datasets:
        data        = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),dataset_name + '.npz'),allow_pickle=True)
        sessions    = data['sessions']
        for ises,ses in enumerate(sessions):
            outfile     = os.path.join(resultdir,filename % ses.session_id)
            if os.path.exists(outfile) and not overwrite:
                print('%s exists, skipped' % outfile); continue
            t0          = time.time()
            inarea      = ses.celldata['roi_name'].to_numpy()==area
            respmat     = ses.respmat[inarea]
            N,K         = respmat.shape
            oris        = np.sort(ses.trialdata['Orientation'].unique())
            S           = len(oris)
            stim_ids    = np.searchsorted(oris,ses.trialdata['Orientation'].to_numpy())

            #Random split in halves within each orientation:
            rng         = np.random.default_rng(seed)
            fold        = np.empty(K,dtype=int)
            for k in range(S):
                idx         = rng.permutation(np.where(stim_ids==k)[0])
                fold[idx]   = np.arange(len(idx)) % nfolds

            #Population rate P_-i (z-scored activity of nearby neurons within 500 um, excluding neuron i; computed at
            # dataset creation, same definition as 02a). Fall back to all other neurons if missing:
            resp_z      = zscore(respmat,axis=1)
            poprate     = np.array(ses.popratemat,dtype=float)[inarea]
            missing     = np.any(np.isnan(poprate),axis=1)
            if np.any(missing):
                poprate[missing] = ((np.nansum(resp_z,axis=0)[None,:] - resp_z)/(N-1))[missing]

            #Responses min-max normalised to [0,1] per neuron before fitting:
            rmin,rmax   = respmat.min(axis=1,keepdims=True),respmat.max(axis=1,keepdims=True)
            resp_norm   = ((respmat-rmin)/np.where(rmax>rmin,rmax-rmin,1)).astype(float)

            fits        = Parallel(n_jobs=n_jobs,batch_size=8)(delayed(fit_neuron)(resp_norm[i],stim_ids,poprate[i],fold,S) for i in range(N))
            stack       = {key:np.stack([f[key] for f in fits]) for key in fits[0]}   #neurons first, then fold x TF (x S)

            cell_id     = ses.celldata['cell_id'].to_numpy().astype(str) if 'cell_id' in ses.celldata else np.arange(len(inarea)).astype(str)  #macaque: row number
            np.savez_compressed(outfile,fold=fold,oris=oris,nl_names=np.array(nl_names),
                                cell_id=cell_id[inarea],missing_poprate=missing,
                                **{'tf_'+key:val for key,val in stack.items()})
            print('%s, session %d/%d %s: %d neurons, %d trials, %.0f s, median test R2 %s' % (area,ises+1,len(sessions),ses.session_id,N,K,
                  time.time()-t0,np.round(np.median(stack['r2_test'],axis=(0,1)),4)),flush=True)
