"""
Does conditioning on the population rate remove overdispersion (analysis plan 5.2)? Computation for 03d,
per neuron in mouse V1 (calcium) and spiking datasets (B, D, E): Fano factor within P-quantile bins per
stimulus (and per P decile), with a shuffled-P control and P estimated from increasing numbers of neurons,
and the (quasi-)Poisson GLM dispersion after regressing out stimulus, P, slow drift and further shared
dimensions of the rest of the population.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from joblib import Parallel, delayed
from sklearn.linear_model import PoissonRegressor

from sharedgain.paths import pipeline_dir

resultdir = pipeline_dir('03c_run_overdispersion_conditional','store')

#%% Datasets: name -> (file, factor converting respmat to spike counts, None for calcium data)
datasets = {'Mouse V1 (Ca2+)':      ('dataset_A_2_V1only',None),
            'Macaque V1/V2 (B)':    ('dataset_B_2_all',899),
            'Macaque V1 (D)':       ('dataset_D_2_all',1),
            'Mouse Neuropixels (E)':('dataset_E_1_exampleses',1)}

nq          = 10                                #number of P quantile bins (>= 10 trials per bin in all datasets)
popsizes    = np.array([5,10,20,40,80,160,320,640])   #number of neurons used to estimate P (plus all)
nshared     = 5                                 #number of shared dimensions (PCs of the other half) in the GLM
rng         = np.random.default_rng(0)

def load_dataset(fname,countfactor):
    sessions = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),fname + '.npz'),allow_pickle=True)['sessions']
    if countfactor is not None:
        for ses in sessions:
            ses.respmat = np.round(ses.respmat*countfactor)
    return sessions

#%% Functions
def zscore_rows(X):
    return (X - X.mean(1,keepdims=True)) / (X.std(1,keepdims=True) + 1e-12)

def binned_fano(R,P,stim_ids,nq=nq):
    """Per neuron: Fano factor within quantile bins of its own P row, per stimulus. R, P: neurons x trials.
    Returns the conditional Fano factor (pooled within-bin variance / mean, averaged over stimuli), the
    Fano factor per P bin (neurons x nq, averaged over stimuli) and the conditional CV (sqrt of the pooled
    within-bin variance / mean, averaged over stimuli; for calcium data, where the Fano factor has units)."""
    N           = R.shape[0]
    ff_cond     = np.zeros(N)
    cv_cond     = np.zeros(N)
    ff_bin      = np.zeros((N,nq))
    nvalid      = np.zeros(N)
    nvalid_bin  = np.zeros((N,nq))
    for k in np.unique(stim_ids):
        idx     = stim_ids==k
        Rk,Pk   = R[:,idx],P[:,idx]
        T       = Rk.shape[1]
        q       = np.argsort(np.argsort(Pk,axis=1),axis=1)*nq//T
        m_b     = np.stack([np.sum(Rk*(q==b),1)/np.sum(q==b,1) for b in range(nq)],1)
        v_b     = np.stack([np.sum((Rk-m_b[:,[b]])**2*(q==b),1)/(np.sum(q==b,1)-1) for b in range(nq)],1)
        mk      = Rk.mean(1)
        ok      = mk>0
        ff_cond[ok]     += v_b[ok].mean(1)/mk[ok]
        cv_cond[ok]     += np.sqrt(v_b[ok].mean(1))/mk[ok]
        nvalid[ok]      += 1
        okb             = m_b>0
        ff_bin[okb]     += (v_b/np.where(okb,m_b,1))[okb]
        nvalid_bin[okb] += 1
    with np.errstate(invalid='ignore',divide='ignore'):
        return ff_cond/nvalid, ff_bin/nvalid_bin, cv_cond/nvalid

def loo_poprate(Z,n,rng):
    """P per neuron from n random other neurons (z-scored mean); n=None: all other neurons."""
    N = Z.shape[0]
    if n is None or n>=N-1:
        return (Z.sum(0,keepdims=True) - Z) / (N-1)
    M = np.zeros((N,N))
    for i in range(N):
        M[i,rng.choice(np.delete(np.arange(N),i),n,replace=False)] = 1/n
    return M @ Z

def glm_dispersion(y,X):
    """Pearson dispersion of a (quasi-)Poisson GLM with log link; X without intercept column."""
    glm = PoissonRegressor(alpha=1e-6,max_iter=500).fit(X,y)
    mu  = glm.predict(X)
    return np.sum((y-mu)**2/mu)/(len(y)-X.shape[1]-1)

def glm_neuron(y,Xstim,P,drift,S):
    """Dispersion for: stimulus only, + P, + P + drift, + P + drift + shared dimensions S."""
    return [glm_dispersion(y,Xstim),
            glm_dispersion(y,np.column_stack([Xstim,P])),
            glm_dispersion(y,np.column_stack([Xstim,P,drift])),
            glm_dispersion(y,np.column_stack([Xstim,P,drift,S]))]

#%% Compute per dataset and session:
for dname,(fname,countfactor) in datasets.items():
    sessions = load_dataset(fname,countfactor)
    results  = []
    ff_bins  = []
    for ses in tqdm(sessions,desc=dname):
        R           = ses.respmat.astype(float)
        N,K         = R.shape
        ori         = ses.trialdata['Orientation'].to_numpy()
        oris        = np.unique(ori)
        stim_ids    = np.searchsorted(oris,ori)
        Z           = zscore_rows(R)

        #unconditional Fano factor (mean over stimuli):
        mu          = np.stack([R[:,stim_ids==k].mean(1) for k in range(len(oris))],1)
        va          = np.stack([R[:,stim_ids==k].var(1,ddof=1) for k in range(len(oris))],1)
        with np.errstate(invalid='ignore',divide='ignore'):
            fano    = np.nanmean(np.where(mu>0,va/mu,np.nan),1)
            cv      = np.nanmean(np.where(mu>0,np.sqrt(va)/mu,np.nan),1)

        #conditional Fano factor on P (all other neurons), on shuffled P and on P from n neurons:
        P_all           = loo_poprate(Z,None,rng)
        fano_cond,ffb,cv_cond = binned_fano(R,P_all,stim_ids)
        P_shuf          = P_all.copy()
        for k in range(len(oris)):  #shuffle trials within stimulus
            idx = np.where(stim_ids==k)[0]
            P_shuf[:,idx] = P_all[:,rng.permutation(idx)]
        fano_shuf,_,cv_shuf = binned_fano(R,P_shuf,stim_ids)
        fano_n          = {}
        for n in popsizes[popsizes<N-1]:
            fano_n[n],_,_ = binned_fano(R,loo_poprate(Z,n,rng),stim_ids)

        #GLM dispersion. Shared dimensions: top PCs of the stimulus-residual activity of the other half of
        #the neurons (random split), so a neuron's own activity never enters its regressors.
        Xstim       = (stim_ids[:,None]==np.arange(1,len(oris))[None,:]).astype(float)  #dummies, intercept in GLM
        tt          = np.linspace(-1,1,K)
        if np.all(np.diff(stim_ids)>=0):    #trials stored per stimulus (dataset D): time = repeat number within the stimulus
            tt          = np.concatenate([np.linspace(-1,1,n) for n in np.bincount(stim_ids)])
        drift       = np.column_stack([tt,tt**2,tt**3])
        Zres        = Z - np.stack([Z[:,stim_ids==k].mean(1) for k in range(len(oris))],1)[:,stim_ids]
        half        = rng.permutation(N) < N//2
        S_half      = {}
        for h in [True,False]:
            U,s,Vt      = np.linalg.svd(Zres[half!=h],full_matrices=False)
            S_half[h]   = (Vt[:nshared].T*s[:nshared]) / np.sqrt(K)
        Y           = R / R.mean(1,keepdims=True) if countfactor is None else R  #quasi-Poisson for calcium
        disp        = Parallel(n_jobs=-1)(delayed(glm_neuron)(Y[i],Xstim,P_all[i],drift,S_half[half[i]]) for i in range(N))
        disp        = np.array(disp)

        df = pd.DataFrame({'dataset':dname,'session_id':ses.session_id,'neuron':np.arange(N),
                           'pop_coupling':ses.celldata['pop_coupling'].to_numpy(),
                           'maxresp':np.nanmax(mu,1),'fano':fano,'fano_cond':fano_cond,'fano_shuf':fano_shuf,
                           'cv':cv,'cv_cond':cv_cond,'cv_shuf':cv_shuf,
                           'disp_stim':disp[:,0],'disp_P':disp[:,1],'disp_P_drift':disp[:,2],'disp_P_drift_shared':disp[:,3],
                           'N_session':N})
        for n,v in fano_n.items():
            df['fano_cond_n%d' % n] = v
        results.append(df)
        ff_bins.append(ffb)

    results = pd.concat(results).reset_index(drop=True)
    tag     = fname.replace('dataset_','')
    results.to_pickle(os.path.join(resultdir,'conditional_fano_%s.pkl' % tag))
    np.save(os.path.join(resultdir,'fano_per_Pbin_%s.npy' % tag),np.concatenate(ff_bins))
    print('%s: saved %d neurons' % (dname,len(results)))
