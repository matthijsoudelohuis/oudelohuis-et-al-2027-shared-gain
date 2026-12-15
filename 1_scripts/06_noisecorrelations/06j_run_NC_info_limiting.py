"""
Information-limiting correlations (analysis plan 6.5), computation for 06k: per session and pair of
neighbouring directions, bias-corrected linear Fisher information vs population size for original,
trial-shuffled and gain-removed responses, variance along the signal direction f' relative to
uncorrelated (differential correlations), the gain share of it, alignment of the gain axis with f',
and preferred orientations / |f'| per stimulus (translation invariance).
"""

#%% ###################################################
import os
import numpy as np
from tqdm import tqdm
from scipy.stats import zscore

from sharedgain.paths import pipeline_dir

resultdir = pipeline_dir('06j_run_NC_info_limiting','store')

#%% Load dataset A (grating sessions, V1 neurons only):
data        = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_2_V1only.npz'),allow_pickle=True)
sessions    = data['sessions']
nSessions   = len(sessions)
rng         = np.random.default_rng(0)

#%% Functions
def remove_gain(X,P):
    """Residuals of each neuron (rows of X; trials of one stimulus in columns) after regressing out the
    population rate P (per stimulus, with intercept). Returns residuals and regression weights."""
    Pc      = P - P.mean()
    beta    = (X - X.mean(axis=1,keepdims=True)) @ Pc / (Pc @ Pc)
    return X - np.outer(beta,Pc), beta

def shuffle_trials(X):
    """Shuffle trials independently per neuron (removes noise correlations, keeps single-neuron statistics)."""
    return np.stack([rng.permutation(x) for x in X],axis=0)

def fisher_bc(X1,X2,ds):
    """Bias-corrected linear Fisher information between two stimuli (Kanitscheider et al. 2015).
    X1, X2: neurons x trials (equal trial numbers), ds: stimulus difference."""
    N,T     = X1.shape
    fprime  = (X2.mean(axis=1) - X1.mean(axis=1)) / ds
    Sigma   = 0.5*(np.cov(X1) + np.cov(X2))
    I       = fprime @ np.linalg.solve(Sigma,fprime)
    return I*(2*T-N-3)/(2*T-2) - 2*N/(T*ds**2)

#%% Per session and pair of neighbouring directions:
ds              = 22.5  #deg, difference between neighbouring directions
popsizes        = np.array([10,20,50,100,200,300,400])  #bias-corrected FI requires N < 2T-3
nreps           = 20
versions        = ['Original','Shuffled','Gain removed']
FI              = np.full((nSessions,len(versions),len(popsizes)),np.nan) #averaged over stimulus pairs
diffcorr        = np.full((nSessions,2),np.nan)     #variance along f' relative to uncorrelated: original, gain removed
gainshare       = np.full(nSessions,np.nan)         #fraction of variance along f' carried by the gain component
gain_fprime_cos = []                                #|cosine| between gain axis and f', all stimulus pairs
prefori_all     = []
absfprime_stim  = np.full((nSessions,16),np.nan)    #mean |f'| per stimulus pair

for ises,ses in enumerate(tqdm(sessions,desc='Information-limiting correlations')):
    oris        = np.sort(ses.trialdata['Orientation'].unique())
    trial_ori   = ses.trialdata['Orientation'].to_numpy()
    R           = ses.respmat
    N           = R.shape[0]
    P           = np.nanmean(zscore(R,axis=1),axis=0)   #population rate
    ntrials     = np.min([np.sum(trial_ori==o) for o in oris])
    resp_meanori = np.stack([R[:,trial_ori==o].mean(axis=1) for o in oris],axis=1)
    prefori_all.append(np.mod(oris[np.argmax(resp_meanori,axis=1)],180))

    FI_stim     = np.full((len(oris),len(versions),len(popsizes)),np.nan)
    dc_stim     = np.full((len(oris),2),np.nan)
    gs_stim     = np.full(len(oris),np.nan)
    for k in range(len(oris)):
        k2          = (k+1) % len(oris)
        t1,t2       = np.where(trial_ori==oris[k])[0][:ntrials],np.where(trial_ori==oris[k2])[0][:ntrials]
        X1g,beta1   = remove_gain(R[:,t1],P[t1])
        X2g,beta2   = remove_gain(R[:,t2],P[t2])
        X           = {'Original':      (R[:,t1],R[:,t2]),
                       'Shuffled':      (shuffle_trials(R[:,t1]),shuffle_trials(R[:,t2])),
                       'Gain removed':  (X1g,X2g)}

        #Signal direction and noise covariance (full population):
        fprime      = (R[:,t2].mean(axis=1) - R[:,t1].mean(axis=1)) / ds
        fhat        = fprime / np.linalg.norm(fprime)
        absfprime_stim[ises,k] = np.mean(np.abs(fprime))
        Sigma       = 0.5*(np.cov(R[:,t1]) + np.cov(R[:,t2]))
        Sigma_g     = 0.5*(np.cov(X1g) + np.cov(X2g))
        beta        = 0.5*(beta1+beta2)
        Sigma_P     = np.outer(beta,beta) * 0.5*(np.var(P[t1]) + np.var(P[t2])) #gain component of the covariance
        v_full      = fhat @ Sigma @ fhat
        v_uncorr    = np.sum(fhat**2 * np.diag(Sigma))  #same projection without correlations
        dc_stim[k]  = [v_full/v_uncorr, (fhat @ Sigma_g @ fhat)/v_uncorr]
        gs_stim[k]  = (fhat @ Sigma_P @ fhat) / v_full
        gain_fprime_cos.append(np.abs(beta @ fhat) / np.linalg.norm(beta))

        #Fisher information vs population size (random subsets of neurons):
        for ip,n in enumerate(popsizes):
            if n >= min(N,2*ntrials-3):
                continue
            vals = np.zeros((len(versions),nreps))
            for irep in range(nreps):
                idx = rng.choice(N,n,replace=False)
                for iv,v in enumerate(versions):
                    vals[iv,irep] = fisher_bc(X[v][0][idx],X[v][1][idx],ds)
            FI_stim[k,:,ip] = vals.mean(axis=1)

    FI[ises]        = np.nanmean(FI_stim,axis=0)
    diffcorr[ises]  = np.nanmean(dc_stim,axis=0)
    gainshare[ises] = np.nanmean(gs_stim)

gain_fprime_cos = np.array(gain_fprime_cos)
prefori_all     = np.concatenate(prefori_all)

#%% Save:
np.savez(os.path.join(resultdir,'info_limiting.npz'),FI=FI,diffcorr=diffcorr,gainshare=gainshare,
         gain_fprime_cos=gain_fprime_cos,prefori_all=prefori_all,absfprime_stim=absfprime_stim,
         popsizes=popsizes,versions=versions,ds=ds,nreps=nreps,
         session_ids=np.array([ses.session_id for ses in sessions]))
