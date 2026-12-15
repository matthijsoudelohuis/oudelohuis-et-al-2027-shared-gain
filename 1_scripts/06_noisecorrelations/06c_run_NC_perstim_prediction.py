"""
Long-running computation for the per-stimulus noise-correlation prediction (analysis plan 6.2-6.3):
per grating session (V1 neurons only), the per-orientation noise correlations (N x N x S), split-half
signal correlations, and per-neuron transfer-function fits r = f(theta_k + gamma*P + b) for every TF
family in NL_CONFIGS, with the TF derivative at each neuron's inferred input per orientation.
Saves one .npz per session to 2_pipeline/06c_run_NC_perstim_prediction/store; analyzed in 06d.
"""

#%% ###################################################
import os
import numpy as np
from tqdm import tqdm
from scipy.stats import zscore
from joblib import Parallel, delayed

from sharedgain.utils.tuning import mean_resp_gr
from sharedgain.utils.nonlin_lib import NL_CONFIGS, fit_nl_models
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

resultdir = pipeline_dir('06c_run_NC_perstim_prediction','store')

#%% Load dataset A (grating sessions; tuning metrics, population rate and coupling already computed):
dataset_name = 'dataset_A_2_V1only'
# dataset_name = 'dataset_A_1_exampleses'
data        = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),dataset_name + '.npz'),allow_pickle=True)
sessions    = data['sessions']
nSessions   = len(sessions)

nl_names    = [c[0] for c in NL_CONFIGS]
max_shape   = max(c[2] for c in NL_CONFIGS) #max number of TF shape parameters
n_jobs      = -1    #parallel TF fits over neurons (all cores)
seed        = 0     #seed for the split-half signal correlation

#%% Helper functions:
def tf_derivative(nl_func, u, shape, h=1e-4):
    """Numerical derivative of the fitted TF at input u. Taken from the NL_CONFIGS function itself, so
    it matches exactly the function that was fitted (incl. e.g. the sigmoid slope factor)."""
    return (nl_func(u + h, *shape) - nl_func(u - h, *shape)) / (2*h)

def fit_neuron(resp_norm, stim_ids, poprate):
    """Fit all TF families to one neuron and return the small per-neuron summary (no predictions)."""
    nstim   = int(stim_ids.max()) + 1
    P_k     = np.array([poprate[stim_ids==k].mean() for k in range(nstim)]) #mean pop. rate per stimulus
    res     = fit_nl_models(resp_norm, stim_ids, poprate, configs=NL_CONFIGS)
    out     = dict(r2=np.full(len(NL_CONFIGS),np.nan), gamma=np.full(len(NL_CONFIGS),np.nan),
                   b=np.full(len(NL_CONFIGS),np.nan), theta=np.full((len(NL_CONFIGS),nstim),np.nan),
                   nl_par=np.full((len(NL_CONFIGS),max_shape),np.nan),
                   u_k=np.full((len(NL_CONFIGS),nstim),np.nan), fprime=np.full((len(NL_CONFIGS),nstim),np.nan))
    for inl,(name,nl_func,n_shape,_,_) in enumerate(NL_CONFIGS):
        r = res[name]
        if r['theta'] is None:
            continue
        shape               = list(r['nl_par'])
        u_k                 = r['theta'] + r['gamma']*P_k + r['b'] #inferred input per stimulus
        out['r2'][inl]      = r['r2']
        out['gamma'][inl]   = r['gamma']
        out['b'][inl]       = r['b']
        out['theta'][inl]   = r['theta']
        out['nl_par'][inl,:n_shape] = shape
        out['u_k'][inl]     = u_k
        out['fprime'][inl]  = tf_derivative(nl_func, u_k, shape)
    return out

#%% Compute per session and save:
for ises,ses in enumerate(sessions):
    [N,K]                   = np.shape(ses.respmat)
    oris                    = np.sort(ses.trialdata['Orientation'].unique())
    trial_ori               = ses.trialdata['Orientation'].to_numpy()
    stim_ids                = np.searchsorted(oris, trial_ori)
    S                       = len(oris)
    print('Session %d/%d: %s (%d neurons, %d trials)' % (ises+1,nSessions,ses.session_id,N,K))

    resp_meanori,respmat_res = mean_resp_gr(ses,trialfilter=None) #mean response per orientation, residuals
    prefori                 = oris[np.argmax(resp_meanori,axis=1)]
    delta_pref              = np.abs(np.mod(np.subtract.outer(prefori, prefori),180))

    #Signal correlation on separate halves of the trials:
    rng                     = np.random.default_rng(seed)
    trialfilter             = rng.random(K) < 0.5
    resp_meanori1,_         = mean_resp_gr(ses,trialfilter=trialfilter)
    resp_meanori2,_         = mean_resp_gr(ses,trialfilter=~trialfilter)
    sig_corr                = 0.5 * (np.corrcoef(resp_meanori1, resp_meanori2)[:N, N:] +
                                     np.corrcoef(resp_meanori2, resp_meanori1)[:N, N:])

    #Noise correlation per orientation (Pearson over the trials of that orientation):
    NC_perstim              = np.empty((N,N,S),dtype=np.float32)
    for iori,ori in enumerate(oris):
        NC_perstim[:,:,iori] = np.corrcoef(respmat_res[:,trial_ori==ori])
        np.fill_diagonal(NC_perstim[:,:,iori],np.nan)

    #Output population coupling product (correlation with the population rate):
    coupling_product        = np.outer(ses.celldata['pop_coupling'],ses.celldata['pop_coupling'])
    for mat in [sig_corr,delta_pref,coupling_product]:
        np.fill_diagonal(mat,np.nan)

    #Population rate P_-i (z-scored activity of nearby neurons within 500 um, excluding neuron i;
    # computed at dataset creation, same definition as 03a). Fall back to all other neurons if missing:
    resp_z                  = zscore(ses.respmat,axis=1)
    poprate                 = np.array(ses.popratemat,dtype=float)
    missing                 = np.any(np.isnan(poprate),axis=1)
    if np.any(missing):
        loo                 = (np.nansum(resp_z,axis=0)[None,:] - resp_z) / (N-1)
        poprate[missing]    = loo[missing]

    #Responses min-max normalised to [0,1] per neuron before fitting (as in fit_nl_models):
    rmin                    = ses.respmat.min(axis=1,keepdims=True)
    rmax                    = ses.respmat.max(axis=1,keepdims=True)
    resp_norm               = (ses.respmat - rmin) / np.where(rmax>rmin,rmax-rmin,1)

    #Per-stimulus standard deviations and population-rate variance:
    sd_norm                 = np.stack([resp_norm[:,stim_ids==k].std(axis=1) for k in range(S)],axis=1) #N x S, fit units
    sd_z                    = np.stack([resp_z[:,stim_ids==k].std(axis=1) for k in range(S)],axis=1)    #N x S, z-scored units
    varP                    = np.stack([poprate[:,stim_ids==k].var(axis=1) for k in range(S)],axis=1)   #N x S
    sd_norm_total           = resp_norm.std(axis=1)

    #Transfer-function fits per neuron (all TF families), in parallel over neurons:
    fits = Parallel(n_jobs=n_jobs)(delayed(fit_neuron)(resp_norm[iN],stim_ids,poprate[iN])
                                   for iN in tqdm(range(N),desc='TF fits %s' % ses.session_id))
    stack = lambda key: np.stack([f[key] for f in fits],axis=0)   #neurons first

    np.savez_compressed(os.path.join(resultdir,'NC_perstim_%s.npz' % ses.session_id),
                        NC_perstim      = NC_perstim,
                        sig_corr        = sig_corr.astype(np.float32),
                        delta_pref      = delta_pref.astype(np.float32),
                        coupling_product= coupling_product.astype(np.float32),
                        resp_meanori    = resp_meanori.astype(np.float32),
                        oris            = oris,
                        sd_norm         = sd_norm,
                        sd_z            = sd_z,
                        varP            = varP,
                        sd_norm_total   = sd_norm_total,
                        nl_names        = np.array(nl_names),
                        tf_r2           = stack('r2'),      #N x nNL
                        tf_gamma        = stack('gamma'),   #N x nNL, input coupling
                        tf_b            = stack('b'),       #N x nNL
                        tf_theta        = stack('theta'),   #N x nNL x S, tuned input drive
                        tf_nlpar        = stack('nl_par'),  #N x nNL x max_shape
                        tf_u            = stack('u_k'),     #N x nNL x S, inferred input per stimulus
                        tf_fprime       = stack('fprime'),  #N x nNL x S, TF derivative at u_k
                        cell_id         = ses.celldata['cell_id'].to_numpy(),
                        roi_name        = ses.celldata['roi_name'].to_numpy(),
                        pop_coupling    = ses.celldata['pop_coupling'].to_numpy(),
                        tuning_var      = ses.celldata['tuning_var'].to_numpy(),
                        gOSI            = ses.celldata['gOSI'].to_numpy(),
                        OSI             = ses.celldata['OSI'].to_numpy(),
                        xloc            = ses.celldata['xloc'].to_numpy(),
                        yloc            = ses.celldata['yloc'].to_numpy(),
                        depth           = ses.celldata['depth'].to_numpy())

print('Saved per-stimulus noise correlations and TF fits for %d sessions to %s' % (nSessions,resultdir))

