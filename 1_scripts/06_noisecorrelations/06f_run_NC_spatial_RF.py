"""
Computes, for all GR and GN sessions with V1, PM and receptive fields, the stimulus-averaged noise
correlation and the noise covariance with the first FA mode removed per area, plus signal correlation,
tuning metrics and pairwise anatomical distances. Saves one stripped session object per session to the
store, for the spatial / delta-RF analyses in 06g.
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import zscore
from sklearn.decomposition import FactorAnalysis as FA

from sharedgain.loaddata.session_info import filter_sessions
from sharedgain.utils.corr_lib import compute_signal_noise_correlation
from sharedgain.utils.pair_lib import compute_pairwise_anatomical_distance
from sharedgain.utils.tuning import compute_tuning_wrapper, mean_resp_gr, mean_resp_gn
from sharedgain.paths import pipeline_dir

resultdir = pipeline_dir('06f_run_NC_spatial_RF','store')

#%% Load all GR and GN sessions with V1 and PM and receptive fields:
sessions,nSessions   = filter_sessions(protocols = ['GR','GN'],filter_areas=['V1','PM'],session_rf=True,filter_noiselevel=True)

#%% Remove sessions with too much drift in them:
sessiondata         = pd.concat([ses.sessiondata for ses in sessions]).reset_index(drop=True)
sessions_in_list    = np.where(~sessiondata['session_id'].isin(['LPE12013_2024_05_02','LPE10884_2023_10_20','LPE09830_2023_04_12']))[0]
sessions            = [sessions[i] for i in sessions_in_list]
nSessions           = len(sessions)
print('%d sessions' % nSessions)

#%% Per session: noise correlation and noise covariance with the first FA mode removed per area
# (Huang et al. 2019: remove the first mode of the covariance, then bin by pairwise distance)
calciumversion  = 'dF'
areas           = ['V1','PM']
n_components    = 20
fa              = FA(n_components=n_components)
comps           = np.arange(1,n_components) #keep all but the first component
keep_attrs      = ['animal_id','sessiondate','session_id','protocol','sessiondata','trialdata','celldata',
                   'respmat','sig_corr','noise_corr','noise_cov','distmat_xyz','distmat_xy']

for ses in tqdm(sessions,total=nSessions,desc='Computing noise correlations'):
    ses.load_respmat(load_behaviordata=True, load_calciumdata=True,load_videodata=True,
                     calciumversion=calciumversion,keepraw=False)
    [ses]   = compute_pairwise_anatomical_distance([ses])
    [ses]   = compute_tuning_wrapper([ses])
    [ses]   = compute_signal_noise_correlation([ses],uppertriangular=False)

    N               = np.shape(ses.respmat)[0]
    if ses.sessiondata['protocol'][0]=='GR':
        resp_meanori,respmat_res    = mean_resp_gr(ses)
    elif ses.sessiondata['protocol'][0]=='GN':
        resp_meanori,respmat_res    = mean_resp_gn(ses)

    stims        = np.sort(ses.trialdata['stimCond'].unique())
    trial_stim   = ses.trialdata['stimCond']
    noise_corr   = np.empty((N,N,len(stims)))
    noise_cov    = np.empty((N,N,len(stims)))
    for i,stim in enumerate(stims):
        data                = zscore(respmat_res[:,trial_stim==stim],axis=1)
        noise_corr[:,:,i]   = np.corrcoef(data)
        for area in areas:
            idx_N               = ses.celldata['roi_name']==area
            fa.fit(data[idx_N,:].T)
            data_T              = fa.transform(data[idx_N,:].T)
            data[idx_N,:]       = np.dot(data_T[:,comps], fa.components_[comps,:]).T        # Reconstruct data
        noise_cov[:,:,i]    = np.cov(data)

    ses.noise_corr       = np.mean(noise_corr,axis=2)
    ses.noise_cov        = np.mean(noise_cov,axis=2)

    #Keep only what the binning functions need, matrices as float32:
    for attr in list(vars(ses).keys()):
        if attr not in keep_attrs:
            setattr(ses,attr,None)
    for attr in ['respmat','sig_corr','noise_corr','noise_cov','distmat_xyz','distmat_xy']:
        setattr(ses,attr,getattr(ses,attr).astype(np.float32))
    with open(os.path.join(resultdir,'session_%s.pkl' % ses.session_id),'wb') as f:
        pickle.dump(ses,f,protocol=pickle.HIGHEST_PROTOCOL)
    for attr in ['respmat','sig_corr','noise_corr','noise_cov','distmat_xyz','distmat_xy']:  #free memory
        setattr(ses,attr,None)
