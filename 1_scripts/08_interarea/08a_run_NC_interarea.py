"""
Computes within- and across-area noise correlations for 08b: (1) per grating session of dataset A_3 (V1, PM
and other areas) the signal and noise correlations with tuning metrics and population coupling, for the
tuning and joint signal x coupling dependence per area pair; (2) per GR/GN session with V1, PM and receptive
fields, the stimulus-averaged noise correlation and noise covariance (first FA mode removed per area);
(3) per spontaneous (SP) session with V1, PM and receptive fields, the trace correlation, covariance (first
FA mode removed per area) and behavior-related / unrelated covariance, for the delta-RF analyses.
Saves stripped session objects (matrices as float32) to the store.
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import zscore
from scipy import linalg
from scipy.sparse.linalg import svds
from sklearn.decomposition import FactorAnalysis as FA
from sklearn.impute import SimpleImputer

from sharedgain.loaddata.session_info import filter_sessions
from sharedgain.utils.corr_lib import compute_signal_noise_correlation
from sharedgain.utils.pair_lib import compute_pairwise_anatomical_distance
from sharedgain.utils.regress_lib import LM
from sharedgain.utils.tuning import compute_tuning_wrapper, mean_resp_gr, mean_resp_gn
from sharedgain.paths import pipeline_dir

resultdir = pipeline_dir('08a_run_NC_interarea','store')

areas           = ['V1','PM']
n_components    = 20
fa              = FA(n_components=n_components)
comps           = np.arange(1,n_components) #keep all but the first component

def remove_first_fa_mode_per_area(data,roi_name):
    """data: neurons x samples; removes the first FA mode within each area (Huang et al. 2019)."""
    data = data.copy()
    for area in areas:
        idx_N = np.asarray(roi_name==area)
        if np.sum(idx_N)<=n_components: continue
        fa.fit(data[idx_N,:].T)
        data[idx_N,:] = np.dot(fa.transform(data[idx_N,:].T)[:,comps], fa.components_[comps,:]).T
    return data

def strip_and_save(ses,keep_attrs,matrices,filename):
    """Keep only what the binning functions need, matrices as float32, and pickle to the store."""
    for attr in list(vars(ses).keys()):
        if attr not in keep_attrs:
            setattr(ses,attr,None)
    for attr in matrices:
        setattr(ses,attr,getattr(ses,attr).astype(np.float32))
    with open(os.path.join(resultdir,filename),'wb') as f:
        pickle.dump(ses,f,protocol=pickle.HIGHEST_PROTOCOL)
    for attr in matrices:  #free memory
        setattr(ses,attr,None)

#%% #####################################################################################################
# (1) DATASET A_3: SIGNAL AND NOISE CORRELATIONS WITH TUNING AND POPULATION COUPLING, ALL AREAS
# #######################################################################################################

#%% Load dataset A_3 (grating sessions, all areas; tuning metrics and population coupling in celldata):
data        = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_3_all.npz'),allow_pickle=True)
sessions    = data['sessions']
del data
print('%d dataset A_3 sessions' % len(sessions))

#%% Per session: split-half signal correlation and noise correlation (per orientation, then averaged):
for ses in tqdm(sessions,desc='A_3 signal/noise correlations'):
    [ses]   = compute_signal_noise_correlation([ses],filter_stationary=False,uppertriangular=False)
    strip_and_save(ses,keep_attrs=['session_id','sessiondata','celldata','sig_corr','noise_corr'],
                   matrices=['sig_corr','noise_corr'],filename='A3session_%s.pkl' % ses.session_id)
del sessions

#%% #####################################################################################################
# (2) GR/GN NOISE CORRELATIONS FOR DELTA RF, V1 AND PM
# #######################################################################################################

#%% Load all GR and GN sessions with V1 and PM and receptive fields:
sessions,nSessions   = filter_sessions(protocols = ['GR','GN'],filter_areas=areas,session_rf=True,filter_noiselevel=True)

#%% Remove sessions with too much drift in them:
sessiondata         = pd.concat([ses.sessiondata for ses in sessions]).reset_index(drop=True)
sessions_in_list    = np.where(~sessiondata['session_id'].isin(['LPE12013_2024_05_02','LPE10884_2023_10_20','LPE09830_2023_04_12']))[0]
sessions            = [sessions[i] for i in sessions_in_list]
nSessions           = len(sessions)
print('%d GR/GN sessions' % nSessions)

#%% Per session: noise correlation and noise covariance with the first FA mode removed per area
calciumversion  = 'dF'
for ses in tqdm(sessions,total=nSessions,desc='GR/GN noise correlations'):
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
        data_s              = zscore(respmat_res[:,trial_stim==stim],axis=1)
        noise_corr[:,:,i]   = np.corrcoef(data_s)
        noise_cov[:,:,i]    = np.cov(remove_first_fa_mode_per_area(data_s,ses.celldata['roi_name'].to_numpy()))

    ses.noise_corr       = np.mean(noise_corr,axis=2)
    ses.noise_cov        = np.mean(noise_cov,axis=2)
    strip_and_save(ses,keep_attrs=['animal_id','sessiondate','session_id','protocol','sessiondata','trialdata','celldata',
                                   'respmat','sig_corr','noise_corr','noise_cov','distmat_xyz','distmat_xy'],
                   matrices=['respmat','sig_corr','noise_corr','noise_cov','distmat_xyz','distmat_xy'],  #respmat: n trials for significance
                   filename='session_%s.pkl' % ses.session_id)

#%% #####################################################################################################
# (3) SPONTANEOUS CORRELATIONS FOR DELTA RF, V1 AND PM
# #######################################################################################################

#%% All spontaneous sessions with V1 and PM and receptive fields:
sessions,nSessions   = filter_sessions(protocols = ['SP'],filter_areas=areas,session_rf=True,filter_noiselevel=True)
print('%d SP sessions' % nSessions)

#%% Per session: trace correlation, covariance without first FA mode, behavior-related/unrelated covariance
vidfields       = np.concatenate((['videoPC_%d'%i for i in range(30)],
                            ['pupil_area','pupil_ypos','pupil_xpos']),axis=0)
si              = SimpleImputer()
rank            = 5     #rank of the behavior-related (reduced-rank regression) activity
matrices        = ['trace_corr','noise_cov','noise_cov_B','noise_cov_noB','distmat_xyz','distmat_xy']

for ses in tqdm(sessions,total=nSessions,desc='SP correlations'):
    ses.load_data(load_behaviordata=True, load_calciumdata=True,load_videodata=True,calciumversion='dF')
    [ses]               = compute_pairwise_anatomical_distance([ses])

    data_s              = np.asarray(zscore(ses.calciumdata,axis=0)).T   #neurons x timepoints
    ses.trace_corr      = np.corrcoef(data_s)
    ses.noise_cov       = np.cov(remove_first_fa_mode_per_area(data_s,ses.celldata['roi_name'].to_numpy()))

    #Reduced rank regression of activity onto video PCs, pupil and running speed:
    Y                   = data_s.T
    B = np.empty((len(ses.ts_F),len(vidfields)+1))
    for ifie,field in enumerate(vidfields):
        B[:,ifie] = np.interp(x=ses.ts_F, xp=ses.videodata['ts'],fp=ses.videodata[field])
    B[:,-1] = np.interp(x=ses.ts_F, xp=ses.behaviordata['ts'],fp=ses.behaviordata['runspeed'])
    B                   = si.fit_transform(B)
    B                   = zscore(B,axis=0,nan_policy='omit')

    B_hat               = LM(Y,B,lam=0)
    Y_hat               = B @ B_hat
    U, s, V             = svds(Y_hat,k=rank)     # low rank approximation of Y_hat
    U, s, V             = U[:, ::-1], s[::-1], V[::-1, :]
    S                   = linalg.diagsvd(s,U.shape[0],s.shape[0])
    Y_hat_rr            = U[:,:rank] @ S[:rank,:rank] @ V[:rank,:]

    ses.noise_cov_B     = np.cov(Y_hat_rr.T)
    np.fill_diagonal(ses.noise_cov_B,np.nan)
    ses.noise_cov_noB   = np.cov((Y-Y_hat_rr).T)
    np.fill_diagonal(ses.noise_cov_noB,np.nan)

    strip_and_save(ses,keep_attrs=['animal_id','sessiondate','session_id','protocol','sessiondata','celldata','ts_F'] + matrices,  #ts_F: n samples for significance
                   matrices=matrices,filename='SPsession_%s.pkl' % ses.session_id)
