"""
Computes, for V1 neurons only, the correlations for the within-V1 spatial analyses in 06g: per GR/GN session
the stimulus-averaged noise correlation and noise covariance (first FA mode removed), per spontaneous (SP)
session the trace correlation, covariance (first FA mode removed) and behavior-related / behavior-unrelated
covariance (reduced-rank regression on video, pupil and running), plus pairwise anatomical distances; and, for
sessions with SP and GR recordings of the same neurons, a V1 pair table relating spontaneous correlations to
GR signal/noise correlation, preferred orientation and distance. The across-area / delta-RF versions are in 08a.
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
from sharedgain.utils.corr_lib import compute_trace_correlation, compute_signal_noise_correlation
from sharedgain.utils.pair_lib import compute_pairwise_anatomical_distance
from sharedgain.utils.regress_lib import LM
from sharedgain.utils.tuning import compute_tuning_wrapper, mean_resp_gr, mean_resp_gn
from sharedgain.paths import pipeline_dir

resultdir = pipeline_dir('06f_run_NC_spatial_V1','store')

n_components    = 20
fa              = FA(n_components=n_components)
comps           = np.arange(1,n_components) #keep all but the first component

#%% #####################################################################################################
# GRATING NOISE CORRELATIONS VS ANATOMICAL DISTANCE (V1)
# #######################################################################################################

#%% Load all GR and GN sessions, V1 neurons only:
sessions,nSessions   = filter_sessions(protocols = ['GR','GN'],filter_areas=['V1'],session_rf=True,filter_noiselevel=True)

#%% Remove sessions with too much drift in them:
sessiondata         = pd.concat([ses.sessiondata for ses in sessions]).reset_index(drop=True)
sessions_in_list    = np.where(~sessiondata['session_id'].isin(['LPE12013_2024_05_02','LPE10884_2023_10_20','LPE09830_2023_04_12']))[0]
sessions            = [sessions[i] for i in sessions_in_list]
nSessions           = len(sessions)
print('%d GR/GN sessions' % nSessions)

#%% Per session: noise correlation and noise covariance with the first FA mode removed
# (Huang et al. 2019: remove the first mode of the covariance, then bin by pairwise distance)
calciumversion  = 'dF'
keep_attrs      = ['animal_id','sessiondate','session_id','protocol','sessiondata','trialdata','celldata',
                   'sig_corr','noise_corr','noise_cov','distmat_xyz','distmat_xy']
matrices        = ['sig_corr','noise_corr','noise_cov','distmat_xyz','distmat_xy']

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
        data                = zscore(respmat_res[:,trial_stim==stim],axis=1)
        noise_corr[:,:,i]   = np.corrcoef(data)
        fa.fit(data.T)
        data_hat            = np.dot(fa.transform(data.T)[:,comps], fa.components_[comps,:]).T  # Reconstruct data
        noise_cov[:,:,i]    = np.cov(data_hat)

    ses.noise_corr       = np.mean(noise_corr,axis=2)
    ses.noise_cov        = np.mean(noise_cov,axis=2)

    #Keep only what the binning functions need, matrices as float32:
    for attr in list(vars(ses).keys()):
        if attr not in keep_attrs:
            setattr(ses,attr,None)
    for attr in matrices:
        setattr(ses,attr,getattr(ses,attr).astype(np.float32))
    with open(os.path.join(resultdir,'session_%s.pkl' % ses.session_id),'wb') as f:
        pickle.dump(ses,f,protocol=pickle.HIGHEST_PROTOCOL)
    for attr in matrices:  #free memory
        setattr(ses,attr,None)

#%% #####################################################################################################
# SPONTANEOUS CORRELATIONS VS ANATOMICAL DISTANCE (V1)
# #######################################################################################################

#%% All spontaneous sessions, V1 neurons only:
sessions,nSessions   = filter_sessions(protocols = ['SP'],filter_areas=['V1'],session_rf=True,filter_noiselevel=True)
print('%d SP sessions' % nSessions)

#%% Per session: trace correlation, covariance without first FA mode, behavior-related/unrelated covariance
vidfields       = np.concatenate((['videoPC_%d'%i for i in range(30)],
                            ['pupil_area','pupil_ypos','pupil_xpos']),axis=0)
si              = SimpleImputer()
rank            = 5     #rank of the behavior-related (reduced-rank regression) activity
matrices        = ['trace_corr','noise_cov','noise_cov_B','noise_cov_noB','distmat_xyz','distmat_xy']
keep_attrs      = ['animal_id','sessiondate','session_id','protocol','sessiondata','celldata'] + matrices

for ses in tqdm(sessions,total=nSessions,desc='SP correlations'):
    ses.load_data(load_behaviordata=True, load_calciumdata=True,load_videodata=True,calciumversion='dF')
    [ses]               = compute_pairwise_anatomical_distance([ses])

    data                = zscore(ses.calciumdata,axis=0)
    ses.trace_corr      = np.corrcoef(data.T)
    fa.fit(data)
    data_hat            = np.dot(fa.transform(data)[:,comps], fa.components_[comps,:])       # Reconstruct data
    ses.noise_cov       = np.cov(data_hat.T)

    #Reduced rank regression of activity onto video PCs, pupil and running speed:
    Y                   = np.asarray(zscore(ses.calciumdata,axis=0))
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

    for attr in list(vars(ses).keys()):
        if attr not in keep_attrs:
            setattr(ses,attr,None)
    for attr in matrices:
        setattr(ses,attr,getattr(ses,attr).astype(np.float32))
    with open(os.path.join(resultdir,'SPsession_%s.pkl' % ses.session_id),'wb') as f:
        pickle.dump(ses,f,protocol=pickle.HIGHEST_PROTOCOL)
    for attr in matrices:  #free memory
        setattr(ses,attr,None)

#%% #####################################################################################################
# LIKE-TO-LIKE STRUCTURE OF SPONTANEOUS CORRELATIONS IN V1 (analysis plan 6.4.3)
# For sessions with both spontaneous (SP) and grating (GR) recordings of the same neurons (matched on
# cell_id), pair table with the spontaneous trace correlation, GR signal and noise correlation, difference
# in preferred orientation (0-90 deg), whether both neurons are tuned and anatomical distance.
# #######################################################################################################

#%% Load sessions with both SP and GR, V1 neurons only:
sp_sessions,_   = filter_sessions(protocols = ['SP'],filter_areas=['V1'],filter_noiselevel=True)
gr_sessions,_   = filter_sessions(protocols = ['GR'],filter_areas=['V1'],filter_noiselevel=True)
both_ids        = sorted(set(s.session_id for s in sp_sessions) & set(s.session_id for s in gr_sessions))
sp_sessions     = sorted([s for s in sp_sessions if s.session_id in both_ids],key=lambda s: s.session_id)
gr_sessions     = sorted([s for s in gr_sessions if s.session_id in both_ids],key=lambda s: s.session_id)
nBoth           = len(both_ids)
print('%d sessions with SP and GR' % nBoth)

def match_index(ids_from,ids_to):
    """Indices into ids_from of the elements of ids_to."""
    order = np.argsort(ids_from)
    return order[np.searchsorted(ids_from,ids_to,sorter=order)]

#%% Per session: SP trace correlation, GR signal and noise correlation, delta pref, distance of matched neurons
calciumversion  = 'deconv'
tuned_thr       = 0.05  #tuning_var threshold for tuned neurons
pairdata        = []
for sp_ses,gr_ses in tqdm(zip(sp_sessions,gr_sessions),total=nBoth,desc='Like-to-like SP vs GR'):
    sp_ses.load_data(load_calciumdata=True,calciumversion=calciumversion)
    [sp_ses]    = compute_trace_correlation([sp_ses],binwidth=1,uppertriangular=False)
    gr_ses.load_respmat(load_behaviordata=True,load_calciumdata=True,load_videodata=True,calciumversion=calciumversion)
    [gr_ses]    = compute_tuning_wrapper([gr_ses])
    [gr_ses]    = compute_signal_noise_correlation([gr_ses],uppertriangular=False)
    [gr_ses]    = compute_pairwise_anatomical_distance([gr_ses])

    #match neurons on cell_id:
    common      = np.intersect1d(sp_ses.celldata['cell_id'],gr_ses.celldata['cell_id'])
    i_sp        = match_index(sp_ses.celldata['cell_id'].to_numpy(),common)
    i_gr        = match_index(gr_ses.celldata['cell_id'].to_numpy(),common)
    cd          = gr_ses.celldata.iloc[i_gr].reset_index(drop=True)
    pref        = cd['pref_ori'].to_numpy()
    dori        = np.abs(np.mod(np.abs(np.subtract.outer(pref,pref))+90,180)-90) #0-90 deg
    tuned       = cd['tuning_var'].to_numpy() > tuned_thr
    iu          = np.triu_indices(len(common),k=1)
    pairdata.append(pd.DataFrame({'session_id':gr_ses.session_id,
                    'sp_corr':      sp_ses.trace_corr[np.ix_(i_sp,i_sp)][iu].astype(np.float32),
                    'sig_corr':     gr_ses.sig_corr[np.ix_(i_gr,i_gr)][iu].astype(np.float32),
                    'noise_corr':   gr_ses.noise_corr[np.ix_(i_gr,i_gr)][iu].astype(np.float32),
                    'dori':         dori[iu].astype(np.float32),
                    'bothtuned':    np.outer(tuned,tuned)[iu],
                    'dist':         gr_ses.distmat_xyz[np.ix_(i_gr,i_gr)][iu].astype(np.float32)}))
    for attr in ['calciumdata','trace_corr']:   #free memory
        if hasattr(sp_ses,attr): delattr(sp_ses,attr)
    for attr in ['sig_corr','noise_corr','distmat_xyz','distmat_xy','respmat','calciumdata']:
        if hasattr(gr_ses,attr): delattr(gr_ses,attr)
pairdata = pd.concat(pairdata).reset_index(drop=True)
pairdata['session_id'] = pairdata['session_id'].astype('category')
print('%d matched pairs' % len(pairdata))

#%% Save:
pairdata.to_pickle(os.path.join(resultdir,'pairdata_SP_GR_likelike_V1.pkl'))
