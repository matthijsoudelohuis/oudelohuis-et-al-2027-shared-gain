"""
Computes correlations in spontaneous activity (SP) for the spatial analyses in 06i: per SP session the
trace correlation, the covariance with the first FA mode removed, and the behavior-related /
behavior-unrelated covariance (reduced-rank regression on video, pupil and running), plus pairwise
distances; and, for sessions with SP and GR recordings of the same neurons, a pair table relating
spontaneous correlations to GR signal/noise correlation, preferred orientation and distance.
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
from sharedgain.utils.tuning import compute_tuning_wrapper
from sharedgain.paths import pipeline_dir

resultdir = pipeline_dir('06h_run_SP_spatial_likelike','store')

#%% #####################################################################################################
# SPONTANEOUS CORRELATIONS VS ANATOMICAL AND RF DISTANCE
# #######################################################################################################

#%% All spontaneous sessions with V1 and PM and receptive fields:
sessions,nSessions   = filter_sessions(protocols = ['SP'],filter_areas=['V1','PM'],session_rf=True,filter_noiselevel=True)
print('%d SP sessions' % nSessions)

#%% Per session: trace correlation, covariance without first FA mode, behavior-related/unrelated covariance
n_components    = 20
fa              = FA(n_components=n_components)
comps           = np.arange(1,n_components) #keep all but the first component
vidfields       = np.concatenate((['videoPC_%d'%i for i in range(30)],
                            ['pupil_area','pupil_ypos','pupil_xpos']),axis=0)
si              = SimpleImputer()
rank            = 5     #rank of the behavior-related (reduced-rank regression) activity
matrices        = ['trace_corr','noise_cov','noise_cov_B','noise_cov_noB','distmat_xyz','distmat_xy']
keep_attrs      = ['animal_id','sessiondate','session_id','protocol','sessiondata','celldata','ts_F'] + matrices

for ses in tqdm(sessions,total=nSessions,desc='SP correlations'):
    ses.load_data(load_behaviordata=True, load_calciumdata=True,load_videodata=True,calciumversion='dF')
    [ses]               = compute_pairwise_anatomical_distance([ses])

    data                = zscore(ses.calciumdata,axis=0)
    ses.trace_corr      = np.corrcoef(data.T)
    fa.fit(data)
    data_T              = fa.transform(data)
    data_hat            = np.dot(data_T[:,comps], fa.components_[comps,:])       # Reconstruct data
    ses.noise_cov       = np.cov(data_hat.T)

    #Reduced rank regression of activity onto video PCs, pupil and running speed:
    Y                   = zscore(ses.calciumdata,axis=0).to_numpy()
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

    #Keep only what the binning functions need, matrices as float32:
    for attr in list(vars(ses).keys()):
        if attr not in keep_attrs:
            setattr(ses,attr,None)
    for attr in matrices:
        setattr(ses,attr,getattr(ses,attr).astype(np.float32))
    with open(os.path.join(resultdir,'SPsession_%s.pkl' % ses.session_id),'wb') as f:
        pickle.dump(ses,f,protocol=pickle.HIGHEST_PROTOCOL)
    for attr in matrices + ['ts_F']:  #free memory
        setattr(ses,attr,None)

#%% #####################################################################################################
# LIKE-TO-LIKE STRUCTURE OF SPONTANEOUS CORRELATIONS (analysis plan 6.4.3)
# For sessions with both spontaneous (SP) and grating (GR) recordings of the same neurons (matched on
# cell_id), pair table with the spontaneous trace correlation, GR signal and noise correlation, difference
# in preferred orientation (0-90 deg), whether both neurons are tuned, anatomical distance and area pair.
# #######################################################################################################

#%% Load sessions with both SP and GR:
sp_sessions,_   = filter_sessions(protocols = ['SP'],filter_areas=['V1','PM'],filter_noiselevel=True)
gr_sessions,_   = filter_sessions(protocols = ['GR'],filter_areas=['V1','PM'],filter_noiselevel=True)
both_ids        = sorted(set(s.session_id for s in sp_sessions) & set(s.session_id for s in gr_sessions))
sp_sessions     = sorted([s for s in sp_sessions if s.session_id in both_ids],key=lambda s: s.session_id)
gr_sessions     = sorted([s for s in gr_sessions if s.session_id in both_ids],key=lambda s: s.session_id)
nBoth           = len(both_ids)
print('%d sessions with SP and GR' % nBoth)

def match_index(ids_from,ids_to):
    """Indices into ids_from of the elements of ids_to."""
    order = np.argsort(ids_from)
    return order[np.searchsorted(ids_from,ids_to,sorter=order)]

def areapair_label(a,b):
    order = {'V1':0,'PM':1}
    return '-'.join(sorted([a,b],key=lambda x: order.get(x,9)))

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
    roi         = cd['roi_name'].to_numpy()
    iu          = np.triu_indices(len(common),k=1)
    pairdata.append(pd.DataFrame({'session_id':gr_ses.session_id,
                    'sp_corr':      sp_ses.trace_corr[np.ix_(i_sp,i_sp)][iu].astype(np.float32),
                    'sig_corr':     gr_ses.sig_corr[np.ix_(i_gr,i_gr)][iu].astype(np.float32),
                    'noise_corr':   gr_ses.noise_corr[np.ix_(i_gr,i_gr)][iu].astype(np.float32),
                    'dori':         dori[iu].astype(np.float32),
                    'bothtuned':    np.outer(tuned,tuned)[iu],
                    'dist':         gr_ses.distmat_xyz[np.ix_(i_gr,i_gr)][iu].astype(np.float32),
                    'areapair':     [areapair_label(a,b) for a,b in zip(roi[iu[0]],roi[iu[1]])]}))
    for attr in ['calciumdata','trace_corr']:   #free memory
        if hasattr(sp_ses,attr): delattr(sp_ses,attr)
    for attr in ['sig_corr','noise_corr','distmat_xyz','distmat_xy','respmat','calciumdata']:
        if hasattr(gr_ses,attr): delattr(gr_ses,attr)
pairdata = pd.concat(pairdata).reset_index(drop=True)
for col in ['session_id','areapair']:
    pairdata[col] = pairdata[col].astype('category')
print('%d matched pairs' % len(pairdata))

#%% Save:
pairdata.to_pickle(os.path.join(resultdir,'pairdata_SP_GR_likelike.pkl'))
