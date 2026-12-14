"""
Long-running computation for the per-stimulus noise-correlation prediction (analysis plan 6.2):
per grating session (V1 neurons only), the per-orientation noise correlation matrices (N x N x S), split-half signal
correlations, difference in preferred orientation and the coupling product PC (gamma_i * gamma_j).
Saves one .npz per session to 2_pipeline/06c_run_NC_perstim_prediction/store; analyzed in 06d.
"""

#%% ###################################################
import os
import numpy as np
from tqdm import tqdm

from sharedgain.utils.tuning import mean_resp_gr
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

resultdir = pipeline_dir('06c_run_NC_perstim_prediction','store')

#%% Load dataset A (grating sessions; tuning metrics and population coupling already in celldata):
dataset_name = 'dataset_A_2_V1only'
# dataset_name = 'dataset_A_1_exampleses'
data        = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),dataset_name + '.npz'),allow_pickle=True)
sessions    = data['sessions']
nSessions   = len(sessions)

#%% Compute per-stimulus noise correlations, signal correlations and coupling product per session:
for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Computing per-stimulus noise correlations'):
    [N,K]                   = np.shape(ses.respmat)
    oris                    = np.sort(ses.trialdata['Orientation'].unique())
    trial_ori               = ses.trialdata['Orientation'].to_numpy()

    resp_meanori,respmat_res = mean_resp_gr(ses,trialfilter=None) #mean response per orientation, residuals
    prefori                 = oris[np.argmax(resp_meanori,axis=1)]
    delta_pref              = np.abs(np.mod(np.subtract.outer(prefori, prefori),180))

    #Signal correlation on separate halves of the trials:
    trialfilter             = np.random.choice([True,False],size=(K),p=[0.5,0.5])
    resp_meanori1,_         = mean_resp_gr(ses,trialfilter=trialfilter)
    resp_meanori2,_         = mean_resp_gr(ses,trialfilter=~trialfilter)
    sig_corr                = 0.5 * (np.corrcoef(resp_meanori1, resp_meanori2)[:N, N:] +
                                     np.corrcoef(resp_meanori2, resp_meanori1)[:N, N:])

    #Noise correlation per orientation (Pearson over the trials of that orientation):
    NC_perstim              = np.empty((N,N,len(oris)),dtype=np.float32)
    for iori,ori in enumerate(oris):
        NC_perstim[:,:,iori] = np.corrcoef(respmat_res[:,trial_ori==ori])
        np.fill_diagonal(NC_perstim[:,:,iori],np.nan)

    #Coupling product PC (population coupling at the output level):
    coupling_product        = np.outer(ses.celldata['pop_coupling'],ses.celldata['pop_coupling'])

    for mat in [sig_corr,delta_pref,coupling_product]:
        np.fill_diagonal(mat,np.nan)

    # TODO (analysis plan 6.2.2): DT, the N x N x S product of transfer-function derivatives
    # f_i'(u_i(k)) * f_j'(u_j(k)) at each neuron's inferred input per orientation, for each TF family.
    # Requires the per-neuron fits from 03a_run_fit_nonlin (store) and the analytical derivatives
    # tfd_* in sharedgain.utils.nonlin_lib. Also gamma_i from the TF fit (input coupling) as an
    # alternative to the output coupling (pop_coupling) used for PC above.

    # TODO (analysis plan 6.2.7): per-stimulus noise covariance of z-scored responses, saved next to NC_perstim.

    np.savez_compressed(os.path.join(resultdir,'NC_perstim_%s.npz' % ses.session_id),
                        NC_perstim=NC_perstim,
                        sig_corr=sig_corr.astype(np.float32),
                        delta_pref=delta_pref.astype(np.float32),
                        coupling_product=coupling_product.astype(np.float32),
                        resp_meanori=resp_meanori.astype(np.float32),
                        oris=oris,
                        cell_id=ses.celldata['cell_id'].to_numpy(),
                        roi_name=ses.celldata['roi_name'].to_numpy(),
                        pop_coupling=ses.celldata['pop_coupling'].to_numpy(),
                        tuning_var=ses.celldata['tuning_var'].to_numpy(),
                        gOSI=ses.celldata['gOSI'].to_numpy())

print('Saved per-stimulus noise correlations for %d sessions to %s' % (nSessions,resultdir))

