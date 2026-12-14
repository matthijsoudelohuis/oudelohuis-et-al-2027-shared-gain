"""
Analysis of the per-stimulus noise correlations computed in 06c: how well signal correlation,
the coupling product PC and their combination explain (per-stimulus) noise correlations, and
example neuron pairs with their per-orientation noise correlation. The core test of the framework
(DT*PC prediction per transfer function, analysis plan 6.2-6.3) is still to be done (TODO).
"""

#%% ###################################################
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import minmax_scale

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.corr_lib import filter_sharednan
from sharedgain.utils.tuning import mean_resp_gr
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('06d_ana_NC_perstim_prediction','out')
resultdir   = pipeline_dir('06c_run_NC_perstim_prediction','store') #output of 06c_run_NC_perstim_prediction.py

#%% Load the example session (V1 neurons only, dataset A_2) and its per-stimulus noise correlations from 06c:
example_session_id = 'LPE12223_2024_06_10'
data        = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_2_V1only.npz'),allow_pickle=True)
ses         = [s for s in data['sessions'] if s.session_id==example_session_id][0]

resultfile  = os.path.join(resultdir,'NC_perstim_%s.npz' % ses.session_id)
if not os.path.exists(resultfile):
    raise FileNotFoundError('%s not found: run 06c_run_NC_perstim_prediction.py first' % resultfile)
res         = np.load(resultfile,allow_pickle=True)
assert np.array_equal(res['cell_id'],ses.celldata['cell_id'].to_numpy()), 'cells in 06c output do not match the session'

oris                = res['oris']
noris               = len(oris)
NC_perstim          = res['NC_perstim']
NC_avgperstim       = np.nanmean(NC_perstim,axis=2)
sig_corr            = res['sig_corr']
coupling_product    = res['coupling_product']
delta_pref          = res['delta_pref']
N                   = len(ses.celldata)

#Mean response per orientation, min-max scaled per orientation across neurons, and the pairwise sum:
resp_meanori        = res['resp_meanori']
response_sum        = np.empty((N,N,noris))
for iori in range(noris):
    temp = minmax_scale(resp_meanori[:,iori])
    response_sum[:,:,iori] = temp[:,np.newaxis] + temp[np.newaxis,:]
    np.fill_diagonal(response_sum[:,:,iori],np.nan)

#%% Distribution of the coupling product:
fig,ax = plt.subplots(1,1,figsize=(6.3*cm,5.1*cm))
sns.histplot(coupling_product.flatten(),bins=50,ax=ax)
ax.set_xlabel('Product of population coupling')
ax.set_ylabel('Count')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()

#%% Stimulus-averaged noise correlation vs 1) signal correlation, 2) coupling product, 3) their product
markersize  = 2
markeralpha = 0.1
idx_N       = np.random.choice(np.where(ses.celldata['gOSI']>0.4)[0],150,replace=False)

def regplot_r2(ax,xdata,ydata,xlabel):
    xdata,ydata = filter_sharednan(xdata,ydata)
    sns.regplot(x=xdata,y=ydata,ax=ax,scatter_kws={'alpha': markeralpha, 's': markersize},line_kws={'color': 'red'})
    ax.text(0.5, 0.95,'R2= %1.2f' % np.corrcoef(xdata,ydata)[0,1]**2,transform=ax.transAxes,
            ha='center',va='top',fontsize=8,color='red')
    ax.set_xlabel(xlabel)

ydata       = NC_avgperstim[np.ix_(idx_N,idx_N)].flatten()
xsig        = sig_corr[np.ix_(idx_N,idx_N)].flatten()
xpc         = coupling_product[np.ix_(idx_N,idx_N)].flatten()
xsigpc      = minmax_scale(minmax_scale(xsig,feature_range=(0,1))**0.5) * xpc

fig,axes = plt.subplots(1,3,figsize=(3*3.5*cm,4*cm),sharey=True)
regplot_r2(axes[0],xsig,ydata,'Signal corr')
regplot_r2(axes[1],xpc,ydata,'PC product')
regplot_r2(axes[2],xsigpc,ydata,'PC * signal corr')
axes[0].set_ylabel('Noise correlation')
sns.despine(fig=fig, top=True, right=True, offset=3,trim=False)
plt.tight_layout()
my_savefig(fig,figdir,'NCavg_vs_SC_PC_%s' % ses.session_id)

#%% Per-stimulus noise correlation vs signal correlation, PC, PC*signal corr, response sum and PC*response sum
markersize  = 1
idx_N       = np.random.choice(np.where(ses.celldata['gOSI']>0.4)[0],50,replace=False)
idx_3d      = np.ix_(idx_N,idx_N,np.arange(noris))

ydata       = NC_perstim[idx_3d].flatten()
xsig        = np.repeat(sig_corr[np.ix_(idx_N,idx_N)][:,:,np.newaxis],noris,axis=2).flatten()
xpc         = np.repeat(coupling_product[np.ix_(idx_N,idx_N)][:,:,np.newaxis],noris,axis=2).flatten()
xsigpc      = minmax_scale(minmax_scale(xsig,feature_range=(0,1))) * xpc
xresp       = response_sum[idx_3d].flatten()
temp        = response_sum[idx_3d].copy()
temp       -= np.nanmin(temp,axis=2,keepdims=True)
temp       /= np.nanmax(temp,axis=2,keepdims=True)
xpcresp     = (coupling_product[np.ix_(idx_N,idx_N)][:,:,np.newaxis] * temp).flatten()

fig,axes = plt.subplots(1,5,figsize=(5*3.5*cm,4*cm),sharey=True)
regplot_r2(axes[0],xsig,ydata,'Signal corr')
regplot_r2(axes[1],xpc,ydata,'PC product')
regplot_r2(axes[2],xsigpc,ydata,'PC * signal corr')
regplot_r2(axes[3],xresp,ydata,'Resp sum')
regplot_r2(axes[4],xpcresp,ydata,'PC * resp sum')
axes[0].set_ylabel('Noise correlation (per stim.)')
sns.despine(fig=fig, top=True, right=True, offset=3,trim=False)
plt.tight_layout()
my_savefig(fig,figdir,'NCperstim_vs_SC_PC_resp_%s' % ses.session_id)

#%% Example neuron pairs: tuning curves, single-trial and residual activity, per-orientation noise correlation
ses.meanresp_orig,ses.respmat_res = mean_resp_gr(ses)

def plot_noise_pair(ses,sourcecell,targetcell,noise_corr):
    oris    = np.sort(ses.trialdata['Orientation'].unique())
    pal     = np.tile(sns.color_palette('husl', int(len(oris)/2)),(2,1))

    fig,axes = plt.subplots(1,6,figsize=(6*6.3*cm,6.3*cm))
    for iN,N in enumerate([sourcecell,targetcell]):
        ax = axes[iN]
        ax.plot(oris,ses.meanresp_orig[N],c='k',linewidth=2)
        for iori,ori in enumerate(oris):
            idx_ori = np.where(ses.trialdata['Orientation']==ori)[0]
            ax.scatter(ses.trialdata['Orientation'][idx_ori],ses.respmat[N,idx_ori],color=pal[iori],s=5,alpha=0.4)
        ax.set_xlabel('Ori')
        ax.set_ylabel('Deconvolved activity')
        ax.set_ylim([0,my_ceil(np.nanpercentile(ses.respmat[N,:],99),-1)])
        ax.set_yticks([0,ax.get_ylim()[1]])
        ax.set_xticks(oris[::2],oris[::2].astype(int),rotation=45)

    ax = axes[2]
    for iori,ori in enumerate(oris):
        idx_ori = np.where(ses.trialdata['Orientation']==ori)[0]
        ax.scatter(ses.respmat[sourcecell,idx_ori],ses.respmat[targetcell,idx_ori],color=pal[iori],s=5,alpha=0.2)
    ax_nticks(ax,3)
    ax.set_xlabel('Neuron 1')
    ax.set_ylabel('Neuron 2')
    ax.set_title('Activity')

    ax = axes[3]
    for iori,ori in enumerate(oris):
        idx_ori = np.where(ses.trialdata['Orientation']==ori)[0]
        ax.scatter(ses.respmat_res[sourcecell,idx_ori],ses.respmat_res[targetcell,idx_ori],color=pal[iori],s=5,alpha=0.2)
    ax_nticks(ax,3)
    ax.set_xlabel('Residual neuron 1')
    ax.set_ylabel('Residual neuron 2')
    ax.set_title('Residual activity')
    ax.text(0.5,0.6,'r= %1.2f' % noise_corr[sourcecell,targetcell],transform=ax.transAxes,ha='center',va='center',fontsize=8)

    NC = np.empty(len(oris))
    for iori,ori in enumerate(oris):
        idx_ori = np.where(ses.trialdata['Orientation']==ori)[0]
        NC[iori] = np.corrcoef(ses.respmat_res[sourcecell,idx_ori],ses.respmat_res[targetcell,idx_ori])[0,1]
    ax = axes[4]
    ax.plot(oris,NC,c='k',linewidth=2)
    ax.set_xticks(oris[::2],oris[::2].astype(int),rotation=45)
    ax.set_xlabel('Stimulus orientation')
    ax.set_ylabel('Noise correlation')
    ax.set_ylim([-0.2,1])
    ax.axhline(0, color='k', lw=0.5, ls=':')

    ax = axes[5]
    resp_product = minmax_scale(ses.meanresp_orig[sourcecell,:]) * minmax_scale(ses.meanresp_orig[targetcell,:])
    ax.scatter(resp_product,NC,c='k',s=8)
    ax.set_xlabel('Tuning product')
    ax.set_ylabel('Noise correlation')

    sns.despine(fig=fig, top=True, right=True, offset=3,trim=False)
    plt.tight_layout()
    return fig

prctile         = 75 #top quarter of tuned neurons (top 10% has no ortho-tuned pair with NC < -0.05 in V1-only data)
idx_tuned       = ses.celldata['tuning_var'].to_numpy()>np.percentile(ses.celldata['tuning_var'],prctile)
signal_filter   = np.outer(idx_tuned,idx_tuned)

#%% Strongly tuned pair with similar preferred orientation and high noise correlation:
sourcecells,targetcells = np.where(np.all((NC_avgperstim > 0.5,delta_pref == 0,signal_filter),axis=0))
if len(sourcecells)>0:
    ipair = np.random.choice(len(sourcecells))
    fig = plot_noise_pair(ses,sourcecells[ipair],targetcells[ipair],NC_avgperstim)
    my_savefig(fig, figdir, 'NC_example_isotuning_%s_cell%d_%d' % (ses.session_id,sourcecells[ipair],targetcells[ipair]))
else:
    print('No iso-tuned pair with noise correlation > 0.5')

#%% Strongly tuned pair with orthogonal preferred orientation and negative noise correlation:
sourcecells,targetcells = np.where(np.all((NC_avgperstim < -0.05,delta_pref == 90,signal_filter),axis=0))
if len(sourcecells)>0:
    ipair = np.random.choice(len(sourcecells))
    fig = plot_noise_pair(ses,sourcecells[ipair],targetcells[ipair],NC_avgperstim)
    my_savefig(fig, figdir, 'NC_example_orthotuning_%s_cell%d_%d' % (ses.session_id,sourcecells[ipair],targetcells[ipair]))
else:
    print('No ortho-tuned pair with noise correlation < -0.05')

#%% TODO (analysis plan 6.2.3-6.2.5): core test, per TF family (from the DT matrices in 06c)
# Predict per-stimulus noise correlation from DT*PC, from DT alone and from PC alone; compare
# variance explained (the product should outperform each factor; for a linear TF, DT is constant).
# Plot predicted vs observed (expected saturating relationship, bounded by 1) and compare the
# sigmoid with the power-law prediction.

#%% TODO (analysis plan 6.2.6): negative noise correlations
# Since f' >= 0, negative noise correlations should only occur for pairs where one neuron is
# negatively coupled (gamma < 0). Fraction of negative noise correlations by sign of gamma_i*gamma_j.

#%% TODO (analysis plan 6.2.7): repeat the prediction with per-stimulus noise covariance of z-scored responses.

#%% TODO (analysis plan 6.3): within-pair regression across stimuli
# For each pair, regress the per-stimulus noise covariance on f_i'(u_i(k)) * f_j'(u_j(k)) across the
# orientations (gamma_i*gamma_j is fixed within a pair). Distribution of slopes across pairs vs 0, and
# example sigmoid pairs where noise covariance peaks at intermediate rather than preferred orientations.

#%% TODO (analysis plan 9.2.3, Fig. 5): cross-area version
# Same DT*PC prediction for V1-PM pairs (and AL/RSP pairs); needs 06c run on dataset A_3_all instead of A_2_V1only.

#%% TODO: all sessions
# Loop over the NC_perstim_<session_id>.npz files in the 06c store to aggregate the analyses above.

