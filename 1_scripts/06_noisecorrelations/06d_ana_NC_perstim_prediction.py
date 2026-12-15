"""
Analysis of the per-stimulus noise correlations and TF fits computed in 06c (analysis plan 6.1-6.3):
example session (signal correlation and coupling product vs noise correlation, example pairs), and over
all sessions: the hockey stick by response level and TF exponent, prediction of per-stimulus noise
correlation and covariance from TF derivatives (DT) and input coupling (PC) per TF family, negative
correlations by coupling sign, and within-pair regression of noise covariance on DT across stimuli.
"""

#%% ###################################################
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy import stats
from scipy.stats import binned_statistic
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

#%% #####################################################################################################
# ALL SESSIONS: transfer-function based prediction of per-stimulus noise correlations
# Model (analysis plan 0.1): u_i(k,t) = theta_i(k) + gamma_i*P_-i(t) + b_i,  r_i = f_i(u_i) + noise.
# Linearised: Cov_ij(k) ~ gamma_i gamma_j f_i'(u_i(k)) f_j'(u_j(k)) Var(P|k), so
#   NC_ij(k) ~ gamma_i gamma_j f_i'(k) f_j'(k) Var(P|k) / (sigma_i(k) sigma_j(k))
# Predictors per pair and stimulus: PC = gamma_i*gamma_j (input coupling from the TF fit), DT = f_i'*f_j',
# DT*PC, and the full normalised prediction. All fits from 06c, per TF family.
# #######################################################################################################

#%% Load all sessions from the 06c store:
resultfiles = sorted([f for f in os.listdir(resultdir) if f.startswith('NC_perstim_') and f.endswith('.npz')])
session_ids = [f[len('NC_perstim_'):-4] for f in resultfiles]
nSes        = len(session_ids)
print('%d sessions in %s' % (nSes,resultdir))

res0        = np.load(os.path.join(resultdir,resultfiles[0]),allow_pickle=True)
nl_names    = list(res0['nl_names'])
nNL         = len(nl_names)
clrs_nl     = sns.color_palette('tab10',nNL)
max_pairs   = 200000    #random subsample of pairs per session for the pair x stimulus analyses
rng         = np.random.default_rng(0)

def corr_finite(x,y):
    ok = np.isfinite(x) & np.isfinite(y)
    if np.sum(ok)<10 or np.std(x[ok])==0 or np.std(y[ok])==0:
        return np.nan
    return np.corrcoef(x[ok],y[ok])[0,1]

def session_pairs(res,max_pairs=max_pairs):
    """Pair-level arrays (pairs x stimuli) for a random subsample of neuron pairs (upper triangle)."""
    N           = len(res['cell_id'])
    i,j         = np.triu_indices(N,k=1)
    if len(i)>max_pairs:
        sel     = rng.choice(len(i),max_pairs,replace=False)
        i,j     = i[sel],j[sel]
    nc          = res['NC_perstim'][i,j,:].astype(float)                #pairs x S
    sd_z        = res['sd_z']
    cov_z       = nc * sd_z[i] * sd_z[j]                                #noise covariance of z-scored responses
    return dict(i=i,j=j,nc=nc,cov_z=cov_z,sig_corr=res['sig_corr'][i,j],
                pc_out=res['coupling_product'][i,j])

def tf_predictors(res,pairs,inl):
    """Predictors of per-stimulus noise correlation / covariance for TF family inl (pairs x S)."""
    i,j         = pairs['i'],pairs['j']
    g           = res['tf_gamma'][:,inl]
    fp          = res['tf_fprime'][:,inl,:]
    PC          = np.repeat((g[i]*g[j])[:,None],fp.shape[1],axis=1)
    DT          = fp[i]*fp[j]
    sdP         = np.sqrt(res['varP'][i]*res['varP'][j])
    cov_norm    = PC*DT*sdP                                             #predicted covariance (fit units)
    full_corr   = cov_norm / (res['sd_norm'][i]*res['sd_norm'][j])      #predicted correlation
    full_cov_z  = cov_norm / (res['sd_norm_total'][i]*res['sd_norm_total'][j])[:,None] #predicted covariance, z units
    return dict(PC=PC,DT=DT,DTPC=PC*DT,Full=full_corr,Full_cov=full_cov_z)

#%% Fraction of neurons best fit by each TF family (training R2):
best_nl = []
for f in resultfiles:
    r2      = np.load(os.path.join(resultdir,f),allow_pickle=True)['tf_r2']
    best_nl.append(np.nanargmax(np.where(np.isnan(r2),-np.inf,r2),axis=1))
best_nl = np.concatenate(best_nl)
for inl,name in enumerate(nl_names):
    print('Best TF %s: %.1f%% of %d neurons' % (name,100*np.mean(best_nl==inl),len(best_nl)))

#%% Hockey stick in the data (analysis plan 6.1.2): stimulus-averaged noise vs signal correlation,
# split by response level (mean response at the preferred orientation, median split per session) and by
# fitted power-law exponent (median split), pairs where both neurons are in the same half
sc_binedges     = np.arange(-1,1.01,0.1)
sc_bins         = sc_binedges[:-1]+0.05
min_pairs       = 50
inl_pow         = nl_names.index('Power-law (p=2)')
hockey          = np.full((2,2,nSes,len(sc_bins)),np.nan) #split type x low/high x sessions x bins
for ises,f in enumerate(tqdm(resultfiles,desc='Hockey stick')):
    res         = np.load(os.path.join(resultdir,f),allow_pickle=True)
    nc_avg      = np.nanmean(res['NC_perstim'],axis=2)
    respref     = res['resp_meanori'].max(axis=1)
    p_exp       = res['tf_nlpar'][:,inl_pow,0]
    for isplit,var in enumerate([respref,p_exp]):
        high    = var >= np.nanmedian(var)  #>= : many power-law exponents sit at the fit bound (p=4)
        for il,nfilt in enumerate([~high,high]):
            pairfilter  = np.outer(nfilt,nfilt) & np.isfinite(nc_avg) & np.isfinite(res['sig_corr'])
            m = binned_statistic(res['sig_corr'][pairfilter],nc_avg[pairfilter],statistic='mean',bins=sc_binedges)[0]
            c = binned_statistic(res['sig_corr'][pairfilter],nc_avg[pairfilter],statistic='count',bins=sc_binedges)[0]
            m[c<min_pairs] = np.nan
            hockey[isplit,il,ises] = m

fig,axes = plt.subplots(1,2,figsize=(10*cm,4.8*cm),sharey=True)
for isplit,(title,labels) in enumerate([('Response at pref. ori',['Low','High']),
                                        ('Fitted power-law exponent',['Low p','High p'])]):
    ax = axes[isplit]
    handles = []
    for il,clr in enumerate(['#56B4E9','#E69F00']):
        handles.append(shaded_error(ax=ax,x=sc_bins,y=hockey[isplit,il],center='mean',error='sem',color=clr))
    ax.set_title(title,fontsize=7)
    ax.set_xlabel('Signal correlation')
    ax.legend(handles,labels,frameon=False,fontsize=6)
axes[0].set_ylabel('Noise correlation')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NC_vs_SC_hockeystick_data_%dsessions' % nSes)

#%% Core test (analysis plan 6.2.3-6.2.5, 6.2.7): correlation between each predictor and the observed
# per-stimulus noise correlation (or covariance of z-scored responses), pooled over pairs x stimuli, per session
predictors      = ['PC','DT','DTPC','Full']
pred_labels     = ['PC','DT','DT·PC','Full']
r_pred          = np.full((2,nSes,nNL,len(predictors)),np.nan)   #NC / cov x sessions x TF x predictor
r_base          = np.full((2,nSes,2),np.nan)                     #baselines: signal corr, output coupling product
binned_obs      = {}                                             #observed NC binned by predicted (Full)
pred_quantiles  = np.linspace(0,100,21)
for name in nl_names:
    binned_obs[name] = np.full((nSes,len(pred_quantiles)-1,2),np.nan)

for ises,f in enumerate(tqdm(resultfiles,desc='TF predictions')):
    res     = np.load(os.path.join(resultdir,f),allow_pickle=True)
    pairs   = session_pairs(res)
    S       = pairs['nc'].shape[1]
    for io,obs in enumerate([pairs['nc'],pairs['cov_z']]):
        r_base[io,ises,0] = corr_finite(np.repeat(pairs['sig_corr'][:,None],S,axis=1).ravel(),obs.ravel())
        r_base[io,ises,1] = corr_finite(np.repeat(pairs['pc_out'][:,None],S,axis=1).ravel(),obs.ravel())
    for inl,name in enumerate(nl_names):
        pr = tf_predictors(res,pairs,inl)
        for ip,p in enumerate(predictors):
            r_pred[0,ises,inl,ip] = corr_finite(pr[p].ravel(),pairs['nc'].ravel())
            r_pred[1,ises,inl,ip] = corr_finite((pr['Full_cov'] if p=='Full' else pr[p]).ravel(),pairs['cov_z'].ravel())
        x,y     = pr['Full'].ravel(),pairs['nc'].ravel()
        ok      = np.isfinite(x) & np.isfinite(y)
        if np.sum(ok)>1000:
            edges = np.percentile(x[ok],pred_quantiles)
            idx   = np.clip(np.digitize(x[ok],edges[1:-1]),0,len(edges)-2)
            binned_obs[name][ises,:,0] = [np.mean(x[ok][idx==b]) for b in range(len(edges)-1)]
            binned_obs[name][ises,:,1] = [np.mean(y[ok][idx==b]) for b in range(len(edges)-1)]

for io,obsname in enumerate(['noise correlation','noise covariance (z-scored)']):
    print('Correlation with per-stimulus %s (mean over %d sessions):' % (obsname,nSes))
    print('  baselines: signal corr %.3f, output coupling product %.3f' % tuple(np.nanmean(r_base[io],axis=0)))
    for inl,name in enumerate(nl_names):
        print('  %-16s' % name + '  '.join(['%s %.3f' % (pl,np.nanmean(r_pred[io,:,inl,ip])) for ip,pl in enumerate(pred_labels)]))
#Does the product outperform each factor? (best non-linear family by Full prediction)
inl_best = np.nanargmax(np.nanmean(r_pred[0,:,:,3],axis=0))
for ip in [0,1]:
    ok = np.isfinite(r_pred[0,:,inl_best,2]) & np.isfinite(r_pred[0,:,inl_best,ip])
    print('%s: DT*PC vs %s, Wilcoxon p=%.2g (n=%d sessions)' % (nl_names[inl_best],predictors[ip],
          stats.wilcoxon(r_pred[0,ok,inl_best,2],r_pred[0,ok,inl_best,ip])[1],np.sum(ok)))
for name in ['Sigmoid','Power-law (p=2)','Exp']:
    a,b = r_pred[0,:,nl_names.index(name),3],r_pred[0,:,nl_names.index('Linear'),3]
    print('Full prediction %s vs Linear: Wilcoxon p=%.2g' % (name,stats.wilcoxon(a,b)[1]))
a,b = r_pred[0,:,nl_names.index('Sigmoid'),3],r_pred[0,:,nl_names.index('Power-law (p=2)'),3]
print('Full prediction Sigmoid (%.3f) vs Power law (%.3f): Wilcoxon p=%.2g' % (np.mean(a),np.mean(b),stats.wilcoxon(a,b)[1]))

#%% Figure: prediction performance per TF family and predictor, and observed vs predicted
fig,axes = plt.subplots(1,3,figsize=(18*cm,5*cm),gridspec_kw={'width_ratios':[1.3,1.3,1]})
width = 0.8/len(predictors)
clrs_pred = ['#0072B2','#009E73','#E69F00','#D55E00']
for io,(ax,title) in enumerate(zip(axes[:2],['Per-stimulus noise correlation','Per-stimulus noise covariance (z)'])):
    for ip,pl in enumerate(pred_labels):
        x = np.arange(nNL) + (ip-(len(predictors)-1)/2)*width
        ax.bar(x,np.nanmean(r_pred[io,:,:,ip],axis=0),width=width,color=clrs_pred[ip],label=pl)
        ax.errorbar(x,np.nanmean(r_pred[io,:,:,ip],axis=0),yerr=np.nanstd(r_pred[io,:,:,ip],axis=0)/np.sqrt(nSes),
                    fmt='none',color='k',lw=0.5)
    ax.axhline(np.nanmean(r_base[io,:,0]),color='grey',ls='--',lw=0.75,label='Signal corr.')
    ax.axhline(np.nanmean(r_base[io,:,1]),color='k',ls=':',lw=0.75,label='Output coupling')
    ax.set_xticks(np.arange(nNL))
    ax.set_xticklabels(nl_names,rotation=45,ha='right',fontsize=6)
    ax.set_ylabel('Correlation with observed')
    ax.set_title(title,fontsize=7)
axes[0].legend(frameon=False,fontsize=5,ncol=2)
ax = axes[2]
for name in ['Linear','Power-law (p=2)','Exp','Sigmoid']:
    inl = nl_names.index(name)
    x,y = np.nanmean(binned_obs[name][:,:,0],axis=0),np.nanmean(binned_obs[name][:,:,1],axis=0)
    ax.plot(x/np.nanmax(np.abs(x)),y,'o-',ms=2,lw=1,color=clrs_nl[inl],label=name)
ax.set_xlabel('Predicted NC (norm., quantile bins)')
ax.set_ylabel('Observed noise correlation')
ax.legend(frameon=False,fontsize=6)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NCperstim_TFprediction_%dsessions' % nSes)

#%% Negative noise correlations (analysis plan 6.2.6): since f' >= 0, negative correlations should only
# arise for pairs with gamma_i*gamma_j < 0. Fraction of significantly negative per-stimulus noise correlations
# (r < -2/sqrt(trials per stimulus)) by sign of the input coupling product.
inl_sign    = inl_best
signgroups  = ['Both +','Mixed','Both -']
frac_neg    = np.full((nSes,len(signgroups)),np.nan)
mean_nc     = np.full((nSes,len(signgroups)),np.nan)
frac_neg_gamma = np.full(nSes,np.nan)
ntrials_ses = {s.session_id:s.trialdata['Orientation'].value_counts().min() for s in data['sessions']}
for ises,f in enumerate(resultfiles):
    res     = np.load(os.path.join(resultdir,f),allow_pickle=True)
    pairs   = session_pairs(res)
    ntrials = ntrials_ses[session_ids[ises]]
    g       = res['tf_gamma'][:,inl_sign]
    frac_neg_gamma[ises] = np.mean(g<0)
    sgn     = np.sign(g[pairs['i']]) + np.sign(g[pairs['j']])
    for ig,filt in enumerate([sgn==2,sgn==0,sgn==-2]):
        x = pairs['nc'][filt].ravel()
        x = x[np.isfinite(x)]
        if len(x)>100:
            frac_neg[ises,ig] = np.mean(x < -2/np.sqrt(ntrials))
            mean_nc[ises,ig]  = np.mean(x)
print('Neurons with negative input coupling (%s fit): %.1f%% (mean over sessions)' % (nl_names[inl_sign],100*np.nanmean(frac_neg_gamma)))
for ig,gl in enumerate(signgroups):
    print('%s: fraction significantly negative NC %.3f +- %.3f, mean NC %.4f (n=%d sessions)' % (gl,np.nanmean(frac_neg[:,ig]),
          np.nanstd(frac_neg[:,ig])/np.sqrt(np.sum(~np.isnan(frac_neg[:,ig]))),np.nanmean(mean_nc[:,ig]),np.sum(~np.isnan(frac_neg[:,ig]))))
ok = ~np.isnan(frac_neg[:,0]) & ~np.isnan(frac_neg[:,1])
print('Mixed vs both +: Wilcoxon p=%.2g' % stats.wilcoxon(frac_neg[ok,1],frac_neg[ok,0])[1])

fig,ax = plt.subplots(1,1,figsize=(5*cm,4.8*cm))
for ig in range(len(signgroups)):
    vals = frac_neg[:,ig]
    ax.scatter(np.full(nSes,ig)+rng.uniform(-0.1,0.1,nSes),vals,s=5,color='grey')
    ax.errorbar(ig,np.nanmean(vals),yerr=np.nanstd(vals)/np.sqrt(np.sum(~np.isnan(vals))),color='k',marker='o',ms=3)
ax.set_xticks(range(len(signgroups)))
ax.set_xticklabels([r'$\gamma_i\gamma_j$: ' + s for s in signgroups],rotation=30,ha='right',fontsize=6)
ax.set_ylabel('Fraction sign. negative NC')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NCperstim_negative_by_couplingsign_%dsessions' % nSes)

#%% Within-pair regression across stimuli (analysis plan 6.3): for a fixed pair gamma_i*gamma_j is constant,
# so only the TF-derivative term varies across stimuli. Per pair, correlation (across the 16 stimuli) between
# the noise covariance of z-scored responses and DT_ij(k) = f_i'(k) f_j'(k); pairs with both gamma > 0 and
# varying DT. Null: same with the stimulus labels of DT permuted within each pair.
families_wp = ['Power-law (p=2)','Exp','Sigmoid','Softplus']
r_within    = np.full((nSes,len(families_wp),2),np.nan)    #median within-pair r: data, shuffled
r_within_all = {name:[] for name in families_wp}
def rowcorr(x,y):
    xc,yc = x-x.mean(axis=1,keepdims=True),y-y.mean(axis=1,keepdims=True)
    return np.sum(xc*yc,axis=1)/np.sqrt(np.sum(xc**2,axis=1)*np.sum(yc**2,axis=1))
for ises,f in enumerate(tqdm(resultfiles,desc='Within-pair regression')):
    res     = np.load(os.path.join(resultdir,f),allow_pickle=True)
    pairs   = session_pairs(res)
    for ifam,name in enumerate(families_wp):
        inl     = nl_names.index(name)
        g       = res['tf_gamma'][:,inl]
        DT      = tf_predictors(res,pairs,inl)['DT']
        keep    = (g[pairs['i']]>0) & (g[pairs['j']]>0) & np.all(np.isfinite(DT),axis=1) & \
                  np.all(np.isfinite(pairs['cov_z']),axis=1) & (np.std(DT,axis=1)>0)
        if np.sum(keep)<100: continue
        y,x     = pairs['cov_z'][keep],DT[keep]
        r       = rowcorr(x,y)
        xs      = np.take_along_axis(x,rng.permuted(np.tile(np.arange(x.shape[1]),(x.shape[0],1)),axis=1),axis=1)
        r_within[ises,ifam] = [np.nanmedian(r),np.nanmedian(rowcorr(xs,y))]
        r_within_all[name].append(r)
for ifam,name in enumerate(families_wp):
    ok = ~np.isnan(r_within[:,ifam,0])
    print('%s: median within-pair r = %.3f (shuffled %.3f), data vs shuffled Wilcoxon p=%.2g (n=%d sessions)' % (
          name,np.nanmean(r_within[:,ifam,0]),np.nanmean(r_within[:,ifam,1]),
          stats.wilcoxon(r_within[ok,ifam,0],r_within[ok,ifam,1])[1],np.sum(ok)))

fig,axes = plt.subplots(1,2,figsize=(11*cm,4.8*cm),gridspec_kw={'width_ratios':[1.3,1]})
ax = axes[0]
for ifam,name in enumerate(families_wp):
    r = np.concatenate(r_within_all[name]) if len(r_within_all[name]) else np.array([])
    ax.hist(r,bins=np.linspace(-1,1,41),histtype='step',density=True,color=clrs_nl[nl_names.index(name)],label=name)
ax.axvline(0,color='k',ls=':',lw=0.5)
ax.set_xlabel(r"Within-pair r(cov$_{ij}$(k), DT$_{ij}$(k))")
ax.set_ylabel('Density')
ax.legend(frameon=False,fontsize=6)
ax = axes[1]
for ifam,name in enumerate(families_wp):
    for isd,mk in enumerate(['o','x']):
        ax.scatter(np.full(nSes,ifam)+[-0.15,0.15][isd],r_within[:,ifam,isd],s=6,marker=mk,
                   color=clrs_nl[nl_names.index(name)] if isd==0 else 'grey')
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xticks(range(len(families_wp)))
ax.set_xticklabels(families_wp,rotation=45,ha='right',fontsize=6)
ax.set_ylabel('Median within-pair r\n(o data, x shuffled)')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NCperstim_withinpair_DT_%dsessions' % nSes)

#%% Example pairs (example session): noise covariance across stimuli vs sigmoid DT, for pairs where DT peaks
# at an orientation that is neither neuron's preferred orientation (saturation at the preferred stimulus)
inl         = nl_names.index('Sigmoid')
res_ex      = np.load(resultfile,allow_pickle=True)
N_ex        = len(res_ex['cell_id'])
g_ex        = res_ex['tf_gamma'][:,inl]
fp_ex       = res_ex['tf_fprime'][:,inl,:]
pref_k      = np.argmax(res_ex['resp_meanori'],axis=1)
cand        = np.where((g_ex>0) & (res_ex['tuning_var']>np.percentile(res_ex['tuning_var'],75)))[0]
i,j         = np.meshgrid(cand,cand,indexing='ij')
i,j         = i[i<j],j[i<j]
DT_ex       = fp_ex[i]*fp_ex[j]
cov_ex      = res_ex['NC_perstim'][i,j,:]*res_ex['sd_z'][i]*res_ex['sd_z'][j]
kpeak       = np.argmax(DT_ex,axis=1)
r_ex        = rowcorr(DT_ex,cov_ex)
intermediate = (kpeak!=pref_k[i]) & (kpeak!=pref_k[j]) & (pref_k[i]==pref_k[j]) & np.isfinite(r_ex)
order       = np.argsort(-np.where(intermediate,r_ex,-np.inf))[:3]
if np.sum(intermediate)>0:
    fig,axes = plt.subplots(1,3,figsize=(15*cm,4.5*cm))
    for ax,ip in zip(axes,order):
        a,b = i[ip],j[ip]
        ax.plot(oris,cov_ex[ip],'k-o',ms=2,lw=1,label='Noise cov.')
        ax2 = ax.twinx()
        ax2.plot(oris,DT_ex[ip],color=clrs_nl[inl],lw=1,label="f'f' (sigmoid)")
        for n,ls in [(a,'--'),(b,':')]:
            tc = res_ex['resp_meanori'][n]
            ax2.plot(oris,tc/tc.max()*DT_ex[ip].max(),color='grey',ls=ls,lw=0.75)
        ax.set_title('cells %d,%d: r=%.2f' % (a,b,r_ex[ip]),fontsize=6)
        ax.set_xticks(oris[::4])
        ax.set_xlabel('Orientation (deg)')
    axes[0].set_ylabel('Noise covariance (z)')
    ax2.set_ylabel("f'f' / tuning (grey)",color=clrs_nl[inl])
    sns.despine(fig=fig,top=True,right=False,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,'NCperstim_examples_sigmoid_intermediate_%s' % example_session_id)
else:
    print('No sigmoid pairs with DT peak at an intermediate orientation')

#%% TODO (analysis plan 9.2.3, Fig. 5): cross-area version
# Same DT*PC prediction for V1-PM pairs (and AL/RSP pairs); needs 06c run on dataset A_3_all instead of A_2_V1only.

