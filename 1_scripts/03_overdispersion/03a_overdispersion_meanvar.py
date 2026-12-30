"""
Single-neuron overdispersion and the mean-variance relationship (analysis plan 5.1) in mouse V1 (calcium,
deconvolved) and in spiking data (macaque V1/V2 Utah arrays B and D, Allen Neuropixels E): variance vs mean
per neuron x stimulus with power-law fit, per-neuron mean-variance exponent, Fano factor, and the gain
variance of the modulated Poisson model (Goris et al. 2014), each related to population coupling (PC_out)
and response level (choristers: strongly coupled and strongly driven neurons).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir
from sharedgain.figlib import save_legend_stats

figdir = pipeline_dir('03a_overdispersion_meanvar','out')

#%% Datasets: name -> (file, factor converting respmat to spike counts, None for calcium data)
# B: mean over 899 1-ms bins (101-999 ms after onset) -> x899 = spike count. D: spike counts. E: spikes in 0-1 s.
datasets = {'Mouse V1 (Ca2+)':      ('dataset_A_2_V1only',None),
            'Macaque V1/V2 (B)':    ('dataset_B_2_all',899),
            'Macaque V1 (D)':       ('dataset_D_2_all',1),
            'Mouse Neuropixels (E)':('dataset_E_1_exampleses',1)}

def load_dataset(fname,countfactor):
    sessions = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),fname + '.npz'),allow_pickle=True)['sessions']
    if countfactor is not None:
        for ses in sessions:
            ses.respmat = np.round(ses.respmat*countfactor)
    return sessions

#%% Functions
def mean_var_per_stim(ses):
    """Mean and variance (ddof=1) of each neuron's response per stimulus condition (neurons x stimuli),
    and the stimulus index of each trial."""
    ori         = ses.trialdata['Orientation'].to_numpy()
    oris        = np.unique(ori)
    stim_ids    = np.searchsorted(oris,ori)
    mu          = np.stack([ses.respmat[:,stim_ids==k].mean(axis=1) for k in range(len(oris))],axis=1)
    va          = np.stack([ses.respmat[:,stim_ids==k].var(axis=1,ddof=1) for k in range(len(oris))],axis=1)
    return mu,va,stim_ids

def meanvar_exponent(mu,va):
    """Slope of log variance vs log mean across stimulus conditions (one neuron)."""
    ok = (mu>0) & (va>0)
    return np.polyfit(np.log10(mu[ok]),np.log10(va[ok]),1)[0] if np.sum(ok)>=4 else np.nan

def gainvar_moment(mu,va):
    """Gain variance of the modulated Poisson model, var = k*mu + sigma_G^2*mu^2, with free k (unknown spike
    count scale for calcium data): intercept of the regression of var/mu^2 on 1/mu. Scale invariant."""
    ok = (mu>0) & (va>0)
    if np.sum(ok)<4: return np.nan
    return np.polyfit(1/mu[ok],va[ok]/mu[ok]**2,1)[1]

def gainvar_nb(r,stim_ids):
    """Goris et al. (2014): spike counts negative binomial (Poisson with gamma-distributed gain of mean 1 and
    variance sigma_G^2), stimulus means free (= empirical means), sigma_G^2 by maximum likelihood (one neuron)."""
    mu = np.array([r[stim_ids==k].mean() for k in range(stim_ids.max()+1)])[stim_ids]
    ok = mu>0
    r,mu = r[ok],mu[ok]
    def nll(logs2):
        s2 = np.exp(logs2); n = 1/s2
        return -np.sum(gammaln(r+n) - gammaln(n) - gammaln(r+1) + n*np.log(n/(n+mu)) + r*np.log(mu/(n+mu)))
    opt = minimize_scalar(nll,bounds=(-12,3),method='bounded')
    return np.exp(opt.x)

#%% Compute per-neuron metrics for all datasets:
celldata_all    = []
ds_info         = {}    #dataset -> number of sessions and animals, for the figure legends
legend_rows     = []    #(tag, key, value) statistics for the figure legends (fig_3.py, fig_s3.py)
legend_tags     = {'Mouse V1 (Ca2+)':'A2_V1','Macaque V1 (D)':'D'}
meanvar_all     = {}    #dataset -> (mean, variance, PC) per neuron x stimulus, for the scatter plots
for dname,(fname,countfactor) in datasets.items():
    sessions = load_dataset(fname,countfactor)
    mv = []
    for ses in sessions:
        mu,va,stim_ids  = mean_var_per_stim(ses)
        cd              = ses.celldata[['pop_coupling','tuning_var']].copy().reset_index(drop=True)
        gosi            = ses.celldata['gOSI'].to_numpy() if 'gOSI' in ses.celldata else np.full(len(cd),np.nan)
        cd['welltuned'] = gosi >= np.nanmedian(gosi)    #top 50% gOSI within the session
        cd['dataset']   = dname
        cd['session_id']= ses.session_id
        with np.errstate(divide='ignore',invalid='ignore'):
            cd['fano']  = np.nanmean(np.where(mu>0,va/mu,np.nan),axis=1)
            cd['cv']    = np.nanmean(np.where(mu>0,np.sqrt(va)/mu,np.nan),axis=1)
        cd['meanresp']  = np.nanmean(mu,axis=1)
        cd['maxresp']   = np.nanmax(mu,axis=1)
        cd['exponent']  = [meanvar_exponent(mu[i],va[i]) for i in range(len(cd))]
        cd['sigmaG2']   = [gainvar_moment(mu[i],va[i]) for i in range(len(cd))]
        if countfactor is not None:
            cd['sigmaG2_nb'] = [gainvar_nb(ses.respmat[i],stim_ids) for i in range(len(cd))]
        celldata_all.append(cd)
        mv.append((mu,va,np.repeat(cd['pop_coupling'].to_numpy()[:,None],mu.shape[1],axis=1),
                   np.repeat(cd['welltuned'].to_numpy()[:,None],mu.shape[1],axis=1)))
    meanvar_all[dname] = [np.concatenate([m[j].ravel() for m in mv]) for j in range(4)]
    ds_info[dname]     = dict(n_sessions=len(sessions),n_animals=len({getattr(s_,'animal_id',s_.session_id) for s_ in sessions}),
                              n_stim=sessions[0].trialdata['Orientation'].nunique(),
                              n_trials_min=min(s_.respmat.shape[1] for s_ in sessions),n_trials_max=max(s_.respmat.shape[1] for s_ in sessions))
    print('%s: %d sessions, %d neurons' % (dname,len(sessions),np.sum([len(s.celldata) for s in sessions])))
celldata = pd.concat(celldata_all).reset_index(drop=True)
celldata.to_csv(os.path.join(figdir,'overdispersion_metrics_per_neuron.csv'),index=False)

#%% Statistics: relation of each metric to population coupling and response level
for dname in datasets:
    cd = celldata[celldata['dataset']==dname]
    print('=== %s (n=%d neurons)' % (dname,len(cd)))
    if datasets[dname][1] is not None:
        print('  Fano factor: median %.2f, fraction > 1: %.2f' % (np.nanmedian(cd['fano']),np.nanmean(cd['fano']>1)))
    for metric in ['fano','exponent','sigmaG2'] + (['sigmaG2_nb'] if datasets[dname][1] is not None else []):
        r_pc    = stats.spearmanr(cd[metric],cd['pop_coupling'],nan_policy='omit')
        r_resp  = stats.spearmanr(cd[metric],cd['maxresp'],nan_policy='omit')
        #partial: coupling controlling for response level (rank-based)
        d       = cd[[metric,'pop_coupling','maxresp']].dropna().rank()
        res_m   = d[metric] - np.polyval(np.polyfit(d['maxresp'],d[metric],1),d['maxresp'])
        res_pc  = d['pop_coupling'] - np.polyval(np.polyfit(d['maxresp'],d['pop_coupling'],1),d['maxresp'])
        print('  %-10s median %.3g | rho(PC)=%.2f (p=%.1g), rho(max resp)=%.2f, partial rho(PC | resp)=%.2f' % (
              metric,np.nanmedian(cd[metric]),r_pc[0],r_pc[1],r_resp[0],np.corrcoef(res_m,res_pc)[0,1]))
    sesr = [stats.spearmanr(g['fano'],g['pop_coupling'],nan_policy='omit')[0] for _,g in cd.groupby('session_id') if len(g)>20]
    if len(sesr)>=5:
        print('  rho(FF,PC) per session: %.2f +- %.2f, Wilcoxon p=%.2g (n=%d sessions)' % (np.mean(sesr),np.std(sesr)/np.sqrt(len(sesr)),stats.wilcoxon(sesr)[1],len(sesr)))

#%% Figures: spread vs mean per neuron x stimulus, well-tuned neurons only (top 50% gOSI per session).
# Equal log axes so the diagonal is at 45 deg. Two versions each: scatter colored by population coupling, and
# 2D density with the median per log-spaced bin of the mean.
# - Mouse V1 (A_2), s.d. vs mean: diagonal s.d. = mean (CV = 1); slope 1 is what pure multiplicative gain
#   predicts, Poisson-like noise gives 0.5. Calcium is in a.u., so only the slope is interpretable. (Fig 3)
# - Macaque V1 (D), variance vs mean: spike counts, so the diagonal var = mean is the Poisson prediction and
#   points above it are overdispersed. (Fig S3)
def plot_spread_vs_mean(dname,quantity,title,units,savename):
    mu,va,pc,wt = meanvar_all[dname]
    ok          = (mu>0) & (va>0) & np.isfinite(pc) & wt.astype(bool)
    mu,va,pc    = mu[ok],va[ok],pc[ok]
    y           = np.sqrt(va) if quantity=='sd' else va
    ylabel      = 's.d.' if quantity=='sd' else 'Variance'
    difflabel   = 's.d. = mean' if quantity=='sd' else 'var = mean (Poisson)'
    lims        = [min(np.percentile(mu,0.5),np.percentile(y,0.5)),max(np.percentile(mu,99.5),np.percentile(y,99.5))]
    a,b         = np.polyfit(np.log10(mu),np.log10(y),1)[::-1]
    xfit        = np.logspace(np.log10(lims[0]),np.log10(lims[1]),50)
    print('%s, well-tuned neurons: %d neuron x stimulus points, %s = %.2f mean^%.2f, median %s/mean %.2f' % (
          dname,len(mu),ylabel,10**a,b,ylabel,np.median(y/mu)))
    tag = legend_tags[dname]
    cdw = celldata[(celldata['dataset']==dname) & celldata['welltuned'].astype(bool)]
    legend_rows.extend([(tag,'spread_n_points',len(mu)),(tag,'spread_n_neurons',len(cdw)),
                        (tag,'spread_slope',b),(tag,'spread_median_ratio',np.median(y/mu))])
    for version in ['scatter','density']:
        fig,ax = plt.subplots(1,1,figsize=panel_figsize(1,1))
        if version=='scatter':
            order   = np.random.default_rng(0).permutation(len(pc))    #random draw order, no coupling on top
            sc      = ax.scatter(mu[order],y[order],c=pc[order],s=0.5 if len(mu)>20000 else 2,alpha=0.5,
                                 cmap='viridis',linewidth=0,rasterized=True,
                                 vmin=np.percentile(pc,5),vmax=np.percentile(pc,95))
            cb      = fig.colorbar(sc,ax=ax,fraction=0.05)
            cb.set_label('Pop. coupling',fontsize=6)
            lw_diag = 1.25
        else:
            hb      = ax.hexbin(mu,y,xscale='log',yscale='log',gridsize=50 if len(mu)>20000 else 30,bins='log',
                                mincnt=1,cmap='Blues',extent=np.log10([lims[0],lims[1],lims[0],lims[1]]),
                                linewidths=0,rasterized=True)
            cb      = fig.colorbar(hb,ax=ax,fraction=0.05)
            cb.set_label('Count',fontsize=6)
            #binned estimator: median per log-spaced bin of the mean
            edges   = np.logspace(np.log10(lims[0]),np.log10(lims[1]),16)
            ibin    = np.digitize(mu,edges)-1
            xb      = np.sqrt(edges[:-1]*edges[1:])
            yb      = np.array([np.median(y[ibin==k]) if np.sum(ibin==k)>=20 else np.nan for k in range(len(xb))])
            ax.plot(xb,yb,'o-',color='tab:red',ms=2,lw=1,label='median per bin')
            lw_diag = 0.625
        ax.plot(lims,lims,color='k',lw=lw_diag,label=difflabel)
        ax.plot(xfit,10**a*xfit**b,color='tab:orange',ls='--',lw=1,label='fit: slope %.2f' % b)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect('equal')
        ax.set_xlabel('Mean (%s)' % units); ax.set_ylabel('%s (%s)' % (ylabel,units if quantity=='sd' else units+'$^2$'))
        ax.set_title(title,fontsize=7)
        ax.legend(frameon=False,fontsize=5,loc='upper left' if quantity=='sd' else 'lower right')
        sns.despine(ax=ax,top=True,right=True,offset=3)
        plt.tight_layout()
        my_savefig(fig,figdir,'%s_%s' % (savename.split('_',1)[0]+'_'+version,savename.split('_',1)[1]))

plot_spread_vs_mean('Mouse V1 (Ca2+)','sd','Mouse V1, top 50% gOSI','a.u.','MeanSD_A2_V1_welltuned')
plot_spread_vs_mean('Macaque V1 (D)','var','Macaque V1 (D), top 50% gOSI','spikes','MeanVariance_D_welltuned')

#%% Figures: variability vs population coupling per neuron, all neurons. Mouse V1 (A_2): CV = s.d./mean
# (calcium a.u., so CV instead of the Fano factor; Fig 3). Macaque V1 (D): Fano factor of spike counts, with the
# Poisson line FF = 1 (Fig S3). Per-neuron values (mean over stimuli), median and IQR per coupling decile.
def plot_variability_vs_coupling(dname,metric,ylabel,title,savename,poisson=False):
    cd      = celldata[celldata['dataset']==dname].dropna(subset=[metric,'pop_coupling'])
    x,y     = cd['pop_coupling'].to_numpy(),cd[metric].to_numpy()
    r,pval  = stats.spearmanr(x,y)
    q       = pd.qcut(pd.Series(x).rank(method='first'),10,labels=False).to_numpy()
    xb      = np.array([np.median(x[q==k]) for k in range(10)])
    yb      = np.array([np.median(y[q==k]) for k in range(10)])
    lo,hi   = [np.array([np.percentile(y[q==k],p) for k in range(10)]) for p in (25,75)]
    print('%s: %s vs coupling, n=%d neurons, Spearman rho=%.2f (p=%.1g)' % (dname,metric,len(x),r,pval))
    tag  = legend_tags[dname]
    sesr = [stats.spearmanr(g_['pop_coupling'],g_[metric])[0] for _,g_ in cd.groupby('session_id') if len(g_)>20]
    legend_rows.extend([(tag,'coupling_n_neurons',len(x)),(tag,'coupling_rho',r),(tag,'coupling_p',pval),
                        (tag,'coupling_median_lowdecile',yb[0]),(tag,'coupling_median_highdecile',yb[-1]),
                        (tag,'coupling_median_all',np.median(y))])
    if len(sesr)>=5:
        legend_rows.extend([(tag,'coupling_rho_session_mean',np.mean(sesr)),(tag,'coupling_rho_session_sem',np.std(sesr)/np.sqrt(len(sesr))),
                            (tag,'coupling_rho_session_p',stats.wilcoxon(sesr)[1])])
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize(1,1))
    ax.scatter(x,y,s=0.5 if len(x)>2000 else 2,color='grey',alpha=0.3,linewidth=0,rasterized=True)
    ax.fill_between(xb,lo,hi,color='tab:red',alpha=0.2,lw=0)
    ax.plot(xb,yb,'o-',color='tab:red',ms=2,lw=1,label='median per decile')
    if poisson:
        ax.axhline(1,color='k',lw=0.625,label='Poisson (FF = 1)')
    ax.set_ylim(np.percentile(y,[0.5,99.5]) * np.array([0.9,1.1]))
    ax.set_xlabel('Population coupling'); ax.set_ylabel(ylabel)
    ax.set_title('%s\n' % title + r'$\rho$ = %.2f, p = %.1g, n = %d' % (r,pval,len(x)),fontsize=6)
    ax.legend(frameon=False,fontsize=5,loc='upper left')
    sns.despine(ax=ax,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,savename)

plot_variability_vs_coupling('Mouse V1 (Ca2+)','cv','CV (s.d./mean)','Mouse V1','CV_vs_coupling_A2_V1')
plot_variability_vs_coupling('Macaque V1 (D)','fano','Fano factor','Macaque V1 (D)','Fano_vs_coupling_D',poisson=True)

#%% Figures: variability as a function of both response level and population coupling. Per neuron x stimulus
# (all neurons): log-spaced bins of the mean response (x) and quantile bins of population coupling (y); color =
# median CV (mouse V1, A_2) or Fano factor (macaque V1, D) per bin. Mean and coupling are clipped to their 1st-99th
# percentile first, so the outer bins do not stretch over the sparse tails. Bins with < 20 points are left empty.
# Prediction: highest for strongly driven, strongly coupled neurons (choristers).
def plot_variability_by_mean_coupling(dname,quantity,label,title,units,savename,nbins=10):
    mu,va,pc,wt = meanvar_all[dname]
    ok          = (mu>0) & (va>0) & np.isfinite(pc)
    mu,va,pc    = mu[ok],va[ok],pc[ok]
    mlo,mhi     = np.percentile(mu,[1,99])
    plo,phi     = np.percentile(pc,[1,99])
    inr         = (mu>=mlo) & (mu<=mhi) & (pc>=plo) & (pc<=phi)
    mu,va,pc    = mu[inr],va[inr],pc[inr]
    z           = np.sqrt(va)/mu if quantity=='cv' else va/mu
    xedges      = np.geomspace(mlo,mhi,nbins+1)
    yedges      = np.quantile(pc,np.linspace(0,1,nbins+1))
    ix          = np.clip(np.searchsorted(xedges,mu,side='right')-1,0,nbins-1)
    iy          = np.clip(np.searchsorted(yedges,pc,side='right')-1,0,nbins-1)
    M           = np.full((nbins,nbins),np.nan)    #rows: coupling bins, columns: mean bins
    for i in range(nbins):
        for j in range(nbins):
            sel = (iy==i) & (ix==j)
            if np.sum(sel)>=20:
                M[i,j] = np.median(z[sel])
    print('%s: %s by mean x coupling (%d x %d bins, %d points in 1-99th pct): low mean & low coupling %.2f, high mean & high coupling %.2f, high mean & low coupling %.2f' % (
          dname,quantity,nbins,nbins,len(z),M[0,0],M[-1,-1],M[0,-1]))
    #coupling dependence at matched response level: Spearman rho(variability, coupling) within each mean bin
    rho_col = np.array([stats.spearmanr(pc[ix==j],z[ix==j])[0] for j in range(nbins) if np.sum(ix==j)>=50])
    print('   within mean bins: rho(%s, coupling) median %.2f (range %.2f to %.2f), %d of %d bins positive' % (
          quantity,np.median(rho_col),rho_col.min(),rho_col.max(),np.sum(rho_col>0),len(rho_col)))
    tag = legend_tags[dname]
    legend_rows.extend([(tag,'meanxpc_rho_within_median',np.median(rho_col)),(tag,'meanxpc_rho_within_min',rho_col.min()),
                        (tag,'meanxpc_rho_within_max',rho_col.max()),(tag,'meanxpc_rho_within_npos',np.sum(rho_col>0)),
                        (tag,'meanxpc_rho_within_nbins',len(rho_col))])
    legend_rows.extend([(tag,'meanxpc_n_points',len(z)),(tag,'meanxpc_nbins',nbins),
                        (tag,'meanxpc_lowlow',M[0,0]),(tag,'meanxpc_highhigh',M[-1,-1]),
                        (tag,'meanxpc_lowmean_highpc',M[-1,0]),(tag,'meanxpc_highmean_lowpc',M[0,-1])])
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize(1,1))
    qm      = ax.pcolormesh(xedges,yedges,M,cmap='magma',shading='flat',rasterized=True)
    ax.set_xscale('log')
    subs    = (1,2,5) if np.log10(mhi/mlo)<2 else (1,)   #labelled ticks at 1-2-5 when the range spans < 2 decades
    ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10,subs=subs))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,_: '%g' % v))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('Mean response (%s)' % units); ax.set_ylabel('Population coupling')
    ax.set_title(title,fontsize=7)
    cb      = fig.colorbar(qm,ax=ax,fraction=0.05)
    cb.set_label(label,fontsize=6)
    sns.despine(ax=ax,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,savename)

plot_variability_by_mean_coupling('Mouse V1 (Ca2+)','cv','CV (s.d./mean)','Mouse V1','a.u.','CV_mean_x_coupling_A2_V1',nbins=10)
plot_variability_by_mean_coupling('Macaque V1 (D)','fano','Fano factor','Macaque V1 (D)','spikes','Fano_mean_x_coupling_D',nbins=6)

#%% Save the statistics for the figure legends (read by 99_figures/fig_3.py and fig_s3.py):
for dname,tag in legend_tags.items():
    for k,v in ds_info[dname].items():
        legend_rows.append((tag,k,v))
    legend_rows.append((tag,'n_neurons',np.sum(celldata['dataset']==dname)))
save_legend_stats(legend_rows,os.path.join(figdir,'legend_stats.csv'))

#%% Figure: Fano factor, mean-variance exponent and gain variance vs population coupling (binned, per dataset)
metrics         = {'fano':'Fano factor','exponent':'Mean-var. exponent','sigmaG2':r'Gain var. $\sigma_G^2$'}
clrs_ds         = sns.color_palette('colorblind',len(datasets))
nbins           = 8
fig,axes = plt.subplots(1,len(metrics),figsize=panel_figsize(len(metrics),1))
for ax,(metric,label) in zip(axes,metrics.items()):
    for ids,dname in enumerate(datasets):
        cd      = celldata[celldata['dataset']==dname].dropna(subset=[metric,'pop_coupling'])
        if metric=='fano' and datasets[dname][1] is None:
            continue    #calcium Fano factor has arbitrary units
        q       = pd.qcut(cd['pop_coupling'].rank(method='first'),nbins,labels=False)
        g       = cd.groupby(q)
        x,y     = g['pop_coupling'].median(),g[metric].median()
        lo,hi   = g[metric].quantile(0.25),g[metric].quantile(0.75)
        ax.plot(x,y,'o-',color=clrs_ds[ids],ms=2,lw=1,label=dname)
        ax.fill_between(x,lo,hi,color=clrs_ds[ids],alpha=0.15,lw=0)
    if metric=='fano':      ax.axhline(1,color='grey',lw=0.5,ls=':')
    if metric=='exponent':  ax.axhline(1,color='grey',lw=0.5,ls=':')
    ax.set_xlabel('Population coupling')
    ax.set_ylabel(label)
axes[1].legend(frameon=False,fontsize=5)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'Overdispersion_vs_coupling_datasets')

#%% Figure: Fano factor (spiking) / relative Fano factor (calcium) by coupling tercile x response tercile
# Prediction: overdispersion concentrated in choristers (high coupling and high response level)
fig,axes = plt.subplots(1,len(datasets),figsize=panel_figsize(len(datasets),1))
for ax,dname in zip(axes,datasets):
    cd      = celldata[celldata['dataset']==dname].dropna(subset=['fano','pop_coupling','maxresp']).copy()
    # terciles within session (response levels and coupling differ between sessions)
    cd['pc_t']   = cd.groupby('session_id')['pop_coupling'].transform(lambda x: pd.qcut(x.rank(method='first'),3,labels=False))
    cd['resp_t'] = cd.groupby('session_id')['maxresp'].transform(lambda x: pd.qcut(x.rank(method='first'),3,labels=False))
    if datasets[dname][1] is None:  #relative Fano factor: normalized by the session median
        cd['fano'] = cd['fano'] / cd.groupby('session_id')['fano'].transform('median')
    M = cd.pivot_table(index='pc_t',columns='resp_t',values='fano',aggfunc='median')
    sns.heatmap(M.iloc[::-1],ax=ax,annot=True,fmt='.2f',cmap='magma',cbar=False,annot_kws={'fontsize':5},
                xticklabels=['Low','Mid','High'],yticklabels=['High','Mid','Low'])
    ax.set_xlabel('Response level')
    ax.set_ylabel('Pop. coupling')
    ax.set_title(dname + ('' if datasets[dname][1] is not None else '\n(FF rel. to median)'),fontsize=6)
plt.tight_layout()
my_savefig(fig,figdir,'Fano_coupling_x_response_datasets')

#%% Goris check (spiking data): moment-based vs negative-binomial maximum-likelihood gain variance
fig,axes = plt.subplots(1,3,figsize=panel_figsize(3,1))
for ax,dname in zip(axes,[d for d in datasets if datasets[d][1] is not None]):
    cd = celldata[celldata['dataset']==dname]
    ax.scatter(cd['sigmaG2_nb'],cd['sigmaG2'],s=2,color='k',linewidth=0)
    ax.plot([0,1],[0,1],color='grey',lw=0.5,ls=':')
    ax.set_xlim([0,np.nanpercentile(cd['sigmaG2_nb'],98)]); ax.set_ylim([-0.1,np.nanpercentile(cd['sigmaG2'],98)])
    ax.set_xlabel(r'$\sigma_G^2$ (NB max. likelihood)')
    ax.set_title('%s, r=%.2f' % (dname,stats.spearmanr(cd['sigmaG2_nb'],cd['sigmaG2'],nan_policy='omit')[0]),fontsize=6)
axes[0].set_ylabel(r'$\sigma_G^2$ (moment fit)')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'GainVariance_NB_vs_moment_spiking')
