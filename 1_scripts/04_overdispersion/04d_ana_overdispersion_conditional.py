"""
Does conditioning on the population rate remove overdispersion (analysis plan 5.2)? From the 04c results:
unconditional vs P-conditional Fano factor, the reduction vs population coupling and response level
(prediction: largest for choristers), the Fano factor per P decile, the dependence on the number of neurons
used to estimate P, and the GLM dispersion after removing P, slow drift and further shared dimensions.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import curve_fit

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('04d_ana_overdispersion_conditional','out')
resultdir   = pipeline_dir('04c_run_overdispersion_conditional','store')

datasets    = {'Mouse V1 (Ca2+)':'A_2_V1only','Macaque V1/V2 (B)':'B_2_all',
               'Macaque V1 (D)':'D_2_all','Mouse Neuropixels (E)':'E_1_exampleses'}
spiking     = {'Mouse V1 (Ca2+)':False,'Macaque V1/V2 (B)':True,'Macaque V1 (D)':True,'Mouse Neuropixels (E)':True}
clrs_ds     = dict(zip(datasets,sns.color_palette('colorblind',len(datasets))))

#%% Load results:
res,ffbin = {},{}
for dname,tag in datasets.items():
    f = os.path.join(resultdir,'conditional_fano_%s.pkl' % tag)
    if not os.path.exists(f):
        raise FileNotFoundError('%s not found: run 04c_run_overdispersion_conditional.py first' % f)
    res[dname]   = pd.read_pickle(f)
    ffbin[dname] = np.load(os.path.join(resultdir,'fano_per_Pbin_%s.npy' % tag))
    d = res[dname]
    d['reduction']  = 1 - d['fano_cond']/d['fano']          #fraction of Fano factor removed by conditioning on P
    d['red_shuf']   = 1 - d['fano_shuf']/d['fano']
    d['pc_t']   = d.groupby('session_id')['pop_coupling'].transform(lambda x: pd.qcut(x.rank(method='first'),3,labels=False))
    d['resp_t'] = d.groupby('session_id')['maxresp'].transform(lambda x: pd.qcut(x.rank(method='first'),3,labels=False))

#%% Statistics:
for dname,d in res.items():
    print('=== %s (n=%d neurons, %d sessions)' % (dname,len(d),d['session_id'].nunique()))
    print('  Fano factor %.3g -> conditional on P %.3g (shuffled P %.3g); median reduction %.3f (shuffled %.4f), Wilcoxon p=%.2g' % (
          d['fano'].median(),d['fano_cond'].median(),d['fano_shuf'].median(),d['reduction'].median(),d['red_shuf'].median(),
          stats.wilcoxon(d['fano'],d['fano_cond'],nan_policy='omit')[1]))
    if spiking[dname]:
        print('  fraction of neurons with FF > 1: unconditional %.2f, conditional %.2f, after P+drift+shared GLM %.2f' % (
              np.mean(d['fano']>1),np.mean(d['fano_cond']>1),np.mean(d['disp_P_drift_shared']>1)))
    print('  rho(FF,PC) = %.2f -> rho(FF|P,PC) = %.2f; rho(reduction,PC) = %.2f, rho(reduction,max resp) = %.2f' % (
          stats.spearmanr(d['fano'],d['pop_coupling'],nan_policy='omit')[0],stats.spearmanr(d['fano_cond'],d['pop_coupling'],nan_policy='omit')[0],
          stats.spearmanr(d['reduction'],d['pop_coupling'],nan_policy='omit')[0],stats.spearmanr(d['reduction'],d['maxresp'],nan_policy='omit')[0]))
    sesr = [stats.spearmanr(g['reduction'],g['pop_coupling'],nan_policy='omit')[0] for _,g in d.groupby('session_id') if len(g)>20]
    if len(sesr)>=5:
        print('  rho(reduction,PC) per session %.2f +- %.2f, Wilcoxon p=%.2g (n=%d)' % (np.mean(sesr),np.std(sesr)/np.sqrt(len(sesr)),stats.wilcoxon(sesr)[1],len(sesr)))
    M = d.pivot_table(index='pc_t',columns='resp_t',values='reduction',aggfunc='median')
    print('  reduction, choristers (high PC, high response) %.3f vs low PC, low response %.3f' % (M.loc[2,2],M.loc[0,0]))
    rel = {c:(d[c]/d['disp_stim']).median() for c in ['disp_P','disp_P_drift','disp_P_drift_shared']}
    print('  GLM dispersion relative to stimulus-only: +P %.3f, +drift %.3f, +%s shared dims %.3f' % (rel['disp_P'],rel['disp_P_drift'],'5',rel['disp_P_drift_shared']))

#%% Figure: unconditional vs conditional Fano factor (spiking datasets), colored by coupling
fig,axes = plt.subplots(1,3,figsize=panel_figsize(3,1))
for ax,dname in zip(axes,[k for k in datasets if spiking[k]]):
    d   = res[dname].sort_values('pop_coupling')
    sc  = ax.scatter(d['fano'],d['fano_cond'],c=d['pop_coupling'],s=2,cmap='viridis',linewidth=0,
                     vmin=d['pop_coupling'].quantile(0.05),vmax=d['pop_coupling'].quantile(0.95),rasterized=True)
    lim = [0.5,np.percentile(d['fano'],99)]
    ax.plot(lim,lim,color='grey',lw=0.5,ls=':')
    ax.axhline(1,color='grey',lw=0.5,ls='--')
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('Fano factor')
    ax.set_title(dname,fontsize=6)
axes[0].set_ylabel('Fano factor | P')
cb = fig.colorbar(sc,ax=axes[-1],fraction=0.05)
cb.set_label('Pop. coupling',fontsize=6)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'Fano_vs_conditionalFano_spiking')

#%% Figure: reduction of the Fano factor by conditioning on P vs coupling (and shuffled control), and per
# coupling x response tercile
fig,axes = plt.subplots(1,1+len(datasets),figsize=panel_figsize(1+len(datasets),1))
ax = axes[0]
for dname,d in res.items():
    q   = pd.qcut(d['pop_coupling'].rank(method='first'),8,labels=False)
    g   = d.groupby(q)
    ax.plot(g['pop_coupling'].median(),g['reduction'].median(),'o-',ms=2,lw=1,color=clrs_ds[dname],label=dname)
    ax.plot(g['pop_coupling'].median(),g['red_shuf'].median(),':',lw=0.75,color=clrs_ds[dname])
ax.axhline(0,color='k',lw=0.5)
ax.set_xlabel('Population coupling')
ax.set_ylabel('Fano factor reduction | P')
ax.legend(frameon=False,fontsize=5)
sns.despine(ax=ax,top=True,right=True,offset=3)
for ax,(dname,d) in zip(axes[1:],res.items()):
    M = d.pivot_table(index='pc_t',columns='resp_t',values='reduction',aggfunc='median')
    sns.heatmap(M.iloc[::-1],ax=ax,annot=True,fmt='.2f',cmap='viridis',cbar=False,annot_kws={'fontsize':5},
                xticklabels=['Low','Mid','High'],yticklabels=['High','Mid','Low'],vmin=0)
    ax.set_xlabel('Response level'); ax.set_ylabel('Pop. coupling')
    ax.set_title(dname,fontsize=6)
plt.tight_layout()
my_savefig(fig,figdir,'FanoReduction_conditionalP_coupling')

#%% Figure: Fano factor per P decile (relative to the neuron's unconditional Fano factor), per coupling tercile
fig,axes = plt.subplots(1,len(datasets),figsize=panel_figsize(len(datasets),1),sharey=True)
clrs_t = ['#56B4E9','#7F7F7F','#D55E00']
for ax,(dname,d) in zip(axes,res.items()):
    rel = ffbin[dname] / d['fano'].to_numpy()[:,None]
    handles = []
    for t,lab in enumerate(['Low','Mid','High']):
        sel = d['pc_t'].to_numpy()==t
        handles.append(shaded_error(ax=ax,x=np.arange(1,rel.shape[1]+1),y=rel[sel],center='median',error='sem',color=clrs_t[t]))
    ax.axhline(1,color='k',lw=0.5,ls=':')
    ax.set_xlabel('P decile')
    ax.set_title(dname,fontsize=6)
axes[0].set_ylabel('Fano factor within P bin\n(rel. to unconditional)')
axes[0].legend(handles,['Low PC','Mid PC','High PC'],frameon=False,fontsize=5)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'Fano_per_Pdecile_couplingtercile')

#%% Conditional Fano factor vs number of neurons used to estimate P: if residual overdispersion were due to
# measurement noise in P, it would keep decreasing with n. Fit FF|P(n) = FF_inf + a/n to the median relative
# Fano factor, using n up to the smallest session in each dataset.
def ff_n_model(n,ffinf,a):
    return ffinf + a/n
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
for dname,d in res.items():
    ncols   = sorted([c for c in d if c.startswith('fano_cond_n')],key=lambda c: int(c[11:]))
    ns      = np.array([int(c[11:]) for c in ncols])
    keep    = ns < d['N_session'].min()-1
    ns,ncols= ns[keep],[c for c,k in zip(ncols,keep) if k]
    ns_all  = np.append(ns,d['N_session'].min())
    y       = np.array([(d[c]/d['fano']).median() for c in ncols] + [(d['fano_cond']/d['fano']).median()])
    popt,_  = curve_fit(ff_n_model,ns_all,y,p0=[y[-1],0.1])
    ax.plot(ns_all,y,'o',ms=2.5,color=clrs_ds[dname],label='%s (n=$\\infty$: %.2f)' % (dname,popt[0]))
    xx = np.logspace(np.log10(ns_all[0]),np.log10(2000),50)
    ax.plot(xx,ff_n_model(xx,*popt),'-',lw=0.75,color=clrs_ds[dname])
    print('%s: relative Fano factor | P with all neurons %.3f, extrapolated to n=inf %.3f' % (dname,y[-1],popt[0]))
ax.set_xscale('log')
ax.set_xlabel('Neurons used to estimate P')
ax.set_ylabel('Fano factor | P (rel.)')
ax.legend(frameon=False,fontsize=4.5)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'ConditionalFano_vs_nNeuronsP')

#%% Figure: GLM dispersion after removing stimulus, + P, + slow drift, + further shared dimensions, per
# coupling tercile (relative to the stimulus-only model; for spiking data the stimulus-only dispersion ~ FF)
steps       = ['disp_stim','disp_P','disp_P_drift','disp_P_drift_shared']
steplabels  = ['Stim.','+P','+drift','+5 shared']
fig,axes = plt.subplots(1,len(datasets),figsize=panel_figsize(len(datasets),1))
for ax,(dname,d) in zip(axes,res.items()):
    for t,lab in enumerate(['Low PC','Mid PC','High PC']):
        sel = d['pc_t']==t
        y   = [d.loc[sel,s].median() for s in steps]
        ax.plot(range(len(steps)),y,'o-',ms=2.5,lw=1,color=clrs_t[t],label=lab)
    if spiking[dname]:
        ax.axhline(1,color='k',lw=0.5,ls=':')
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels(steplabels,rotation=45,ha='right')
    ax.set_title(dname,fontsize=6)
    ax.set_ylabel('GLM dispersion' + ('' if spiking[dname] else ' (quasi-Poisson)'))
axes[0].legend(frameon=False,fontsize=5)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'GLMdispersion_steps_coupling')
