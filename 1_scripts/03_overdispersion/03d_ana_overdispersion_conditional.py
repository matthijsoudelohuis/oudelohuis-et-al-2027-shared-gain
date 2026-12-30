"""
Does conditioning on the population rate remove overdispersion (analysis plan 5.2)? From the 03c results:
unconditional vs P-conditional Fano factor, the reduction vs population coupling and response level
(prediction: largest for choristers), and the GLM dispersion after removing P, slow drift and further shared
dimensions. Single panels for Fig 3 (mouse V1, A_2: CV, since the calcium Fano factor has units) and Fig S7
(macaque V1, D: Fano factor): metric vs metric | P, reduction vs coupling, GLM dispersion steps. Fig 7c (macaque V1, D):
Fano factor with and without P held fixed, vs coupling.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir
from sharedgain.figlib import save_legend_stats

figdir      = pipeline_dir('03d_ana_overdispersion_conditional','out')
resultdir   = pipeline_dir('03c_run_overdispersion_conditional','store')

datasets    = {'Mouse V1 (Ca2+)':'A_2_V1only','Macaque V1/V2 (B)':'B_2_all',
               'Macaque V1 (D)':'D_2_all','Mouse Neuropixels (E)':'E_1_exampleses'}
spiking     = {'Mouse V1 (Ca2+)':False,'Macaque V1/V2 (B)':True,'Macaque V1 (D)':True,'Mouse Neuropixels (E)':True}
clrs_ds     = dict(zip(datasets,sns.color_palette('colorblind',len(datasets))))
clrs_t      = ['#56B4E9','#7F7F7F','#D55E00']     #low / mid / high coupling tercile

#%% Load results:
res = {}
for dname,tag in datasets.items():
    f = os.path.join(resultdir,'conditional_fano_%s.pkl' % tag)
    if not os.path.exists(f):
        raise FileNotFoundError('%s not found: run 03c_run_overdispersion_conditional.py first' % f)
    res[dname]   = pd.read_pickle(f)
    d = res[dname]
    d['reduction']  = 1 - d['fano_cond']/d['fano']          #fraction of Fano factor removed by conditioning on P
    d['red_shuf']   = 1 - d['fano_shuf']/d['fano']
    d['reduction_cv'] = 1 - d['cv_cond']/d['cv']              #same for the CV (used for calcium data)
    d['red_shuf_cv']  = 1 - d['cv_shuf']/d['cv']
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
dnames_spk = [k for k in datasets if spiking[k]]
fig,axes = plt.subplots(1,len(dnames_spk),figsize=panel_figsize(len(dnames_spk),1))
for ax,dname in zip(axes,dnames_spk):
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

#%% Single panels for Fig 3 (mouse V1, CV) and Figs 7 and S7 (macaque V1 D, Fano factor)
legend_rows = []    #(tag, key, value) statistics for the figure legends (fig_3.py, fig_7.py, fig_s7.py)
panels = {'Mouse V1 (Ca2+)':dict(metric='cv',label='CV',title='Mouse V1',tag='A2_V1'),
          'Macaque V1 (D)': dict(metric='fano',label='Fano factor',title='Macaque V1',tag='D')}

def panel_conditional_scatter(dname,cfg):
    """Panel d: metric over all trials vs within P bins, per neuron, colored by coupling."""
    d       = res[dname].dropna(subset=[cfg['metric'],cfg['metric']+'_cond'])
    d       = d.iloc[np.random.default_rng(0).permutation(len(d))]
    x,y     = d[cfg['metric']],d[cfg['metric']+'_cond']
    tag     = cfg['tag']
    legend_rows.extend([(tag,'cond_n_neurons',len(d)),(tag,'cond_median_all',x.median()),(tag,'cond_median_P',y.median()),
                        (tag,'cond_wilcoxon_p',stats.wilcoxon(x,y)[1]),
                        (tag,'cond_frac_above1_all',np.mean(x>1)),(tag,'cond_frac_above1_P',np.mean(y>1))])
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize(1,1))
    sc      = ax.scatter(x,y,c=d['pop_coupling'],s=0.5 if len(d)>2000 else 2,alpha=0.6,cmap='viridis',linewidth=0,
                         vmin=d['pop_coupling'].quantile(0.05),vmax=d['pop_coupling'].quantile(0.95),rasterized=True)
    lim     = [min(np.percentile(x,0.5),np.percentile(y,0.5))*0.95,np.percentile(x,99.5)]
    ax.plot(lim,lim,color='k',lw=0.625,label='no change')
    if spiking[dname]:
        ax.axhline(1,color='grey',lw=0.625,ls='--',label='Poisson')
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
    ax.set_xlabel('%s (all trials)' % cfg['label']); ax.set_ylabel('%s | P' % cfg['label'])
    ax.set_title(cfg['title'],fontsize=7)
    ax.legend(frameon=False,fontsize=5,loc='upper left')
    cb      = fig.colorbar(sc,ax=ax,fraction=0.05)
    cb.set_label('Pop. coupling',fontsize=6)
    sns.despine(ax=ax,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,'Conditional%s_scatter_%s' % ('CV' if cfg['metric']=='cv' else 'Fano',cfg['tag']))

def panel_reduction_vs_coupling(dname,cfg):
    """Panel e: fraction of the metric removed by conditioning on P vs coupling (median, IQR per decile),
    with the shuffled-P control."""
    red,shuf = ('reduction_cv','red_shuf_cv') if cfg['metric']=='cv' else ('reduction','red_shuf')
    d       = res[dname].dropna(subset=[red,'pop_coupling'])
    q       = pd.qcut(d['pop_coupling'].rank(method='first'),10,labels=False)
    g       = d.groupby(q)
    x       = g['pop_coupling'].median()
    r,pval  = stats.spearmanr(d['pop_coupling'],d[red])
    print('%s: %s reduction vs coupling rho=%.2f (p=%.1g); median reduction %.3f, shuffled %.4f' % (
          dname,cfg['metric'],r,pval,d[red].median(),d[shuf].median()))
    tag     = cfg['tag']
    M       = d.pivot_table(index='pc_t',columns='resp_t',values=red,aggfunc='median')
    sesr    = [stats.spearmanr(g_['pop_coupling'],g_[red])[0] for _,g_ in d.groupby('session_id') if len(g_)>20]
    legend_rows.extend([(tag,'red_rho',r),(tag,'red_p',pval),(tag,'red_median',d[red].median()),
                        (tag,'red_median_shuf',d[shuf].median()),(tag,'red_vs_shuf_p',stats.wilcoxon(d[red],d[shuf])[1]),
                        (tag,'red_median_topdecile',g[red].median().iloc[-1]),(tag,'red_median_bottomdecile',g[red].median().iloc[0]),
                        (tag,'red_choristers',M.loc[2,2]),(tag,'red_lowlow',M.loc[0,0])])
    if len(sesr)>=5:
        legend_rows.extend([(tag,'red_rho_session_mean',np.mean(sesr)),(tag,'red_rho_session_sem',np.std(sesr)/np.sqrt(len(sesr))),
                            (tag,'red_rho_session_p',stats.wilcoxon(sesr)[1]),(tag,'red_n_sessions',len(sesr))])
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize(1,1))
    ax.fill_between(x,g[red].quantile(0.25),g[red].quantile(0.75),color='tab:red',alpha=0.2,lw=0)
    ax.plot(x,g[red].median(),'o-',color='tab:red',ms=2,lw=1,label='P')
    ax.plot(x,g[shuf].median(),'o--',color='grey',ms=1.5,lw=0.75,label='shuffled P')
    ax.axhline(0,color='k',lw=0.5)
    ax.set_xlabel('Population coupling'); ax.set_ylabel('%s reduction | P' % cfg['label'])
    ax.set_title('%s\n' % cfg['title'] + r'$\rho$ = %.2f, ' % r + ('p = %.1g' % pval if pval>0 else 'p < 1e-300'),fontsize=6)
    ax.legend(frameon=False,fontsize=5,loc='upper left')
    sns.despine(ax=ax,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,'%sReduction_vs_coupling_%s' % ('CV' if cfg['metric']=='cv' else 'Fano',cfg['tag']))

def panel_glm_steps(dname,cfg):
    """Panel f: GLM dispersion with stimulus only, + P, + drift, + 5 shared dims, per coupling tercile."""
    d       = res[dname]
    tag     = cfg['tag']
    for t,lab in enumerate(['low','mid','high']):
        for st in steps:
            legend_rows.append((tag,'glm_%s_%s' % (st,lab),d.loc[d['pc_t']==t,st].median()))
    legend_rows.append((tag,'glm_frac_above1_full',np.mean(d['disp_P_drift_shared']>1)))
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize(1,1))
    for t,lab in enumerate(['Low PC','Mid PC','High PC']):
        sel = d['pc_t']==t
        ax.plot(range(len(steps)),[d.loc[sel,st].median() for st in steps],'o-',ms=2.5,lw=1,color=clrs_t[t],label=lab)
    if spiking[dname]:
        ax.axhline(1,color='k',lw=0.5,ls=':',label='Poisson')
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels(steplabels,rotation=45,ha='right')
    ax.set_ylabel('GLM dispersion' + ('' if spiking[dname] else '\n(quasi-Poisson)'))
    ax.set_title(cfg['title'],fontsize=7)
    ax.legend(frameon=False,fontsize=5)
    sns.despine(ax=ax,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,'GLMdispersion_steps_%s' % cfg['tag'])

def panel_conditional_vs_coupling(dname,cfg):
    """Fig 7c: Fano factor over all trials and with P held fixed, per coupling decile (median, IQR)."""
    d       = res[dname].dropna(subset=['fano','fano_cond','pop_coupling'])
    g       = d.groupby(pd.qcut(d['pop_coupling'].rank(method='first'),10,labels=False))
    x       = g['pop_coupling'].median()
    fig,ax  = plt.subplots(figsize=panel_figsize())
    for key,c,lab,name in (('fano','k','All trials','all'),('fano_cond','#D55E00','P held fixed','P')):
        ax.fill_between(x,g[key].quantile(0.25),g[key].quantile(0.75),color=c,alpha=0.15,lw=0)
        ax.plot(x,g[key].median(),'o-',color=c,ms=2.5,lw=1,label=lab)
        legend_rows.extend([(cfg['tag'],'condpc_%s_low' % name,g[key].median().iloc[0]),(cfg['tag'],'condpc_%s_high' % name,g[key].median().iloc[-1]),
                            (cfg['tag'],'condpc_%s_rho' % name,stats.spearmanr(d['pop_coupling'],d[key])[0])])
    ax.axhline(1,color='grey',lw=0.75,ls=':'); ax.text(x.iloc[-1],0.97,'Poisson',color='grey',fontsize=5,ha='right',va='top')
    ax.set_ylim(0,None)
    ax.set_xlabel('Population coupling'); ax.set_ylabel('Fano factor')
    ax.legend(frameon=False,fontsize=5,loc='upper left',handlelength=1.2)
    sns.despine(ax=ax,top=True,right=True,offset=3)
    my_savefig(fig,figdir,'Fano_withP_vs_coupling_%s' % cfg['tag'])

panel_conditional_vs_coupling('Macaque V1 (D)',panels['Macaque V1 (D)'])
for dname,cfg in panels.items():
    panel_conditional_scatter(dname,cfg)
    panel_reduction_vs_coupling(dname,cfg)
    panel_glm_steps(dname,cfg)

#%% Save the statistics for the figure legends (read by 99_figures/fig_3.py, fig_7.py and fig_s7.py):
save_legend_stats(legend_rows,os.path.join(figdir,'legend_stats.csv'))
