"""
Poisson-likelihood vs Gaussian (least-squares) transfer-function fits on spiking data (analysis plan 5.4),
from the 04e results: cross-validated Poisson deviance explained per TF family and fit type, the part
explained beyond a stimulus-only model (population-rate contribution), the best TF family per neuron under
each criterion, and the Poisson-fitted input coupling vs population coupling.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sharedgain.utils.nonlin_lib import NL_CONFIGS
from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('04f_ana_poisson_TF_fits','out')
resultdir   = pipeline_dir('04e_run_poisson_TF_fits','store')
datasets    = {'Macaque V1/V2 (B)':'B_2_all','Macaque V1 (D)':'D_2_all','Mouse Neuropixels (E)':'E_1_exampleses'}
nl_names    = [c[0] for c in NL_CONFIGS]
clrs_nl     = sns.color_palette('tab10',len(nl_names))

#%% Load results and compute cross-validated deviance explained (D2) and R2:
res = {}
for dname,tag in datasets.items():
    f = os.path.join(resultdir,'poisson_TF_fits_%s.pkl' % tag)
    if not os.path.exists(f):
        raise FileNotFoundError('%s not found: run 04e_run_poisson_TF_fits.py first' % f)
    d = pd.read_pickle(f)
    d = d[d['dev_null']>0].reset_index(drop=True)
    d['D2_stim'] = 1 - d['dev_stim']/d['dev_null']
    for fit in ['gauss','poisson']:
        for name in nl_names:
            d['D2_%s_%s' % (fit,name)]   = 1 - d['dev_%s_%s' % (fit,name)]/d['dev_null']
            d['dD2_%s_%s' % (fit,name)]  = 1 - d['dev_%s_%s' % (fit,name)]/d['dev_stim']   #beyond stimulus-only
            d['R2_%s_%s' % (fit,name)]   = 1 - d['sse_%s_%s' % (fit,name)]/d['sse_null']
    res[dname] = d

#%% Statistics:
for dname,d in res.items():
    print('=== %s (n=%d neurons)' % (dname,len(d)))
    print('  stimulus-only model: CV D2 %.3f' % d['D2_stim'].median())
    for name in nl_names:
        g,p = d['dD2_gauss_%s' % name],d['dD2_poisson_%s' % name]
        print('  %-16s CV deviance reduction beyond stimulus: Gaussian fit %.3f, Poisson fit %.3f (Wilcoxon p=%.2g) | CV R2 Gaussian %.3f, Poisson %.3f' % (
              name,g.median(),p.median(),stats.wilcoxon(g,p,nan_policy='omit')[1],d['R2_gauss_%s' % name].median(),d['R2_poisson_%s' % name].median()))
    for crit,cols in [('CV Poisson deviance, Poisson fits',['dev_poisson_%s' % n for n in nl_names]),
                      ('CV squared error, Gaussian fits',['sse_gauss_%s' % n for n in nl_names])]:
        best = np.nanargmin(d[cols].to_numpy(),axis=1)
        d['best_' + cols[0].split('_')[1]] = best
        print('  best TF by %s: ' % crit + ', '.join(['%s %.1f%%' % (n,100*np.mean(best==i)) for i,n in enumerate(nl_names)]))
    print('  rho(Poisson Exp gamma, pop coupling) = %.2f' % stats.spearmanr(d['gamma_poisson_Exp'],d['pop_coupling'],nan_policy='omit')[0])

#%% Figure: deviance reduction beyond stimulus per TF family (Gaussian vs Poisson fits), best family per neuron
fig,axes = plt.subplots(2,len(datasets),figsize=panel_figsize(len(datasets),2))
width = 0.38
for ids,(dname,d) in enumerate(res.items()):
    ax = axes[0,ids]
    for ifit,(fit,clr) in enumerate([('gauss','#7F7F7F'),('poisson','#0072B2')]):
        y   = [d['dD2_%s_%s' % (fit,n)].median() for n in nl_names]
        lo  = [d['dD2_%s_%s' % (fit,n)].quantile(0.25) for n in nl_names]
        hi  = [d['dD2_%s_%s' % (fit,n)].quantile(0.75) for n in nl_names]
        x   = np.arange(len(nl_names)) + (ifit-0.5)*width
        ax.bar(x,y,width=width,color=clr,label={'gauss':'Least squares','poisson':'Poisson ML'}[fit])
        ax.errorbar(x,y,yerr=[np.array(y)-lo,np.array(hi)-y],fmt='none',color='k',lw=0.5)
    ax.axhline(0,color='k',lw=0.5)
    ax.set_xticks(range(len(nl_names)))
    ax.set_xticklabels(nl_names)
    ax.set_ylim(top=ax.get_ylim()[1]*1.25)
    ax.set_title(dname,fontsize=6)
    ax.set_ylabel('CV deviance reduction\nbeyond stimulus')
    ax = axes[1,ids]
    for icrit,(col,lab) in enumerate([('best_poisson','Poisson dev.'),('best_gauss','Squared error')]):
        frac = [np.mean(d[col]==i) for i in range(len(nl_names))]
        left = 0
        for i,n in enumerate(nl_names):
            ax.barh(icrit,frac[i],left=left,color=clrs_nl[i],label=n if icrit==0 else None)
            left += frac[i]
    ax.set_yticks([0,1])
    ax.set_yticklabels(['Poisson dev.\n(Poisson fit)','Sq. error\n(LS fit)'])
    ax.set_xlabel('Fraction best TF (CV)')
axes[0,0].legend(frameon=False,fontsize=5,loc='upper left',ncol=2)
axes[1,-1].legend(frameon=False,fontsize=5,bbox_to_anchor=(1,1),loc='upper left')
sns.despine(fig=fig,top=True,right=True,offset=3)
for ax in axes[0]:  #after despine: offsetting spines resets tick label properties
    plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
plt.tight_layout()
my_savefig(fig,figdir,'PoissonTF_CVdeviance_bestTF')

#%% Figure: Poisson-fitted input coupling (Exp TF) vs population coupling
fig,axes = plt.subplots(1,len(datasets),figsize=panel_figsize(len(datasets),1))
for ax,(dname,d) in zip(axes,res.items()):
    ax.scatter(d['pop_coupling'],d['gamma_poisson_Exp'],s=2,color='k',linewidth=0)
    ax.set_xlabel('Population coupling')
    ax.set_title('%s\nrho=%.2f' % (dname,stats.spearmanr(d['gamma_poisson_Exp'],d['pop_coupling'],nan_policy='omit')[0]),fontsize=6)
axes[0].set_ylabel(r'$\gamma$ (Poisson fit, Exp TF)')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'PoissonTF_gamma_vs_popcoupling')
