"""
Shared plus private noise model (analysis plan 5.2), analysis of the 03l fits: which of shared-only, private-only
and full models wins on held-out trials, whether the full model reproduces the measured FF and FF | P, how the
excess variance (FF - 1) splits into a shared (gamma*P) and a private part across coupling terciles, and the
fitted power-law exponents (cf. Charles et al. 2018). Explains the residual FF | P > 1 (03-02) as private input
passed through the same transfer function.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.paths import pipeline_dir
from sharedgain.figlib import save_legend_stats

storedir    = pipeline_dir('03l_run_private_shared_model','store')
figdir      = pipeline_dir('03m_ana_private_shared_model','out')
tags        = {'Macaque V1 (D)':'D_2_all'}
legend_tags = {'Macaque V1 (D)':'D'}
tf_names    = {'exp':'exponential','pow':'power law'}
tf_main     = 'pow'     #better than exp for most units
legend_rows = []

#%% Load the 03l results:
data = {}
for dname,tag in tags.items():
    fpath = os.path.join(storedir,'private_shared_%s.pkl' % tag)
    if not os.path.exists(fpath):
        raise FileNotFoundError('%s missing: run 03l_run_private_shared_model first' % fpath)
    d           = pd.read_pickle(fpath)
    d['terc']   = d.groupby('session_id')['pop_coupling'].transform(lambda x: pd.qcut(x,3,labels=False))
    data[dname] = d

#%% Statistics:
for dname,d in data.items():
    tag = legend_tags[dname]
    print('%s: %d units, %d sessions; measured median FF %.2f, FF | P (bins) %.2f' % (
          dname,len(d),d['session_id'].nunique(),d.ff_data.median(),d.ffP_data.median()))
    legend_rows.extend([(tag,'n_units',len(d)),(tag,'n_sessions',d['session_id'].nunique()),
                        (tag,'ff_median',d.ff_data.median()),(tag,'ffP_median',d.ffP_data.median())])
    for tf in tf_names:
        ll      = d[['ll_%s_full' % tf,'ll_%s_shared' % tf,'ll_%s_private' % tf]].to_numpy()
        ffm     = 1 + d['priv_%s' % tf] + d['shar_%s' % tf]
        ffPm    = 1 + d['priv_%s' % tf]
        frac    = d['shar_%s' % tf]/(d['priv_%s' % tf] + d['shar_%s' % tf])
        fr_t    = frac.groupby(d['terc']).median()
        pr_t    = d['priv_%s' % tf].groupby(d['terc']).median()
        sh_t    = d['shar_%s' % tf].groupby(d['terc']).median()
        w_sh    = stats.wilcoxon(ll[:,0]-ll[:,1]); w_pr = stats.wilcoxon(ll[:,0]-ll[:,2])
        print('  %s TF: full beats shared-only for %.0f%% (p = %.1e), private-only for %.0f%% (p = %.1e) of units (held-out LL)' % (
              tf,100*np.mean(ll[:,0]>ll[:,1]),w_sh.pvalue,100*np.mean(ll[:,0]>ll[:,2]),w_pr.pvalue))
        print('     model FF %.2f (rho with measured %.2f), model FF | P %.2f (rho with binned %.2f)' % (
              ffm.median(),stats.spearmanr(ffm,d.ff_data)[0],ffPm.median(),stats.spearmanr(ffPm,d.ffP_data)[0]))
        print('     shared fraction of the excess: median %.2f; per coupling tercile %.2f / %.2f / %.2f' % (frac.median(),*fr_t))
        print('     private excess per tercile %.2f / %.2f / %.2f, shared %.2f / %.2f / %.2f; rho with PC: private %.2f, shared %.2f' % (
              *pr_t,*sh_t,stats.spearmanr(d['priv_%s' % tf],d.pop_coupling)[0],stats.spearmanr(d['shar_%s' % tf],d.pop_coupling)[0]))
        legend_rows.extend([(tag,'%s_full_vs_shared_frac' % tf,np.mean(ll[:,0]>ll[:,1])),(tag,'%s_full_vs_shared_p' % tf,w_sh.pvalue),
                            (tag,'%s_full_vs_private_frac' % tf,np.mean(ll[:,0]>ll[:,2])),(tag,'%s_full_vs_private_p' % tf,w_pr.pvalue),
                            (tag,'%s_ffmodel_median' % tf,ffm.median()),(tag,'%s_ffmodel_rho' % tf,stats.spearmanr(ffm,d.ff_data)[0]),
                            (tag,'%s_ffPmodel_median' % tf,ffPm.median()),(tag,'%s_ffPmodel_rho' % tf,stats.spearmanr(ffPm,d.ffP_data)[0]),
                            (tag,'%s_sharedfrac_median' % tf,frac.median()),
                            (tag,'%s_sharedfrac_low' % tf,fr_t.iloc[0]),(tag,'%s_sharedfrac_mid' % tf,fr_t.iloc[1]),(tag,'%s_sharedfrac_high' % tf,fr_t.iloc[2]),
                            (tag,'%s_shared_rho_pc' % tf,stats.spearmanr(d['shar_%s' % tf],d.pop_coupling)[0]),
                            (tag,'%s_private_rho_pc' % tf,stats.spearmanr(d['priv_%s' % tf],d.pop_coupling)[0])])
    dll = d.ll_pow_full - d.ll_exp_full
    print('  power law vs exponential (full model): power law better for %.0f%% of units; exponent p median %.2f (IQR %.2f-%.2f), > 1 for %.0f%%' % (
          100*np.mean(dll>0),d.p_pow.median(),*d.p_pow.quantile([.25,.75]),100*np.mean(d.p_pow>1)))
    legend_rows.extend([(tag,'pow_better_frac',np.mean(dll>0)),(tag,'pow_better_p',stats.wilcoxon(dll).pvalue),
                        (tag,'p_median',d.p_pow.median()),(tag,'p_q25',d.p_pow.quantile(.25)),(tag,'p_q75',d.p_pow.quantile(.75)),
                        (tag,'p_frac_above1',np.mean(d.p_pow>1))])

#%% Figure: excess variance (FF - 1) split into a private and a shared part, median per coupling tercile
def panel_excess_split(dname,tf,savename):
    d       = data[dname]
    pr      = d['priv_%s' % tf].groupby(d['terc']).median().to_numpy()
    sh      = d['shar_%s' % tf].groupby(d['terc']).median().to_numpy()
    x       = np.arange(3)
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize(1,1))
    ax.bar(x,pr,width=0.6,color=sns.color_palette('colorblind')[7],label='private ($\\sigma z$)')
    ax.bar(x,sh,width=0.6,bottom=pr,color=sns.color_palette('colorblind')[3],label='shared ($\\gamma P$)')
    ax.set_xticks(x); ax.set_xticklabels(['Low','Mid','High'])
    ax.set_xlabel('Population coupling (tercile)'); ax.set_ylabel('Model FF $-$ 1')
    ax.set_title('%s, %s TF' % (dname.split(' (')[0],tf_names[tf]),fontsize=6)
    ax.legend(frameon=False,fontsize=6,loc='upper left')
    sns.despine(ax=ax,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,savename)

panel_excess_split('Macaque V1 (D)',tf_main,'PrivateShared_excess_by_coupling_D')

#%% Figure: model FF | P (= 1 + private part) vs the measured FF within P-decile bins, per unit
def panel_ffP_model_vs_binned(dname,tf,savename):
    d       = data[dname]
    x,y     = d['ffP_data'],1 + d['priv_%s' % tf]
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize(1,1))
    sc      = ax.scatter(x,y,c=d['pop_coupling'],cmap='viridis',s=5,linewidth=0)
    lim     = [min(x.min(),y.min()),max(x.quantile(.99),y.quantile(.99))]
    ax.plot(lim,lim,color='k',lw=0.5)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('FF | P (measured, P bins)'); ax.set_ylabel('1 + private part (model)')
    ax.set_title('%s, %s TF\n$\\rho$ = %.2f, n = %d' % (dname,tf_names[tf],stats.spearmanr(x,y)[0],len(d)),fontsize=6)
    cb      = fig.colorbar(sc,ax=ax,fraction=0.05); cb.set_label('Pop. coupling',fontsize=6)
    sns.despine(ax=ax,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,savename)

panel_ffP_model_vs_binned('Macaque V1 (D)',tf_main,'PrivateShared_FFcondP_model_vs_binned_D')

#%% Save the statistics for the figure legends:
save_legend_stats(legend_rows,os.path.join(figdir,'legend_stats.csv'))
