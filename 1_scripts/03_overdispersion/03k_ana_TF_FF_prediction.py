"""
Does each unit's fitted gamma and transfer function predict its overdispersion (issue 03-03, analysis plan 5.4)?
Analysis of the 03j fits (spiking data, dataset D; mouse V1 calcium, A_2, P-driven variance only): FF_pred = 1 + Var_t(lambda)/E_t(lambda) from the Poisson TF
fit versus the measured FF and versus the part of the FF that conditioning on P removes (FF - FF | P, P-decile
bins as in 03c); the first-order gamma^2 formula against the exact prediction; and, per unit, whether the
predicted P-driven variance follows the measured one across stimuli. With a single gamma per unit the TF shape
alone sets that stimulus dependence: constant variance for a linear TF, increasing with the drive for an
expansive TF, falling again at saturation.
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

storedir    = pipeline_dir('03j_run_TF_FF_prediction','store')
figdir      = pipeline_dir('03k_ana_TF_FF_prediction','out')
tags        = {'Macaque V1 (D)':'D_2_all','Mouse V1 (Ca2+)':'A_2_V1only'}
legend_tags = {'Macaque V1 (D)':'D','Mouse V1 (Ca2+)':'A2_V1'}
spiking     = {'Macaque V1 (D)':True,'Mouse V1 (Ca2+)':False}   #calcium: only the P-driven variance (no Poisson FF)
units_lbl   = {'Macaque V1 (D)':('Mean spike count','spikes$^2$'),'Mouse V1 (Ca2+)':('Mean response (a.u.)','a.u.$^2$')}
tf_main     = 'Sigmoid'     #best family by Poisson likelihood for most units (D)
tf_order    = ['Linear','ReLU','Exp','Power-law (p=2)','Softplus','Sigmoid']
legend_rows = []

#%% Load the 03j results:
data,pars = {},{}
for dname,tag in tags.items():
    fpred = os.path.join(storedir,'TF_FF_prediction_%s.pkl' % tag)
    if not os.path.exists(fpred):
        raise FileNotFoundError('%s missing: run 03j_run_TF_FF_prediction first' % fpred)
    d               = pd.read_pickle(fpred)
    d               = d[d['mean']>0].copy()
    d['ff']         = d['var']/d['mean']
    d['ff_condP']   = d['var_condP']/d['mean']
    d['exc_meas']   = (d['var']-d['var_condP'])/d['mean']   #part of the FF removed by conditioning on P
    d['exc_pred']   = d['lam_var']/d['lam_mean']            #P-driven part predicted by the TF fit
    data[dname]     = d
    pars[dname]     = pd.read_pickle(os.path.join(storedir,'TF_params_%s.pkl' % tag))

def per_unit(d,tf):
    g = d[d['tf']==tf]
    return g.groupby('unit').agg(ff=('ff','mean'),ff_condP=('ff_condP','mean'),ff_pred=('ff_pred','mean'),
                                 ff_lin=('ff_lin','mean'),exc_meas=('exc_meas','mean'),exc_pred=('exc_pred','mean'),
                                 pop_coupling=('pop_coupling','first'),session_id=('session_id','first'))

def within_unit_rho(d,tf):
    """Per unit: Spearman rho across stimuli between measured and predicted P-driven variance."""
    g = d[d['tf']==tf]
    return pd.Series({u:stats.spearmanr(x['var']-x['var_condP'],x['lam_var'])[0]
                      for u,x in g.groupby('unit') if x['lam_var'].std()>0})

#%% Statistics:
for dname,d in data.items():
    tag     = legend_tags[dname]
    pr      = pars[dname]
    best    = pr.loc[pr.groupby('unit')['loss'].idxmin(),'tf'].value_counts()
    u       = per_unit(d,tf_main)
    print('%s, %d units, %d sessions; best TF by %s: %s' % (dname,len(u),u['session_id'].nunique(),
          'Poisson likelihood' if spiking[dname] else 'R2',best.to_dict()))
    legend_rows.extend([(tag,'n_units',len(u)),(tag,'n_sessions',u['session_id'].nunique()),
                        (tag,'frac_best_%s' % tf_main,best.get(tf_main,0)/best.sum())])
    for tf in tf_order:
        w   = within_unit_rho(d,tf)
        wt  = stats.wilcoxon(w.dropna())
        print('  within unit across stimuli, %-16s median rho %5.2f, positive in %.0f%% of units, Wilcoxon p = %.1e' % (
              tf,w.median(),100*np.mean(w>0),wt.pvalue))
        key = tf.split(' ')[0].replace('-','')
        legend_rows.extend([(tag,'within_rho_%s' % key,w.median()),(tag,'within_fracpos_%s' % key,np.mean(w>0)),
                            (tag,'within_p_%s' % key,wt.pvalue)])
    if not spiking[dname]:
        continue
    print('  %s: median FF %.2f measured, %.2f predicted (rho %.2f); FF | P %.2f' % (tf_main,u.ff.median(),u.ff_pred.median(),
          stats.spearmanr(u.ff_pred,u.ff)[0],u.ff_condP.median()))
    print('  P-driven excess: measured (FF - FF|P) %.2f, predicted %.2f, rho %.2f; gamma^2 formula vs exact rho %.2f' % (
          u.exc_meas.median(),u.exc_pred.median(),stats.spearmanr(u.exc_pred,u.exc_meas)[0],stats.spearmanr(u.ff_lin,u.ff_pred)[0]))
    legend_rows.extend([(tag,'ff_median',u.ff.median()),(tag,'ffpred_median',u.ff_pred.median()),
                        (tag,'ffcondP_median',u.ff_condP.median()),
                        (tag,'ffpred_rho',stats.spearmanr(u.ff_pred,u.ff)[0]),(tag,'ffpred_p',stats.spearmanr(u.ff_pred,u.ff)[1]),
                        (tag,'exc_meas_median',u.exc_meas.median()),(tag,'exc_pred_median',u.exc_pred.median()),
                        (tag,'exc_rho',stats.spearmanr(u.exc_pred,u.exc_meas)[0]),(tag,'exc_p',stats.spearmanr(u.exc_pred,u.exc_meas)[1]),
                        (tag,'lin_vs_exact_rho',stats.spearmanr(u.ff_lin,u.ff_pred)[0]),
                        (tag,'frac_excess_explained',np.median(u.exc_pred/(u.ff-1)))])

#%% Figure: predicted vs measured FF per unit, and predicted vs measured P-driven excess
def panel_pred_vs_measured(dname,xcol,ycol,xlabel,ylabel,savename):
    u       = per_unit(data[dname],tf_main)
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize(1,1))
    sc      = ax.scatter(u[xcol],u[ycol],c=u['pop_coupling'],cmap='viridis',s=6,linewidth=0)
    lim     = [min(u[xcol].min(),u[ycol].min()),max(u[xcol].quantile(.99),u[ycol].quantile(.99))]
    ax.plot(lim,lim,color='k',lw=0.5)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    r,p     = stats.spearmanr(u[xcol],u[ycol])
    ax.set_title('%s, %s TF\n$\\rho$ = %.2f, n = %d' % (dname,tf_main,r,len(u)),fontsize=6)
    cb      = fig.colorbar(sc,ax=ax,fraction=0.05); cb.set_label('Pop. coupling',fontsize=6)
    sns.despine(ax=ax,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,savename)

panel_pred_vs_measured('Macaque V1 (D)','ff','ff_pred','Fano factor (measured)','Fano factor (TF + $\\gamma P$)','FFpred_vs_FF_D')
panel_pred_vs_measured('Macaque V1 (D)','exc_meas','exc_pred','FF $-$ FF | P (measured)','Var$_t(\\lambda)/\\lambda$ (TF + $\\gamma P$)',
                       'FFexcess_pred_vs_condP_D')

#%% Figure: within unit, does the predicted P-driven variance follow the measured one across stimuli?
def panel_within_unit(dname,savename):
    d       = data[dname]
    w       = pd.DataFrame({tf:within_unit_rho(d,tf) for tf in tf_order})
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize(1,1))
    sns.boxplot(data=w,ax=ax,color='lightgrey',fliersize=0,linewidth=0.5,width=0.6)
    sns.stripplot(data=w,ax=ax,color='k',size=1.2,alpha=0.5,jitter=0.2)
    ax.axhline(0,color='k',lw=0.5,ls=':')
    ax.set_xticks(np.arange(len(tf_order)))
    ax.set_xticklabels(['Lin.','ReLU','Exp','Pow.','Soft.','Sigm.'],fontsize=6)
    ax.set_xlabel('Transfer function')
    ax.set_ylabel('$\\rho$ across stimuli\n(predicted vs measured P-driven var.)')
    ax.set_title(dname.split(' (')[0],fontsize=7)
    sns.despine(ax=ax,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,savename)

panel_within_unit('Macaque V1 (D)','FFpred_withinunit_rho_D')
panel_within_unit('Mouse V1 (Ca2+)','FFpred_withinunit_rho_A2_V1')

#%% Figure: example unit, squared slope of the response to P per stimulus, (Var - Var | P) / Var(P), against the
# mean; predicted (f'(u_k) gamma)^2 for a linear TF (flat) and the main TF. Normalising by Var_k(P) removes the
# stimulus-to-stimulus differences in the spread of P, which both models pass through unchanged.
def panel_example(dname,savename):
    d       = data[dname]
    u       = per_unit(d,tf_main)
    w       = within_unit_rho(d,tf_main)
    cand    = u[(u['pop_coupling']>u['pop_coupling'].quantile(.67))].index.intersection(w.index)
    ex      = w[cand].sort_values().index[len(cand)//2]        #median-rho unit among the strongly coupled
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize(1,1))
    g       = d[(d['unit']==ex) & (d['tf']==tf_main)].sort_values('mean')
    ax.plot(g['mean'],(g['var']-g['var_condP'])/g['varP'],'o',ms=3,color='k',label='measured')
    for tf,clr in [('Linear',sns.color_palette('colorblind')[7]),(tf_main,sns.color_palette('colorblind')[3])]:
        gt = d[(d['unit']==ex) & (d['tf']==tf)].sort_values('mean')
        ax.plot(gt['mean'],gt['var_lin']/gt['varP'],'-',lw=1,color=clr,label='%s TF' % tf)
    ax.axhline(0,color='k',lw=0.5,ls=':')
    ax.set_xlabel(units_lbl[dname][0])
    ax.set_ylabel("P-driven var. / Var(P)\n= (f$'\\gamma$)$^2$ (%s)" % units_lbl[dname][1])
    ax.set_title('%s, example unit\nPC = %.2f, $\\rho$ = %.2f' % (dname.split(' (')[0],u.loc[ex,'pop_coupling'],w[ex]),fontsize=6)
    ax.set_ylim(top=1.35*ax.get_ylim()[1])     #room for the legend
    ax.legend(frameon=False,fontsize=5,loc='upper left',handlelength=1.2)
    sns.despine(ax=ax,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,savename)
    legend_rows.extend([(legend_tags[dname],'example_pc',u.loc[ex,'pop_coupling']),(legend_tags[dname],'example_rho',w[ex]),
                        (legend_tags[dname],'example_nstim',len(g))])
    print('example unit %s, within-unit rho %.2f' % (ex,w[ex]))

panel_example('Macaque V1 (D)','FFpred_example_unit_D')
panel_example('Mouse V1 (Ca2+)','FFpred_example_unit_A2_V1')

#%% Save the statistics for the figure legends:
save_legend_stats(legend_rows,os.path.join(figdir,'legend_stats.csv'))
