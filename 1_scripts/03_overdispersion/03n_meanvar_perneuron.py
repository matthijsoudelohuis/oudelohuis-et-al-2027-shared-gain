"""
Mean-variance relationship per neuron (issue 03-04, analysis plan 5.1): a single Fano factor per neuron does not
characterise its variability (Charles et al. 2018, Neural Comput 30:1012), because the transfer function sets how
the variance grows with the mean across stimuli. Spiking data (macaque V1, D): variance vs mean spike count across
the 12 orientations; slope 1 = constant FF (Poisson, rectified square), 2 = multiplicative gain (exponential TF).
Calcium (mouse V1, A_2): s.d. vs mean across the 16 orientations; slope 1 = constant CV.
Per neuron: slope of the log-log regression across stimuli (same definition as the 'exponent' of 03a), and the
Spearman correlation of FF (D) or CV (A) with the mean across stimuli. Example units with the same average FF and
different slopes; slope by coupling tercile; for D, the slope predicted by the fitted sigmoid TF + gamma*P (03j,
subset of units) against the measured slope.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.paths import pipeline_dir
from sharedgain.figlib import save_legend_stats

figdir      = pipeline_dir('03n_meanvar_perneuron','out')
dir_03j     = pipeline_dir('03j_run_TF_FF_prediction','store')

#Datasets: name -> (file, factor converting respmat to spike counts or None for calcium, legend tag)
datasets    = {'Macaque V1 (D)':  ('dataset_D_2_all',1,'D'),
               'Mouse V1 (Ca2+)': ('dataset_A_2_V1only',None,'A2_V1')}
min_range   = 2.0       #slope distribution: neurons whose mean response varies >= 2-fold across stimuli
legend_rows = []

#%% Per neuron x stimulus mean and variance, per neuron slopes:
def slope_loglog(x,y):
    ok = (x>0) & (y>0)
    return np.polyfit(np.log10(x[ok]),np.log10(y[ok]),1)[0] if np.sum(ok)>=6 else np.nan

cells,curves = {},{}
for dname,(fname,countfactor,tag) in datasets.items():
    sessions = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),fname + '.npz'),allow_pickle=True)['sessions']
    rows     = []
    for ses in sessions:
        R           = ses.respmat.astype(float) if countfactor is None else np.round(ses.respmat.astype(float)*countfactor)
        ori         = ses.trialdata['Orientation'].to_numpy()
        stim_ids    = np.searchsorted(np.unique(ori),ori)
        nstim       = stim_ids.max()+1
        mu          = np.stack([R[:,stim_ids==k].mean(1) for k in range(nstim)],1)
        va          = np.stack([R[:,stim_ids==k].var(1,ddof=1) for k in range(nstim)],1)
        for i in range(R.shape[0]):
            m,v     = mu[i],va[i]
            ok      = (m>0) & (v>0)
            with np.errstate(divide='ignore',invalid='ignore'):
                disp = v/m if countfactor is not None else np.sqrt(v)/m     #FF (spikes) or CV (calcium)
            spread  = v if countfactor is not None else np.sqrt(v)        #variance (spikes) or s.d. (calcium)
            key     = '%s_%d' % (ses.session_id,i)
            rows.append(dict(unit=key,session_id=ses.session_id,pop_coupling=ses.celldata['pop_coupling'].iloc[i],
                             disp_mean=np.mean(disp[ok]) if ok.any() else np.nan,
                             slope=slope_loglog(m,spread),
                             rho_disp_mean=stats.spearmanr(m[ok],disp[ok])[0] if ok.sum()>=6 else np.nan,
                             p_disp_mean=stats.spearmanr(m[ok],disp[ok])[1] if ok.sum()>=6 else np.nan,
                             mean_range=m[ok].max()/m[ok].min() if ok.sum()>=2 and m[ok].min()>0 else np.nan))
            curves[(dname,key)] = (m,spread)
    c           = pd.DataFrame(rows)
    c['terc']   = c.groupby('session_id')['pop_coupling'].transform(lambda x: pd.qcut(x,3,labels=False))
    cells[dname] = c

#%% Statistics:
for dname,(fname,countfactor,tag) in datasets.items():
    c       = cells[dname]
    sel     = c[(c['mean_range']>=min_range) & c['slope'].notna()]
    ref     = 1.0               #constant FF (spikes, variance slope) or constant CV (calcium, s.d. slope)
    w       = stats.wilcoxon(sel['slope']-ref)
    r_pc    = stats.spearmanr(sel['slope'],sel['pop_coupling'])
    st      = sel.groupby('terc')['slope'].median()
    rd      = c['rho_disp_mean'].dropna()
    fsig    = np.mean((c['p_disp_mean']<0.05) & (c['rho_disp_mean']>0)), np.mean((c['p_disp_mean']<0.05) & (c['rho_disp_mean']<0))
    print('%s: %d neurons, %d with mean range >= %.0f-fold' % (dname,len(c),len(sel),min_range))
    print('  slope median %.2f (IQR %.2f-%.2f), vs %.0f: Wilcoxon p = %.1e; per coupling tercile %.2f / %.2f / %.2f; rho(slope, PC) %.2f (p = %.1e)' % (
          sel.slope.median(),*sel.slope.quantile([.25,.75]),ref,w.pvalue,*st,r_pc[0],r_pc[1]))
    print('  %s vs mean within neuron: median rho %.2f; rises significantly for %.0f%%, falls for %.0f%% of neurons (p < 0.05)' % (
          'FF' if countfactor else 'CV',rd.median(),100*fsig[0],100*fsig[1]))
    legend_rows.extend([(tag,'pn_n_neurons',len(c)),(tag,'pn_n_slope',len(sel)),(tag,'pn_min_range',min_range),
                        (tag,'pn_slope_median',sel.slope.median()),(tag,'pn_slope_q25',sel.slope.quantile(.25)),
                        (tag,'pn_slope_q75',sel.slope.quantile(.75)),(tag,'pn_slope_vs1_p',w.pvalue),
                        (tag,'pn_slope_low',st.iloc[0]),(tag,'pn_slope_mid',st.iloc[1]),(tag,'pn_slope_high',st.iloc[2]),
                        (tag,'pn_slope_rho_pc',r_pc[0]),(tag,'pn_slope_p_pc',r_pc[1]),
                        (tag,'pn_rho_disp_mean_median',rd.median()),(tag,'pn_frac_disp_rises',fsig[0]),(tag,'pn_frac_disp_falls',fsig[1])])

#%% Figure: two example neurons with a similar average FF / CV but different mean-variance slopes
def pick_examples(c):
    """Two neurons with a wide mean range (>= 3-fold): one with a slope near the 10th and one near the 90th
    percentile of the slope distribution (5-15th and 85-95th), the pair with the closest average FF / CV."""
    s       = c[(c['mean_range']>=3) & c['slope'].notna()]
    q       = s['slope'].quantile([.05,.15,.85,.95]).to_numpy()
    lo      = s[(s['slope']>=q[0]) & (s['slope']<=q[1])]
    hi      = s[(s['slope']>=q[2]) & (s['slope']<=q[3])]
    d       = np.abs(lo['disp_mean'].to_numpy()[:,None] - hi['disp_mean'].to_numpy()[None,:])
    i,j     = np.unravel_index(np.argmin(d),d.shape)
    return [lo['unit'].iloc[i],hi['unit'].iloc[j]]

def panel_examples(dname,savename):
    c       = cells[dname].set_index('unit')
    spiking = datasets[dname][1] is not None
    ex      = pick_examples(cells[dname])
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize(1,1))
    clrs    = [sns.color_palette('colorblind')[0],sns.color_palette('colorblind')[3]]
    allm    = []
    for u_,clr in zip(ex,clrs):
        m,s = curves[(dname,u_)]
        ok  = (m>0) & (s>0)
        b   = np.polyfit(np.log10(m[ok]),np.log10(s[ok]),1)
        xx  = np.geomspace(m[ok].min(),m[ok].max(),20)
        ax.plot(m[ok],s[ok],'o',ms=3,color=clr,
                label='%s %.2f, slope %.2f' % ('FF' if spiking else 'CV',c.loc[u_,'disp_mean'],c.loc[u_,'slope']))
        ax.plot(xx,10**np.polyval(b,np.log10(xx)),'-',lw=1,color=clr)
        allm.extend(m[ok])
    xx      = np.geomspace(min(allm),max(allm),20)
    ax.plot(xx,xx,'k:',lw=0.5,label='var = mean' if spiking else 's.d. = mean')
    ax.set_xscale('log'); ax.set_yscale('log')
    for axis in [ax.xaxis,ax.yaxis]:
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,_: '%g' % v))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('Mean (%s)' % ('spikes' if spiking else 'a.u.'))
    ax.set_ylabel('Variance (spikes$^2$)' if spiking else 's.d. (a.u.)')
    ax.set_title('%s, two example %s' % (dname,'units' if spiking else 'neurons'),fontsize=6)
    ax.legend(frameon=False,fontsize=5,loc='upper left')
    sns.despine(ax=ax,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,savename)
    tag = datasets[dname][2]
    for n_,u_ in zip(['a','b'],ex):
        legend_rows.extend([(tag,'pn_ex%s_disp' % n_,c.loc[u_,'disp_mean']),(tag,'pn_ex%s_slope' % n_,c.loc[u_,'slope'])])
    print('%s examples: %s' % (dname,', '.join('%s (disp %.2f, slope %.2f)' % (u_,c.loc[u_,'disp_mean'],c.loc[u_,'slope']) for u_ in ex)))

panel_examples('Macaque V1 (D)','MeanVar_perneuron_examples_D')
panel_examples('Mouse V1 (Ca2+)','MeanSD_perneuron_examples_A2_V1')

#%% Figure: distribution of per-neuron slopes by coupling tercile
def panel_slopes(dname,savename):
    c       = cells[dname]
    sel     = c[(c['mean_range']>=min_range) & c['slope'].notna()]
    spiking = datasets[dname][1] is not None
    fig,ax  = plt.subplots(1,1,figsize=panel_figsize(1,1))
    sns.boxplot(data=sel,x='terc',y='slope',ax=ax,color='lightgrey',fliersize=0,linewidth=0.5,width=0.6)
    sns.stripplot(data=sel,x='terc',y='slope',ax=ax,color='k',size=1.5 if spiking else 0.8,alpha=0.5 if spiking else 0.2,jitter=0.25)
    ax.axhline(1,color='k',lw=0.5,ls=':')
    if spiking:
        ax.axhline(2,color='k',lw=0.5,ls='--')
    ax.set_xticks([0,1,2]); ax.set_xticklabels(['Low','Mid','High'])
    ax.set_xlabel('Population coupling (tercile)')
    ax.set_ylabel('Slope, log variance vs log mean' if spiking else 'Slope, log s.d. vs log mean')
    ax.set_ylim(np.nanpercentile(sel['slope'],[1,99]))
    r,p     = stats.spearmanr(sel['slope'],sel['pop_coupling'])
    ax.set_title('%s\n$\\rho$ = %.2f, n = %d' % (dname,r,len(sel)),fontsize=6)
    sns.despine(ax=ax,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,savename)

panel_slopes('Macaque V1 (D)','MeanVar_perneuron_slope_by_coupling_D')
panel_slopes('Mouse V1 (Ca2+)','MeanSD_perneuron_slope_by_coupling_A2_V1')

#%% Figure (D): measured slope vs the slope predicted by the fitted sigmoid TF + gamma*P (03j, subset of units).
# Predicted variance per stimulus = lam_mean + Var_t(lam) (Poisson count given P); no private input, so the predicted
# variance is too low (see 03l), but the slope (how it grows with the mean) can be compared.
fpred = os.path.join(dir_03j,'TF_FF_prediction_D_2_all.pkl')
if not os.path.exists(fpred):
    raise FileNotFoundError('%s missing: run 03j_run_TF_FF_prediction first' % fpred)
pj      = pd.read_pickle(fpred)
fig,ax  = plt.subplots(1,1,figsize=panel_figsize(1,1))
res     = {}
for tf,clr in [('Linear',sns.color_palette('colorblind')[7]),('Exp',sns.color_palette('colorblind')[0]),('Sigmoid',sns.color_palette('colorblind')[3])]:
    g   = pj[(pj['tf']==tf) & (pj['mean']>0)]
    sp  = g.groupby('unit').apply(lambda x: slope_loglog(x['lam_mean'].to_numpy(),(x['lam_mean']+x['lam_var']).to_numpy()))
    sm  = g.groupby('unit').apply(lambda x: slope_loglog(x['mean'].to_numpy(),x['var'].to_numpy()))
    rng_= g.groupby('unit').apply(lambda x: x['mean'].max()/x['mean'].min())
    ok  = sp.notna() & sm.notna() & (rng_>=min_range)
    res[tf] = (sm[ok],sp[ok])
    r,p = stats.spearmanr(sm[ok],sp[ok])
    ax.scatter(sm[ok],sp[ok],s=4,color=clr,linewidth=0,alpha=0.8,label='%s TF, $\\rho$ = %.2f' % (tf,r))
    print('D slope measured vs predicted, %s TF: rho %.2f, median measured %.2f, predicted %.2f (n = %d)' % (
          tf,r,sm[ok].median(),sp[ok].median(),ok.sum()))
    legend_rows.extend([('D','pn_pred_rho_%s' % tf,r),('D','pn_pred_slope_%s' % tf,sp[ok].median()),('D','pn_pred_n',ok.sum())])
legend_rows.append(('D','pn_pred_meas_slope',res['Sigmoid'][0].median()))
lim = [0.5,2.5]
ax.plot(lim,lim,'k',lw=0.5)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Measured slope (log var vs log mean)'); ax.set_ylabel('Predicted slope (TF + $\\gamma P$)')
ax.set_title('Macaque V1 (D)',fontsize=7)
ax.legend(frameon=False,fontsize=5,loc='upper left')
sns.despine(ax=ax,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'MeanVar_perneuron_slope_pred_vs_meas_D')

#%% Save the statistics for the figure legends:
save_legend_stats(legend_rows,os.path.join(figdir,'legend_stats.csv'))
