"""
Timescale of gain fluctuations (analysis plan 5.3): autocorrelation across trials of the population rate per
area and of each neuron's residual gain (stimulus-conditioned residual), before and after removing the
population-rate component, in mouse V1/PM/AL/RSP (calcium), macaque (B, D) and mouse Neuropixels (E, six areas).
Tests whether strongly coupled neurons (choristers) have longer-lasting gain fluctuations, and whether the
population-rate timescale increases along the visual hierarchy. Resolution is one trial (2 s in the mouse
imaging data; imaging frame rate ~5 Hz), so only slow fluctuations (>= seconds) are captured.
Residuals are detrended (cubic in trial index, within each stimulus condition) to separate slow recording
drift from gain persistence; raw and detrended statistics are both printed. Note: dataset D stores trials
sorted by stimulus (repeats in time order), so its lags count repeats of the same stimulus, not trials.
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

figdir = pipeline_dir('04g_gain_timescale','out')

datasets = {'Mouse V1/PM/AL/RSP (Ca2+)':    'dataset_A_3_all',
            'Macaque V1/V2 (B)':     'dataset_B_2_all',
            'Macaque V1 (D)':        'dataset_D_2_all',
            'Mouse Neuropixels (E)': 'dataset_E_1_exampleses'}
maxlag      = 40        #trials
lags        = np.arange(1,maxlag+1)
shortlags   = lags<=5   #index of slow gain: mean autocorrelation at lags 1-5 trials
detrend_deg = 3         #polynomial order of the slow-drift trend removed within each stimulus condition (as in 04c)

#%% Functions
def stim_residual(R,stim_ids):
    """Responses z-scored within stimulus condition (neurons x trials): trial-by-trial gain fluctuations."""
    Z = np.empty_like(R,dtype=float)
    for k in np.unique(stim_ids):
        idx     = stim_ids==k
        Z[:,idx]= (R[:,idx] - R[:,idx].mean(1,keepdims=True)) / (R[:,idx].std(1,keepdims=True) + 1e-12)
    return Z

def detrend_within_stim(Z,stim_ids,deg=detrend_deg):
    """Remove a polynomial trend in trial index from each row of Z, separately per stimulus condition
    (within-condition trial order follows recording time also when trials are stored sorted by stimulus)."""
    Zd = np.empty_like(Z)
    for k in np.unique(stim_ids):
        idx     = np.where(stim_ids==k)[0]
        t       = np.linspace(-1,1,len(idx))
        X       = np.vander(t,deg+1)                                #trials x (deg+1), incl. intercept
        coef    = np.linalg.lstsq(X,Z[:,idx].T,rcond=None)[0]       #(deg+1) x neurons
        Zd[:,idx] = Z[:,idx] - (X @ coef).T
    return Zd

def acf(X,lags):
    """Autocorrelation of each row of X (rows x trials) at the given lags."""
    X = (X - X.mean(-1,keepdims=True)) / (X.std(-1,keepdims=True) + 1e-12)
    T = X.shape[-1]
    return np.stack([np.mean(X[...,:T-l]*X[...,l:],axis=-1) for l in lags],axis=-1)

def exp_offset(l,a,tau,c):
    return a*np.exp(-l/tau) + c

def fit_tau(y,lags):
    try:
        popt,_ = curve_fit(exp_offset,lags,y,p0=[y[0],5,0],bounds=([0,0.1,-1],[2,1000,1]),maxfev=10000)
        return popt[1]
    except Exception:
        return np.nan

#%% Compute autocorrelations, on raw and on detrended stimulus residuals:
area_acf    = []    #population rate per area and session
neuron_data = []
for dname,fname in datasets.items():
    sessions = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),fname + '.npz'),allow_pickle=True)['sessions']
    for ses in sessions:
        ori         = ses.trialdata['Orientation'].to_numpy()
        stim_ids    = np.searchsorted(np.unique(ori),ori)
        Zraw        = stim_residual(ses.respmat,stim_ids)
        areas       = ses.celldata['roi_name'].to_numpy()
        iti         = np.median(np.diff(ses.trialdata['tOnset'])) if 'tOnset' in ses.trialdata else np.nan
        for version,Z in [('raw',Zraw),('detrended',detrend_within_stim(Zraw,stim_ids))]:
            for area in np.unique(areas):
                idx_a   = np.where(areas==area)[0]
                if len(idx_a)<10: continue
                P_a     = Z[idx_a].mean(0)
                a       = acf(P_a,lags)
                area_acf.append(dict(dataset=dname,session_id=ses.session_id,area=area,version=version,acf=a,
                                     tau=fit_tau(a,lags),iti=iti,acf_short=a[shortlags].mean(),nneurons=len(idx_a)))
                #per neuron: residual gain, and residual gain after regressing out the leave-one-out area rate
                P_loo   = (Z[idx_a].sum(0,keepdims=True) - Z[idx_a]) / (len(idx_a)-1)
                Zi      = Z[idx_a]
                beta    = np.sum(Zi*P_loo,1,keepdims=True) / np.sum(P_loo**2,1,keepdims=True)
                Zpriv   = Zi - beta*P_loo
                a_n     = acf(Zi,lags)
                a_p     = acf(Zpriv,lags)
                neuron_data.append(pd.DataFrame({'dataset':dname,'session_id':ses.session_id,'area':area,'version':version,
                        'pop_coupling':ses.celldata['pop_coupling'].to_numpy()[idx_a],
                        'acf_short':a_n[:,shortlags].mean(1),'acf_short_private':a_p[:,shortlags].mean(1),
                        'acf':list(a_n),'acf_private':list(a_p)}))
area_acf    = pd.DataFrame(area_acf)
neuron_data = pd.concat(neuron_data).reset_index(drop=True)

#%% Statistics (raw and detrended):
for version in ['raw','detrended']:
    ga = area_acf[area_acf['version']==version]
    gn_all = neuron_data[neuron_data['version']==version]
    print('===== %s residuals =====' % version.upper())
    print('Population-rate autocorrelation (mean over lags 1-5) and timescale (exp. fit) per dataset and area:')
    for (dname,area),g in ga.groupby(['dataset','area'],sort=False):
        print('  %-22s %-3s acf(1-5) %.3f, tau %.1f trials%s (n=%d sessions)' % (dname,area,g['acf_short'].mean(),g['tau'].median(),
              (' = %.1f s' % (g['tau'].median()*g['iti'].median())) if np.isfinite(g['iti'].median()) else '',len(g)))
    d = ga[ga['dataset']=='Mouse V1/PM/AL/RSP (Ca2+)'].pivot_table(index='session_id',columns='area',values='acf_short')
    if {'V1','PM'}.issubset(d.columns):
        d = d[['V1','PM']].dropna()
        if len(d)>=5:
            print('  Mouse V1 vs PM population-rate acf(1-5): %.3f vs %.3f, Wilcoxon p=%.2g (n=%d sessions)' % (
                  d['V1'].mean(),d['PM'].mean(),stats.wilcoxon(d['V1'],d['PM'])[1],len(d)))
    print('Neuron residual gain autocorrelation (lags 1-5) vs population coupling:')
    for dname,g in gn_all.groupby('dataset',sort=False):
        r1 = stats.spearmanr(g['acf_short'],g['pop_coupling'],nan_policy='omit')
        r2 = stats.spearmanr(g['acf_short_private'],g['pop_coupling'],nan_policy='omit')
        print('  %-22s total: rho=%.2f (p=%.1g); after removing P: rho=%.2f (p=%.1g); median acf %.3f -> %.3f' % (
              dname,r1[0],r1[1],r2[0],r2[1],g['acf_short'].median(),g['acf_short_private'].median()))
        sesr = [stats.spearmanr(s['acf_short'],s['pop_coupling'])[0] for _,s in g.groupby('session_id') if len(s)>20]
        if len(sesr)>=5:
            print('     per session rho %.2f +- %.2f, Wilcoxon p=%.2g (n=%d)' % (np.mean(sesr),np.std(sesr)/np.sqrt(len(sesr)),stats.wilcoxon(sesr)[1],len(sesr)))

#Figures below use the detrended residuals:
area_acf_raw,neuron_data_raw = area_acf,neuron_data
area_acf    = area_acf_raw[area_acf_raw['version']=='detrended'].reset_index(drop=True)
neuron_data = neuron_data_raw[neuron_data_raw['version']=='detrended'].reset_index(drop=True)

#%% Figure (detrended residuals): population-rate autocorrelation per dataset/area, neuron residual-gain
# autocorrelation per coupling tercile (total and after removing P). Shading: SEM across sessions; for a
# single-session dataset (E) the bottom-row shading is SEM across neurons and the top row has no shading.
clrs_t  = ['#56B4E9','#7F7F7F','#D55E00']
fig,axes = plt.subplots(2,len(datasets),figsize=panel_figsize(len(datasets),2))
for ids,dname in enumerate(datasets):
    ax  = axes[0,ids]
    g   = area_acf[area_acf['dataset']==dname]
    areas_ds = list(dict.fromkeys(g['area']))
    clrs_a   = sns.color_palette('viridis',len(areas_ds))
    for ia,area in enumerate(areas_ds):
        y = np.stack(g[g['area']==area]['acf'])     #sessions x lags
        shaded_error(lags,y,ax=ax,center='mean',error='sem',color=clrs_a[ia],linewidth=1,label=area)
    ax.axhline(0,color='k',lw=0.5,ls=':')
    ax.set_title(dname,fontsize=6)
    ax.set_xlabel('Lag (trials)')
    ax.legend(frameon=False,fontsize=5,ncol=2)
    ax  = axes[1,ids]
    gn  = neuron_data[neuron_data['dataset']==dname].copy()
    gn['pc_t'] = gn.groupby('session_id')['pop_coupling'].transform(lambda x: pd.qcut(x.rank(method='first'),3,labels=False))
    nses = gn['session_id'].nunique()
    for t,lab in enumerate(['Low PC','Mid PC','High PC']):
        sel = gn['pc_t']==t
        for col,ls,lw,lb in [('acf','-',1,lab),('acf_private','--',0.75,None)]:
            if nses>1:  #session means (sessions x lags)
                y = np.stack([np.stack(s[col]).mean(0) for _,s in gn[sel].groupby('session_id')])
            else:       #single session: neurons x lags
                y = np.stack(gn.loc[sel,col])
            shaded_error(lags,y,ax=ax,center='mean',error='sem',color=clrs_t[t],linewidth=lw,linestyle=ls,label=lb)
    ax.axhline(0,color='k',lw=0.5,ls=':')
    ax.set_xlabel('Lag (trials)')
axes[0,0].set_ylabel('Autocorr. pop. rate')
axes[1,0].set_ylabel('Autocorr. residual gain\n(dashed: P removed)')
axes[1,0].legend(frameon=False,fontsize=5)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'GainTimescale_autocorrelation')

#%% Figure: slow-gain index (autocorrelation lags 1-5) vs population coupling (binned) per dataset, and the
# population-rate index per area (Allen Neuropixels areas ordered by hierarchy score)
fig,axes = plt.subplots(1,2,figsize=panel_figsize(2,1))
ax = axes[0]
clrs_ds = sns.color_palette('colorblind',len(datasets))
for ids,(dname,g) in enumerate(neuron_data.groupby('dataset',sort=False)):
    q   = pd.qcut(g['pop_coupling'].rank(method='first'),8,labels=False)
    gb  = g.groupby(q)
    ax.plot(gb['pop_coupling'].median(),gb['acf_short'].median(),'o-',ms=2,lw=1,color=clrs_ds[ids],label=dname)
    ax.plot(gb['pop_coupling'].median(),gb['acf_short_private'].median(),':',lw=0.75,color=clrs_ds[ids])
ax.axhline(0,color='k',lw=0.5)
ax.set_xlabel('Population coupling')
ax.set_ylabel('Residual gain autocorr. (lags 1-5)')
ax.legend(frameon=False,fontsize=4.5)
ax = axes[1]
hierarchy = ['V1','RL','LI','AL','PM','AM']     #Siegle et al. 2021 anatomical hierarchy order
g = area_acf[area_acf['dataset']=='Mouse Neuropixels (E)'].set_index('area').reindex(hierarchy)
ax.plot(range(len(hierarchy)),g['acf_short'],'o-',color='k',ms=3,lw=1)
ax.set_xticks(range(len(hierarchy)))
ax.set_xticklabels(hierarchy)
ax.set_xlabel('Area (Neuropixels, by hierarchy)')
ax.set_ylabel('Pop. rate autocorr. (lags 1-5)')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'GainTimescale_vs_coupling_hierarchy')
