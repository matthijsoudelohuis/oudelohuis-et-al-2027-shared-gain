"""
Overdispersion in the transfer-function model with Poisson spiking (analysis plan 5.1/5.2, manuscript
'Model A'): r_i ~ Poisson(f_i(theta_i(k) + gamma_i*P + b_i)) with a fluctuating additive population rate P.
For linear, power-law and exponential transfer functions: Fano factor vs coupling and response level,
mean-variance relationship, modulated-Poisson gain variance vs gamma^2 Var(P), and the Fano factor after
conditioning on the true P (decile bins or Poisson GLM) or on P estimated from a finite population (with and
without private slow input).
"""

#%% ###################################################
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from joblib import Parallel, delayed
from sklearn.linear_model import PoissonRegressor

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('04b_overdispersion_model','out')
rng    = np.random.default_rng(0)

#%% Model:
# u_i(t) = theta_i(k_t) + gamma_i*P(t) + b_i + xi_i(t),  rate_i(t) = A * f(u_i(t)),  r_i(t) ~ Poisson(rate_i(t))
# theta_i(k): von Mises tuning (orientation, 16 directions), gamma_i ~ U(-0.1,1), P ~ N(0,sigma_P),
# xi_i: private slow input fluctuation (0 in the default model, else sd 0.5*sigma_P). Baseline, tuning amplitude and A set the
# mean spike counts to ~1-25 per trial for each TF; sigma_P is calibrated per TF such that the median
# unconditional Fano factor matches the spiking data (~2), so TF families are compared at equal overall
# overdispersion.
nNeurons    = 400
nStim       = 16
nRep        = 200
target_FF   = 2.0     #median Fano factor in the spiking datasets (04a)
nq          = 10      #number of P quantile bins for the conditional Fano factor
oris        = np.arange(nStim)*360/nStim
stim_ids    = np.repeat(np.arange(nStim),nRep)
nTrials     = len(stim_ids)

TFs = {'Linear':    lambda u: np.maximum(u,0),
       'Power-law': lambda u: np.maximum(u,0)**2,
       'Exp':       lambda u: np.exp(u)}
#input range per TF such that mean spike counts span ~0.5-30 (comparable to the data)
TF_input = {'Linear':(1.0,1.5,8),'Power-law':(0.5,1.0,10),'Exp':(0.0,2.0,1.5)}  #(baseline, tuning amplitude, A)

def simulate(tf,sigma_P,sigma_priv=0.0,seed=0):
    rng         = np.random.default_rng(seed)
    base,amp,A  = TF_input[tf]
    pref        = rng.uniform(0,360,nNeurons)
    tuning      = rng.uniform(0,1,nNeurons)*amp
    b           = base + rng.normal(0,0.1,nNeurons)
    gamma       = rng.uniform(-0.1,1,nNeurons)
    theta       = tuning[:,None]*np.exp(2*(np.cos(np.deg2rad(oris[None,:]-pref[:,None]))-1))  #N x S
    P           = rng.normal(0,sigma_P,nTrials)
    xi          = rng.normal(0,sigma_priv,(nNeurons,nTrials))
    u           = theta[:,stim_ids] + gamma[:,None]*P[None,:] + b[:,None] + xi
    rate        = A*TFs[tf](u)
    R           = rng.poisson(rate).astype(float)
    return R,P,gamma

def quick_fano(R):
    """Median over neurons of the Fano factor averaged over stimuli."""
    mu = np.stack([R[:,stim_ids==k].mean(1) for k in range(nStim)],1)
    va = np.stack([R[:,stim_ids==k].var(1,ddof=1) for k in range(nStim)],1)
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.nanmedian(np.nanmean(np.where(mu>0,va/mu,np.nan),1))

def cond_fano(r,p,nq=nq):
    """Fano factor within quantile bins of p (one neuron, one stimulus): pooled within-bin variance / mean."""
    q = np.argsort(np.argsort(p))*nq//len(p)
    return np.mean([r[q==b].var(ddof=1) for b in range(nq)]) / np.mean(r)

def glm_dispersion_trueP(r,P):
    """Pearson dispersion of a Poisson GLM (log link) with stimulus dummies and the true P: conditioning on P
    without binning (exact model for the Exp TF)."""
    X   = np.column_stack([(stim_ids[:,None]==np.arange(1,nStim)[None,:]).astype(float),P])
    mu  = PoissonRegressor(alpha=1e-6,max_iter=500).fit(X,r).predict(X)
    return np.sum((r-mu)**2/mu)/(len(r)-X.shape[1]-1)

def neuron_metrics(R,P,gamma,n_est=(10,50)):
    """Per neuron: Fano factor (mean over stimuli), conditional on true P and on P estimated from n_est
    random other neurons (z-scored mean), max mean response, mean-variance exponent, gain variance."""
    N   = R.shape[0]
    Z   = (R - R.mean(1,keepdims=True)) / (R.std(1,keepdims=True)+1e-9)
    out = []
    for i in range(N):
        others  = np.delete(np.arange(N),i)
        P_est   = {n:Z[rng.choice(others,n,replace=False)].mean(0) for n in n_est}
        mu,va,ffc,ffe = [],[],[],{n:[] for n in n_est}
        for k in range(nStim):
            idx = stim_ids==k
            r   = R[i,idx]
            if r.mean()<=0: continue
            mu.append(r.mean()); va.append(r.var(ddof=1))
            ffc.append(cond_fano(r,P[idx]))
            for n in n_est: ffe[n].append(cond_fano(r,P_est[n][idx]))
        mu,va = np.array(mu),np.array(va)
        ok = va>0
        d = dict(gamma=gamma[i],fano=np.mean(va/mu),fano_condP=np.mean(ffc),maxresp=mu.max(),
                 exponent=np.polyfit(np.log10(mu[ok]),np.log10(va[ok]),1)[0] if ok.sum()>=4 else np.nan,
                 sigmaG2=np.polyfit(1/mu[ok],va[ok]/mu[ok]**2,1)[1] if ok.sum()>=4 else np.nan)
        for n in n_est: d['fano_condP%d' % n] = np.mean(ffe[n])
        out.append(d)
    out = pd.DataFrame(out)
    out['disp_trueP_glm'] = Parallel(n_jobs=-1)(delayed(glm_dispersion_trueP)(R[i],P) for i in range(N))
    return out

#%% Calibrate sigma_P per TF family (default model without private input):
sigmaP_grid = np.linspace(0.05,1.5,30)
sigma_P_tf  = {}
for tf in TFs:
    ff = [quick_fano(simulate(tf,sP)[0]) for sP in sigmaP_grid]
    sigma_P_tf[tf] = sigmaP_grid[np.argmin(np.abs(np.array(ff)-target_FF))]
    print('%s TF: sigma_P = %.2f gives median FF %.2f' % (tf,sigma_P_tf[tf],np.min(np.abs(np.array(ff)-target_FF))+target_FF))

#%% Simulate all TF families, without and with private slow input:
sims = {}
for tf in TFs:
    for priv_frac in [0.0,0.5]:
        sigma_P         = sigma_P_tf[tf]
        sigma_priv      = priv_frac*sigma_P
        R,P,gamma       = simulate(tf,sigma_P,sigma_priv=sigma_priv)
        df              = neuron_metrics(R,P,gamma)
        df['tf']        = tf
        df['priv_frac'] = priv_frac
        sims[(tf,priv_frac)] = (R,P,df)
        print('%-9s private sd=%.2f: FF median %.2f, rho(FF,gamma)=%.2f, rho(FF,max resp)=%.2f, exponent %.2f | FF|P %.2f, FF|P_est50 %.2f, FF|P_est10 %.2f, GLM|P %.2f' % (
              tf,sigma_priv,df['fano'].median(),stats.spearmanr(df['fano'],df['gamma'])[0],stats.spearmanr(df['fano'],df['maxresp'])[0],
              df['exponent'].median(),df['fano_condP'].median(),df['fano_condP50'].median(),df['fano_condP10'].median(),df['disp_trueP_glm'].median()))
        print('           gain variance sigma_G^2 vs exp(gamma^2 var P)-1 (exact for Exp TF): rho=%.2f' % (
              stats.spearmanr(df['sigmaG2'],np.exp(df['gamma']**2*sigma_P**2)-1,nan_policy='omit')[0]))
simdata = pd.concat([v[2] for v in sims.values()]).reset_index(drop=True)

#%% Figure: per TF family (default model): mean vs variance colored by gamma, Fano factor by gamma x response
# level, and Fano factor unconditional / conditional on true P / estimated P vs gamma
clrs_cond   = {'fano':'k','fano_condP10':'#E69F00','fano_condP50':'#56B4E9','fano_condP':'#009E73','disp_trueP_glm':'#CC79A7'}
labels_cond = {'fano':'Unconditional','fano_condP10':'| P (10 neurons)','fano_condP50':'| P (50 neurons)','fano_condP':'| true P (deciles)',
               'disp_trueP_glm':'| true P (GLM)'}
fig,axes = plt.subplots(len(TFs),3,figsize=panel_figsize(3,len(TFs)))
for itf,tf in enumerate(TFs):
    R,P,df = sims[(tf,0.0)]
    ax = axes[itf,0]
    mu = np.stack([R[:,stim_ids==k].mean(1) for k in range(nStim)],1)
    va = np.stack([R[:,stim_ids==k].var(1,ddof=1) for k in range(nStim)],1)
    g  = np.repeat(df['gamma'].to_numpy()[:,None],nStim,1)
    ok = (mu>0)&(va>0)
    ax.scatter(mu[ok],va[ok],c=g[ok],s=0.5,cmap='viridis',linewidth=0,rasterized=True)
    lims = [np.percentile(mu[ok],1),np.percentile(va[ok],99.5)]
    ax.plot(lims,lims,color='grey',lw=0.5,ls=':')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_ylabel('%s TF\nVariance' % tf)
    ax.set_xlabel('Mean (spikes)')

    ax = axes[itf,1]
    df = df.copy()
    df['g_t'] = pd.qcut(df['gamma'],3,labels=['Low','Mid','High'])
    df['r_t'] = pd.qcut(df['maxresp'],3,labels=['Low','Mid','High'])
    M = df.pivot_table(index='g_t',columns='r_t',values='fano',aggfunc='median',observed=False)
    sns.heatmap(M.iloc[::-1],ax=ax,annot=True,fmt='.2f',cmap='magma',cbar=False,annot_kws={'fontsize':5})
    ax.set_xlabel('Response level'); ax.set_ylabel(r'Coupling $\gamma$')

    ax = axes[itf,2]
    bins = pd.qcut(df['gamma'],6)
    for col,clr in clrs_cond.items():
        gb = df.groupby(bins,observed=False)
        ax.plot(gb['gamma'].median(),gb[col].median(),'o-',ms=2,lw=1,color=clr,label=labels_cond[col])
    ax.axhline(1,color='grey',lw=0.5,ls=':')
    ax.set_xlabel(r'Coupling $\gamma$'); ax.set_ylabel('Fano factor')
axes[0,2].legend(frameon=False,fontsize=5)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'Model_overdispersion_TFfamilies')

#%% Figure: private slow input fluctuations add a coupling-independent overdispersion that conditioning on P
# cannot remove (Exp TF)
fig,axes = plt.subplots(1,2,figsize=panel_figsize(2,1),sharey=True)
for ax,priv_frac in zip(axes,[0.0,0.5]):
    df   = sims[('Exp',priv_frac)][2]
    bins = pd.qcut(df['gamma'],6)
    for col,clr in clrs_cond.items():
        gb = df.groupby(bins,observed=False)
        ax.plot(gb['gamma'].median(),gb[col].median(),'o-',ms=2,lw=1,color=clr,label=labels_cond[col])
    ax.axhline(1,color='grey',lw=0.5,ls=':')
    ax.set_title('Exp TF, private input sd = %.1f x sd(P)' % priv_frac,fontsize=6)
    ax.set_xlabel(r'Coupling $\gamma$')
axes[0].set_ylabel('Fano factor')
axes[0].legend(frameon=False,fontsize=5)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'Model_conditionalFano_privateinput_Exp')
