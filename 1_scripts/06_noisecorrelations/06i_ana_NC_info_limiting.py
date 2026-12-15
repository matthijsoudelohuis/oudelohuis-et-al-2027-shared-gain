"""
Are the gain-induced, tuning-dependent noise correlations information limiting (analysis plan 6.5)?
Statistics and figure from the 06h results: bias-corrected linear Fisher information vs population size
(original, trial-shuffled, gain removed), the strength of information-limiting (differential) correlations
from its saturation, noise variance along f' relative to uncorrelated, alignment of the gain axis with f',
and translation invariance of the population.
"""

#%% ###################################################
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('06i_ana_NC_info_limiting','out')
resultfile  = os.path.join(pipeline_dir('06h_run_NC_info_limiting','store'),'info_limiting.npz')
if not os.path.exists(resultfile):
    raise FileNotFoundError('%s not found: run 06h_run_NC_info_limiting.py first' % resultfile)

#%% Load results:
res             = np.load(resultfile,allow_pickle=True)
FI              = res['FI']
diffcorr        = res['diffcorr']
gainshare       = res['gainshare']
gain_fprime_cos = res['gain_fprime_cos']
prefori_all     = res['prefori_all']
absfprime_stim  = res['absfprime_stim']
popsizes        = res['popsizes']
versions        = list(res['versions'])
nSessions       = len(res['session_ids'])
rng             = np.random.default_rng(0)

#%% Statistics:
print("Variance along f' relative to uncorrelated (1 = no differential correlations):")
for iv,label in enumerate(['original','gain removed']):
    print('  %s: %.2f +- %.2f (mean +- sem, n=%d sessions)' % (label,np.mean(diffcorr[:,iv]),np.std(diffcorr[:,iv])/np.sqrt(nSessions),nSessions))
print('  original vs gain removed: Wilcoxon p=%.2g' % stats.wilcoxon(diffcorr[:,0],diffcorr[:,1])[1])
print("Fraction of variance along f' carried by the gain component: %.3f +- %.3f" % (np.mean(gainshare),np.std(gainshare)/np.sqrt(nSessions)))
print("|cos| between gain axis and f': median %.3f" % np.median(gain_fprime_cos))
for ip,n in enumerate(popsizes):
    ok = ~np.isnan(FI[:,0,ip])
    if np.sum(ok)<5: continue
    print('N=%d (n=%d sessions):' % (n,np.sum(ok)) + ''.join(['  %s/original %.2f (Wilcoxon p=%.2g)' % (
          v,np.mean(FI[ok,iv,ip]/FI[ok,0,ip]),stats.wilcoxon(FI[ok,iv,ip],FI[ok,0,ip])[1]) for iv,v in enumerate(versions) if iv>0]))

#%% Strength of information-limiting (differential) correlations (analysis plan 6.5.2):
# with differential correlations of strength eps (Sigma = Sigma_0 + eps f'f'^T), I(N) = I_0(N)/(1+eps I_0(N)),
# so for I_0 growing linearly in N: 1/I(N) = 1/(a N) + eps. eps = intercept of 1/FI vs 1/N (N >= 20),
# per session, for original, shuffled (eps = 0 by construction) and gain-removed responses. If the shared gain
# is not information limiting, removing it should leave eps (the asymptotic information 1/eps) unchanged.
min_popsize     = 20
eps             = np.full((nSessions,len(versions)),np.nan)
for ises in range(nSessions):
    for iv in range(len(versions)):
        ok = (popsizes>=min_popsize) & np.isfinite(FI[ises,iv]) & (FI[ises,iv]>0)
        if np.sum(ok)>=3:
            eps[ises,iv] = np.polyfit(1/popsizes[ok],1/FI[ises,iv,ok],1)[1]
print('Differential correlation strength eps (intercept of 1/FI vs 1/N, deg^2):')
for iv,v in enumerate(versions):
    print('  %s: %.3g +- %.3g (n=%d sessions)' % (v,np.nanmean(eps[:,iv]),np.nanstd(eps[:,iv])/np.sqrt(np.sum(~np.isnan(eps[:,iv]))),np.sum(~np.isnan(eps[:,iv]))))
for iv in [1,2]:
    ok = ~np.isnan(eps[:,0]) & ~np.isnan(eps[:,iv])
    print('  original vs %s: Wilcoxon p=%.2g' % (versions[iv],stats.wilcoxon(eps[ok,0],eps[ok,iv])[1]))

#%% Figure: Fisher information vs population size, differential correlations, gain axis, translation invariance
clrs_versions = ['k','grey','#D55E00']
fig,axes = plt.subplots(1,5,figsize=panel_figsize(5,1))
ax = axes[0]
handles = []
for iv in range(len(versions)):
    handles.append(shaded_error(ax=ax,x=popsizes,y=FI[:,iv,:],center='mean',error='sem',color=clrs_versions[iv]))
ax.set_xlabel('Number of neurons')
ax.set_ylabel(r'Linear Fisher info. (deg$^{-2}$)')
ax.legend(handles,versions,frameon=False,fontsize=6)

ax = axes[1]
for iv in range(len(versions)):
    ax.scatter(np.full(nSessions,iv)+rng.uniform(-0.1,0.1,nSessions),eps[:,iv],s=5,color=clrs_versions[iv])
    ax.errorbar(iv,np.nanmean(eps[:,iv]),yerr=np.nanstd(eps[:,iv])/np.sqrt(np.sum(~np.isnan(eps[:,iv]))),color='k',marker='o',ms=3)
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xticks(range(len(versions)))
ax.set_xticklabels(['Original','Shuffled','Gain\nremoved'])
ax.set_ylabel(r'Info.-limiting $\epsilon$ (deg$^2$)')

ax = axes[2]
for iv,label in enumerate(['Original','Gain removed']):
    ax.scatter(np.full(nSessions,iv)+rng.uniform(-0.1,0.1,nSessions),diffcorr[:,iv],s=5,color=clrs_versions[[0,2][iv]])
    ax.errorbar(iv,np.mean(diffcorr[:,iv]),yerr=np.std(diffcorr[:,iv])/np.sqrt(nSessions),color='k',marker='o',ms=3)
ax.axhline(1,color='k',ls=':',lw=0.5)
ax.set_xticks([0,1])
ax.set_xticklabels(['Original','Gain\nremoved'])
ax.set_xlim([-0.5,1.5])
ax.set_ylabel("Var. along f' / uncorrelated")

ax = axes[3]
ax.hist(gain_fprime_cos,bins=np.arange(0,1.01,0.05),color='grey')
ax.set_xlabel("|cos(gain axis, f')|")
ax.set_ylabel('Stimulus pairs')
ax.set_title("Gain share of var. along f': %.2f" % np.mean(gainshare),fontsize=6)

ax = axes[4]
ax.hist(prefori_all,bins=np.arange(0,180+22.5,22.5)-11.25,color='grey',density=True)
ax2 = ax.twinx()
ax2.plot(np.mod(np.arange(16)*22.5+11.25,180),np.nanmean(absfprime_stim/np.nanmean(absfprime_stim,axis=1,keepdims=True),axis=0),
         'o',color='#0072B2',ms=2)
ax2.set_ylabel("Norm. mean |f'|",color='#0072B2',fontsize=6)
ax2.set_ylim([0,1.5])
ax.set_xlabel('Pref. orientation (deg)')
ax.set_ylabel('Density')
ax.set_title('Translation invariance',fontsize=6)
sns.despine(fig=fig,top=True,right=False,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'InfoLimiting_FI_diffcorr_gain_%dsessions' % nSessions)

