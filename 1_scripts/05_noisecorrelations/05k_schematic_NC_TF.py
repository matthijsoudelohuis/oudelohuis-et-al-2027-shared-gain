"""
Schematic (Fig 4a): the same shared input fluctuation gamma*dP reaches two neurons, but each passes it on in
proportion to the local slope f'(u) of its transfer function. Co-tuned neurons are on the steep part of f for the
same stimuli, so the product f_i' f_j', and with it the noise covariance, is large there; orthogonally tuned neurons
are never steep together. With a linear TF the slope is constant and the covariance does not depend on tuning.
No data; model illustration only.
"""

#%% ###################################################
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('05k_schematic_NC_TF','out')

#%% Model: sigmoid TF, von Mises orientation tuning of the input
oris        = np.linspace(0,180,181)
drive       = lambda pref: -3.2 + 3.0*np.exp(2.5*(np.cos(np.deg2rad(2*(oris-pref)))-1))   #tuned input u(k)
fprime      = lambda u: 4*np.exp(-u)/(1+np.exp(-u))**2                                   #slope, maximum 1
pairs       = {'Co-tuned':(80,100),'Orthogonal':(45,135)}
clr_i,clr_j,clr_cov = '#0072B2','#009E73','#D55E00'
total       = {name:np.mean(fprime(drive(a))*fprime(drive(b))) for name,(a,b) in pairs.items()}
print('Mean slope product: co-tuned %.3f, orthogonal %.3f' % tuple(total.values()))

#%% Figure: TF slope per orientation (top) and the product of the two slopes (bottom)
fig,axes = plt.subplots(2,2,figsize=panel_figsize(),sharex=True,sharey=True)
for ic,(name,(a,b)) in enumerate(pairs.items()):
    si,sj   = fprime(drive(a)),fprime(drive(b))
    axes[0,ic].plot(oris,si,color=clr_i,lw=1); axes[0,ic].plot(oris,sj,color=clr_j,lw=1)
    axes[0,ic].set_title(name,fontsize=6)
    axes[1,ic].fill_between(oris,0,si*sj,color=clr_cov,alpha=0.4,lw=0); axes[1,ic].plot(oris,si*sj,color=clr_cov,lw=1)
    axes[1,ic].axhline(0.25,color='grey',ls='--',lw=0.75)
    axes[1,ic].set_xticks([0,90,180]); axes[1,ic].set_xlabel('Orientation (deg)')
axes[0,0].text(2,0.97,r"$f'_i$",color=clr_i,fontsize=6,va='top'); axes[0,0].text(150,0.97,r"$f'_j$",color=clr_j,fontsize=6,va='top')
axes[1,1].text(178,0.29,'linear TF',color='grey',fontsize=5,ha='right',va='bottom')
axes[0,0].set_ylabel('TF slope'); axes[1,0].set_ylabel(r"Cov $\propto\gamma_i\gamma_j f'_i f'_j$")
for ax in axes.flat: ax.set_yticks([]); ax.set_ylim(0,1.05)
sns.despine(fig=fig,top=True,right=True)
plt.tight_layout()
my_savefig(fig,figdir,'Schematic_TFslope_product')
