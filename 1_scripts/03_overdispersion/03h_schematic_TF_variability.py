"""
Schematic (Fig 3a): additive input fluctuations through a sigmoid transfer function produce supra-Poisson
variability. The same input fluctuation gamma*dP at three operating points (foot, steep part, saturation) is
mapped through f: the rate fluctuation scales with the local slope f'(u). With Poisson spiking on top,
Var[r] = f(u) + (f'(u) gamma sigma_P)^2, so FF = 1 + f'(u)^2 gamma^2 sigma_P^2 / f(u) > 1, largest on the steep
part and close to 1 at the foot and in saturation. No data; model illustration only.
"""

#%% ###################################################
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('03h_schematic_TF_variability','out')

#%% Model: sigmoid TF, three operating points, the same additive input fluctuation at each
rmax,u0,k   = 10,0,0.8                                  #max rate, midpoint, slope scale
f           = lambda u: rmax/(1+np.exp(-(u-u0)/k))
fprime      = lambda u: f(u)*(1-f(u)/rmax)/k
sigma_in    = 0.45                                      #s.d. of the additive input fluctuation gamma*dP
u_ops       = {'foot':-2.6,'steep':0.0,'saturation':2.6}
clrs        = dict(zip(u_ops,[sns.color_palette('colorblind')[i] for i in (0,1,4)]))   #blue, orange, purple
for name,u in u_ops.items():
    print('%-10s u=%5.2f  f=%5.2f  f\'=%5.2f  rate s.d.=%4.2f  FF=1+%.2f' % (
          name,u,f(u),fprime(u),fprime(u)*sigma_in,(fprime(u)*sigma_in)**2/f(u)))

#%% Figure: sigmoid TF with input distributions (bottom) mapped to rate distributions (left)
uu          = np.linspace(-4.5,4.5,400)
y_in0       = -2.6          #baseline of the input distributions
x_out0      = -4.5          #baseline of the output distributions
h_in        = 1.6           #peak height of the input distributions (in rate units)

fig,ax      = plt.subplots(1,1,figsize=panel_figsize(1,1))
ax.plot(uu,f(uu),color='k',lw=1.25,zorder=3)
for name,u in u_ops.items():
    c       = clrs[name]
    sd_out  = fprime(u)*sigma_in                            #linearized rate fluctuation
    # input distribution along x (same width at every operating point)
    g_in    = np.exp(-0.5*((uu-u)/sigma_in)**2)
    ax.fill_between(uu,y_in0,y_in0+h_in*g_in,color=c,alpha=0.35,lw=0)
    ax.plot(uu,y_in0+h_in*g_in,color=c,lw=0.75)
    # projection of u +- sigma through the TF to the rate axis
    for du in (-sigma_in,sigma_in):
        ax.plot([u+du,u+du],[y_in0,f(u+du)],color=c,lw=0.5,ls=':')
        ax.plot([x_out0,u+du],[f(u+du),f(u+du)],color=c,lw=0.5,ls=':')
    # rate distribution along y: area-normalized, so a wide distribution is flat
    rr      = np.linspace(-1,rmax+1,400)
    w_out   = 0.55*sigma_in/max(sd_out,0.05)                #peak height ~ 1/s.d.
    g_out   = np.exp(-0.5*((rr-f(u))/max(sd_out,0.05))**2)*min(w_out,1.4)
    ax.fill_betweenx(rr,x_out0,x_out0+g_out,color=c,alpha=0.35,lw=0)
    ax.plot(x_out0+g_out,rr,color=c,lw=0.75)
    ax.plot(u,f(u),'o',color=c,ms=3,zorder=4)

ax.text(4.4,y_in0+h_in+0.15,r'same input fluctuation $\gamma\,\delta P$',fontsize=5,ha='right',va='bottom')
ax.text(-2.85,rmax*0.93,'rate fluctuation\n'+r'$\propto f^\prime(u)\,\gamma\,\delta P$',fontsize=5,ha='left',va='top')
ax.text(4.4,1.2,r'FF $\approx 1 + \dfrac{f^\prime(u)^2\,\gamma^2\sigma_P^2}{f(u)}$',fontsize=5.5,ha='right',va='bottom')
ax.text(4.4,0.4,r'> 1, largest where $f^\prime$ is steep',fontsize=5,ha='right',va='bottom')

ax.set_xlim([x_out0,4.6]); ax.set_ylim([y_in0,rmax+0.8])
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel(r'Input $u = \theta(k) + \gamma P + b$')
ax.set_ylabel('Rate $f(u)$')
sns.despine(ax=ax,top=True,right=True)
plt.tight_layout()
my_savefig(fig,figdir,'Schematic_sigmoid_TF_variability')
