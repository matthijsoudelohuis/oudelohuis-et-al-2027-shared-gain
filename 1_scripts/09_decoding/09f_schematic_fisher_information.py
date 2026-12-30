"""
Schematics (Fig 8a-g): how the population rate P changes the information of single neurons and of a population about
orientation, in the model of the paper: input u = s(theta) + gamma*P + b, response r = f(u) with a sigmoid f, Poisson-like
noise (variance = mean). No data; model illustration only.

One neuron: Fisher information for a small orientation change is I = r'(theta)^2/Var(r), and r'(theta) = f'(u)*s'(theta), so
    I = s'(theta)^2 * f'(u)^2/f(u) .
P does not change the tuned input s, only the factor f'^2/f (information per unit of input slope), by moving u along the
TF. For a sigmoid with maximum rmax: f'^2/f = f*(1-f/rmax)^2, which is largest at f = rmax/3, below the steepest point
(rmax/2). Private input noise of variance s2 gives I = s'^2/(f/f'^2 + s2): smaller values, same optimum.
The noise law matters: with variance ~ mean^alpha, information rises with P only where 2f''/f' > alpha*f'/f. For a power law
u^p and alpha = 1 this needs p > 2; for a sigmoid and alpha = 2 it is never the case (no noise floor).

Population: Cov = D + Var(P) g g^T with D the private variances and g_i = f'_i*gamma_i the effect of P on each neuron, so
    I = r'^T Cov^-1 r' = I0 - Var(P)*(r'^T D^-1 g)^2/(1 + Var(P) g^T D^-1 g) .
r'_i = f'_i*s'_i changes sign between the two flanks of the tuning curve and g_i does not, so the overlap r'^T D^-1 g
averages out if coupling does not depend on preferred orientation: fluctuations of P then cost little information.
"""

#%% ###################################################
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.figlib import save_legend_stats
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('09f_schematic_fisher_information','out')
stats       = []        #tag, key, value for the figure legend

#%% Model
rmax        = 10                                                    #maximum response
kappa       = 2                                                     #width of the tuned input
P_lo,P_hi   = -1,1                                                  #low and high population rate (z-score)
f           = lambda u: rmax/(1+np.exp(-u))
fprime      = lambda u: f(u)*(1-f(u)/rmax)
eff         = lambda u: fprime(u)**2/f(u)                           #information per unit of (input slope)^2
s_in        = lambda d,A: A*np.exp(kappa*(np.cos(np.deg2rad(2*d))-1))               #tuned input, d = theta - pref (deg)
ds_in       = lambda d,A: -2*kappa*np.deg2rad(1)*np.sin(np.deg2rad(2*d))*s_in(d,A)  #its slope (per deg)

#Example neurons: baseline input b, tuned input amplitude A, input coupling gamma
neurons     = {'Chorister':         dict(b=-4.5,A=3.5,g=0.8),
               'Soloist':           dict(b=-4.5,A=3.5,g=0.1),
               'Saturating\nchorister': dict(b=-1.8,A=3.5,g=0.8),
               'Negatively\ncoupled':  dict(b=-3.7,A=3.5,g=-0.5)}
clrs_n      = dict(zip(neurons,['#D55E00','#7F7F7F','#CC79A7','#0072B2']))
clr_lo,clr_hi = '#9ECAE1','#08306B'                                 #low / high population rate
inp         = lambda d,P,n: s_in(d,n['A']) + n['g']*P + n['b']
info        = lambda d,P,n: ds_in(d,n['A'])**2*eff(inp(d,P,n))      #Fisher information (deg^-2)
d           = np.linspace(-90,90,361)

#Checks: formula versus numerical derivative of the tuning curve, and the optimum of f'^2/f
for n in neurons.values():
    h       = 1e-4
    num     = ((f(inp(d+h,1,n))-f(inp(d-h,1,n)))/(2*h))**2/f(inp(d,1,n))
    assert np.allclose(num,info(d,1,n),atol=1e-8)
uu          = np.linspace(-6,5,4001)
f_opt       = f(uu[np.argmax(eff(uu))])/rmax
assert abs(f_opt-1/3)<0.01
stats.append(('model','f_opt',f_opt))

#%% Panel: Fisher information from the slope of the tuning curve and the response noise
n           = neurons['Chorister']
r           = lambda x: f(inp(x,1,n))
step        = 12                                                    #orientation difference of each stimulus pair (deg)
flank       = d[np.argmax(info(d,1,n)*(d<0))]
pairs       = {'flank':(flank,'#D55E00'),'peak':(0,'#7F7F7F')}
fig,axes    = plt.subplots(2,2,figsize=panel_figsize(),width_ratios=[2.6,1],height_ratios=[1.5,1],sharex='col')
ax          = axes[0,0]
ax.fill_between(d,r(d)-np.sqrt(r(d)),r(d)+np.sqrt(r(d)),color='k',alpha=0.12,lw=0)
ax.plot(d,r(d),color='k',lw=1)
yy          = np.linspace(-1.5,7.3,300)
for name,(c0,c) in pairs.items():
    for x,ls in zip((c0-step/2,c0+step/2),('-','--')):
        ax.plot(x,r(x),'o',color=c,ms=2.5,mfc=c if ls=='-' else 'w',mew=0.75,zorder=4)
        axes[0,1].plot(norm.pdf(yy,r(x),np.sqrt(r(x)))+(0.62 if name=='flank' else 0),yy,color=c,lw=0.75,ls=ls)
    dp      = abs(r(c0+step/2)-r(c0-step/2))/np.sqrt((r(c0+step/2)+r(c0-step/2))/2)
    print('%s: d\' = %.2f' % (name,dp)); stats.append(('panel_a','dprime_'+name,dp))
axes[0,1].text(0.0,7.7,'peak',color=pairs['peak'][1],fontsize=5); axes[0,1].text(0.62,7.7,'flank',color=pairs['flank'][1],fontsize=5)
axes[0,1].set_ylim(-1.5,7.5); axes[0,1].axis('off'); axes[1,1].axis('off')
ax.set_ylim(-1.5,7.5); ax.set_yticks([]); ax.set_ylabel('Response r')
ax          = axes[1,0]
ax.fill_between(d,0,info(d,1,n),color='k',alpha=0.12,lw=0); ax.plot(d,info(d,1,n),color='k',lw=1)
for c0,c in pairs.values(): ax.plot(c0,info(c0,1,n),'o',color=c,ms=2.5,clip_on=False,zorder=4)
ax.set_xticks([-90,0,90]); ax.set_yticks([]); ax.set_ylim(0,None)
ax.set_xlabel(r'$\theta$ $-$ preferred (deg)'); ax.set_ylabel('Information')
axes[1,1].text(-0.05,0.55,r"$I=\dfrac{r'(\theta)^2}{\mathrm{Var}(r)}$",fontsize=6,transform=axes[1,1].transAxes,va='center')
sns.despine(fig=fig); plt.tight_layout(w_pad=0.3,h_pad=0.4)
my_savefig(fig,figdir,'Schematic_FI_definition')

#%% Panel: the same step in tuned input gives a larger step in response at high P
fig,ax      = plt.subplots(1,1,figsize=panel_figsize())
x           = np.linspace(-5.2,2.6,300); x0,y0 = x[0],-1.6
ax.plot(x,f(x),color='k',lw=1.25,zorder=3)
du,centre,g = 0.9,-2.1,1.3
steps       = {}
for P,c,lab in ((P_lo,clr_lo,'low P'),(P_hi,clr_hi,'high P')):
    u1,u2   = centre+g*P-du/2,centre+g*P+du/2
    for u in (u1,u2):
        ax.plot([u,u],[y0,f(u)],color=c,lw=0.6,ls=':'); ax.plot([x0,u],[f(u),f(u)],color=c,lw=0.6,ls=':')
    ax.plot([u1,u2],[y0,y0],color=c,lw=3,solid_capstyle='butt',clip_on=False)
    ax.plot([x0,x0],[f(u1),f(u2)],color=c,lw=3,solid_capstyle='butt',clip_on=False)
    ax.plot(uu[(uu>=u1)&(uu<=u2)],f(uu[(uu>=u1)&(uu<=u2)]),color=c,lw=2.5,zorder=4)
    ax.text(u1-0.1 if P==P_lo else u2+0.1,y0+0.15,lab,color=c if P==P_hi else '#4292C6',fontsize=5,ha='right' if P==P_lo else 'left',va='bottom')
    steps[P] = f(u2)-f(u1)
ax.annotate('',xy=(centre+g-0.55,-1.25),xytext=(centre-g+0.55,-1.25),arrowprops=dict(arrowstyle='->',lw=0.75,color='k',shrinkA=0,shrinkB=0))
ax.text(centre,-1.15,r'$\gamma\,\Delta P$',fontsize=6,ha='center',va='bottom')
ax.text(x0+0.3,9.6,r"$r'(\theta)=f'(u)\,s'(\theta)$",fontsize=6,va='top')
ax.text(x0+0.3,8.1,'same input step,\nlarger response step',fontsize=5,va='top')
ax.set_xlim(x0,x[-1]); ax.set_ylim(y0,10); ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel(r'Input $u=s(\theta)+\gamma P+b$',labelpad=4); ax.set_ylabel('Response r = f(u)',labelpad=4)
sns.despine(fig=fig); plt.tight_layout()
my_savefig(fig,figdir,'Schematic_FI_TFslope')
print('Response step high/low P: %.1f' % (steps[P_hi]/steps[P_lo])); stats.append(('panel_b','step_ratio',steps[P_hi]/steps[P_lo]))

#%% Panel (two panels wide): tuning curves and information at low and high P for four types of neuron
fig,axes    = plt.subplots(2,4,figsize=panel_figsize(2,1),sharex=True,sharey='row')
for ic,(name,n) in enumerate(neurons.items()):
    for P,c,lab in ((P_lo,clr_lo,'low P'),(P_hi,clr_hi,'high P')):
        axes[0,ic].plot(d,f(inp(d,P,n)),color=c,lw=1,label=lab)
        axes[1,ic].plot(d,info(d,P,n)*1e3,color=c,lw=1)
    Ilo,Ihi = info(d,P_lo,n),info(d,P_hi,n)
    axes[1,ic].fill_between(d,Ilo*1e3,Ihi*1e3,where=Ihi>=Ilo,color='#D55E00',alpha=0.3,lw=0)
    axes[1,ic].fill_between(d,Ilo*1e3,Ihi*1e3,where=Ihi<Ilo,color='#0072B2',alpha=0.3,lw=0)
    ratio   = Ihi.mean()/Ilo.mean()
    peaks   = [abs(d[np.argmax(I)]) for I in (Ilo,Ihi)]
    axes[0,ic].set_title(name,fontsize=6,color=clrs_n[name])
    axes[1,ic].text(0.5,1.0,r'$\times$%.1f' % ratio,transform=axes[1,ic].transAxes,fontsize=5,ha='center',va='top')
    axes[1,ic].set_xticks([-90,0,90])
    key     = name.replace('\n','_').replace(' ','_')
    stats += [('panel_c',key+'_ratio',ratio),('panel_c',key+'_peak_lo',peaks[0]),('panel_c',key+'_peak_hi',peaks[1])]
    print('%-22s total information high/low P %.2f, peak at %.0f -> %.0f deg' % (name.replace('\n',' '),ratio,*peaks))
axes[0,0].legend(loc='upper left',bbox_to_anchor=(-0.05,1.05),handlelength=0.8,borderpad=0)
axes[0,0].set_ylim(0,rmax); axes[1,0].set_ylim(0,1.22*axes[1,0].get_ylim()[1])
for ax in axes.flat: ax.set_yticks([])
axes[0,0].set_ylabel('Response'); axes[1,0].set_ylabel('Information')
fig.supxlabel(r'$\theta$ $-$ preferred orientation (deg)',fontsize=6,y=0.03)
sns.despine(fig=fig); plt.tight_layout(w_pad=0.5,h_pad=0.5)
my_savefig(fig,figdir,'Schematic_FI_neurontypes')

#%% Panel: information per unit of input slope along the TF, and where P moves each neuron
fig,ax      = plt.subplots(1,1,figsize=panel_figsize())
ax.plot(uu,f(uu)/rmax,color='0.7',lw=1); ax.text(1.5,0.9,'f(u)',color='0.6',fontsize=6,ha='right')
e           = eff(uu)/eff(uu).max()
ax.plot(uu,e,color='k',lw=1.25); ax.text(-1.2,1.04,r"$f'(u)^2/f(u)$",fontsize=6,ha='center',va='bottom')
u_opt       = uu[np.argmax(e)]
ax.plot([u_opt,u_opt],[0,1],color='k',lw=0.5,ls=':')
starts      = dict(zip(neurons,[-2.9,-4.6,0.5,-2.2]))               #input at low P (schematic)
for name,n in neurons.items():
    u1,u2   = starts[name],starts[name]+n['g']*(P_hi-P_lo)
    c       = clrs_n[name]
    off     = 0.09 if name.startswith('Neg') else 0                 #draw beside the curve where two arrows overlap
    seg     = np.linspace(u1,u2,50); y = eff(seg)/eff(uu).max()
    ax.plot(seg-off*3,y+off*0.5,color=c,lw=1.5,zorder=4)
    ax.annotate('',xy=(seg[-1]-off*3,y[-1]+off*0.5),xytext=(seg[-4]-off*3,y[-4]+off*0.5),arrowprops=dict(arrowstyle='-|>',color=c,lw=1,mutation_scale=6,shrinkA=0,shrinkB=0),zorder=5)
ax.text(-2.1,0.80,'chorister',color=clrs_n['Chorister'],fontsize=5,ha='right',va='center')
ax.text(-5.9,0.13,'soloist',color=clrs_n['Soloist'],fontsize=5)
ax.text(1.75,0.42,'saturating',color=clrs_n['Saturating\nchorister'],fontsize=5)
ax.text(-3.2,0.52,'negatively\ncoupled',color=clrs_n['Negatively\ncoupled'],fontsize=5,ha='right',va='center')
ax.set_xlim(-6,4.5); ax.set_ylim(0,1.2); ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel('Input u'); ax.set_ylabel('Information per input slope')
sns.despine(fig=fig); plt.tight_layout()
my_savefig(fig,figdir,'Schematic_FI_operatingpoint')

#%% Panel: responses of two neurons to two nearby stimuli while P varies
fig,axes    = plt.subplots(1,2,figsize=panel_figsize(),sharex=True,sharey=True)
n           = neurons['Chorister']; Ps = np.linspace(-1.5,1.5,50)
t           = np.linspace(0,2*np.pi,100); clrs_s = ['#E69F00','#6A3D9A']
for ax,(name,prefs) in zip(axes,{'Opposite flanks':(-22,22),'Same flank':(22,30)}.items()):
    for th,c in zip((-6,6),clrs_s):
        m   = np.array([f(inp(th-p,Ps,n)) for p in prefs])
        ax.plot(m[0],m[1],color=c,lw=1.25)
        ax.annotate('',xy=m[:,-1],xytext=m[:,-4],arrowprops=dict(arrowstyle='-|>',color=c,lw=1,mutation_scale=6,shrinkA=0,shrinkB=0))
        for P in (-1,0,1):                                          #private noise, 0.5 s.d. for clarity
            mu = np.array([f(inp(th-p,P,n)) for p in prefs])
            ax.fill(mu[0]+0.5*np.sqrt(mu[0])*np.cos(t),mu[1]+0.5*np.sqrt(mu[1])*np.sin(t),color=c,alpha=0.22,lw=0)
    ax.set_title(name,fontsize=6); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal'); ax.set_xlabel('Response i')
    ax.set_xlim(0,4); ax.set_ylim(0,4)
axes[0].set_ylabel('Response j')
axes[0].text(2.7,2.05,r'$\theta_1$',color=clrs_s[0],fontsize=6,va='top'); axes[0].text(1.5,3.9,r'$\theta_2$',color=clrs_s[1],fontsize=6,va='top')
axes[1].text(3.95,0.1,'arrows: P',fontsize=5,ha='right',va='bottom')
sns.despine(fig=fig); plt.tight_layout(w_pad=0.5)
my_savefig(fig,figdir,'Schematic_FI_pairgeometry')

#%% Simulated populations: heterogeneous coupling and operating point, evenly spread preferred orientations
rng         = np.random.default_rng(0)
npop,N      = 100,300
sd_P        = 0.5                                                   #fluctuation of P around each level
Pl          = np.linspace(-1.5,1.5,13)
groups      = {'chorister':(0.6,2),'soloist':(-0.2,0.2),'negatively coupled':(-2,-0.2)}
I           = {key:np.zeros((npop,len(Pl))) for key in ('fixed','correlated','shuffled')}
I_group     = {key:np.full((npop,len(Pl)),np.nan) for key in groups}
for ip in range(npop):
    pref    = rng.uniform(-90,90,N); g = rng.normal(0.4,0.4,N); b = rng.normal(-4,1,N)
    for iP,P in enumerate(Pl):
        u       = s_in(-pref,3.5)+g*P+b                             #stimulus at 0 deg
        D,fp    = f(u),fprime(u)
        rp,gp   = fp*ds_in(-pref,3.5),fp*g                          #signal and shared-noise direction
        single  = rp**2/D
        I['fixed'][ip,iP]       = single.sum()
        I['correlated'][ip,iP]  = single.sum()-sd_P**2*np.sum(rp*gp/D)**2/(1+sd_P**2*np.sum(gp**2/D))    #closed form, see top
        I['shuffled'][ip,iP]    = np.sum(rp**2/(D+sd_P**2*gp**2))   #same variances, no correlations
        for key,(lo,hi) in groups.items():
            I_group[key][ip,iP] = single[(g>lo)&(g<hi)].mean()
full        = rp@np.linalg.solve(np.diag(D)+sd_P**2*np.outer(gp,gp),rp)     #check the closed form with the full covariance (last case)
assert np.isclose(full,I['correlated'][-1,-1])
m           = {key:val.mean(0) for key,val in I.items()}
boost       = m['fixed'][-1]/m['fixed'][0]
for key in I: stats.append(('panel_g','boost_'+key,m[key][-1]/m[key][0]))
for key in ('correlated','shuffled'): stats.append(('panel_g','loss_'+key,np.mean(1-m[key]/m['fixed'])))
print({key:(np.round(m[key][-1]/m[key][0],2),np.round(np.mean(1-m[key]/m['fixed']),3)) for key in I})
stats += [('panel_g','N',N),('panel_g','npop',npop),('panel_g','sd_P',sd_P)]

#%% Panel: information per neuron versus P, by coupling
fig,ax      = plt.subplots(1,1,figsize=panel_figsize())
i0          = len(Pl)//2
for key,c in zip(groups,[clrs_n[k] for k in ('Chorister','Soloist','Negatively\ncoupled')]):
    y       = I_group[key].mean(0); y = y/y[i0]
    ax.plot(Pl,y,color=c,lw=1.25)
    stats.append(('panel_f','boost_'+key.replace(' ','_'),y[-1]/y[0])); print('%s: high/low %.2f' % (key,y[-1]/y[0]))
    ax.text(0.03,{'chorister':0.98,'soloist':0.90,'negatively coupled':0.82}[key],key,color=c,fontsize=5,transform=ax.transAxes,va='top')
ax.axhline(1,color='0.8',lw=0.5,zorder=0); ax.set_ylim(0,1.6); ax.set_xticks([-1,0,1])
ax.set_xlabel('Population rate (z-score)'); ax.set_ylabel('Information per neuron\n(relative to P = 0)')
sns.despine(fig=fig); plt.tight_layout()
my_savefig(fig,figdir,'Schematic_FI_coupling')

#%% Panel: population information versus P, with and without fluctuations of P and noise correlations
fig,ax      = plt.subplots(1,1,figsize=panel_figsize())
for key,c,ls,lab in (('fixed','k','-','private noise only'),('correlated','#D55E00','--','+ fluctuations of P'),('shuffled','#7F7F7F','-','+ fluctuations of P, shuffled')):
    ax.plot(Pl,m[key]/m['fixed'][i0],color=c,ls=ls,lw=1.25,label=lab)
ax.legend(loc='upper left',handlelength=1.6,borderpad=0); ax.axhline(1,color='k',lw=0.5,ls=':',zorder=0); ax.set_ylim(0.7,1.3); ax.set_yticks([0.8,1,1.2]); ax.set_xticks([-1,0,1])
ax.set_xlabel('Mean population rate (z-score)'); ax.set_ylabel('Population information\n(relative to P = 0)')
sns.despine(fig=fig); plt.tight_layout()
my_savefig(fig,figdir,'Schematic_FI_population')

#%% Statistics for the legend
save_legend_stats(stats,os.path.join(figdir,'legend_stats.csv'))
