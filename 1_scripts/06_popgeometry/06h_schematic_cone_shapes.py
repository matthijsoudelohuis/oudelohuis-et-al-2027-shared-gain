"""
Schematic (Fig 5a): shape traced by the orientation ring when the population rate P increases, for three ways in which P
can act on single neurons. Linear TF (additive): the ring moves along the P axis at constant size (cylinder).
Multiplicative gain: ring size and position grow together (straight cone). Additive input through a saturating TF: the
ring grows less at high P (bullet). No data; model illustration only.
"""

#%% ###################################################
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('06h_schematic_cone_shapes','out')

#%% Ring size as a function of position along the P axis (both 0-1):
shapes  = {'Linear TF':lambda h: np.full_like(h,0.6),'Multipl.\ngain':lambda h: h,'Saturating\nTF':lambda h: np.tanh(2.2*h)/np.tanh(2.2)}
levels  = np.linspace(0.12,1,5)
phi     = np.linspace(0,2*np.pi,9)[:-1]
pal     = sns.color_palette('husl',8)
cmap    = plt.get_cmap('magma')
t       = np.linspace(0,2*np.pi,200)

fig,axes = plt.subplots(1,3,figsize=panel_figsize(),sharex=True,sharey=True)
for ax,(name,size) in zip(axes,shapes.items()):
    h       = np.linspace(0.02,1,100)
    for p,c in zip(phi,pal):                #path of each orientation as P increases
        ax.plot(size(h)*np.cos(p),2.6*h+0.22*size(h)*np.sin(p),color=c,lw=0.75)
    for l in levels:                        #ring at each level of P
        s       = size(np.array([l]))[0]
        ax.plot(s*np.cos(t),2.6*l+0.22*s*np.sin(t),color=cmap(0.85*l),lw=1)
    ax.set_title(name,fontsize=6); ax.axis('off')
    ax.set_xlim(-1.15,1.15); ax.set_ylim(-0.35,3)
axes[0].annotate('',xy=(-0.95,2.6),xytext=(-0.95,0.2),arrowprops=dict(arrowstyle='->',lw=0.75))
axes[0].text(-1.1,1.4,'Population rate P',rotation=90,ha='right',va='center',fontsize=6)
for ax,txt in zip(axes,('cylinder','cone','bullet')): ax.text(0,-0.35,txt,ha='center',va='top',fontsize=6)
plt.subplots_adjust(wspace=0.15,left=0.1,right=1,top=0.85,bottom=0.08)
my_savefig(fig,figdir,'Schematic_cone_shapes')
