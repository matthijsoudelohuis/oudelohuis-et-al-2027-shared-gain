"""
What is needed for the cone geometry (Fig S5a-d): PCA of single-trial V1 responses for untuned vs tuned neurons, weakly
vs strongly coupled neurons, trials with little vs much variation in population rate, and trials without locomotion.
Also cones of other animals (S5f) and of macaque V1 (Fig 7e), and of neurons with additive vs multiplicative modulation
(not in a figure). These panels are illustrations; the same conditions are quantified in all sessions in 06f/06g.
Groups that are compared have the same number of neurons and trials and share their axis limits.
"""

#%% Import libs:
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import zscore,rankdata
from sklearn.decomposition import PCA

from sharedgain.utils.plot_lib import * #sns, matplotlib, cm, my_savefig, figure style
from sharedgain.utils.params import params
from sharedgain.utils.gain_lib import fitAffine_GR_singleneuron_split
from sharedgain.figlib import save_legend_stats
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('06b_cone_requirements','out')
datadir     = pipeline_dir('00a_create_datasets','store')
legend_rows = []
rng         = np.random.default_rng(0)

#%% Functions:
def cone_projection(Z,poprate):
    """First 3 PCs of the trials, rotated within PC space so that the population-rate axis is vertical (a rotation
    leaves the geometry unchanged). Z: z-scored neurons x trials."""
    pca     = PCA(n_components=3,random_state=0)
    X       = pca.fit_transform(Z.T)
    g       = X.T@(poprate-poprate.mean())
    g       = g/np.linalg.norm(g)
    e       = np.eye(3)[np.argmin(np.abs(g))]
    a       = np.cross(g,e); a = a/np.linalg.norm(a)
    return X@np.stack([a,np.cross(g,a),g],axis=1),pca.explained_variance_ratio_.sum()

def plot_cones(clouds,filename,s=1.5,key=False):
    """key: orientation colour key. clouds: list of (title, X, orientation, limits group). Clouds of one group share their axis limits."""
    fig     = plt.figure(figsize=panel_figsize(len(clouds),1))
    for i,(title,X,ori,grp) in enumerate(clouds):
        ax      = fig.add_subplot(1,len(clouds),i+1,projection='3d')
        ori     = np.mod(ori,180); uoris = np.unique(ori)
        pal     = np.array(sns.color_palette('husl',len(uoris)))
        ax.scatter(*X.T,c=pal[np.searchsorted(uoris,ori)],s=s,alpha=0.75,lw=0,rasterized=True)
        ref     = np.concatenate([c[1] for c in clouds if c[3]==grp])
        lim     = np.percentile(ref,[0.5,99.5],axis=0)
        half    = np.max(np.ptp(lim,axis=0))/2; mid = lim.mean(axis=0)     #equal scaling of the three axes
        for setlim,m in zip((ax.set_xlim,ax.set_ylim,ax.set_zlim),mid): setlim(m-half,m+half)
        ax.set_box_aspect((1,1,1),zoom=1.45)
        ax.view_init(elev=15,azim=35)
        ax.set_axis_off()
        ax.set_title(title,fontsize=6,y=0.97)
        if key and i==0:
            for j in range(0,len(uoris),2): ax.text2D(0.02,0.36-0.045*j,'%d°' % uoris[j],color=pal[j],transform=ax.transAxes,fontsize=6)
    fig.subplots_adjust(left=0,right=1,bottom=0,top=0.92,wspace=0)
    my_savefig(fig,figdir,filename)

#%% Load an example session:
ses         = np.load(os.path.join(datadir,'dataset_A_1_exampleses.npz'),allow_pickle=True)['sessions'][0]
isV1        = ses.celldata['roi_name'].to_numpy()=='V1'
Z           = zscore(ses.respmat,axis=1)
poprate     = np.nanmean(Z[isV1],axis=0)
ori         = ses.trialdata['Orientation'].to_numpy()
pc          = ses.celldata['pop_coupling'].to_numpy()
gosi        = ses.celldata['gOSI'].to_numpy()
tuned       = isV1 & (ses.celldata['tuning_var'].to_numpy()>0.025)

def cone(idx_N,idx_T=None):
    """Projection of a subset of neurons and trials."""
    idx_T   = np.ones(len(poprate),dtype=bool) if idx_T is None else idx_T
    return cone_projection(Z[idx_N][:,idx_T],poprate[idx_T])[0],ori[idx_T]

#%% S5a: untuned vs tuned neurons (bottom and top tercile of gOSI)
lo,hi       = np.nanpercentile(gosi[isV1],[100/3,200/3])
groups      = [np.where(isV1 & (gosi>hi))[0],np.where(isV1 & (gosi<lo))[0]]
n           = min(len(g) for g in groups)
plot_cones([(t,*cone(rng.permutation(g)[:n]),0) for t,g in zip(('Tuned','Untuned'),groups)],'Cone_tuned_untuned',key=True)
legend_rows.append(('A1_example','n_tuning',n))

#%% S5b: strongly vs weakly coupled neurons (top and bottom quintile)
lo,hi       = np.nanpercentile(pc[isV1],[20,80])
groups      = [np.where(isV1 & (pc>hi))[0],np.where(isV1 & (pc<lo))[0]]
n           = min(len(g) for g in groups)
plot_cones([(t,*cone(rng.permutation(g)[:n]),0) for t,g in zip(('Coupled','Uncoupled'),groups)],'Cone_coupled_uncoupled')
legend_rows.append(('A1_example','n_coupling',n))

#%% S5c: outer vs central 50% of the trials of each stimulus, ranked by population rate (same number of trials)
rk          = np.empty(len(poprate))
for o in np.unique(ori):
    idx     = ori==o
    rk[idx] = (rankdata(poprate[idx],method='ordinal')-0.5)/idx.sum()
central     = np.abs(rk-0.5)<0.25
plot_cones([(t,*cone(tuned,T),0) for t,T in (('High P variance',~central),('Low P variance',central))],'Cone_high_low_Pvariance')
legend_rows += [('A1_example','n_tuned',tuned.sum()),('A1_example','n_trials_central',central.sum())]

#%% S5d: stationary trials
still       = np.asarray(ses.respmat_runspeed)<params['thr_still']
plot_cones([('Stationary trials',*cone(tuned,still),0)],'Cone_stationary')
legend_rows += [('A1_example','n_trials_still',still.sum()),('A1_example','thr_still',params['thr_still'])]

#%% S5f: other animals, largest session of each (S5e is made in 06g)
sessions    = np.load(os.path.join(datadir,'dataset_A_2_V1only.npz'),allow_pickle=True)['sessions']
largest     = {}
for s in sessions:
    if s.animal_id!=ses.animal_id and len(s.respmat)>len(largest.get(s.animal_id,s).respmat)-1: largest[s.animal_id] = s
others      = sorted(largest.values(),key=lambda s:-len(s.respmat))[:4]
clouds      = []
for i,s in enumerate(others):
    Zs      = zscore(s.respmat,axis=1)
    X,_     = cone_projection(Zs[s.celldata['tuning_var'].to_numpy()>0.025],Zs.mean(axis=0))
    clouds.append(('Mouse %d' % (i+2),X,s.trialdata['Orientation'].to_numpy(),i))
    legend_rows.append(('A2_animals','n_neurons_%d' % (i+2),np.sum(s.celldata['tuning_var']>0.025)))
plot_cones(clouds,'Cone_other_animals')

#%% Fig 7e: macaque V1, spiking data
mon         = np.load(os.path.join(datadir,'dataset_D_2_all.npz'),allow_pickle=True)['sessions'][0]
Zm          = zscore(mon.respmat,axis=1)
X,ev        = cone_projection(Zm,Zm.mean(axis=0))
plot_cones([('Macaque V1',X,mon.trialdata['Orientation'].to_numpy(),0)],'Cone_macaque_%s' % mon.session_id,key=True)
legend_rows += [('D_example','n_neurons',len(Zm)),('D_example','n_trials',Zm.shape[1])]

#%% Not in a figure: soloists, additive choristers and multiplicative choristers, same number of neurons
ses         = fitAffine_GR_singleneuron_split([ses],recompute_poprate=False)[0]
alpha,beta  = ses.celldata['aff_alpha_grsplit'].to_numpy(),ses.celldata['aff_beta_grsplit'].to_numpy()
ok          = isV1 & (gosi>np.nanmedian(gosi[isV1]))
top         = lambda x: x>np.nanpercentile(x[isV1],75)
groups      = [np.where(ok & (pc<np.nanpercentile(pc[isV1],25)))[0],np.where(ok & top(pc) & top(beta) & ~top(alpha))[0],
               np.where(ok & top(pc) & top(alpha) & ~top(beta))[0]]
n           = min(len(g) for g in groups)
print('Neurons per group before matching:',[len(g) for g in groups])
plot_cones([('%s (n=%d)' % (t,n),*cone(rng.permutation(g)[:n]),i) for i,(t,g) in
            enumerate(zip(('soloists','add. choristers','mult. choristers'),groups))],'Cone_Affine_Pops_%s' % ses.session_id)

#%% Save statistics for the figure legends:
save_legend_stats(legend_rows,os.path.join(figdir,'legend_stats.csv'))
