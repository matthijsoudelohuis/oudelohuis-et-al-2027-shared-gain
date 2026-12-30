"""
Population geometry of an example grating session: 3D PCA of single-trial V1 responses,
showing the cone formed by population rate fluctuations around the orientation ring, colored by
orientation (Fig 5b) and by population rate, seen along the gain axis (Fig 5c), and one arm
of the cone (Fig 5f).
"""

#%% Import libs:
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
from scipy.stats import zscore
from scipy.optimize import curve_fit
from sklearn.decomposition import PCA

from sharedgain.utils.plot_lib import * #sns, matplotlib, cm, my_savefig, ax_3d_makeup, figure style
from sharedgain.figlib import save_legend_stats
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('06a_example_cone','out')

#%% Load an example session: 
data = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_1_exampleses' + '.npz'),allow_pickle=True)
sessions = data['sessions']

#%% 
ises = 0
ses = sessions[0]

idx_N = np.all((
                ses.celldata['roi_name']=='V1',
                ses.celldata['tuning_var']>0.025
                ),axis=0)
ori = ses.trialdata['Orientation']
oris = np.sort(pd.Series.unique(ses.trialdata['Orientation']))

ori_ind = [np.argwhere(np.array(ori) == iori)[:, 0] for iori in oris]

pal = sns.color_palette('husl', len(oris))
pal = np.tile(sns.color_palette('husl', 8), (2, 1))
minperc = 5
maxperc = 95
poprate = np.nanmean(zscore(ses.respmat, axis=1), axis=0)
sizes = (poprate- np.percentile(poprate, minperc)) / \
    (np.percentile(poprate, maxperc) -
        np.percentile(poprate, minperc))

plotgainaxis = True

fig = plt.figure(figsize=panel_figsize())
# fig,axes = plt.figure(1, len(areas), figsize=[len(areas)*3, 3])
# 
respmat_zsc = zscore(ses.respmat[idx_N, :], axis=1)
# construct PCA object with specified number of components
pca = PCA(n_components=3)
# fit pca to response matrix (n_samples by n_features)
Xp = pca.fit_transform(respmat_zsc.T).T
# dimensionality is now reduced from N by K to ncomp by K
ax = fig.add_subplot(111, projection='3d', proj_type='ortho') #orthographic: one scale bar holds everywhere

if plotgainaxis:
    # gain_weights        = np.array([np.corrcoef(poprate,respmat_zsc[n,:])[0,1] for n in range(respmat_zsc.shape[0])])
    # g = np.outer([0,10],gain_weights)
    g = np.outer(np.percentile(poprate,[0,100]),np.ones(np.sum(idx_N)))
    Xg = pca.transform(g).T

# plot orientation separately with diff colors
for t, t_type in enumerate(oris):
    # get all data points for this ori along first PC or projection pairs
    x = Xp[0, ori_ind[t]]
    y = Xp[1, ori_ind[t]]  # and the second
    z = Xp[2, ori_ind[t]]  # and the second
    # each trial is one dot
    clrs = pal[t]
    xpop = poprate[ori_ind[t]]
    xpop -= np.min(xpop)
    xpop /= np.max(xpop)
    xpop = 1 - xpop

    clrs = np.tile(xpop[:,np.newaxis],3) * np.tile(pal[t][np.newaxis,:],(len(ori_ind[t]),1))

    ax.scatter(x, y, z, c=clrs, s=np.clip(sizes[ori_ind[t]],0,None)*7+0.5, alpha=0.6, lw=0, rasterized=True)
    # ax.scatter(x, y, z, color=pal[t], s=sizes[ori_ind[t]]*6, alpha=0.4)

if plotgainaxis:
    ax.plot(Xg[0,:],Xg[1,:],Xg[2,:],color='k',linewidth=2)

ax.set_xlim(np.percentile(Xp[0,:],[1,99.5]))
ax.set_ylim(np.percentile(Xp[1,:],[1,99.5]))
ax.set_zlim(np.percentile(Xp[2,:],[1,99.5]))
lims = np.array([ax.get_xlim(),ax.get_ylim(),ax.get_zlim()]) #3 x 2

#equal scaling of the three PCs (box sides proportional to their data ranges), so one scale bar
#length holds for all three axes:
ax.set_box_aspect(np.ptp(lims,axis=1),zoom=1.1) #room for the orientation key
ax.view_init(elev=-18, azim=25, roll=25)
ax.set_axis_off() #no axis lines, labels, ticks, grid or panes

fig.set_layout_engine('none') #keep the axes position below when saving
ax.set_position([0.05,0.16,0.77,0.77])

#Scale bars of the three PCs, equal length. The projection is orthographic, so the bars can be drawn beside the data
#(lower right corner of the panel) with their direction and length as in the cone:
fig.canvas.draw()
def to_fig(p):
    """3D data coordinates to figure coordinates."""
    x,y,_   = proj3d.proj_transform(*p,ax.get_proj())
    return fig.transFigure.inverted().transform(ax.transData.transform((x,y)))
center      = lims.mean(axis=1)
barlen      = float('%.1g' % (0.25*np.min(np.ptp(lims,axis=1)))) #round length, about 25% of the shortest side
vecs        = [to_fig(center+barlen*np.eye(3)[i])-to_fig(center) for i in range(3)]
ends        = np.vstack((np.zeros((1,2)),vecs))
origin      = np.array([0.8,0.17])-(ends.min(axis=0)+ends.max(axis=0))/2     #bars centred in the lower right corner
for i,v in enumerate(vecs):
    fig.add_artist(plt.Line2D(*np.column_stack((origin,origin+v)),color='k',lw=1))
    fig.text(*(origin+v+0.045*v/np.linalg.norm(v)),'PC%d' % (i+1),fontsize=5,ha='center',va='center')
fig.text(0.8,origin[1]+ends[:,1].min()-0.03,'%g a.u.' % barlen,fontsize=5,ha='center',va='top')

for i,iori in enumerate(oris[:8]): #orientation key
    fig.text(0.96,0.95-0.055*i,('%.1f°' % iori).replace('.0',''),color=pal[i],fontsize=5,ha='right',va='top')
my_savefig(fig,figdir,'Example_Cone_3D_V1_%s' % ses.session_id)

#%% Same trials and same view, coloured by population rate, with the mean ring in each of 10 bins of the population rate:
nPopRateBins    = 10
cmap            = plt.get_cmap('magma')
oris180         = np.mod(ses.trialdata['Orientation'].to_numpy(),180)
uoris           = np.unique(oris180)
poprate         = np.nanmean(zscore(ses.respmat,axis=1),axis=0)
lo,hi           = np.percentile(poprate,[1,99])
c               = 0.92*(np.clip(poprate,lo,hi)-lo)/(hi-lo)

fig = plt.figure(figsize=panel_figsize())
ax  = fig.add_subplot(111,projection='3d')
ax.scatter(Xp[0],Xp[1],Xp[2],c=cmap(c),s=2,alpha=0.6,lw=0,rasterized=True)

#Bins of the population rate within each orientation, so that every ring has all orientations:
q   = np.empty(len(poprate),dtype=int)
for ori in uoris:
    idx     = np.where(oris180==ori)[0]
    q[idx]  = np.argsort(np.argsort(poprate[idx]))*nPopRateBins//len(idx)
for iq in range(nPopRateBins):
    m       = np.stack([Xp[:,(q==iq) & (oris180==ori)].mean(axis=1) for ori in uoris],axis=1)
    m       = np.concatenate((m,m[:,:1]),axis=1)
    ax.plot(*m,color='w',linewidth=1.75); ax.plot(*m,color=cmap(np.mean(c[q==iq])),linewidth=1)

ax.set_xlim(lims[0]); ax.set_ylim(lims[1]); ax.set_zlim(lims[2])
ax.set_box_aspect(np.ptp(lims,axis=1))
ax.view_init(elev=-18, azim=25, roll=25)
ax.set_axis_off()
plt.subplots_adjust(left=0,right=1,bottom=0,top=1)
cax = fig.add_axes([0.08,0.62,0.03,0.28])
cax.imshow(cmap(np.linspace(0.92,0,50))[:,None],aspect='auto')
cax.set_xticks([]); cax.set_yticks([0,49],['High','Low'],fontsize=5); cax.yaxis.tick_right(); cax.tick_params(length=0)
cax.set_title('P',fontsize=6,pad=2)
my_savefig(fig,figdir,'Example_Cone_3D_PopRate_%s' % ses.session_id)

#%% Top view: the same cone seen along the population-rate (gain) axis. The 3 PCs are projected on the plane orthogonal to
# the axis drawn in the 3D plot, which is the point (0,0); each ring is the mean response per orientation in one P bin.
axis        = Xg[:,1]-Xg[:,0]; axis = axis/np.linalg.norm(axis)
X0          = Xp-Xg[:,:1]
rings       = np.stack([np.stack([X0[:,(q==iq) & (oris180==ori)].mean(axis=1) for ori in uoris]) for iq in range(nPopRateBins)]) #bins x ori x PC
flat        = rings-(rings@axis)[...,None]*axis
plane       = np.linalg.svd(flat.reshape(-1,3),full_matrices=False)[2][:2]     #two orthogonal axes of the plane
xy          = rings@plane.T
clrs_q      = cmap(np.linspace(0,0.88,nPopRateBins))

fig,ax      = plt.subplots(figsize=panel_figsize())
for i in range(len(uoris)): ax.plot(*xy[:,i].T,color=pal[i],lw=0.5,alpha=0.6,zorder=1)     #path of each orientation with P
for iq in range(nPopRateBins):
    ax.plot(*np.concatenate((xy[iq],xy[iq,:1])).T,color=clrs_q[iq],lw=1,zorder=2)
ax.scatter(*xy[-1].T,s=8,color=pal[:len(uoris)],lw=0,zorder=3)
ax.plot(0,0,marker='+',color='k',ms=5,mew=1,zorder=4)
ax.set_aspect('equal'); ax.axis('off')
lim         = np.array([xy.reshape(-1,2).min(axis=0),xy.reshape(-1,2).max(axis=0)])
half        = 0.55*np.max(np.ptp(lim,axis=0)); mid = lim.mean(axis=0)
ax.set_xlim(mid[0]-half,mid[0]+half); ax.set_ylim(mid[1]-half,mid[1]+half)
fig.set_layout_engine('none')
ax.set_position([0.05,0.14,0.74,0.74])
bar         = float('%.1g' % (0.4*half))
ax.plot([mid[0]-half,mid[0]-half+bar],[mid[1]-half]*2,color='k',lw=1,clip_on=False)
ax.text(mid[0]-half,mid[1]-half*1.04,'%g a.u.' % bar,fontsize=5,ha='left',va='top')
cax         = fig.add_axes([0.83,0.55,0.03,0.33])
cax.imshow(clrs_q[::-1][:,None],aspect='auto')
cax.set_xticks([]); cax.set_yticks([-0.5,nPopRateBins-0.5],['100','0'],fontsize=5); cax.yaxis.tick_right(); cax.tick_params(length=0)
cax.set_title('P (pct.)',fontsize=5,pad=3)
my_savefig(fig,figdir,'Example_Cone_topview_%s' % ses.session_id)

#%% One arm of the cone (Fig 5f): all trials of one grating direction, projected on the population-rate axis (mean over
# neurons) and on the orientation axis (mean response to this direction, orthogonal to the population-rate axis). Responses
# (not z-scored) of neurons with gOSI > 0.5, as in 06c. The orientation axis comes from one half of the trials and is applied
# to the other half, and vice versa. Both projections are divided by their mean.
ex_dir      = 90
resp_arm    = ses.respmat[(ses.celldata['roi_name']=='V1') & (ses.celldata['gOSI']>0.5)]

def sat_func(x,a,b,c):
    """Saturating exponential (b>0)."""
    return c-a*np.exp(-b*x)
def fit_arm(x,y):
    """Linear and saturating fit, returned as functions."""
    p_lin       = np.polyfit(x,y,1)
    p_sat,_     = curve_fit(sat_func,x,y,p0=[np.ptp(y),1/np.ptp(x),y.max()],bounds=([0,1e-3,-np.inf],np.inf),maxfev=20000)
    return lambda q: np.polyval(p_lin,q),lambda q: sat_func(q,*p_sat)
def project_arm(direction):
    """Projections of all trials of one direction and the 10-fold cross-validated R2 of both fits."""
    R           = resp_arm[:,ses.trialdata['Orientation'].to_numpy()==direction].astype(float)
    rng         = np.random.default_rng(0)
    half        = rng.permutation(R.shape[1])%2
    x,y         = R.mean(axis=0),np.empty(R.shape[1])
    for h in range(2):
        w           = R[:,half!=h].mean(axis=1)
        w           = w-w.mean()                    #orthogonal to the population-rate axis
        y[half==h]  = w@R[:,half==h]/(w@w)
    x,y         = x/x.mean(),y/y.mean()
    cvfold,pred = rng.permutation(len(x))%10,np.empty((2,len(x)))
    for k in range(10):
        for i,fun in enumerate(fit_arm(x[cvfold!=k],y[cvfold!=k])): pred[i,cvfold==k] = fun(x[cvfold==k])
    return x,y,1-np.mean((y-pred)**2,axis=1)/np.var(y)
arms        = {d:project_arm(d) for d in oris}
r2_arm      = np.array([arms[d][2] for d in oris])          #directions x (linear, saturating)
x_arm,y_arm,(r2_lin,r2_sat) = arms[ex_dir]
print('One arm, %d trials: cross-validated R2 linear %.3f, saturating %.3f; saturating better in %d of %d directions' %
      (len(x_arm),r2_lin,r2_sat,np.sum(r2_arm[:,1]>r2_arm[:,0]),len(oris)))

fig,ax      = plt.subplots(figsize=panel_figsize())
ax.scatter(x_arm,y_arm,s=5,color=pal[list(oris).index(ex_dir)],alpha=0.6,lw=0)
xs          = np.linspace(x_arm.min(),x_arm.max(),200)
f_lin,f_sat = fit_arm(x_arm,y_arm)
ax.plot(xs,f_lin(xs),color='0.5',lw=1,ls='--',label='Linear')
ax.plot(xs,f_sat(xs),color='k',lw=1,label='Saturating')
ax.set_xlabel('Projection on P axis (norm.)'); ax.set_ylabel('Projection on %d° axis (norm.)' % ex_dir)
ax.set_xlim(0,None); ax.set_ylim(0,None)
ax.legend(frameon=False,loc='lower right',handlelength=1.5)
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'Example_Cone_arm_%s' % ses.session_id)

#%% Statistics for the figure legend:
save_legend_stats([('A1_example','n_neurons',np.sum(idx_N)),('A1_example','n_trials',ses.respmat.shape[1]),
                   ('A1_example','n_bins',nPopRateBins),('A1_example','arm_dir',ex_dir),('A1_example','arm_n_trials',len(x_arm)),
                   ('A1_example','arm_r2_lin',r2_lin),('A1_example','arm_r2_sat',r2_sat),('A1_example','arm_n_neurons',len(resp_arm)),
                   ('A1_example','arm_n_better',np.sum(r2_arm[:,1]>r2_arm[:,0])),('A1_example','arm_n_dirs',len(oris)),('A1_example','ev_3pcs',np.sum(pca.explained_variance_ratio_))],
                  os.path.join(figdir,'legend_stats.csv'))
