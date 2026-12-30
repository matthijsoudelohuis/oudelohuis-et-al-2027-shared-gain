"""
Shared variability between areas is mostly population rate P (panels of Fig 6, S6, 7g-i and S7l; computed in 07i). Example session:
P of V1, PM and AL (6a), coupling to the own vs the other area (6c), cones per area (6f). All sessions: correlation of P
between areas (6b), covariance left after removing P or behaviour (6d), ring size vs P of the other area (6g), correlation of
the canonical dimensions with P (6h), canonical correlations per coupling quintile (6i), the first one also without P (6j),
canonical correlations of all neurons with and without P (S6a), prediction of the per-stimulus covariance (S6b), convexity at
matched coupling (S6d), coupling in epochs with low and high correlation of P (S6e). Macaque V1-V2: cones (7g), ring size vs
P of the other area (7h), canonical correlations (7i), correlation of P and covariance left (S7l). The session is the unit
of all statistics.
"""

#%% ###################################################
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon,zscore
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import proj3d

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.figlib import save_legend_stats
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('07j_ana_interarea_poprate','out')
resultdir   = pipeline_dir('07i_run_interarea_poprate','store') #output of 07i_run_interarea_poprate.py

#%% Parameters and data:
example     = 'LPE12223_2024_06_10'
legend_rows = []            #(tag, key, value) for the figure legends
areas       = ['V1','PM','AL']
clr         = dict(zip(areas,get_clr_areas(areas)))
example_B   = '106r002p70'  #macaque
areas_B     = ('V1','V2')
clr['V2']   = '#0072B2'
clr_data,clr_noP,clr_shuf = 'k','#D55E00','0.6'

def load(tag):
    files   = sorted(glob.glob(os.path.join(resultdir,'interarea_%s_*.npz' % tag)))
    if not files:
        raise FileNotFoundError('No output for %s in %s: run 07i_run_interarea_poprate.py first' % (tag,resultdir))
    return [dict(np.load(f)) for f in files]
data        = {tag:load(tag) for tag in ('A3','B')}
get         = lambda tag,key: np.array([x[key] for x in data[tag]],dtype=float)      #sessions x ...
A           = data['A3']
nSes        = len(A)
areapairs,pred_names,cov_names = [[str(s) for s in A[0][k]] for k in ('areapairs','pred_names','cov_names')]

#%% Functions:
def signed_rank(x,y=None):
    x       = np.asarray(x) if y is None else np.asarray(x)-np.asarray(y)
    return wilcoxon(x[np.isfinite(x)])[1]

def leg(tag,key,value): legend_rows.append((tag,key,value))

def leg_dist(tag,key,x):
    x       = np.asarray(x)[np.isfinite(x)]
    for k,v in (('median',np.median(x)),('q1',np.percentile(x,25)),('q3',np.percentile(x,75)),('min',x.min()),('max',x.max()),('n',len(x))):
        leg(tag,'%s_%s' % (key,k),v)

def leg_test(tag,key,x,y=None):
    """p value and the number of sessions with x > y."""
    d       = np.asarray(x)-(0 if y is None else np.asarray(y))
    d       = d[np.isfinite(d)]
    leg(tag,key+'_p',signed_rank(d)); leg(tag,key+'_ngreater',np.sum(d>0)); leg(tag,key+'_ntest',len(d))

def strip(ax,vals,colors,labels,lines=True,rotate=True):
    """One dot per session, black line at the median."""
    vals    = np.array(vals,dtype=float)                #groups x sessions
    if lines: ax.plot(np.arange(len(vals)),vals,color='0.8',lw=0.5,zorder=1)
    for i,v in enumerate(vals):
        ax.scatter(np.full(len(v),i),v,s=6,color=colors[i],lw=0,zorder=2)
        ax.plot([i-0.3,i+0.3],[np.nanmedian(v)]*2,color='k',lw=1.2,zorder=4)
    ax.set_xlim(-0.5,len(vals)-0.5)
    sns.despine(ax=ax,top=True,right=True,offset=3)
    ax.set_xticks(range(len(vals)),labels)
    if rotate: plt.setp(ax.get_xticklabels(),rotation=45,ha='right',rotation_mode='anchor',fontsize=5)

def lines_sem(ax,x,Y,color,label=None,ls='-',single=True):
    """Mean +- s.e.m. over sessions (rows of Y), with one thin line per session."""
    Y       = Y[np.all(np.isfinite(Y),axis=1)]
    if single: ax.plot(x,Y.T,color=color,lw=0.4,alpha=0.25,zorder=1)
    ax.errorbar(x,Y.mean(axis=0),Y.std(axis=0,ddof=1)/np.sqrt(len(Y)),color=color,lw=1,ls=ls,marker='o',ms=2.5,elinewidth=0.75,label=label,zorder=3)

#%% Data description for the legends:
for tag in data:
    ntr     = get(tag,'n_trials')
    animals = set(str(x['session_id'])[:3] if tag=='B' else str(x['animal_id']) for x in data[tag])     #B: animal_id is the session; monkeys 105, 106, 107
    for k,v in (('n_sessions',len(data[tag])),('n_animals',len(animals)),('n1',get(tag,'n1').sum()),('n2',get(tag,'n2').sum()),
                ('n1_min',get(tag,'n1').min()),('n1_max',get(tag,'n1').max()),('n2_min',get(tag,'n2').min()),('n2_max',get(tag,'n2').max()),
                ('n_trials_min',ntr.min()),('n_trials_max',ntr.max()),('n_stim',get(tag,'n_stim')[0])):
        leg(tag,k,v)

#%% Example session, Fig 6a: P of each area in 100 trials (window with the largest variance of P)
ses         = [s for s in np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_3_all.npz'),allow_pickle=True)['sessions']
               if s.session_id==example][0]
roi         = ses.celldata['roi_name'].to_numpy()
Z           = zscore(ses.respmat,axis=1)
Pex         = np.stack([zscore(Z[roi==a].mean(axis=0)) for a in areas])
ntr_show,nskip = 100,100
wv          = [np.sum(np.var(Pex[:,s:s+ntr_show],axis=1)) for s in range(nskip,Pex.shape[1]-ntr_show+1)]
t0          = nskip+int(np.argmax(wv))
excerpt     = Pex[:,t0:t0+ntr_show]
step        = 1.05*np.max(np.ptp(excerpt,axis=1))
fig,ax      = plt.subplots(figsize=panel_figsize())
for i,a in enumerate(areas):
    y       = excerpt[i]-excerpt[i].min()-i*step
    ax.plot(np.arange(ntr_show),y,color=clr[a],lw=0.75)
    ax.text(-4,y.mean(),a,color=clr[a],ha='right',va='center',fontsize=6)
yb          = -(len(areas)-1)*step-0.12*step
xb          = ntr_show+7            #right of the traces
ax.plot([xb-20,xb,xb],[yb,yb,yb+2],color='k',lw=1,clip_on=False)
ax.text(xb-10,yb-0.08*step,'20 trials',ha='center',va='top',fontsize=5)
ax.text(xb+2,yb+1,'2 s.d.',ha='left',va='center',fontsize=5)
ax.set_xlim(-14,ntr_show+22); ax.set_ylim(yb-0.3*step,None); ax.axis('off')
my_savefig(fig,figdir,'Poprate_excerpt_V1PMAL')
Pres        = Pex.copy()
ori         = ses.trialdata['Orientation'].to_numpy()
for o in np.unique(ori): Pres[:,ori==o] -= Pres[:,ori==o].mean(axis=1,keepdims=True)
for i,j in ((0,1),(0,2),(1,2)): leg('A3_example','P_r_%s_%s' % (areas[i],areas[j]),np.corrcoef(Pres[i],Pres[j])[0,1])

#%% Fig 6b: correlation of P between V1 and PM
fig,ax      = plt.subplots(figsize=panel_figsize())
strip(ax,[get('A3','P_raw'),get('A3','P_corr'),get('A3','P_beh')],['k','#0072B2','#E69F00'],['All','− stimulus','− stimulus\n& behaviour'])
ax.set_ylim(0,1); ax.set_ylabel('Correlation of P, V1–PM')
my_savefig(fig,figdir,'Poprate_corr_V1PM')
for k in ('P_raw','P_corr','P_beh','P_diff'): leg_dist('A3',k,get('A3',k)); leg_test('A3',k,get('A3',k))
for k in ('P_V1_AL','P_PM_AL','P_V1_RSP','P_PM_RSP'): leg_dist('A3',k,get('A3',k))

#%% Fig 6c: coupling to P of the own and of the other area, example session (all sessions in the legend)
x           = [x for x in A if str(x['session_id'])==example][0]
fig,ax      = plt.subplots(figsize=panel_figsize())
for j,(a,o) in enumerate((('V1','PM'),('PM','V1'))):
    ax.scatter(x['coup_own%d' % (j+1)],x['coup_other%d' % (j+1)],s=2,color=clr[a],alpha=0.5,lw=0,rasterized=True)
    ax.text(0.05,0.97-0.09*j,'%s neurons, r = %.2f' % (a,x['c_own_other'][j]),color=clr[a],transform=ax.transAxes,fontsize=5,va='top')
lim         = [min(x[k].min() for k in ('coup_own1','coup_own2','coup_other1','coup_other2')),max(x[k].max() for k in ('coup_own1','coup_own2','coup_other1','coup_other2'))]
ax.plot(lim,lim,color='grey',lw=0.75,ls='--',zorder=0)
ax.set_xlabel('Coupling to own area'); ax.set_ylabel('Coupling to other area')
sns.despine(ax=ax,top=True,right=True,offset=3)
my_savefig(fig,figdir,'Coupling_own_vs_other')
co,cr       = get('A3','c_own_other'),get('A3','c_own_own')
leg('A3_example','n_V1',int(x['n1'])); leg('A3_example','n_PM',int(x['n2']))
for j,a in enumerate(('V1','PM')):
    leg('A3_example','c_own_other_'+a,x['c_own_other'][j])
    leg_dist('A3','c_own_other_'+a,co[:,j]); leg_dist('A3','c_own_own_'+a,cr[:,j])

#%% Fig S6b: prediction of the per-stimulus noise covariance. A fitted TF can exceed the free slope on held-out
# trials, because the free slope has more parameters.
tfp         = get('A3','tf_pred')               #sessions x area pairs x predictions x (all, within pairs)
main_tf     = 'Sigmoid'                         #as in 05d
clrs_nl     = ['#0072B2','#56B4E9','#E69F00','#CC79A7','#7F7F7F','#D55E00']     #as in 05d
fams        = pred_names[:-2]
fig,axes    = plt.subplots(1,2,figsize=panel_figsize(2,1),sharey=True)
for iw,(ax,t) in enumerate(zip(axes,('All pairs × stimuli','Within pairs, across stimuli'))):
    for q in range(len(areapairs)):
        for im,m in enumerate(fams):
            v       = tfp[:,q,im,iw]
            ax.errorbar(q+(im-2.5)*0.12,np.median(v),np.abs(np.percentile(v,[25,75])-np.median(v))[:,None],color=clrs_nl[im],marker='o',ms=2.5,lw=0.75,
                        label=m.replace(' (p=2)','') if q==0 else None)
        ax.plot([q-0.4,q+0.4],[np.median(tfp[:,q,-1,iw])]*2,color='k',lw=1,label='Ceiling' if q==0 else None)
        ax.plot([q-0.4,q+0.4],[np.median(tfp[:,q,-2,iw])]*2,color='k',lw=0.75,ls=':',label='Free slope on P' if q==0 else None)
    ax.axhline(0,color='grey',ls=':',lw=0.5)
    ax.set_title(t,fontsize=6)
    sns.despine(ax=ax,top=True,right=True,offset=3)
    ax.set_xticks(range(len(areapairs)),[a.replace('-','–') for a in areapairs])
axes[0].set_ylabel('Prediction of covariance\n(r, held-out)')
axes[1].legend(frameon=False,fontsize=5,loc='upper left',bbox_to_anchor=(1,1.05),handlelength=1)
my_savefig(fig,figdir,'Covariance_prediction_TFs')
for q,pair in enumerate(areapairs):
    for im,m in enumerate(pred_names):
        for iw,w in enumerate(('all','within')): leg_dist('A3','pred_%s_%s_%s' % (pair,m.split(' (')[0].replace(' ',''),w),tfp[:,q,im,iw])
    for iw,w in enumerate(('all','within')):
        i,l         = pred_names.index(main_tf),pred_names.index('Linear')
        leg_test('A3','pred_%s_TF_vs_linear_%s' % (pair,w),tfp[:,q,i,iw],tfp[:,q,l,iw])
        leg_dist('A3','pred_%s_fracceil_%s' % (pair,w),tfp[:,q,i,iw]/tfp[:,q,-1,iw])

#%% Fig 6f: cones of V1, PM and AL, example session. First 3 PCs, rotated so that the population-rate axis is vertical (as in 06b)
def cone_projection(Z,P):
    """Projection of the trials, and the directions of PC1-3 (rows) in the rotated space."""
    X       = PCA(n_components=3,random_state=0).fit_transform(Z.T)
    g       = X.T@(P-P.mean()); g = g/np.linalg.norm(g)
    e       = np.eye(3)[np.argmin(np.abs(g))]
    a       = np.cross(g,e); a = a/np.linalg.norm(a)
    rot     = np.stack([a,np.cross(g,a),g],axis=1)
    return X@rot,rot
def plot_cones(Z,P,ori,sel,filename,s=1.5):
    """One cone per area. Z: z-scored neurons x trials, P: areas x trials, sel: {area: neurons}."""
    dx      = 0.9/len(sel)
    ori180  = np.mod(ori,180); uoris = np.unique(ori180)
    pal     = np.array(sns.color_palette('husl',len(uoris)))
    fig     = plt.figure(figsize=panel_figsize(2,1))
    fig.set_layout_engine('none')
    for i,a in enumerate(sel):
        X,pcdir = cone_projection(Z[sel[a]],P[i])
        ax      = fig.add_axes([dx*i,0.17,dx,0.76],projection='3d',proj_type='ortho')
        ax.scatter(*X.T,c=pal[np.searchsorted(uoris,ori180)],s=s,alpha=0.75,lw=0,rasterized=True,clip_on=False)
        lim     = np.percentile(X,[0.5,99.5],axis=0)
        half    = np.max(np.ptp(lim,axis=0))/2; mid = lim.mean(axis=0)     #equal scaling of the three axes
        for setlim,m in zip((ax.set_xlim,ax.set_ylim,ax.set_zlim),mid): setlim(m-half,m+half)
        ax.set_box_aspect((1,1,1),zoom=1.45)
        ax.view_init(elev=15,azim=35); ax.set_axis_off()
        #Scale bars of the three PCs below the cloud, equal length, with their direction as in the cone (orthographic, as in 06a):
        fig.canvas.draw()
        def to_fig(p): return fig.transFigure.inverted().transform(ax.transData.transform(proj3d.proj_transform(*p,ax.get_proj())[:2]))
        barlen  = float('%.1g' % (0.35*half))
        vecs    = np.array([to_fig(mid+barlen*v)-to_fig(mid) for v in pcdir])
        #The sign of a PC is arbitrary: take the signs with the largest angles between the bars, so that the labels do not overlap
        ang     = lambda w: np.sort(np.angle((w*[2,1])@[1,1j]))         #the figure is twice as wide as high
        gap     = lambda w: np.min(np.diff(np.append(ang(w),ang(w)[0]+2*np.pi)))
        vecs    = max((vecs*np.array(sg)[:,None] for sg in ((1,1,1),(1,1,-1),(1,-1,1),(-1,1,1))),key=gap)
        ends    = np.vstack((np.zeros(2),vecs))
        origin  = np.array([dx*(i+0.5)-0.03,0.13])-(ends.min(axis=0)+ends.max(axis=0))/2
        for j,v in enumerate(vecs):
            fig.add_artist(plt.Line2D(*np.column_stack((origin,origin+v)),color='k',lw=0.75))
            u       = v*np.array([2,1]); u = u/np.linalg.norm(u)*0.04
            fig.text(*(origin+v+u*np.array([0.6,1])),'PC%d' % (j+1),fontsize=5,ha='left' if u[0]>0.01 else 'right' if u[0]<-0.01 else 'center',va='center')
        fig.text(dx*(i+0.5)+0.10,0.13,'%g a.u.' % barlen,fontsize=5,ha='center',va='center')
        fig.text(dx*(i+0.5),0.97,a,color=clr[a],ha='center',va='top',fontsize=6)
    for i,o in enumerate(uoris): fig.text(0.99,0.85-0.07*i,('%.1f°' % o).replace('.0',''),color=pal[i],fontsize=5,ha='right',va='top')
    my_savefig(fig,figdir,filename)
tuned       = ses.celldata['tuning_var'].to_numpy()>0.025
sel         = {a:(roi==a) & tuned for a in areas}
plot_cones(Z,Pex,ori,sel,'Cones_V1PMAL')
leg('A3_example','n_trials',len(ori))
for a in areas: leg('A3_example','n_tuned_'+a,sel[a].sum())

#%% Fig 7g: cones of macaque V1 and V2, example session (all units, as in 06b)
sesB        = [s for s in np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_B_2_all.npz'),allow_pickle=True)['sessions']
               if s.session_id==example_B][0]
roiB        = sesB.celldata['roi_name'].to_numpy()
ZB          = zscore(sesB.respmat,axis=1)
selB        = {a:roiB==a for a in areas_B}
plot_cones(ZB,np.stack([ZB[selB[a]].mean(axis=0) for a in areas_B]),sesB.trialdata['Orientation'].to_numpy(),selB,'Cones_V1V2_macaque')
leg('B_example','n_trials',ZB.shape[1])
for a in areas_B: leg('B_example','n_'+a,selB[a].sum())

#%% Fig 6g (mouse) and Fig 7h (macaque): ring size vs P of the other area
def plot_ring(tag,pair,filename):
    fig,ax  = plt.subplots(figsize=panel_figsize())
    for a,o in (pair,pair[::-1]):
        rg,px   = get(tag,'ring_'+a),get(tag,'ringP_'+a)
        n       = len(rg)
        for i in range(n): ax.plot(px[i],rg[i],color=clr[a],lw=0.4,alpha=0.3)
        sem     = lambda y: y.std(axis=0,ddof=1)/np.sqrt(n)
        ax.errorbar(px.mean(axis=0),rg.mean(axis=0),yerr=sem(rg),xerr=sem(px),color=clr[a],lw=1,marker='o',ms=2.5,elinewidth=0.75,label='%s ring, P of %s' % (a,o))
        ratio   = rg[:,-1]/rg[:,0]
        leg_dist(tag,'ring_'+a,ratio); leg_test(tag,'ring_'+a,rg[:,-1],rg[:,0])
    leg(tag,'n_Pbins',rg.shape[1])
    ax.set_xlabel('P of the other area (z-score)'); ax.set_ylabel('Ring size (norm.)'); ax.set_ylim(0,None)
    ax.legend(frameon=False,loc='upper left',fontsize=5,handlelength=1.2)
    sns.despine(fig=fig,top=True,right=True,offset=3)
    my_savefig(fig,figdir,filename)
plot_ring('A3',('V1','PM'),'RingSize_vs_other_poprate')
plot_ring('B',areas_B,'RingSize_vs_other_poprate_macaque')
rAL         = get('A3','ring_AL'); leg_dist('A3','ring_AL',rAL[:,-1]/rAL[:,0])

#%% Fig S6a (mouse) and Fig 7i (macaque): canonical correlations with and without P
def plot_cca(tag,ylabel,filename):
    fig,ax  = plt.subplots(figsize=panel_figsize())
    dims    = np.arange(1,get(tag,'cca').shape[1]+1)
    for key,c,l in (('cca',clr_data,'Data'),('cca_noP',clr_noP,'P removed'),('cca_shuf',clr_shuf,'Trials shuffled')):
        lines_sem(ax,dims,get(tag,key),c,l,single=key!='cca_shuf')
    ax.set_xticks(dims); ax.set_ylim(-0.05,1); ax.set_xlabel('Canonical dimension'); ax.set_ylabel(ylabel)
    ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,0.05),fontsize=5,handlelength=1.2,labelspacing=0.2)
    sns.despine(fig=fig,top=True,right=True,offset=3)
    my_savefig(fig,figdir,filename)
    for d in dims:
        for key in ('cca','cca_noP','cca_shuf','cca_rP'): leg_dist(tag,'%s_%d' % (key,d),get(tag,key)[:,d-1])
        if tag=='A3': leg_test(tag,'cca_drop_%d' % d,get(tag,'cca')[:,d-1],get(tag,'cca_noP')[:,d-1])
    leg(tag,'n_cca_min',get(tag,'n_cca').min()); leg(tag,'n_cca1_max',get(tag,'n_cca')[:,0].max()); leg(tag,'n_cca2_max',get(tag,'n_cca')[:,1].max()); leg(tag,'n_cca2_min',get(tag,'n_cca')[:,1].min())
plot_cca('A3','Canonical corr. V1–PM','CCA_dims_V1PM')
plot_cca('B','Canonical corr. V1–V2','CCA_dims_macaque')

#%% Fig 6i: canonical correlations per coupling quintile
qd          = get('A3','q_all')                 #sessions x quintiles x dimensions
qd          = qd[np.all(np.isfinite(qd),axis=(1,2))]
dims        = np.arange(1,qd.shape[2]+1)
clrs_q      = plt.get_cmap('viridis_r')(np.linspace(0.08,1,5))
fig,ax      = plt.subplots(figsize=panel_figsize())
for q in range(5):
    ax.errorbar(dims,qd[:,q].mean(axis=0),qd[:,q].std(axis=0,ddof=1)/np.sqrt(len(qd)),color=clrs_q[q],lw=1,marker='o',ms=2.5,elinewidth=0.75)
    ax.text(0.98,0.70+0.065*q,('Q%d' % (q+1))+{0:' (low)',4:' (high)'}.get(q,''),color=clrs_q[q],transform=ax.transAxes,fontsize=5,ha='right',va='bottom')
ax.text(0.98,1.03,'Coupling quintile',transform=ax.transAxes,fontsize=5,ha='right',va='bottom')
ax.axhline(0,color='grey',ls=':',lw=0.5)
ax.set_xticks(dims); ax.set_ylim(-0.05,1); ax.set_xlabel('Canonical dimension'); ax.set_ylabel('Canonical corr. V1–PM\n(held-out trials)')
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'CCA_dims_vs_coupling')
for d in dims:
    for q in range(5): leg_dist('A3','qdim_%d_%d' % (d,q+1),qd[:,q,d-1])
    leg_test('A3','qdim_%d' % d,qd[:,4,d-1],qd[:,0,d-1])

#%% Fig 6j: first canonical correlation per coupling quintile, with and without P (rate-matched quintiles: in the legend)
fig,ax      = plt.subplots(figsize=panel_figsize())
qs          = {'q_all':get('A3','q_all')[:,:,0],'q_noP':get('A3','q_noP'),'q_match':get('A3','q_match')}
for key,c,l in (('q_all','k','Data'),('q_noP',clr_noP,'P removed')): lines_sem(ax,range(5),qs[key],c,l)
ax.set_xticks(range(5),['Low','','Mid','','High']); ax.set_ylim(-0.05,1)
ax.set_xlabel('Population coupling (quintile)'); ax.set_ylabel('First canonical corr. V1–PM')
ax.legend(frameon=False,loc='upper left',fontsize=5,handlelength=1.2)
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'CCA1_vs_coupling_noP')
for key,q in qs.items():
    for i in range(5): leg_dist('A3','%s_%d' % (key,i+1),q[:,i])
    leg_test('A3',key,q[:,-1],q[:,0])
leg('A3','n_group',get('A3','n_group')[0]); leg_dist('A3','n_match',get('A3','n_match'))

#%% Fig 6d: cross-area covariance left after removing P or behaviour
cl          = get('A3','cov_left')
fig,ax      = plt.subplots(figsize=panel_figsize())
strip(ax,cl.T,['#D55E00','#CC79A7','#E69F00','#0072B2','0.6'],['P','P, per stimulus','Behaviour','Behaviour & P','Shuffled P'],lines=False)
ax.axhline(1,color='grey',ls='--',lw=0.75); ax.set_ylim(0,1.1); ax.set_ylabel('V1–PM covariance left')
my_savefig(fig,figdir,'Covariance_left_V1PM')
for i,n in enumerate(cov_names):
    key     = 'left_'+n.replace(' ','').replace('+','_')
    leg_dist('A3',key,cl[:,i])
    if i<4: leg_test('A3',key,1-cl[:,i])
leg_test('A3','left_P_vs_Behaviour',cl[:,2],cl[:,0]); leg_test('A3','left_Both_vs_Behaviour',cl[:,2],cl[:,3])

#%% Fig 6h: correlation of the canonical dimensions with P
fig,ax      = plt.subplots(figsize=panel_figsize())
strip(ax,get('A3','cca_rP').T,['k']*5,range(1,6),rotate=False)
ax.set_ylim(0,1); ax.set_xlabel('Canonical dimension'); ax.set_ylabel('|Correlation with P|')
my_savefig(fig,figdir,'CCA_dims_corr_P')

#%% Fig S6d: neurons with matched coupling but a more or less convex dependence on P
cv          = get('A3','conv')                  #(high coupling, convex), (high, concave), (low, convex), (low, concave)
fig,ax      = plt.subplots(figsize=panel_figsize())
strip(ax,cv.T,['#D55E00','#0072B2']*2,['High c., convex','High c., less convex','Low c., convex','Low c., less convex'],lines=False)
for i in (0,2): ax.plot([i,i+1],cv[:,i:i+2].T,color='0.8',lw=0.5,zorder=1)
ax.set_ylim(-0.05,1); ax.set_ylabel('First canonical corr. V1–PM')
my_savefig(fig,figdir,'CCA1_convexity')
for i,n in enumerate(('high_convex','high_concave','low_convex','low_concave')): leg_dist('A3','conv_'+n,cv[:,i])
leg_test('A3','conv_high',cv[:,0],cv[:,1]); leg_test('A3','conv_low',cv[:,2],cv[:,3])

#%% Fig S6e: own- vs other-area coupling in epochs with the lowest and highest correlation of P
pe,ce       = get('A3','P_epoch'),get('A3','c_epoch')
fig,ax      = plt.subplots(figsize=panel_figsize())
for i in range(nSes): ax.plot(pe[i],ce[i],color='0.8',lw=0.5,zorder=1)
for q,(c,l) in enumerate((('#56B4E9','Lowest P correlation'),('#0072B2','Highest P correlation'))): ax.scatter(pe[:,q],ce[:,q],s=8,color=c,lw=0,label=l,zorder=2)
ax.set_xlim(0,1); ax.set_ylim(0,1)
ax.set_xlabel('Correlation of P, V1–PM'); ax.set_ylabel('Own- vs other-area\ncoupling (r)')
ax.legend(frameon=False,loc='lower left',fontsize=5,handletextpad=0.2)
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'Coupling_own_other_epochs')
for q,n in enumerate(('low','high')): leg_dist('A3','P_epoch_'+n,pe[:,q]); leg_dist('A3','c_epoch_'+n,ce[:,q])
leg_test('A3','c_epoch',ce[:,1],ce[:,0])

#%% Fig S7l: macaque V1-V2, correlation of P and covariance left after removing P
clB         = get('B','cov_left')
fig,ax      = plt.subplots(figsize=panel_figsize())
strip(ax,[get('B','P_corr'),clB[:,0],clB[:,-1]],['k','#D55E00','0.6'],['Correlation of P','Covariance left:\nP','Covariance left:\nshuffled P'],lines=False)
ax.set_ylim(0,1.1); ax.set_ylabel('Macaque V1–V2')
my_savefig(fig,figdir,'Poprate_corr_macaque')
leg_dist('B','P_corr',get('B','P_corr')); leg_dist('B','left_P',clB[:,0]); leg_dist('B','left_ShuffledP',clB[:,-1])
for j,a in enumerate(('V1','V2')): leg_dist('B','c_own_other_'+a,get('B','c_own_other')[:,j])

#%% Save statistics for the figure legends:
save_legend_stats(legend_rows,os.path.join(figdir,'legend_stats.csv'))
