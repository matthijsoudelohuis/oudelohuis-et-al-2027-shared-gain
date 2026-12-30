"""
Shape of the cone, data vs models (Fig 5d, e, g-i, S5e; macaque: Fig 7f, S7j, k). Loads the output of 06f_run_cone_geometry.
Ring size vs population rate, dependence on population coupling, slice through the cone (ring size vs position along the
population-rate axis), its curvature and the held-out error of each model; conditions needed for a cone; and the same
slice, curvature and error for macaque V1 spiking data. The session is the unit of all statistics.
"""

#%% ###################################################
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.figlib import save_legend_stats
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('06g_ana_cone_geometry','out')
resultdir   = pipeline_dir('06f_run_cone_geometry','store') #output of 06f_run_cone_geometry.py

#%% Parameters and data:
example     = {'A2_V1':'LPE12223_2024_06_10','D':'monkey1'}
curv_ylim   = {'A2_V1':(-1.7,0.6),'D':(-0.8,0.2)}    #sessions outside are drawn at the edge, as triangles
err_ylim    = {'A2_V1':(0,0.8),'D':(0,0.35)}
legend_rows = []            #(tag, key, value) for the figure legends
clrs        = {'Data':'k','Shuffled P':'0.6','Linear':'#0072B2','Multiplicative':'#E69F00','Affine':'#CC79A7',
               'Softplus':'#56B4E9','Sigmoid':'#D55E00'}

def load(tag):
    files   = sorted(glob.glob(os.path.join(resultdir,'cone_%s_*.npz' % tag)))
    if not files:
        raise FileNotFoundError('No output for %s in %s: run 06f_run_cone_geometry.py first' % (tag,resultdir))
    return [dict(np.load(f)) for f in files]
data        = {tag:load(tag) for tag in ('A2_V1','D')}
names       = list(data['D'][0]['model_names'])
binedges    = data['D'][0]['binedges']
ntop        = np.sum(binedges[:-1]<0.9-1e-9)    #bins below the top decile

#%% Functions:
def curvature(a,s):
    """Quadratic coefficient of ring size (relative to its mean) vs axial position (scaled to 0-1).
    0: straight cone or cylinder; negative: the ring grows less at high P (bullet)."""
    return np.polyfit((a-a[0])/(a[-1]-a[0]),s/s.mean(),2)[0]

def signed_rank(x,y=None):
    x       = np.asarray(x) if y is None else np.asarray(x)-np.asarray(y)
    return wilcoxon(x[np.isfinite(x)])[1]

def leg_dist(tag,key,x):
    x       = np.asarray(x)[np.isfinite(x)]
    for k,v in (('median',np.median(x)),('q1',np.percentile(x,25)),('q3',np.percentile(x,75)),('min',x.min()),
                ('max',x.max()),('n',len(x)),('n_neg',np.sum(x<0))):
        legend_rows.append((tag,'%s_%s' % (key,k),v))

def strip(ax,vals,colors,labels,ylim=None):
    """One dot per session, black line at the median."""
    vals    = np.array(vals,dtype=float)                #groups x sessions
    ax.plot(np.arange(len(vals)),vals,color='0.8',lw=0.5,zorder=1)
    for i,v in enumerate(vals):
        out     = np.zeros(len(v),dtype=bool) if ylim is None else (v>ylim[1])|(v<ylim[0])
        ax.scatter(np.full(np.sum(~out),i),v[~out],s=6,color=colors[i],lw=0,zorder=2)
        if np.any(out): ax.scatter(np.full(out.sum(),i),np.clip(v[out],*ylim),s=10,marker='^',color=colors[i],lw=0,zorder=3,clip_on=False)
        ax.plot([i-0.3,i+0.3],[np.nanmedian(v)]*2,color='k',lw=1.2,zorder=4)
    if ylim is not None: ax.set_ylim(ylim)
    ax.set_xlim(-0.5,len(vals)-0.5)
    sns.despine(ax=ax,top=True,right=True,offset=3)
    ax.set_xticks(range(len(vals)),labels)
    plt.setp(ax.get_xticklabels(),rotation=45,ha='right',rotation_mode='anchor',fontsize=5)

#%% Curvature and held-out error of every model, both datasets:
curv,err    = {},{}
for tag,L in data.items():
    axial,rg    = np.array([x['axial'] for x in L]),np.array([x['ring'] for x in L])       #sessions x models x bins
    curv[tag]   = {m:np.array([curvature(axial[i,j],rg[i,j]) for i in range(len(L))]) for j,m in enumerate(names) if m!='Shuffled P'}
    curv_low    = {m:np.array([curvature(axial[i,j,:ntop],rg[i,j,:ntop]) for i in range(len(L))]) for j,m in enumerate(names) if m!='Shuffled P'}
    err[tag]    = {m:np.sqrt(np.mean((rg[:,j]-rg[:,0])**2,axis=1)) for j,m in enumerate(names) if m not in ('Data','Shuffled P')}
    for j,m in enumerate(names):
        key     = m.replace(' ','')
        leg_dist(tag,'ratio_'+key,rg[:,j,-1]/rg[:,j,0])
        if m=='Shuffled P': continue
        leg_dist(tag,'curv_'+key,curv[tag][m])
        leg_dist(tag,'curvlow_'+key,curv_low[m])
        if m!='Data': leg_dist(tag,'err_'+key,err[tag][m])
        if tag=='A2_V1':
            legend_rows.append((tag,'curv_%s_p' % key,signed_rank(curv[tag][m])))
            legend_rows.append((tag,'curvlow_%s_p' % key,signed_rank(curv_low[m])))
            if m!='Data': legend_rows.append((tag,'curv_Data_vs_%s_p' % key,signed_rank(curv[tag]['Data'],curv[tag][m])))
            if m not in ('Data','Sigmoid'):
                legend_rows.append((tag,'err_Sigmoid_vs_%s_p' % key,signed_rank(err[tag]['Sigmoid'],err[tag][m])))
                legend_rows.append((tag,'err_Sigmoid_vs_%s_nbetter' % key,np.sum(err[tag]['Sigmoid']<err[tag][m])))
    if tag=='A2_V1':
        legend_rows.append((tag,'ratio_p',signed_rank(rg[:,0,-1],rg[:,0,0])))
    out         = [i for i,x in enumerate(L) if err[tag]['Sigmoid'][i]>1]     #session with a diverging TF prediction
    legend_rows += [(tag,'n_diverging',len(out))]+[(tag,'diverging_n_neurons',int(L[i]['n_neurons'])) for i in out]
    ntr         = [int(x['n_trials']) for x in L]
    for k,v in (('n_sessions',len(L)),('n_animals',len(set(str(x['animal_id']) for x in L))),('n_neurons',sum(int(x['n_neurons']) for x in L)),
                ('n_trials_min',min(ntr)),('n_trials_max',max(ntr)),('n_stim',int(L[0]['n_stim']))):
        legend_rows.append((tag,k,v))

#%% Fig 5d: ring size vs population rate
L           = data['A2_V1']
rg          = np.array([x['ring'] for x in L])
Pb          = np.array([x['P_bin'] for x in L])         #sessions x bins, mean z-scored P per quantile bin
sem         = lambda x: x.std(axis=0,ddof=1)/np.sqrt(len(x))
fig,ax      = plt.subplots(figsize=panel_figsize())
for x,y in zip(Pb,rg[:,0]): ax.plot(x,y,color='0.75',lw=0.5)
ax.plot(Pb.mean(axis=0),rg[:,1].mean(axis=0),color=clrs['Shuffled P'],lw=1,ls='--',label='Shuffled P')
ax.errorbar(Pb.mean(axis=0),rg[:,0].mean(axis=0),yerr=sem(rg[:,0]),xerr=sem(Pb),color='k',lw=1,marker='o',ms=2.5,elinewidth=0.75,label='Data')
ax.set_xlabel('Population rate P (z-score)'); ax.set_ylabel('Ring size (norm.)')
ax.set_ylim(0,None)
ax.legend(frameon=False,loc='lower right')
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'RingSize_vs_poprate_A2_V1')
legend_rows += [('A2_V1','Pz_low_mean',Pb[:,0].mean()),('A2_V1','Pz_high_mean',Pb[:,-1].mean()),('A2_V1','n_Pbins',Pb.shape[1])]

#%% Fig 5e: ring growth per population-coupling quintile
gm,gall     = np.array([x['growth_coupling_matched'] for x in L]),np.array([x['growth_coupling'] for x in L])
ok          = np.all(np.isfinite(gm),axis=1)
gm,gall     = gm[ok],gall[ok]
fig,ax      = plt.subplots(figsize=panel_figsize())
ax.plot(range(5),gm.T,color='0.75',lw=0.5)
ax.errorbar(range(5),gm.mean(axis=0),gm.std(axis=0,ddof=1)/np.sqrt(len(gm)),color='k',lw=1,marker='o',ms=2.5,elinewidth=0.75)
ax.axhline(0,color='grey',ls=':',lw=0.75)
ax.set_xticks(range(5),['Low','','Mid','','High'])
ax.set_xlabel('Population coupling (quintile)'); ax.set_ylabel('Ring growth, high − low P')
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'RingGrowth_vs_coupling_A2_V1')
for key,g in (('coup',gm),('coupall',gall)):
    for q in range(5):
        legend_rows += [('A2_V1','%s_q%d_mean' % (key,q+1),g[:,q].mean()),('A2_V1','%s_q%d_sem' % (key,q+1),g[:,q].std(ddof=1)/np.sqrt(len(g)))]
    legend_rows += [('A2_V1',key+'_p',signed_rank(g[:,-1],g[:,0])),('A2_V1',key+'_n',len(g))]

#%% Fig 5g and S7j: slice through the cone, example session
def plot_slice(tag):
    x       = [x for x in data[tag] if str(x['session_id'])==example[tag]][0]
    fig,ax  = plt.subplots(figsize=panel_figsize())
    for m in ('Linear','Affine','Sigmoid','Data'):
        j       = names.index(m)
        ax.plot(x['axial'][j],x['ring'][j],color=clrs[m],lw=1,marker='o' if m=='Data' else None,ms=2.5,label=m)
    ax.set_xlabel('Position along P axis (z)'); ax.set_ylabel('Ring size (norm.)')
    ax.set_ylim(0,None)
    ax.legend(frameon=False,loc='lower right',handlelength=1.2)
    sns.despine(fig=fig,top=True,right=True,offset=3)
    my_savefig(fig,figdir,'ConeSlice_example_%s' % tag)
for tag in data: plot_slice(tag)

#%% Fig 5h and 7f: curvature; Fig 5i and S7k: held-out error of the predicted ring size
order       = ['Linear','Multiplicative','Affine','Softplus','Sigmoid']
short       = {'Multiplicative':'Multipl.'}
for tag in data:
    fig,ax  = plt.subplots(figsize=panel_figsize())
    ms      = ['Data']+order
    ax.axhline(0,color='grey',ls=':',lw=0.75)
    strip(ax,[curv[tag][m] for m in ms],[clrs[m] for m in ms],[short.get(m,m) for m in ms],ylim=curv_ylim[tag])
    ax.set_ylabel('Curvature of the cone')
    my_savefig(fig,figdir,'ConeCurvature_models_%s' % tag)

    fig,ax  = plt.subplots(figsize=panel_figsize())
    strip(ax,[err[tag][m] for m in order],[clrs[m] for m in order],[short.get(m,m) for m in order],ylim=err_ylim[tag])
    ax.set_ylabel('Error of ring size (RMSE)')
    my_savefig(fig,figdir,'ConeError_models_%s' % tag)

#%% Fig S5e: conditions for a cone, ring growth relative to all neurons and trials
cn          = list(L[0]['cond_names'])
cg          = np.array([x['cond_growth']/x['cond_growth'][0] for x in L])
show        = ['Tuned','Untuned','Coupled','Uncoupled','High P variance','Low P variance','Stationary']
lab         = ['Tuned','Untuned','Coupled','Uncoupled','High P var.','Low P var.','Stationary']
cc          = ['#0072B2','#56B4E9','#D55E00','#E69F00','#7F3C8D','#CC79A7','0.3']
fig,ax      = plt.subplots(figsize=panel_figsize())
strip(ax,[cg[:,cn.index(c)] for c in show],cc,lab)
for l in ax.lines[:len(L)]: l.set_visible(False)        #conditions are pairs, no line through all
for i in (0,2,4): ax.plot([i,i+1],cg[:,[cn.index(show[i]),cn.index(show[i+1])]].T,color='0.8',lw=0.5,zorder=1)
ax.axhline(1,color='grey',ls='--',lw=0.75); ax.axhline(0,color='grey',ls=':',lw=0.75)
ax.set_ylabel('Ring growth (rel. to all)')
my_savefig(fig,figdir,'ConeConditions_A2_V1')
for c in show:
    key     = 'cond_'+c.replace(' ','')
    leg_dist('A2_V1',key,cg[:,cn.index(c)])
    legend_rows.append(('A2_V1',key+'_p0',signed_rank(cg[:,cn.index(c)])))
for a,b in (show[0:2],show[2:4],show[4:6]):
    legend_rows.append(('A2_V1','cond_%s_vs_%s_p' % (a.replace(' ',''),b.replace(' ','')),signed_rank(cg[:,cn.index(a)],cg[:,cn.index(b)])))

#%% Save statistics for the figure legends:
save_legend_stats(legend_rows,os.path.join(figdir,'legend_stats.csv'))
