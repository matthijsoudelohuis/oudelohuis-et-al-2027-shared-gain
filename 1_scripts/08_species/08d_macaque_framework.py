"""
Shared gain in spiking activity of macaque V1 (Fig 7a, b, d, j), with the analyses used for the mouse.
(a) population rate P and example units; (b) distribution of population coupling per session; (d) per-stimulus noise
covariance predicted from the cross-validated transfer-function (TF) fits of 05c, as in 05d: coupling only (linear TF),
coupling x mean response (multiplicative gain), coupling x TF slope, and a free slope on P per unit and stimulus;
(j) noise correlations between mouse and macaque V1 neurons, trials matched by orientation and by rank of P, as in 05e.
Datasets: D (Smith & Kohn, V1, 3 monkeys) and B (Zandvakili & Kohn, V1-V2, 5 sessions; orientations match the mouse data).
The other macaque panels of Figs 7 and S7 are drawn in 03a, 03d, 03k, 03m, 06b, 06g and 07j. Run 05c first. Runtime ~30 s.
"""

#%% ###################################################
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import binned_statistic,zscore,wilcoxon

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.figlib import save_legend_stats
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('08d_macaque_framework','out')
fitdir      = pipeline_dir('05c_run_NC_perstim_prediction','store') #output of 05c_run_NC_perstim_prediction.py
datadir     = pipeline_dir('00a_create_datasets','store')

#%% Load the macaque sessions, V1 units only:
def load_V1(tag):
    out     = []
    for ses in np.load(os.path.join(datadir,'dataset_%s_2_all.npz' % tag),allow_pickle=True)['sessions']:
        ia      = ses.celldata['roi_name'].to_numpy()=='V1'
        file    = os.path.join(fitdir,'TFfits_cv_%s_%s.npz' % (tag,ses.session_id))
        if not os.path.exists(file):
            raise FileNotFoundError('%s not found: run 05c_run_NC_perstim_prediction.py first' % file)
        fit     = dict(np.load(file))
        assert np.array_equal(fit['cell_id'],np.where(ia)[0].astype(str)), 'units in 05c output do not match the session'
        ori     = ses.trialdata['Orientation'].to_numpy()
        out.append(dict(tag=tag,id=ses.session_id,R=np.array(ses.respmat,dtype=float)[ia],P=np.array(ses.popratemat,dtype=float)[ia],ori=ori,
                        sid=np.searchsorted(np.unique(ori),ori),coupling=ses.celldata['pop_coupling'].to_numpy()[ia],tuning_var=ses.celldata['tuning_var'].to_numpy()[ia],fit=fit))
    return out
macaque     = {tag:load_V1(tag) for tag in ('D','B')}
allses      = macaque['D']+macaque['B']
clr_ds      = {'D':'#0072B2','B':'#56B4E9'}
marker_ds   = {'D':'s','B':'o'}
label_ds    = {'D':'V1 dataset','B':'V1–V2 dataset'}
legend_rows = []            #(tag, key, value) for the figure legends
def leg(tag,key,value): legend_rows.append((tag,key,value))
def leg_dist(tag,key,x):
    for k,v in (('median',np.median(x)),('min',np.min(x)),('max',np.max(x))): leg(tag,'%s_%s' % (key,k),v)
for tag,L in macaque.items():
    for k,v in (('n_sessions',len(L)),('n_units',sum(len(d['R']) for d in L)),('n_trials',len(L[0]['ori'])),('n_stim',L[0]['sid'].max()+1)): leg(tag,k,v)

#%% Fig 7a: P and three example units (strong, intermediate and weak coupling), stimulus means removed. Dataset B, because
# its trials are stored in recorded order (in D they are sorted by stimulus). Units: among those with an above-median
# response, at the 95th, 50th and 5th percentile of coupling. Window: largest variance of P.
example     = '106r002p70'  #as in Fig 7g
nshow       = 60            #trials
d           = [d for d in macaque['B'] if d['id']==example][0]
E           = d['R'].copy()
for k in np.unique(d['sid']): E[:,d['sid']==k] -= E[:,d['sid']==k].mean(axis=1,keepdims=True)
E           = zscore(E,axis=1)
cand        = np.where(d['R'].mean(axis=1)>np.median(d['R'].mean(axis=1)))[0]
cand        = cand[np.argsort(d['coupling'][cand])]
units       = [cand[int(round(q*(len(cand)-1)))] for q in (0.95,0.5,0.05)]
Pres        = zscore(E.mean(axis=0))
t0          = int(np.argmax([Pres[t:t+nshow].var() for t in range(len(Pres)-nshow)]))
traces      = np.vstack([Pres,E[units]])[:,t0:t0+nshow]
step        = 6.5           #s.d. between the traces
fig,ax      = plt.subplots(figsize=panel_figsize())
clrs        = ['k']+list(plt.get_cmap('viridis_r')([1.0,0.55,0.15]))
for i,(y,c) in enumerate(zip(traces,clrs)):
    ax.plot(np.arange(nshow),y-i*step,color=c,lw=1 if i==0 else 0.75)
    ax.text(-2,-i*step,'P' if i==0 else 'r = %.2f' % d['coupling'][units[i-1]],color=c,ha='right',va='center',fontsize=5 if i else 6)
yb          = traces[-1].min()-3*step-1.2
ax.plot([nshow-10,nshow,nshow],[yb,yb,yb+3],color='k',lw=1,clip_on=False)
ax.text(nshow-5,yb-0.5,'10 trials',ha='center',va='top',fontsize=5)
ax.text(nshow+1,yb+1.5,'3 s.d.',ha='left',va='center',fontsize=5)
ax.set_xlim(-14,nshow+8); ax.set_ylim(yb-2.5,None); ax.axis('off')
my_savefig(fig,figdir,'Poprate_example_units')
for u,n in zip(units,('high','mid','low')): leg('B_example','coupling_'+n,d['coupling'][u])
leg('B_example','n_units',len(E))

#%% Fig 7b: population coupling per session
bins        = np.arange(-0.4,1.01,0.1)
fig,ax      = plt.subplots(figsize=panel_figsize())
for tag,L in macaque.items():
    for i,d in enumerate(L):
        ax.plot(bins[:-1]+0.05,np.histogram(d['coupling'],bins=bins)[0]/len(d['coupling']),color=clr_ds[tag],lw=0.75,label=label_ds[tag] if i==0 else None)
    c       = np.concatenate([d['coupling'] for d in L])
    leg_dist(tag,'coupling_ses',[np.median(d['coupling']) for d in L])
    leg(tag,'coupling_p5',np.percentile(c,5)); leg(tag,'coupling_p95',np.percentile(c,95)); leg(tag,'coupling_fracneg',np.mean(c<0))
ax.set_ylim(0,ax.get_ylim()[1]*1.2)
ax.axvline(0,ymax=0.8,color='grey',ls=':',lw=0.75)
ax.set_xlabel('Population coupling'); ax.set_ylabel('Fraction of units')
ax.legend(frameon=False,fontsize=5,loc='upper left',handlelength=1,borderaxespad=0)
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'Popcoupling_histogram')

#%% Fig 7d: per-stimulus noise covariance predicted from the other half of the trials, all pairs of a session
nl_names    = [str(n) for n in allses[0]['fit']['nl_names']]
extra       = ['Multiplicative','Free slope','Ceiling']
pred_names  = nl_names+extra

def predict_covariance(d):
    """Correlation of the measured covariance (test half) with each prediction from the training half, over all pairs x
    stimuli and within pairs across stimuli. h: P-driven s.d. of a unit at each stimulus, in units of its total s.d.; the
    prediction for a pair is h_i*h_j. Ceiling: square root of the split-half reliability of the covariance."""
    R,P,sid,fold,fit = d['R'],d['P'],d['sid'],d['fit']['fold'],d['fit']
    S,N     = sid.max()+1,len(R)
    Z       = zscore(R,axis=1)
    amp     = R.max(axis=1)-R.min(axis=1)           #05c fits responses scaled to 0-1
    iu      = np.triu_indices(N,k=1)
    C       = np.empty((2,len(iu[0]),S))
    h       = np.empty((2,len(pred_names)-1,N,S))
    for fo in range(2):
        tr      = fold==fo
        sd      = R[:,tr].std(axis=1)
        m,sdP   = np.empty((N,S)),np.empty((N,S))
        num,den = 0,0
        for k in range(S):
            t       = tr&(sid==k)
            z       = Z[:,t]-Z[:,t].mean(axis=1,keepdims=True)
            p       = P[:,t]-P[:,t].mean(axis=1,keepdims=True)
            C[fo,:,k] = (z@z.T/t.sum())[iu]
            sdP[:,k] = p.std(axis=1); m[:,k] = R[:,t].mean(axis=1)
            for q in range(len(nl_names)): h[fo,q,:,k] = fit['tf_gamma'][:,fo,q]*fit['tf_fprime'][:,fo,q,k]*amp*sdP[:,k]/sd
            pz      = np.sum(p*z,axis=1)
            h[fo,-1,:,k] = pz/t.sum()/sdP[:,k]
            num     = num+m[:,k]*pz; den = den+m[:,k]**2*np.sum(p**2,axis=1)      #multiplicative gain: z = g*m_k*p
        h[fo,-2] = (num/den)[:,None]*m*sdP
    within  = lambda x: x-x.mean(axis=1,keepdims=True)
    corr    = lambda x,y: np.array([np.corrcoef(x.ravel(),y.ravel())[0,1],np.corrcoef(within(x).ravel(),within(y).ravel())[0,1]])
    out     = np.zeros((len(pred_names),2))
    for fo in range(2):
        for q in range(len(pred_names)-1):
            pr      = h[fo,q][iu[0]]*h[fo,q][iu[1]]
            ok      = np.all(np.isfinite(pr),axis=1)
            out[q] += corr(pr[ok],C[1-fo][ok])/2
    out[-1] = np.sqrt(np.maximum(corr(C[0],C[1]),0))
    return out
pred        = np.stack([predict_covariance(d) for d in allses])       #sessions x predictions x (all, within pairs)

show        = [('Linear','Coupling','#0072B2'),('Multiplicative','Multiplicative','#E69F00'),('Sigmoid','Coupling × TF slope','#D55E00'),
               ('Free slope','Free slope','0.4'),('Ceiling','Ceiling','k')]
Y           = np.stack([pred[:,pred_names.index(n),0] for n,_,_ in show],axis=1)
fig,ax      = plt.subplots(figsize=panel_figsize())
for y,d in zip(Y,allses):
    ax.plot(range(len(show)),y,color='0.8',lw=0.5,zorder=1)
    ax.scatter(range(len(show)),y,c=[c for _,_,c in show],s=7,marker=marker_ds[d['tag']],lw=0,zorder=2)
for i,y in enumerate(np.median(Y,axis=0)): ax.plot([i-0.3,i+0.3],[y,y],color='k',lw=1.2,zorder=4)
ax.set_ylim(0,1); ax.set_xlim(-0.5,len(show)-0.5); ax.set_ylabel('Prediction of covariance\n(r, held-out)')
for t in marker_ds: ax.scatter([],[],marker=marker_ds[t],color='0.4',s=7,lw=0,label=label_ds[t])
ax.legend(frameon=False,fontsize=5,loc='lower right',handletextpad=0.1,borderaxespad=0)
sns.despine(ax=ax,top=True,right=True,offset=3)
ax.set_xticks(range(len(show)),[l for _,l,_ in show])
plt.setp(ax.get_xticklabels(),rotation=45,ha='right',rotation_mode='anchor',fontsize=5)
my_savefig(fig,figdir,'Covariance_prediction_macaque')
for q,n in enumerate(pred_names):
    for iw,w in enumerate(('all','within')): leg_dist('V1','pred_%s_%s' % (n.split(' (')[0].replace(' ',''),w),pred[:,q,iw])
leg('V1','n_sessions',len(allses)); leg('V1','n_units',sum(len(d['R']) for d in allses))
isg         = pred_names.index('Sigmoid')
for iw,w in enumerate(('all','within')):
    for n in ('Linear','Multiplicative'): leg('V1','nbetter_Sigmoid_%s_%s' % (n,w),np.sum(pred[:,isg,iw]>pred[:,pred_names.index(n),iw]))
for iw,w in enumerate(('all pairs x stimuli','within pairs')):
    print(w); print('            '+' '.join('%9s' % n[:9] for n in pred_names))
    for d,p in zip(allses,pred): print('%-12s' % d['id']+' '.join('%9.3f' % v for v in p[:,iw]))

#%% Fig 7j: noise correlations between mouse V1 and macaque V1 neurons, which cannot interact (as in 05e / Fig 4h)
tuned_prct  = 200/3         #tuned: top tercile of tuning_var per session, as in 05e
dori_bins   = np.arange(0,90+22.5,22.5)
dori_edges  = np.append(dori_bins-11.25,90+11.25)
rng         = np.random.default_rng(0)

def prepare(R,direction,tuning_var):
    """Residuals (mean per direction removed) and preferred orientation of the tuned neurons, and P of the other neurons."""
    dirs    = np.unique(direction)
    M       = np.stack([R[:,direction==k].mean(axis=1) for k in dirs],axis=1)
    res     = R-M[:,np.searchsorted(dirs,direction)]
    tuned   = tuning_var>np.percentile(tuning_var,tuned_prct)
    return dict(res=res[tuned],pref=np.mod(dirs[np.argmax(M[tuned],axis=1)],180),ori=np.mod(direction,180),P=zscore(res[~tuned],axis=1).mean(axis=0))

def matched_trials(p1,p2,order):
    """Trials with the same orientation and, within orientation, the same rank of P ('sorted') or a random order
    ('shuffled'). The smaller trial count is used, at evenly spaced ranks of the session with more trials."""
    idx     = [[],[]]
    for o in np.unique(p1['ori']):
        t       = [np.where(p['ori']==o)[0] for p in (p1,p2)]
        n       = min(len(x) for x in t)
        for i,p in enumerate((p1,p2)):
            ti      = t[i][np.argsort(p['P'][t[i]])] if order=='sorted' else rng.permutation(t[i])
            idx[i].append(ti[np.round(np.linspace(0,len(ti)-1,n)).astype(int)])
    return [np.concatenate(x) for x in idx]

def nc_curve(p1,p2,idx1,idx2):
    """Mean noise correlation of all pairs per difference in preferred orientation, without self-pairs."""
    nc      = zscore(p1['res'][:,idx1],axis=1)@zscore(p2['res'][:,idx2],axis=1).T/len(idx1)
    dori    = np.abs(np.mod(np.subtract.outer(p1['pref'],p2['pref'])+90,180)-90)
    ok      = ~np.eye(len(nc),dtype=bool) if p1 is p2 else np.ones(nc.shape,dtype=bool)
    return binned_statistic(dori[ok],nc[ok],statistic='mean',bins=dori_edges)[0]

mouse       = [prepare(np.array(ses.respmat,dtype=float),ses.trialdata['Orientation'].to_numpy(),ses.celldata['tuning_var'].to_numpy()) for ses in
               np.load(os.path.join(datadir,'dataset_A_2_V1only.npz'),allow_pickle=True)['sessions']]
monkey      = [prepare(d['R'],d['ori'],d['tuning_var']) for d in macaque['B']]
assert all(np.array_equal(np.unique(mouse[0]['ori']),np.unique(m['ori'])) for m in mouse+monkey), 'orientations differ'
nc          = {order:np.array([[nc_curve(a,b,*matched_trials(a,b,order)) for b in monkey] for a in mouse]) for order in ('sorted','shuffled')}  #mouse x macaque sessions x bins
within      = {n:np.array([nc_curve(p,p,*[np.arange(len(p['ori']))]*2) for p in L]) for n,L in (('mouse',mouse),('macaque',monkey))}

fig,ax      = plt.subplots(figsize=panel_figsize())
for y in nc['sorted'].mean(axis=0): ax.plot(dori_bins,y,color='#D55E00',lw=0.4,alpha=0.5)        #macaque sessions
h           = [shaded_error(ax=ax,x=dori_bins,y=nc[key].mean(axis=1),center='mean',error='sem',color=c,linewidth=1) for key,c in (('sorted','#D55E00'),('shuffled','grey'))]
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xlabel(u'Δ pref. orientation (deg)'); ax.set_ylabel('Noise correlation,\nmouse V1–macaque V1'); ax.set_xticks([0,45,90])
ax.set_ylim(top=ax.get_ylim()[1]*1.3)
ax.legend(h,['Trials sorted by P','Trials shuffled'],loc='upper right',fontsize=5,handlelength=1,frameon=False)
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,figdir,'NC_deltaOri_mouse_macaque')
mod         = {k:v[...,0]-v[...,-1] for k,v in nc.items()}      #co-tuned minus orthogonal, per session pair
leg('cross','n_mouse',len(mouse)); leg('cross','n_macaque',len(monkey)); leg('cross','n_pairs',mod['sorted'].size); leg('cross','n_positive',np.sum(mod['sorted']>0))
leg('cross','n_tuned_mouse',sum(len(p['pref']) for p in mouse)); leg('cross','n_tuned_macaque',sum(len(p['pref']) for p in monkey))
for k,m in mod.items():
    mm      = m.mean(axis=1)                                    #per mouse session
    leg('cross',k+'_mean',mm.mean()); leg('cross',k+'_sem',mm.std(ddof=1)/np.sqrt(len(mm))); leg('cross',k+'_p',wilcoxon(mm)[1])
    leg('cross',k+'_macaque_min',m.mean(axis=0).min()); leg('cross',k+'_macaque_max',m.mean(axis=0).max())
for n,c in within.items(): leg('cross','within_%s_mean' % n,np.mean(c[:,0]-c[:,-1])); leg('cross','within_%s_min' % n,np.min(c[:,0]-c[:,-1])); leg('cross','within_%s_max' % n,np.max(c[:,0]-c[:,-1]))
leg('cross','sorted_vs_shuffled_p',wilcoxon(mod['sorted'].mean(axis=1),mod['shuffled'].mean(axis=1))[1])
print('mouse x macaque: sorted',nc['sorted'].mean(axis=(0,1)).round(4),'shuffled',nc['shuffled'].mean(axis=(0,1)).round(4),'positive in %d of %d' % (np.sum(mod['sorted']>0),mod['sorted'].size))
print('within species, co-tuned minus orthogonal:',{n:(c[:,0]-c[:,-1]).round(3) for n,c in within.items()})

#%% Save statistics for the figure legends:
save_legend_stats(legend_rows,os.path.join(figdir,'legend_stats.csv'))
