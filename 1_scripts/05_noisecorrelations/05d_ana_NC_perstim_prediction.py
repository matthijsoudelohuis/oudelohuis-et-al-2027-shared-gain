"""
Per-stimulus noise correlations predicted from the cross-validated transfer-function (TF) fits of 05c (analysis
plan 6.1-6.3; panels of Fig 4 and Fig S4). Model: u_i(k,t) = theta_i(k) + gamma_i*P_-i(t) + b_i, r_i = f_i(u_i) + noise,
so Cov_ij(k) ~ gamma_i gamma_j f_i'(u_i(k)) f_j'(u_j(k)) Var(P|k).
All predictions are cross-validated: every quantity in a prediction comes from one half of the trials (train), the
noise correlation or covariance it is compared with from the other half (test); both directions are averaged.
Controls: the product of the mean responses (covariance grows with the response, whatever the mechanism) and a
purely multiplicative gain (coupling x response).
Ceiling (Fig 4d): a free slope on P per neuron and stimulus, the best that any TF of P can do to first order. What it
leaves unexplained is tested with the activity of other, similarly tuned neurons (not in a figure).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy import stats
from scipy.stats import binned_statistic,zscore

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.nonlin_lib import NL_CONFIGS
from sharedgain.figlib import save_legend_stats
from sharedgain.paths import pipeline_dir

figdir      = pipeline_dir('05d_ana_NC_perstim_prediction','out')
resultdir   = pipeline_dir('05c_run_NC_perstim_prediction','store') #output of 05c_run_NC_perstim_prediction.py

#%% Parameters and data:
example_session_id = 'LPE12223_2024_06_10'
main_tf     = 'Sigmoid'     #nonlinear TF of the main figure (all families in Fig S4)
max_pairs   = 50000         #random subsample of pairs per session for the pair x stimulus analyses (200000 gives the same results)
min_pairs   = 50            #minimum number of pairs per signal-correlation bin
sc_binedges = np.arange(-1,1.01,0.1)
sc_bins     = sc_binedges[:-1]+0.05
rng         = np.random.default_rng(0)
legend_rows = []            #(tag, key, value) for the figure legends
def leg(key,value): legend_rows.append(('A2_V1',key,value))

nl_names    = [c[0] for c in NL_CONFIGS]
nl_funcs    = {c[0]:(c[1],c[2]) for c in NL_CONFIGS}
nl_labels   = [n.replace(' (p=2)','') for n in nl_names]    #the exponent is a free parameter
nNL         = len(nl_names)
clrs_nl     = dict(zip(nl_names,['#0072B2','#56B4E9','#E69F00','#CC79A7','#7F7F7F','#D55E00']))

data        = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),'dataset_A_2_V1only.npz'),allow_pickle=True)
sessions    = data['sessions']
nSes        = len(sessions)

#%% Helper functions:
def rotate_xticks(ax,fontsize=5):
    """Rotate the x tick labels; call after sns.despine(offset=...), which resets the tick properties."""
    plt.setp(ax.get_xticklabels(),rotation=45,ha='right',rotation_mode='anchor',fontsize=fontsize)

def rowcorr(x,y):
    xc,yc   = x-x.mean(axis=1,keepdims=True),y-y.mean(axis=1,keepdims=True)
    with np.errstate(invalid='ignore',divide='ignore'):
        return np.sum(xc*yc,axis=1)/np.sqrt(np.sum(xc**2,axis=1)*np.sum(yc**2,axis=1))

def partialcorr(rxy,rxz,ryz):
    """Partial correlation of x and y given z."""
    with np.errstate(invalid='ignore',divide='ignore'):
        return (rxy-rxz*ryz)/np.sqrt((1-rxz**2)*(1-ryz**2))

def corr_finite(x,y):
    ok      = np.isfinite(x) & np.isfinite(y)
    return np.corrcoef(x[ok],y[ok])[0,1]

def prepare(ses):
    """Responses, stimuli, population rate and the 05c fits of one session, all in the normalisation of 05c."""
    file    = os.path.join(resultdir,'TFfits_cv_%s.npz' % ses.session_id)
    if not os.path.exists(file):
        raise FileNotFoundError('%s not found: run 05c_run_NC_perstim_prediction.py first' % file)
    fit     = dict(np.load(file,allow_pickle=True))
    assert np.array_equal(fit['cell_id'],ses.celldata['cell_id'].to_numpy().astype(str)), 'cells in 05c output do not match the session'
    assert list(fit['nl_names'])==nl_names
    sid     = np.searchsorted(fit['oris'],ses.trialdata['Orientation'].to_numpy())
    P       = np.array(ses.popratemat,dtype=float)
    miss    = fit['missing_poprate']
    if np.any(miss):
        rz      = zscore(ses.respmat,axis=1)
        P[miss] = ((np.nansum(rz,axis=0)[None,:]-rz)/(len(rz)-1))[miss]
    rmin,rmax = ses.respmat.min(axis=1,keepdims=True),ses.respmat.max(axis=1,keepdims=True)
    R       = ((ses.respmat-rmin)/np.where(rmax>rmin,rmax-rmin,1)).astype(float)
    return dict(R=R,P=P,sid=sid,fold=fit['fold'],oris=fit['oris'],S=len(fit['oris']),fit=fit,cd=ses.celldata)

def stim_stats(X,sid,S):
    """Mean and s.d. per neuron and stimulus."""
    return (np.stack([X[:,sid==k].mean(axis=1) for k in range(S)],axis=1),
            np.stack([X[:,sid==k].std(axis=1) for k in range(S)],axis=1))

def perstim_z(X,sid,k):
    """Responses to stimulus k, z-scored per neuron: X @ X.T / ntrials is the noise correlation."""
    x       = X[:,sid==k]
    sd      = x.std(axis=1,keepdims=True)
    return (x-x.mean(axis=1,keepdims=True))/np.where(sd>0,sd,np.nan)

def train_params(d,fo):
    """Everything a prediction needs, from the training half fo. Slopes are in z-scored response units."""
    tr      = d['fold']==fo
    R,P,sid,S = d['R'][:,tr],d['P'][:,tr],d['sid'][tr],d['S']
    m,sd    = stim_stats(R,sid,S)
    Pm,sdP  = stim_stats(P,sid,S)
    sd_tot  = R.std(axis=1,keepdims=True)
    #multiplicative gain per neuron: (r - rbar_k) = g * rbar_k * (P - Pbar_k)
    x       = m[:,sid]*(P-Pm[:,sid])
    g_mult  = np.sum(x*(R-m[:,sid]),axis=1)/np.sum(x**2,axis=1)
    return dict(m=m,sd=sd,sdP=sdP,sd_tot=sd_tot,g_mult=g_mult,
                gamma=d['fit']['tf_gamma'][:,fo],fprime=d['fit']['tf_fprime'][:,fo])

def quantile_bins(x,n):
    return np.digitize(x,np.percentile(x,np.linspace(0,100,n+1)[1:-1]))

def free_slopes(R,Xs,sid,tr,S):
    """Residual responses on the test trials predicted from the regressors Xs (list of neurons x trials), with a free
    slope per neuron, stimulus and regressor, fitted on the training trials tr."""
    te          = ~tr
    out         = np.zeros((len(R),np.sum(te)))
    for k in range(S):
        a           = tr & (sid==k)
        y           = R[:,a]-R[:,a].mean(axis=1,keepdims=True)
        X           = np.stack([x[:,a]-x[:,a].mean(axis=1,keepdims=True) for x in Xs],axis=2)
        w           = np.linalg.solve(np.einsum('nti,ntj->nij',X,X)+1e-6*np.eye(len(Xs)),np.einsum('nti,nt->ni',X,y)[...,None])
        Xt          = np.stack([x[:,te][:,sid[te]==k] for x in Xs],axis=2)
        out[:,sid[te]==k] = np.einsum('nti,ni->nt',Xt,w[...,0])
    return out

def sc_curve(sc,nc):
    """Mean noise correlation per signal-correlation bin (upper triangle of the pair matrices)."""
    iu          = np.triu_indices(len(sc),k=1)
    x,y         = sc[iu],nc[iu]
    ok          = np.isfinite(x) & np.isfinite(y)
    c           = binned_statistic(x[ok],y[ok],statistic='count',bins=sc_binedges)[0]
    return np.where(c>=min_pairs,binned_statistic(x[ok],y[ok],statistic='mean',bins=sc_binedges)[0],np.nan)

#%% Loop over sessions: (1) noise vs signal correlation, data and TF predictions; (2) prediction of per-stimulus
# noise covariance and correlation; (3) within-pair correlation across stimuli; (4) noise correlation by sign of gamma
predictors  = ['PC','DT','Full']            #gamma*gamma, f'*f', and both
controls    = ['Resp','CoupResp']           #response product, coupling x response (multiplicative gain)
hockey      = np.full((nSes,1+nNL,len(sc_bins)),np.nan)             #data, then the prediction of each TF
hockey_ceil = np.full((nSes,len(sc_bins)),np.nan)                   #free slope on P per stimulus
l2l_names   = ['Data','P','P + co-tuned','P + orthogonal']          #regressors from the other half of the neurons
hockey_l2l  = np.full((nSes,len(l2l_names),len(sc_bins)),np.nan)
hockey_split = np.full((nSes,2,2,len(sc_bins)),np.nan)              #split by response / exponent x low, high
r_pred      = np.full((2,nSes,nNL,len(predictors)),np.nan)          #covariance / correlation
r_ctrl      = np.full((2,nSes,len(controls)),np.nan)
rs_full     = np.full((nSes,nNL+len(controls)),np.nan)              #Spearman, covariance (robust to outliers)
qbins       = 20
binned      = np.full((nSes,nNL,qbins,2),np.nan)                    #mean predicted, observed correlation
wp_names    = [n for n in nl_names if n!='Linear']                  #f' is constant for a linear TF
r_wp        = np.full((nSes,len(wp_names),2),np.nan)                #median within-pair r: data, shuffled stimuli
r_wp_resp   = np.full(nSes,np.nan)                                  #same for the response product
r_wp_part   = np.full((nSes,2),np.nan)                              #partial r: f'f' | resp, resp | f'f' (main TF)
wp_all      = {key:[] for key in ['tf','shuffle','resp']}
osi_thr     = 0.5                                                   #tuned neurons only (as in 05a)
nx_gosi,nc_gosi = 5,3                                               #quantile bins of the tuning variable, of joint coupling
prof_names  = ['cov','covmodel','corr','corrmodel']
gosi_x      = np.full((nSes,2,nx_gosi),np.nan)                      #bin means of gOSI(f'f') and signal correlation
gosi_y      = np.full((nSes,4,2,nx_gosi,nc_gosi),np.nan)            #gOSI per profile x tuning variable x bin x coupling
amp_y       = np.full((nSes,4,2,nx_gosi,nc_gosi),np.nan)            #modulation amplitude, same bins
gosi_npairs = np.zeros(nSes)
signgroups  = ['+ +','+ –','– –']
nc_sign     = np.full((nSes,3),np.nan)
frac_neg    = np.full(nSes,np.nan)
r2_test     = []
n_wp        = 0
ilin,imain  = nl_names.index('Linear'),nl_names.index(main_tf)

for ises,ses in enumerate(tqdm(sessions,desc='Sessions')):
    d           = prepare(ses)
    R,P,sid,S   = d['R'],d['P'],d['sid'],d['S']
    N           = len(R)
    r2_test.append(np.mean(d['fit']['tf_r2_test'],axis=1))
    iu          = np.triu_indices(N,k=1)
    sel         = rng.choice(len(iu[0]),max_pairs,replace=False) if len(iu[0])>max_pairs else np.arange(len(iu[0]))
    i,j         = iu[0][sel],iu[1][sel]

    #--- (1) Noise correlation vs split-half signal correlation. Noise correlation of the residuals pooled over stimuli
    # (as in 05e), i.e. stimulus-averaged covariance / pooled s.d.: a linear TF then predicts no tuning dependence. An
    # average of per-stimulus correlations would divide by the s.d. at each stimulus, which itself depends on tuning.
    m0,_        = stim_stats(R[:,d['fold']==0],sid[d['fold']==0],S)
    m1,_        = stim_stats(R[:,d['fold']==1],sid[d['fold']==1],S)
    sc          = np.corrcoef(m0,m1)[:N,N:]
    sc          = 0.5*(sc+sc.T)
    nc          = np.zeros((1+nNL,N,N),dtype=np.float32)
    def pooled_corr(X,sid,sd_total=None):
        """Correlation of the residuals pooled over stimuli. sd_total: measured s.d. of the residuals, for predictions:
        the variance that P does not explain is private output noise."""
        x           = X-stim_stats(X,sid,S)[0][:,sid]
        sd          = x.std(axis=1)
        if sd_total is not None:
            sd          = np.maximum(sd,sd_total)
        x           = x/np.where(sd>0,sd,np.nan)[:,None]
        return (x@x.T/x.shape[1]).astype(np.float32)
    nc[0]       = pooled_corr(R,sid)
    for fo in range(2):     #fits of half fo, applied to the population rate of the other half
        te          = d['fold']!=fo
        ste,Pte     = sid[te],P[:,te]
        sd_te       = (R[:,te]-stim_stats(R[:,te],ste,S)[0][:,ste]).std(axis=1)
        for inl,name in enumerate(nl_names):
            f,ns        = nl_funcs[name]
            sh          = [d['fit']['tf_nlpar'][:,fo,inl,q][:,None] for q in range(ns)]
            lam         = f(d['fit']['tf_v'][:,fo,inl][:,ste]+d['fit']['tf_gamma'][:,fo,inl][:,None]*Pte,*sh)
            nc[1+inl]  += pooled_corr(np.clip(lam,-1,1),ste,sd_te)/2     #responses are normalised to a maximum of 1
    #Ceiling, and shared input beyond P. For the latter, neurons are split in two random halves: regressors are the
    # mean activity of all neurons of half A (P), and of those in A with the same or the orthogonal preferred
    # orientation as the predicted neuron; predictions are for pairs in half B, so no neuron predicts itself or its partner.
    inA         = rng.random(N)<0.5
    B           = np.where(~inA)[0]
    Zr          = zscore(R,axis=1)
    Zr          = Zr-stim_stats(Zr,sid,S)[0][:,sid]
    hockey_l2l[ises,0] = sc_curve(sc[np.ix_(B,B)],nc[0][np.ix_(B,B)])
    ceil,l2l    = [],[]
    for fo in range(2):
        tr          = d['fold']==fo
        ste         = sid[~tr]
        sd_te       = (R[:,~tr]-stim_stats(R[:,~tr],ste,S)[0][:,ste]).std(axis=1)
        ceil.append(sc_curve(sc,pooled_corr(free_slopes(R,[P],sid,tr,S),ste,sd_te)))
        nori        = S//2      #directions 180 deg apart are the same orientation
        pori        = np.argmax([m0,m1][fo],axis=1) % nori
        PA          = Zr[inA].mean(axis=0)
        grp         = np.stack([Zr[inA & (pori==o)].mean(axis=0) if np.sum(inA & (pori==o))>=5 else PA for o in range(nori)])
        XP          = np.tile(PA,(len(B),1))
        l2l.append([sc_curve(sc[np.ix_(B,B)],pooled_corr(free_slopes(R[B],Xs,sid,tr,S),ste,sd_te[B]))
                    for Xs in ([XP],[XP,grp[pori[B]]],[XP,grp[(pori[B]+nori//2)%nori]])])
    hockey_ceil[ises],hockey_l2l[ises,1:] = np.mean(ceil,axis=0),np.mean(l2l,axis=0)

    x_sc        = sc[iu]
    for im in range(1+nNL):
        y           = nc[im][iu]
        ok          = np.isfinite(x_sc) & np.isfinite(y)
        c           = binned_statistic(x_sc[ok],y[ok],statistic='count',bins=sc_binedges)[0]
        b           = binned_statistic(x_sc[ok],y[ok],statistic='mean',bins=sc_binedges)[0]
        hockey[ises,im] = np.where(c>=min_pairs,b,np.nan)
    p_exp       = np.mean(d['fit']['tf_nlpar'][:,:,nl_names.index('Power-law (p=2)'),0],axis=1)
    resp_pref   = stim_stats(ses.respmat,sid,S)[0].max(axis=1)      #mean response at the preferred orientation
    for isp,var in enumerate([resp_pref,p_exp]):
        high        = var>=np.nanmedian(var)
        for il,nf in enumerate([~high,high]):
            ok          = nf[iu[0]] & nf[iu[1]] & np.isfinite(x_sc) & np.isfinite(nc[0][iu])
            c           = binned_statistic(x_sc[ok],nc[0][iu][ok],statistic='count',bins=sc_binedges)[0]
            b           = binned_statistic(x_sc[ok],nc[0][iu][ok],statistic='mean',bins=sc_binedges)[0]
            hockey_split[ises,isp,il] = np.where(c>=min_pairs,b,np.nan)
    del nc

    #--- (5) Tuning of the per-stimulus covariance profile, pairs of tuned neurons. Cov_ij(k) = [gi*gj*Var(P)]*fi'(k)*fj'(k):
    # the bracket cancels in the gOSI, so gOSI(Cov) = gOSI(fi'*fj') whatever the coupling, while the amplitude of the
    # modulation scales with the coupling. For f' ~ exp(kappa*cos2(theta-pref)): gOSI = I1(q)/I0(q), q = 2*kappa*|cos(dpref)|.
    # The gOSI of a single noisy profile is biased upward; here |sum_k C(k)exp(2i*theta_k)|^2 and (sum_k C(k))^2 are
    # products of the two halves of the trials averaged over the pairs of a bin, so independent noise averages out.
    tps         = [train_params(d,fo) for fo in range(2)]
    gam         = np.stack([t['gamma'][:,imain] for t in tps])
    fps         = [t['fprime'][:,imain] for t in tps]
    pcoup       = ses.celldata['pop_coupling'].to_numpy()
    ok          = (ses.celldata['OSI'].to_numpy()>osi_thr) & np.all(gam>0,axis=0) & np.isfinite(pcoup)
    for f,t in zip(fps,tps):
        ok         &= np.all(np.isfinite(f),axis=1) & (np.std(f,axis=1)>1e-9) & np.all(t['sd']>0,axis=1)
    tuned       = np.where(ok)[0]
    a,b         = np.triu_indices(len(tuned),k=1)
    s           = rng.choice(len(a),max_pairs,replace=False) if len(a)>max_pairs else np.arange(len(a))
    it,jt       = tuned[a[s]],tuned[b[s]]
    gosi_npairs[ises] = len(it)
    E2          = np.exp(2j*np.deg2rad(d['oris']))
    prof        = np.empty((4,2,2,len(it)),dtype=complex)           #profile x half x (2nd harmonic, sum) x pair
    for fo,t in enumerate(tps):
        tr          = d['fold']==fo
        nct         = np.empty((len(it),S))
        for k in range(S):
            z           = perstim_z(R[:,tr],sid[tr],k)
            nct[:,k]    = np.einsum('ij,ij->i',z[it],z[jt])/z.shape[1]
        srel        = t['sd']/t['sd_tot']
        h           = gam[fo][:,None]*fps[fo]*t['sdP']/t['sd_tot']  #P-driven s.d. of the z-scored response
        hr          = np.clip(h/srel,-1,1)
        for ip,x in enumerate([nct*srel[it]*srel[jt],h[it]*h[jt],nct,hr[it]*hr[jt]]):
            prof[ip,fo] = x@E2,x.sum(axis=1)
    ff          = np.mean(fps,axis=0)
    ff          = ff[it]*ff[jt]
    bc          = quantile_bins(pcoup[it]*pcoup[jt],nc_gosi)
    for iv,v in enumerate([np.abs(ff@E2)/ff.sum(axis=1),sc[it,jt]]):
        bx          = quantile_bins(v,nx_gosi)
        gosi_x[ises,iv] = [v[bx==q].mean() for q in range(nx_gosi)]
        for q in range(nx_gosi):
            for c in range(nc_gosi):
                s           = (bx==q) & (bc==c)
                if np.sum(s)<100:
                    continue
                num         = np.mean((prof[:,0,0,s]*np.conj(prof[:,1,0,s])).real,axis=1)
                den         = np.mean((prof[:,0,1,s]*prof[:,1,1,s]).real,axis=1)
                amp_y[ises,:,iv,q,c] = 2/S*np.sign(num)*np.sqrt(np.abs(num))
                gosi_y[ises,:,iv,q,c] = np.where(den>0,np.sign(num)*np.sqrt(np.abs(num)/np.where(den>0,den,1)),np.nan)

    #--- (2-4) Per pair and stimulus, both folds:
    acc         = []
    for fo in range(2):
        tp          = train_params(d,fo)
        te          = d['fold']!=fo
        sd_te       = stim_stats(R[:,te],sid[te],S)[1]
        sdtot_te    = R[:,te].std(axis=1,keepdims=True)
        nc_te       = np.empty((len(i),S))
        for k in range(S):
            z           = perstim_z(R[:,te],sid[te],k)
            nc_te[:,k]  = np.einsum('ij,ij->i',z[i],z[j])/z.shape[1]
        s_te        = sd_te/sdtot_te
        cov_te      = nc_te*s_te[i]*s_te[j]             #noise covariance of z-scored responses
        ratio       = tp['sd_tot']/np.where(tp['sd']>0,tp['sd'],np.nan)         #z-scored units -> correlation units
        ratio       = ratio[i]*ratio[j]
        ncf         = lambda a: a[i]*a[j]
        resp        = ncf(tp['m']/tp['sd_tot'])
        cresp       = ncf(tp['g_mult'][:,None]*tp['m']*tp['sdP']/tp['sd_tot'])
        fo_r        = dict(pred=np.full((2,nNL,3),np.nan),ctrl=np.full((2,2),np.nan),rs=np.full(nNL+2,np.nan),
                           binned=np.full((nNL,qbins,2),np.nan),wp=np.full((len(wp_names),2),np.nan))
        for ic,x in enumerate([resp,cresp]):
            fo_r['ctrl'][0,ic]  = corr_finite(x.ravel(),cov_te.ravel())
            fo_r['ctrl'][1,ic]  = corr_finite((x*ratio).ravel(),nc_te.ravel())
            fo_r['rs'][nNL+ic]  = stats.spearmanr(x.ravel(),cov_te.ravel(),nan_policy='omit')[0]
        r_resp      = rowcorr(resp,cov_te)
        for inl,name in enumerate(nl_names):
            g,fp        = tp['gamma'][:,inl][:,None],tp['fprime'][:,inl]/tp['sd_tot']
            PC,DT,full  = ncf(g*tp['sdP']),ncf(fp),ncf(g*fp*tp['sdP'])
            for ip,x in enumerate([PC,DT,full]):
                fo_r['pred'][0,inl,ip] = corr_finite(x.ravel(),cov_te.ravel())
                fo_r['pred'][1,inl,ip] = corr_finite((x*ratio if ip else x).ravel(),nc_te.ravel())
            fo_r['rs'][inl] = stats.spearmanr(full.ravel(),cov_te.ravel(),nan_policy='omit')[0]
            x,y         = (full*ratio).ravel(),nc_te.ravel()
            ok          = np.isfinite(x) & np.isfinite(y)
            q           = np.clip(np.digitize(x[ok],np.percentile(x[ok],np.linspace(0,100,qbins+1)[1:-1])),0,qbins-1)
            for iq in range(qbins):
                if np.any(q==iq):
                    fo_r['binned'][inl,iq] = np.median(x[ok][q==iq]),np.mean(y[ok][q==iq])
            if name in wp_names:    #pairs with both gamma > 0 and a TF slope that varies across stimuli
                keep        = (g[i,0]>0) & (g[j,0]>0) & np.all(np.isfinite(DT),axis=1) & np.all(np.isfinite(cov_te),axis=1) & (np.std(DT,axis=1)>1e-9)
                x,y         = DT[keep],cov_te[keep]
                r           = rowcorr(x,y)
                rsh         = rowcorr(rng.permuted(x,axis=1),y)
                fo_r['wp'][wp_names.index(name)] = np.nanmedian(r),np.nanmedian(rsh)
                if name==main_tf:
                    r_re        = r_resp[keep]
                    r_xz        = rowcorr(x,resp[keep])
                    fo_r['wp_resp'] = np.nanmedian(r_re)
                    fo_r['part']    = np.nanmedian(partialcorr(r,r_re,r_xz)),np.nanmedian(partialcorr(r_re,r,r_xz))
                    n_wp           += np.sum(keep)/2
                    for key,v in zip(['tf','shuffle','resp'],[r,rsh,r_re]):
                        wp_all[key].append(v[np.isfinite(v)].astype(np.float32))
        g           = tp['gamma'][:,imain]
        fo_r['neg'] = np.mean(g<0)
        sg          = np.sign(g[i])+np.sign(g[j])
        ncm         = np.nanmean(nc_te,axis=1)
        fo_r['sign'] = np.array([np.nanmean(ncm[sg==s]) if np.sum(sg==s)>=30 else np.nan for s in [2,0,-2]])
        acc.append(fo_r)
    av          = lambda key: np.mean([a[key] for a in acc],axis=0)
    r_pred[:,ises],r_ctrl[:,ises],rs_full[ises],binned[ises] = av('pred'),av('ctrl'),av('rs'),av('binned')
    r_wp[ises],r_wp_resp[ises],r_wp_part[ises],nc_sign[ises],frac_neg[ises] = av('wp'),av('wp_resp'),av('part'),av('sign'),av('neg')

#%% Print and collect statistics (sessions are the unit of all tests):
def wil(a,b=None):
    x           = a if b is None else a-b
    return stats.wilcoxon(x[np.isfinite(x)])[1]
ms          = lambda x: (np.nanmean(x),np.nanstd(x,ddof=1)/np.sqrt(np.sum(np.isfinite(x))))
def leg_ms(key,x):
    leg(key+'_mean',ms(x)[0]); leg(key+'_sem',ms(x)[1])
leg('n_sessions',nSes); leg('n_neurons',sum(len(s.celldata) for s in sessions)); leg('n_animals',len(set(s.session_id.split('_')[0] for s in sessions)))
leg('n_trials_min',min(s.respmat.shape[1] for s in sessions)); leg('n_trials_max',max(s.respmat.shape[1] for s in sessions)); leg('n_stim',S)
r2_test     = np.concatenate(r2_test)
best        = np.argmax(np.where(np.isfinite(r2_test),r2_test,-np.inf),axis=1)
print('Held-out R2 (median) and % of neurons for which the TF is best:')
for inl,name in enumerate(nl_names):
    print('  %-16s %.4f  %.1f%%' % (name,np.nanmedian(r2_test[:,inl]),100*np.mean(best==inl)))
    leg('best_%s' % nl_labels[inl],np.mean(best==inl))
for io,obs in enumerate(['covariance','correlation']):
    print('Held-out per-stimulus noise %s, r with prediction (PC, DT, both):' % obs)
    for inl,name in enumerate(nl_names):
        print('  %-16s %s' % (name,np.round(r_pred[io,:,inl].mean(axis=0),3)))
    print('  response product %.3f, coupling x response %.3f' % tuple(r_ctrl[io].mean(axis=0)))
    for lab,x in [('PC',r_pred[io,:,imain,0]),('DT',r_pred[io,:,imain,1]),('linear',r_pred[io,:,ilin,2]),('resp',r_ctrl[io,:,0]),('coupresp',r_ctrl[io,:,1])]:
        print('    %s full vs %s: %.3f vs %.3f, p=%.2g, higher in %d/%d' % (main_tf,lab,r_pred[io,:,imain,2].mean(),x.mean(),wil(r_pred[io,:,imain,2],x),np.sum(r_pred[io,:,imain,2]>x),nSes))
        leg_ms('%s_%s' % (obs,lab),x); leg('%s_full_vs_%s_p' % (obs,lab),wil(r_pred[io,:,imain,2],x))
    leg_ms('%s_full' % obs,r_pred[io,:,imain,2])
print('Spearman, covariance:',dict(zip(nl_names+controls,np.round(rs_full.mean(axis=0),3))))
print('Within-pair r (held-out): '+', '.join('%s %.3f (shuffled %.3f)' % (n,*r_wp[:,q].mean(axis=0)) for q,n in enumerate(wp_names)))
qm          = wp_names.index(main_tf)
print('  response product %.3f; TF vs resp p=%.2g (higher in %d/%d); partial r: TF|resp %.3f (p=%.2g), resp|TF %.3f (p=%.2g)' % (
      r_wp_resp.mean(),wil(r_wp[:,qm,0],r_wp_resp),np.sum(r_wp[:,qm,0]>r_wp_resp),nSes,r_wp_part[:,0].mean(),wil(r_wp_part[:,0]),r_wp_part[:,1].mean(),wil(r_wp_part[:,1])))
leg_ms('wp_tf',r_wp[:,qm,0]); leg_ms('wp_shuffle',r_wp[:,qm,1]); leg_ms('wp_resp',r_wp_resp); leg_ms('wp_partial_tf',r_wp_part[:,0]); leg_ms('wp_partial_resp',r_wp_part[:,1])
leg('wp_tf_vs_shuffle_p',wil(r_wp[:,qm,0],r_wp[:,qm,1])); leg('wp_tf_vs_resp_p',wil(r_wp[:,qm,0],r_wp_resp))
leg('wp_partial_tf_p',wil(r_wp_part[:,0])); leg('wp_partial_resp_p',wil(r_wp_part[:,1])); leg('wp_n_pairs',n_wp)
for q,s in enumerate(['pp','pm','mm']):
    leg_ms('sign_%s' % s,nc_sign[:,q]); leg('sign_%s_n' % s,np.sum(np.isfinite(nc_sign[:,q]))); leg('sign_%s_p' % s,wil(nc_sign[np.isfinite(nc_sign[:,q]),q])); leg('sign_%s_nneg' % s,np.sum(nc_sign[:,q]<0))
    print('gamma signs %s: mean NC %.4f +- %.4f, p=%.2g, negative in %d/%d' % (signgroups[q],*ms(nc_sign[:,q]),wil(nc_sign[np.isfinite(nc_sign[:,q]),q]),np.sum(nc_sign[:,q]<0),nSes))
leg('frac_neg_gamma',np.nanmean(frac_neg)); print('Neurons with gamma < 0: %.1f%%' % (100*np.nanmean(frac_neg)))
full5       = np.all(np.isfinite(gosi_y),axis=(1,2,3,4))            #sessions with enough tuned pairs in every bin
gosi_x,gosi_y,amp_y = gosi_x[full5],gosi_y[full5],amp_y[full5]
print('Tuning of the covariance profile, tuned pairs: %d sessions, %d-%d pairs' % (np.sum(full5),gosi_npairs[full5].min(),gosi_npairs[full5].max()))
leg('prof_n',np.sum(full5)); leg('prof_osi_thr',osi_thr); leg('prof_max_pairs',max_pairs); leg('prof_min_pairs',gosi_npairs[full5].min())
for ip,name in enumerate(prof_names):
    for iv,var in enumerate(['ff','sc']):
        for meas,y in [('gosi',gosi_y),('amp',amp_y)]:
            y           = y[:,ip,iv]
            lo,hi       = y[:,0].mean(axis=1),y[:,-1].mean(axis=1)              #lowest, highest bin of the tuning variable
            cl,ch       = y[:,:,0].mean(axis=1),y[:,:,-1].mean(axis=1)          #lowest, highest coupling
            key         = '%s_%s_%s' % (meas,name,var)
            for k2,v in [('lo',lo),('hi',hi),('cl',cl),('ch',ch),('dc',ch-cl),('rx',hi/lo),('rc',ch/cl)]:
                leg_ms(key+'_'+k2,v)
            leg(key+'_px',wil(hi,lo)); leg(key+'_pc',wil(ch,cl))
            print('  %-18s low %.3f high %.3f p=%.2g | coupling low %.3f high %.3f p=%.2g' % (key,lo.mean(),hi.mean(),wil(hi,lo),cl.mean(),ch.mean(),wil(ch,cl)))
#Hockey stick: rise of NC from uncorrelated to similarly tuned pairs, data and TF predictions
lo,hi       = np.abs(sc_bins)<0.11,sc_bins>0.6
rise        = np.nanmean(hockey[:,:,hi],axis=2)-np.nanmean(hockey[:,:,lo],axis=2)
for im,name in enumerate(['Data']+nl_labels):
    ok          = np.isfinite(hockey[:,0]) & np.isfinite(hockey[:,im])
    err         = np.array([np.sqrt(np.mean((hockey[s,im][ok[s]]-hockey[s,0][ok[s]])**2)) for s in range(nSes)])
    print('Hockey stick %-9s NC(SC>0.6)-NC(SC~0) = %.4f +- %.4f, p=%.2g; rmse to data %.4f' % (name,*ms(rise[:,im]),wil(rise[:,im]),err.mean()))
    leg_ms('rise_%s' % name,rise[:,im]); leg('rise_%s_p' % name,wil(rise[:,im]))
leg('rise_n',np.sum(np.isfinite(rise[:,0]))); leg('rise_tf_vs_linear_p',wil(rise[:,1+imain],rise[:,1+ilin]))
risef       = lambda x: np.nanmean(x[:,hi],axis=1)-np.nanmean(x[:,lo],axis=1)
rise_ceil   = risef(hockey_ceil)
top         = len(sc_bins)-1        #signal correlation > 0.9
print('Ceiling (free slope on P per stimulus): rise %.4f +- %.4f; vs data p=%.2g, vs %s p=%.2g' % (*ms(rise_ceil),wil(rise[:,0],rise_ceil),main_tf,wil(rise_ceil,rise[:,1+imain])))
print('Signal correlation > 0.9: data %.3f, %s %.3f, ceiling %.3f' % (np.nanmean(hockey[:,0,top]),main_tf,np.nanmean(hockey[:,1+imain,top]),np.nanmean(hockey_ceil[:,top])))
leg_ms('rise_ceiling',rise_ceil); leg('rise_data_vs_ceiling_p',wil(rise[:,0],rise_ceil)); leg('rise_ceiling_vs_tf_p',wil(rise_ceil,rise[:,1+imain]))
leg_ms('top_data',hockey[:,0,top]); leg_ms('top_tf',hockey[:,1+imain,top]); leg_ms('top_ceiling',hockey_ceil[:,top])
rise_l2l    = np.stack([risef(hockey_l2l[:,q]) for q in range(len(l2l_names))],axis=1)
for q,(name,key) in enumerate(zip(l2l_names,['data','P','cotuned','orth'])):
    print('Held-out neurons, %-15s rise %.4f +- %.4f; SC > 0.9: %.3f' % (name,*ms(rise_l2l[:,q]),np.nanmean(hockey_l2l[:,q,top])))
    leg_ms('l2l_%s' % key,rise_l2l[:,q])
for key,a,b in [('cotuned_vs_P',2,1),('orth_vs_P',3,1),('cotuned_vs_orth',2,3),('data_vs_cotuned',0,2)]:
    diff        = rise_l2l[:,a]-rise_l2l[:,b]; diff = diff[np.isfinite(diff)]
    print('  %s: %.4f, p=%.2g, higher in %d/%d' % (key,diff.mean(),wil(diff),np.sum(diff>0),len(diff)))
    leg('l2l_%s_p' % key,wil(diff)); leg('l2l_%s_npos' % key,np.sum(diff>0)); leg('l2l_n',len(diff))
save_legend_stats(legend_rows,os.path.join(figdir,'legend_stats.csv'))

#%% Not in a figure (removed from Fig 4, 2026-12-30): tuning-dependent noise correlation beyond P
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
clrs_l2l    = ['k','grey','#CC79A7']
h = [shaded_error(ax=ax,x=sc_bins,y=hockey_l2l[:,q],center='mean',error='sem',color=c,linewidth=1) for q,c in enumerate(clrs_l2l)]
ax.set_xlabel('Signal correlation'); ax.set_ylabel('Noise correlation'); ax.set_ylim(bottom=0)
ax.legend(h,['Data','P (any TF)','P + co-tuned neurons'],loc='upper left')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'Hockeystick_beyond_P')

#%% Fig 4d: noise vs signal correlation, data and the predictions of a linear and the nonlinear TF
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
h = [shaded_error(ax=ax,x=sc_bins,y=hockey[:,0],center='mean',error='sem',color='k',linewidth=1)]
for name in ['Linear',main_tf]:
    h.append(shaded_error(ax=ax,x=sc_bins,y=hockey[:,1+nl_names.index(name)],center='mean',error='sem',color=clrs_nl[name],linewidth=1))
ax.set_xlabel('Signal correlation'); ax.set_ylabel('Noise correlation'); ax.set_ylim(bottom=0)
h += ax.plot(sc_bins,np.nanmean(hockey_ceil,axis=0),color='grey',ls='--',lw=1)
ax.legend(h,['Data','Linear TF','%s TF' % main_tf,'Ceiling, any TF of P'],loc='upper left')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'Hockeystick_data_vs_TF')

#%% Fig S4b: predictions of all TF families
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
ax.plot(sc_bins,np.nanmean(hockey[:,0],axis=0),color='k',lw=1.5,label='Data')
for inl,name in enumerate(nl_names):
    ax.plot(sc_bins,np.nanmean(hockey[:,1+inl],axis=0),color=clrs_nl[name],lw=0.75,label=nl_labels[inl])
ax.set_xlabel('Signal correlation'); ax.set_ylabel('Noise correlation'); ax.set_ylim(bottom=0)
ax.legend(loc='upper left',ncol=2,fontsize=4.5,handlelength=1,columnspacing=0.8)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'Hockeystick_all_TFs')

#%% Fig S4e: tuning of the covariance profile (tuned pairs): gOSI set by f'f', amplitude also by the coupling
fig,axes = plt.subplots(1,2,figsize=panel_figsize(2,1))
for ax,iv,y,xlab,ylab in [(axes[0],0,gosi_y,r"gOSI of $f'_i f'_j$",'gOSI of per-stimulus\nnoise covariance'),
                          (axes[1],1,amp_y,'Signal correlation','Tuning amplitude of\nnoise covariance (z²)')]:
    x = gosi_x[:,iv].mean(axis=0)
    h = []
    for c,clr in enumerate(['#9ecae1','#4292c6','#08306b']):
        h.append(shaded_error(ax=ax,x=x,y=y[:,0,iv,:,c],center='mean',error='sem',color=clr,linewidth=1))
        ax.plot(x,y[:,1,iv,:,c].mean(axis=0),color=clr,ls='--',lw=0.75)
    ax.set_xlabel(xlab); ax.set_ylabel(ylab); ax.set_ylim(bottom=0)
axes[0].set_ylim(0,1); axes[0].set_xlim(left=0)
axes[1].legend(h+[plt.Line2D([],[],color='k',lw=1),plt.Line2D([],[],color='k',ls='--',lw=0.75)],
               ['Low coupling','Medium','High','Data','Sigmoid TF'],loc='upper left')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NCprofile_tuning_tunedpairs')

#%% Not in a figure (removed from Fig S4, 2026-12-30): data by response level and by fitted power-law exponent
fig,axes = plt.subplots(1,2,figsize=panel_figsize(2,1),sharey=True)
for isp,(title,labels) in enumerate([('Response at pref. ori.',['Low','High']),('Fitted power-law exponent',['Low','High'])]):
    ax = axes[isp]
    h = [shaded_error(ax=ax,x=sc_bins,y=hockey_split[:,isp,il],center='mean',error='sem',color=c) for il,c in enumerate(['#56B4E9','#E69F00'])]
    ax.set_title(title,fontsize=6); ax.set_xlabel('Signal correlation'); ax.legend(h,labels,loc='upper left')
axes[0].set_ylabel('Noise correlation'); axes[0].set_ylim(bottom=0)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'Hockeystick_by_response_exponent')

#%% Fig 4f: prediction of held-out per-stimulus noise covariance, one dot per session
cols = [(r"Coupling",r_pred[0,:,imain,0],'grey'),(r"TF slope",r_pred[0,:,imain,1],'grey'),
        ('Response',r_ctrl[0,:,0],'grey'),('Linear TF',r_pred[0,:,ilin,2],clrs_nl['Linear']),
        ('Coupling × response',r_ctrl[0,:,1],'#009E73'),('Coupling × TF slope',r_pred[0,:,imain,2],clrs_nl[main_tf])]
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
ax.plot(range(len(cols)),np.stack([c[1] for c in cols]),color='0.8',lw=0.3,zorder=0)
for q,(lab,x,c) in enumerate(cols):
    ax.scatter(np.full(nSes,q),x,s=3,color=c,alpha=0.6,lw=0)
    ax.errorbar(q,ms(x)[0],yerr=ms(x)[1],color='k',marker='_',ms=7,lw=1)
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[0] for c in cols],fontsize=5)
ax.set_ylabel('Held-out noise covariance,\ncorrelation with prediction')
sns.despine(fig=fig,top=True,right=True,offset=3)
rotate_xticks(ax)
plt.tight_layout()
my_savefig(fig,figdir,'NCperstim_prediction_cv')

#%% Fig S4f: all TF families and predictors, covariance and correlation
fig,axes = plt.subplots(1,2,figsize=panel_figsize(2,1))
for io,(ax,title) in enumerate(zip(axes,['Noise covariance','Noise correlation'])):
    for ip,(lab,c) in enumerate(zip(['Coupling','TF slope','Both'],['#56B4E9','#7F7F7F','#D55E00'])):
        y = r_pred[io,:,:,ip]
        ax.bar(np.arange(nNL)+(ip-1)*0.27,y.mean(axis=0),width=0.27,color=c,label=lab,yerr=y.std(axis=0,ddof=1)/np.sqrt(nSes),error_kw=dict(lw=0.5))
    ax.axhline(r_ctrl[io,:,0].mean(),color='k',ls=':',lw=0.75,label='Response')
    ax.axhline(r_ctrl[io,:,1].mean(),color='#009E73',ls='--',lw=0.75,label='Coupling × response')
    ax.set_xticks(range(nNL)); ax.set_xticklabels(nl_labels,rotation=45,ha='right'); ax.set_title(title,fontsize=6)
axes[0].set_ylabel('Correlation with\nheld-out data')
axes[0].set_ylim(top=axes[0].get_ylim()[1]*1.6)
axes[0].legend(ncol=2,fontsize=4.5,loc='upper left',columnspacing=0.8,handlelength=1.2)
sns.despine(fig=fig,top=True,right=True,offset=3)
for ax in axes: rotate_xticks(ax)
plt.tight_layout()
my_savefig(fig,figdir,'NCperstim_prediction_cv_allTF')

#%% Fig S4d: observed vs predicted noise correlation (held-out), absolute units
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
for name in ['Linear','Power-law (p=2)','Softplus','Sigmoid']:
    b = np.nanmean(binned[:,nl_names.index(name)],axis=0)
    ax.plot(b[:,0],b[:,1],'o-',ms=1.5,lw=0.75,color=clrs_nl[name],label=nl_labels[nl_names.index(name)])
lim = [np.nanmin(np.nanmean(binned,axis=0)[...,1])-0.01,np.nanmax(np.nanmean(binned,axis=0)[...,1])+0.02]
ax.plot(lim,lim,color='k',ls='--',lw=0.5)
ax.set_xlim(lim[0],2*lim[1])     #the highest bins of the linear TF fall outside
ax.set_xlabel('Predicted noise correlation'); ax.set_ylabel('Observed (held-out)'); ax.legend(loc='lower right')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NCperstim_observed_vs_predicted_cv')

#%% Fig 4g: within a pair, covariance across stimuli vs the product of TF slopes, response-product control, shuffle
fig,axes = plt.subplots(1,2,figsize=panel_figsize(),gridspec_kw={'width_ratios':[1.2,1]})
specs = [('tf','TF slope',clrs_nl[main_tf],r_wp[:,qm,0]),('resp','Response','#009E73',r_wp_resp),('shuffle','Shuffled','grey',r_wp[:,qm,1])]
for key,lab,c,_ in specs:
    axes[0].hist(np.concatenate(wp_all[key]),bins=np.linspace(-1,1,41),histtype='step',density=True,color=c,lw=0.75)
axes[0].axvline(0,color='k',ls=':',lw=0.5); axes[0].set_xlabel('Within-pair r'); axes[0].set_ylabel('Density'); axes[0].set_xticks([-1,0,1])
axes[1].plot(range(3),np.stack([s[3] for s in specs]),color='0.8',lw=0.3,zorder=0)
for q,(_,lab,c,x) in enumerate(specs):
    axes[1].scatter(np.full(nSes,q),x,s=3,color=c,alpha=0.6,lw=0)
    axes[1].errorbar(q,ms(x)[0],yerr=ms(x)[1],color='k',marker='_',ms=6,lw=1)
axes[1].axhline(0,color='k',ls=':',lw=0.5); axes[1].set_ylabel('Median r per session')
axes[1].set_xticks(range(3)); axes[1].set_xticklabels([s[1] for s in specs],rotation=45,ha='right',fontsize=5)
sns.despine(fig=fig,top=True,right=True,offset=3)
for t,s in zip(axes[1].get_xticklabels(),specs): t.set_color(s[2])
rotate_xticks(axes[1])
plt.tight_layout()
my_savefig(fig,figdir,'NCperstim_withinpair_cv')

#%% Fig S4g: noise correlation by the sign of the two input couplings
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
for q in range(3):
    ax.scatter(np.full(nSes,q)+rng.uniform(-0.1,0.1,nSes),nc_sign[:,q],s=4,color='grey',alpha=0.6,lw=0)
    ax.errorbar(q,ms(nc_sign[:,q])[0],yerr=ms(nc_sign[:,q])[1],color='k',marker='o',ms=3,lw=1)
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xticks(range(3)); ax.set_xticklabels(signgroups); ax.set_xlabel(r'Sign of $\gamma_i$, $\gamma_j$'); ax.set_ylabel('Noise correlation (held-out)')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NC_by_couplingsign_cv')

#%% Example pairs (example session). Covariance from all trials, TF slopes: mean of the two half fits.
ses         = [s for s in sessions if s.session_id==example_session_id][0]
d           = prepare(ses)
R,sid,S,oris = d['R'],d['sid'],d['S'],d['oris']
m,sd        = stim_stats(R,sid,S)
g           = d['fit']['tf_gamma'][:,:,imain]
fp          = d['fit']['tf_fprime'][:,:,imain].mean(axis=1)
pref        = np.argmax(m,axis=1)
tv,pc       = ses.celldata['tuning_var'].to_numpy(),ses.celldata['pop_coupling'].to_numpy()
cand        = np.where((tv>np.percentile(tv,75)) & (pc>np.percentile(pc,200/3)) & np.all(g>0,axis=1))[0]
ii,jj       = np.meshgrid(cand,cand,indexing='ij'); ii,jj = ii[ii<jj],jj[ii<jj]
dori        = np.abs(np.mod(oris[pref[ii]]-oris[pref[jj]]+90,180)-90)
NCk         = np.empty((len(ii),S))
for k in range(S):
    z           = perstim_z(R,sid,k)
    NCk[:,k]    = np.einsum('ij,ij->i',z[ii],z[jj])/z.shape[1]
sdz         = sd/R.std(axis=1,keepdims=True)
cov         = NCk*sdz[ii]*sdz[jj]
DT          = fp[ii]*fp[jj]
r_ex        = rowcorr(DT,cov)

def pick(sel,q,by):
    """Example pair at the q-th percentile of `by` among the selected pairs (not the best pair)."""
    idx         = np.where(sel)[0]
    return idx[np.argsort(by[idx])[int(q/100*(len(idx)-1))]]
ncm         = NCk.mean(axis=1)
ex_co       = pick((dori==0) & np.isfinite(r_ex),75,r_ex)
ex_orth     = pick((dori==90) & np.isfinite(r_ex),50,ncm)
print('Example pairs: co-tuned %d,%d (r=%.2f, NC %.2f), orthogonal %d,%d (NC %.2f); %d co-tuned candidates, r median %.2f' % (
      ii[ex_co],jj[ex_co],r_ex[ex_co],ncm[ex_co],ii[ex_orth],jj[ex_orth],ncm[ex_orth],np.sum(dori==0),np.nanmedian(r_ex[dori==0])))
leg('ex_r',r_ex[ex_co]); leg('ex_nc_co',ncm[ex_co]); leg('ex_nc_orth',ncm[ex_orth])
save_legend_stats(legend_rows,os.path.join(figdir,'legend_stats.csv'))

#%% Fig 4e: co-tuned pair, covariance per orientation with the product of TF slopes (top) and tuning curves (bottom)
fig,axes = plt.subplots(2,1,figsize=panel_figsize(),sharex=True,gridspec_kw={'height_ratios':[1.6,1]})
ax = axes[0]
ax.plot(oris,cov[ex_co],'k-o',ms=1.5,lw=0.75,label='Noise cov. (data)')
b = np.polyfit(DT[ex_co],cov[ex_co],1)
ax.plot(oris,np.polyval(b,DT[ex_co]),color=clrs_nl[main_tf],lw=1,label=r"$f'_i f'_j$ (scaled)")
ax.set_ylabel('Noise cov. (z)'); ax.set_ylim(top=ax.get_ylim()[1]*1.15); ax.legend(loc='upper right',bbox_to_anchor=(1.08,1.05),fontsize=4.5,handlelength=0.9,handletextpad=0.4)
for n,ls in [(ii[ex_co],'-'),(jj[ex_co],'--')]:
    axes[1].plot(oris,m[n]/m[n].max(),color='grey',ls=ls,lw=0.75)
axes[1].set_ylabel('Response\n(norm.)'); axes[1].set_ylim(bottom=0); axes[1].set_xlabel('Direction (deg)'); axes[1].set_xticks([0,90,180,270])
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'Example_pair_cov_vs_TFslope')

#%% Fig S4a,c: example pairs in detail
pal = np.tile(sns.color_palette('husl',S//2),(2,1))
for lab,ex in [('cotuned',ex_co),('orthogonal',ex_orth)]:
    a,b = ii[ex],jj[ex]
    fig,axes = plt.subplots(1,3,figsize=panel_figsize(3,1))
    for n,ls,c in [(a,'-','k'),(b,'--','grey')]:
        axes[0].errorbar(oris,m[n]/m[n].max(),yerr=sd[n]/m[n].max()/np.sqrt(np.bincount(sid)),color=c,ls=ls,lw=0.75,elinewidth=0.5)
    axes[0].set_xlabel('Direction (deg)'); axes[0].set_ylabel('Mean response (norm.)'); axes[0].set_xticks([0,90,180,270]); axes[0].set_ylim(bottom=0)
    axes[0].set_ylim(top=1.5); axes[0].set_yticks([0,0.5,1]); axes[0].legend(['Neuron 1','Neuron 2'],loc='upper right',ncol=2)
    za,zb = zscore(R[a]),zscore(R[b])
    for k in range(S):
        za[sid==k] -= za[sid==k].mean(); zb[sid==k] -= zb[sid==k].mean()
    axes[1].scatter(za,zb,s=1.5,c=pal[sid],alpha=0.4,lw=0,rasterized=True)
    axes[1].set_xlabel('Residual, neuron 1 (z)'); axes[1].set_ylabel('Residual, neuron 2 (z)')
    axes[1].set_xlim(np.percentile(za,[0.1,99.7])); axes[1].set_ylim(np.percentile(zb,[0.1,99.7]))
    axes[2].plot(oris,NCk[ex],color='grey',lw=0.75,zorder=1); axes[2].scatter(oris,NCk[ex],c=pal,s=8,lw=0,zorder=2); axes[2].axhline(0,color='k',ls=':',lw=0.5)
    axes[2].set_xlabel('Direction (deg)'); axes[2].set_ylabel('Per-stimulus noise correlation'); axes[2].set_xticks([0,90,180,270])
    axes[2].set_ylim(min(-0.2,NCk[ex].min()-0.05),max(0.8,NCk[ex].max()+0.05))
    sns.despine(fig=fig,top=True,right=True,offset=3)
    plt.tight_layout()
    my_savefig(fig,figdir,'Example_pair_%s' % lab)
