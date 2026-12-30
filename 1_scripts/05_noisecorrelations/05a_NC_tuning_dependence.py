"""
Tuning-dependent noise correlations between V1 neurons in grating sessions (dataset A_2, V1 only):
noise correlation as a function of the difference in preferred orientation for untuned and tuned
neurons, noise correlation as a function of signal correlation and joint population coupling (product
of the two neurons' population coupling), the OSI distribution (plan 6.4.1), and tuning dependence split
by co-tuning and co-coupling (plan 6.4.2). The across-area versions are in 07b.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import binned_statistic,binned_statistic_2d

from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.corr_lib import *
from sharedgain.utils.params import params
from sharedgain.figlib import save_legend_stats
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('05a_NC_tuning_dependence','out')

#%% Load dataset A (grating sessions; tuning metrics and population coupling already in celldata):
dataset_name = 'dataset_A_2_V1only'
data        = np.load(os.path.join(pipeline_dir('00a_create_datasets','store'),dataset_name + '.npz'),allow_pickle=True)
sessions    = data['sessions']
nSessions   = len(sessions)

oris        = np.sort(sessions[0].trialdata['Orientation'].unique())
legend_rows = []    #(tag, key, value) for the legend of Fig 4
np.random.seed(0)   #split-half signal correlation and jitter

#%% ########################## Compute signal and noise correlations: ###################################
# signal correlation: split-half; noise correlation: computed per orientation, then averaged
sessions    = compute_signal_noise_correlation(sessions,filter_stationary=False,uppertriangular=False)

#%% #########################################################################################
# Noise correlations as a function of the difference in preferred direction, for all neurons and
# for the bottom and top tuned neurons (tuning_var percentiles)

extremefrac = 15
binedges    = np.arange(0,360+22.5,22.5)-22.5/2
tunelabels  = ['All','Untuned','Tuned']
data        = np.full((nSessions,len(oris),len(tunelabels)),np.nan)

for ises in range(nSessions):
    celldata    = sessions[ises].celldata
    sessions[ises].delta_pref = np.abs(np.subtract.outer(celldata['pref_ori'].values,celldata['pref_ori'].values))

    idx_unt     = celldata['tuning_var']<np.percentile(celldata['tuning_var'],extremefrac)
    idx_tune    = celldata['tuning_var']>np.percentile(celldata['tuning_var'],100-extremefrac)
    tunefilters = [np.ones((len(celldata),len(celldata)),dtype=bool),
                   np.outer(idx_unt,idx_unt),
                   np.outer(idx_tune,idx_tune)]

    nanfilter   = np.all((~np.isnan(sessions[ises].noise_corr),~np.isnan(sessions[ises].delta_pref)),axis=0)

    for itune,tunefilter in enumerate(tunefilters):
        cellfilter  = np.all((tunefilter,nanfilter),axis=0)
        if np.sum(cellfilter)>0:
            data[ises,:,itune] = binned_statistic(x=sessions[ises].delta_pref[cellfilter].flatten(),
                                        values=sessions[ises].noise_corr[cellfilter].flatten(),
                                        statistic='mean',bins=binedges)[0]

#%% Untuned vs tuned neurons:
clrs    = ['black','blue','green']

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
handles = []
for itune in [0,1,2]:
    handles.append(shaded_error(ax=ax,x=oris,y=np.roll(data[:,:,itune],8,axis=1),center='mean',error='std',color=clrs[itune]))
ax.set_xlabel(r'$\Delta$ pref. ori')
ax.set_ylabel('noise correlation')
ax.set_ylim([0,my_ceil(np.nanmax(data[:,:,:]),2)])
ax.legend(handles,tunelabels,frameon=False,loc='upper right')
sns.despine(trim=False,top=True,right=True,offset=3)
ax.set_xticks(oris[::2],(oris[::2]-180).astype(int),rotation=45)
ax.set_xlim([0,360])
plt.tight_layout()
my_savefig(fig, figdir, 'NC_deltaOri_V1_tuningperc_%dsessions' % (nSessions))

#%% #########################################################################################
# Noise correlation as a function of signal correlation and joint coupling (pop_coupling_i * pop_coupling_j)

for ises,ses in enumerate(sessions):
    sessions[ises].joint_coupling = np.outer(ses.celldata['pop_coupling'].values,ses.celldata['pop_coupling'].values)

#%% Example session: scatter of noise correlation vs joint coupling and vs signal correlation (tuned pairs)
ises        = 0
tunethr     = 0.5
subsample   = 100
idx_N       = np.outer(sessions[ises].celldata['OSI']>tunethr,sessions[ises].celldata['OSI']>tunethr)

fig,axes = plt.subplots(1,2,figsize=panel_figsize(2,1))
ax = axes[0]
ax.scatter(sessions[ises].joint_coupling[idx_N].flatten()[::subsample],sessions[ises].noise_corr[idx_N].flatten()[::subsample],c='k',s=1)
ax.set_xlabel('Joint coupling')
ax.set_ylabel('Noise correlation')
ax = axes[1]
ax.scatter(sessions[ises].sig_corr[idx_N].flatten()[::subsample],sessions[ises].noise_corr[idx_N].flatten()[::subsample],c='k',s=1)
ax.set_xlabel('Signal correlation')
ax.set_ylabel('Noise correlation')
sns.despine(fig=fig, top=True, right=True,offset=3)
plt.tight_layout()

#%% 2D binned map: mean noise correlation per (signal correlation, joint coupling) bin
x,y         = [np.linspace(-1,1,20),np.linspace(-0.15,0.5,20)] #x: signal correlation, y: joint coupling
X,Y         = np.meshgrid(y,x)

data2d      = np.full((nSessions,len(x)-1,len(y)-1),np.nan)
for ises in range(nSessions):
    tunefilter  = np.outer(sessions[ises].celldata['OSI']>tunethr,sessions[ises].celldata['OSI']>tunethr)
    nanfilter   = np.all((~np.isnan(sessions[ises].sig_corr),
                          ~np.isnan(sessions[ises].joint_coupling),
                          ~np.isnan(sessions[ises].noise_corr)),axis=0)
    cellfilter  = np.all((tunefilter,nanfilter),axis=0)
    if np.sum(cellfilter)>0:
        data2d[ises,:,:] = binned_statistic_2d(sessions[ises].sig_corr[cellfilter].flatten(),
                                                    sessions[ises].joint_coupling[cellfilter].flatten(),
                                                    sessions[ises].noise_corr[cellfilter].flatten(),
                                                    statistic='mean', bins=[x,y])[0]

#%%
cmaplim = 0.5
fig,axes = plt.subplots(1,figsize=panel_figsize())
ax = axes
pcm = ax.pcolor(X,Y,np.nanmean(data2d[:,:,:],axis=0),vmin=-cmaplim,vmax=cmaplim,cmap='bwr')
ax.set_facecolor('gray')
ax.set_ylabel('Signal correlation')
ax.set_xlabel('Joint coupling')
ax.axhline(0,c='k',lw=0.25,ls='--')
ax.axvline(0,c='k',lw=0.25,ls='--')
cb_ax = fig.add_axes([0.98, 0.5, 0.01, 0.3])
cb = fig.colorbar(pcm, cax=cb_ax, shrink=0.5)
cb.ax.tick_params(labelsize=7)
sns.despine(fig=fig, top=True, right=True,offset=3)
fig.tight_layout()
my_savefig(fig,figdir,'GR_Signal_Coupling_NC_V1_%dsessions' % (nSessions))

#%% Fig 4c: the same map as a single panel, with the partial dependence on each factor per session
partial     = np.full((nSessions,2),np.nan) #Spearman-like: r of ranks NC ~ joint coupling, signal correlation (multiple regression)
npairs_map  = 0
for ises,ses in enumerate(sessions):
    tuned       = (ses.celldata['OSI']>tunethr).to_numpy()
    iu          = np.triu_indices(np.sum(tuned),k=1)
    vals        = [m[np.ix_(tuned,tuned)][iu] for m in (ses.joint_coupling,ses.sig_corr,ses.noise_corr)]
    ok          = np.all(np.isfinite(vals),axis=0)
    npairs_map += np.sum(ok)
    jc,sc,nc    = [stats.zscore(stats.rankdata(v[ok])) for v in vals]
    partial[ises] = np.linalg.lstsq(np.column_stack([jc,sc]),nc,rcond=None)[0]
for q,key in enumerate(['jc','sc']):
    p           = stats.wilcoxon(partial[:,q])[1]
    print('NC (ranks) ~ %s: beta %.3f +- %.3f, p=%.2g' % (key,partial[:,q].mean(),partial[:,q].std(ddof=1)/np.sqrt(nSessions),p))
    legend_rows += [('A2_V1','map_beta_%s_mean'%key,partial[:,q].mean()),('A2_V1','map_beta_%s_sem'%key,partial[:,q].std(ddof=1)/np.sqrt(nSessions)),('A2_V1','map_beta_%s_p'%key,p)]
legend_rows += [('A2_V1','map_n_pairs',npairs_map),('A2_V1','map_osi_thr',tunethr)]

fig,ax = plt.subplots(1,1,figsize=panel_figsize())
pcm = ax.pcolormesh(y,x,np.nanmean(data2d,axis=0),vmin=-cmaplim,vmax=cmaplim,cmap='RdBu_r',rasterized=True)
ax.set_facecolor('0.85')
ax.axhline(0,c='k',lw=0.5,ls=':'); ax.axvline(0,c='k',lw=0.5,ls=':')
ax.set_xlabel('Joint population coupling'); ax.set_ylabel('Signal correlation')
cb = fig.colorbar(pcm,ax=ax,shrink=0.7,ticks=[-cmaplim,0,cmaplim]); cb.set_label('Noise correlation'); cb.outline.set_linewidth(0.5)
sns.despine(ax=ax,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NC_map_signalcorr_coupling_V1')

#%% OSI distribution (analysis plan 6.4.1): skewed, with few strongly tuned neurons
celldata_all = pd.concat([ses.celldata for ses in sessions]).reset_index(drop=True)
fig,axes = plt.subplots(1,2,figsize=panel_figsize(2,1))
for ax,metric in zip(axes,['OSI','gOSI']):
    vals = celldata_all[metric].dropna().to_numpy()
    ax.hist(vals,bins=np.arange(0,1.0001,0.025),color='grey',density=True)
    ax.axvline(np.median(vals),color='k',ls='--',lw=0.75)
    ax.set_xlabel(metric)
    ax.set_title('median %.2f, skew %.2f' % (np.median(vals),stats.skew(vals)),fontsize=7)
    print('%s: median %.3f, skewness %.2f, fraction > 0.5: %.3f (n=%d neurons)' % (
          metric,np.median(vals),stats.skew(vals),np.mean(vals>0.5),len(vals)))
axes[0].set_ylabel('Density')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'OSI_distribution_%dsessions' % nSessions)

#%% Tuning dependence only for co-tuned AND co-coupled pairs (analysis plan 6.4.2)
# Per session, neurons are tuned / untuned (top / bottom tercile of tuning_var) and coupled / uncoupled
# (top / bottom tercile of pop_coupling). Pairs where both neurons are in the same tuning and coupling
# class form four groups. Noise correlation is binned by the difference in preferred orientation
# (0-90 deg, direction ignored). Prediction: tuning dependence only for co-tuned, co-coupled pairs.
grouplabels     = ['Tuned, coupled','Tuned, uncoupled','Untuned, coupled','Untuned, uncoupled']
dori_bins       = np.arange(0,90+22.5,22.5)
dori_binedges   = np.append(dori_bins-11.25,90+11.25)
data_groups     = np.full((nSessions,len(grouplabels),len(dori_bins)),np.nan)
min_pairs       = 20

for ises,ses in enumerate(sessions):
    celldata    = ses.celldata
    dori        = np.abs(np.subtract.outer(celldata['pref_ori'].values,celldata['pref_ori'].values))
    dori        = np.abs(np.mod(dori+90,180)-90)    #orientation difference 0-90 deg
    tv,pc       = celldata['tuning_var'].values,celldata['pop_coupling'].values
    tuned       = tv>np.nanpercentile(tv,200/3)
    untuned     = tv<np.nanpercentile(tv,100/3)
    coupled     = pc>np.nanpercentile(pc,200/3)
    uncoupled   = pc<np.nanpercentile(pc,100/3)
    nanfilter   = ~np.isnan(ses.noise_corr) & ~np.eye(len(celldata),dtype=bool)
    for igroup,(tfilt,cfilt) in enumerate([(tuned,coupled),(tuned,uncoupled),(untuned,coupled),(untuned,uncoupled)]):
        nfilt       = tfilt & cfilt
        pairfilter  = np.outer(nfilt,nfilt) & nanfilter
        if np.sum(pairfilter)==0:
            continue
        binmean     = binned_statistic(dori[pairfilter],ses.noise_corr[pairfilter],statistic='mean',bins=dori_binedges)[0]
        bincount    = binned_statistic(dori[pairfilter],ses.noise_corr[pairfilter],statistic='count',bins=dori_binedges)[0]
        binmean[bincount<min_pairs] = np.nan
        data_groups[ises,igroup,:] = binmean

#Tuning modulation of noise correlation: NC(co-tuned, 0 deg) - NC(orthogonal, 90 deg), per session:
tunemod = data_groups[:,:,0] - data_groups[:,:,-1]

#%% Plot the four groups:
clrs_groups = ['#D55E00','#E69F00','#0072B2','#56B4E9']
fig,axes = plt.subplots(1,2,figsize=panel_figsize(2,1),gridspec_kw={'width_ratios':[1.4,1]})
ax = axes[0]
handles = []
for igroup in range(len(grouplabels)):
    handles.append(shaded_error(ax=ax,x=dori_bins,y=data_groups[:,igroup,:],center='mean',error='sem',color=clrs_groups[igroup]))
ax.set_xlabel(r'$\Delta$ pref. ori (deg)')
ax.set_ylabel('Noise correlation')
ax.set_xticks(dori_bins[::2])
ax.legend(handles,grouplabels,frameon=False,fontsize=5,loc='center left',bbox_to_anchor=(0.0,0.5),handlelength=1,labelspacing=0.2)

ax = axes[1]
for igroup in range(len(grouplabels)):
    vals = tunemod[:,igroup]
    ax.scatter(np.full(nSessions,igroup)+np.random.uniform(-0.1,0.1,nSessions),vals,s=4,color=clrs_groups[igroup],alpha=0.6)
    ax.errorbar(igroup,np.nanmean(vals),yerr=np.nanstd(vals)/np.sqrt(np.sum(~np.isnan(vals))),color='k',marker='o',ms=3)
    vals = vals[~np.isnan(vals)]
    if len(vals)>=5:
        p = stats.wilcoxon(vals)[1]
        ax.text(igroup,np.nanmax(tunemod)*1.1,'%s' % ('***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'n.s.'),ha='center',fontsize=6)
        print('%s: NC(0) - NC(90) = %.4f +- %.4f (mean +- sem, n=%d sessions), Wilcoxon p=%.2g' % (
              grouplabels[igroup],np.mean(vals),np.std(vals)/np.sqrt(len(vals)),len(vals),p))
ax.axhline(0,color='k',ls=':',lw=0.5)
ax.set_xticks(range(len(grouplabels)))
ax.set_xticklabels(['T,C','T,U','U,C','U,U'],fontsize=6)    #tuned/untuned, coupled/uncoupled
ax.set_ylabel(r'NC(0$^\circ$) - NC(90$^\circ$)')
sns.despine(fig=fig,top=True,right=True,offset=3)
for ticklabel,clr in zip(ax.get_xticklabels(),clrs_groups): #after despine, which resets tick properties
    ticklabel.set_color(clr)
plt.tight_layout()
my_savefig(fig,figdir,'NC_deltaOri_tuned_coupled_groups_%dsessions' % nSessions)

#Is tuning modulation larger for co-tuned coupled than co-tuned uncoupled pairs?
ok = ~np.isnan(tunemod[:,0]) & ~np.isnan(tunemod[:,1])
print('Tuned coupled vs tuned uncoupled: Wilcoxon signed-rank p=%.2g (n=%d sessions)' % (stats.wilcoxon(tunemod[ok,0],tunemod[ok,1])[1],np.sum(ok)))

#%% Fig 4b: the four groups as a single panel, with legend statistics
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
handles = [shaded_error(ax=ax,x=dori_bins,y=data_groups[:,ig,:],center='mean',error='sem',color=clrs_groups[ig],linewidth=1) for ig in range(4)]
ax.set_xlabel(r'$\Delta$ pref. orientation (deg)'); ax.set_ylabel('Noise correlation')
ax.set_xticks([0,45,90]); ax.set_ylim(-0.012,0.17)
for ig,(xt,yt,ha,va) in enumerate([(90,0.066,'right','top'),(20,0.030,'left','bottom'),(90,0.137,'right','bottom'),(0,0.005,'left','top')]):
    ax.text(xt,yt,grouplabels[ig],color=clrs_groups[ig],fontsize=5,ha=ha,va=va)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,figdir,'NC_deltaOri_tuned_coupled_groups_panel')

for ig,key in enumerate(['TC','TU','UC','UU']):
    v = tunemod[~np.isnan(tunemod[:,ig]),ig]
    legend_rows += [('A2_V1','tunemod_%s_mean'%key,v.mean()),('A2_V1','tunemod_%s_sem'%key,v.std(ddof=1)/np.sqrt(len(v))),
                    ('A2_V1','tunemod_%s_p'%key,stats.wilcoxon(v)[1]),('A2_V1','tunemod_%s_n'%key,len(v))]
legend_rows.append(('A2_V1','tunemod_TC_vs_TU_p',stats.wilcoxon(tunemod[ok,0],tunemod[ok,1])[1]))
save_legend_stats(legend_rows,os.path.join(figdir,'legend_stats.csv'))
