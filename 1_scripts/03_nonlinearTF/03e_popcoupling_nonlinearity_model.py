"""
Model simulations: how different transfer-function nonlinearities (ReLU, softplus,
sigmoid, power law, exponential, ...) turn an additive population-rate input into apparent
gain changes, compared for weakly and strongly population-coupled model neurons.
"""

#%% 
import os
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import vonmises
from sklearn.decomposition import PCA


from sharedgain.utils.gain_lib import * 
from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('03e_popcoupling_nonlinearity_model','out')

#%% Define nonlinearities:

def lin(x):
    return x

def relu(x):
    return np.maximum(0, x)

def softplus(x, beta=1.0):
    return np.log1p(np.exp(beta * x)) / beta

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def exp(x):
    return np.maximum(0, np.exp(x) - 1)  # Shifted to be zero at x=0

def tanh(x):
    return np.tanh((x))+1  # Shifted to be zero at x=0

def powerlaw(x, p=2):
    return np.maximum(0, x) ** p



#%%
def tuning_input(stim, pref=0.0, width=1.0, gain=1.0):
    return gain * np.exp(-(stim - pref)**2 / (2 * width**2))


#%%
def simulate_responses(
    x,
    nonlinearity,
    noise_std=0.2,
    n_trials=1000
):
    responses = []
    for _ in range(n_trials):
        noisy_x = x + np.random.normal(0, noise_std, size=x.shape)
        y = nonlinearity(noisy_x)
        responses.append(y)
    return np.array(responses)

#%% Show transfer functions for different nonlinearities:
nonlinearities = [lin, relu, lambda x: softplus(x, beta=2), 
                sigmoid, tanh, lambda x: powerlaw(x, p=2), exp]
nonlinearity_names = ['Linear', 'ReLU', 'Softplus', 'Sigmoid', 'Tanh', 'Power-law (p=2)', 'Exp']
nnonlinearities = len(nonlinearities)

operating_range = np.array([[0,1],
                            [-0.5,1],
                            [-3,3],
                            [-5,5],
                            [-2.5,2.5],
                            [-.5,3],
                            [-.5,2]])

fig, axes = plt.subplots(3,3,figsize=panel_figsize(3,3))
axes = axes.flatten()
x = np.linspace(-10, 10, 100)
x = np.linspace(-5, 5, 100)
# x = np.linspace(-1, 1, 100)

for i, nonlinearity in enumerate(nonlinearities):
    ax = axes[i]
    y = nonlinearity(x)
    ax.plot(x, y)
    ax.set_title(nonlinearity_names[i])
    ax.set_xlabel('Input')
    ax.set_ylabel('Output')
    ax.grid()
plt.tight_layout()
sns.despine(offset=3)
# my_savefig(plt.gcf(),figdir,f'{nonlinearity_names[i]}_Nonlinearity_TransferFunction')
# my_savefig(fig,figdir,f'Tranfer_functions_overview')

#%% Show gain as well: 


#%% Plotting:

nonlinearities = [lin, relu, softplus, sigmoid, tanh, lambda x: powerlaw(x, p=2), exp]
nonlinearity_names = ['Linear', 'ReLU', 'Softplus', 'Sigmoid', 'Tanh', 'Power-law (p=2)', 'Exp']
nnonlinearities = len(nonlinearities)

tuninglevels = np.linspace(0.1, 1.0, 5)
ntuninglevels = len(tuninglevels)

fig, axes = plt.subplots(ntuninglevels, nnonlinearities, figsize=panel_figsize(nnonlinearities,ntuninglevels), 
                         sharex=True, sharey='col')
for i, nonlinearity in enumerate(nonlinearities):
    for j, gain in enumerate(tuninglevels):
        stim = np.linspace(-5, 5, 100)
        input = tuning_input(stim, pref=0.0, width=1.0, gain=gain) * gain

        input /= np.max(input) 
        input *= (operating_range[i,1] -  operating_range[i,0])
        input += operating_range[i,0]

        # responses = simulate_responses(input, lambda x: nonlinearity(x * gain), noise_std=0.2, n_trials=1000)
        responses = simulate_responses(input, lambda x: nonlinearity(x), noise_std=0.2, n_trials=1000)
        mean_response = responses.mean(axis=0)
        std_response = responses.std(axis=0)
        # variance = responses.var(axis=0)
        # fano_factor = variance / (mean_response + 1e-9)

        ax = axes[j, i]
        ax.plot(stim, mean_response, label='Mean Response')
        ax.fill_between(stim, mean_response - std_response, mean_response + std_response, alpha=0.3, label='±1 Std Dev')
        # ax.plot(stim, variance, label='Variance')
        # ax.plot(stim, fano_factor, label='Fano Factor')
        ax.set_title(f'{nonlinearity_names[i]} (Gain={gain:.1f})')
        # ax.legend(
plt.tight_layout()
sns.despine(fig=fig,right=True,top=True,offset=3)
# my_savefig(fig,figdir,'Nonlinearity_Simulation_PopCouplingModel')

#%% Now for each nonlinearity, compare for neurons with high vs low poppulation rate and population coupling:

#%% Plotting:
ntuninglevels = 5
tuninglevels = np.linspace(0, 1.0, ntuninglevels)
stim = np.linspace(-5, 5, 100)

npopmodulations = 5
# popmodulation = np.linspace(0,1,npopmodulations) #simulate different levels of population modulation
popmodulations = np.linspace(0,0.5,npopmodulations) #simulate different levels of population modulation

fig, axes = plt.subplots(ntuninglevels, npopmodulations, figsize=panel_figsize(npopmodulations,ntuninglevels), sharex=True, sharey=True)
for ip, popmod in enumerate(popmodulations):
    for ituning, tuning in enumerate(tuninglevels):
        ax = axes[ituning, ip]
        input = tuning_input(stim, pref=0.0, width=1.0, gain=tuning)
        ax.plot(stim, input, label='Low', color='blue')

        responses = simulate_responses(input, lambda x: nonlinearity(x * tuning), noise_std=0.2, n_trials=1000)

        ax.plot(stim, input + popmod, label='High', color='orange')
        ax.set_title(f'{popmod} (Gain={tuning:.1f})')
plt.tight_layout()
sns.despine(fig=fig,right=True,top=True,offset=3)
# my_savefig(fig,figdir,'Nonlinearity_Simulation_PopCouplingModel')

#%% Plotting:

nonlinearity_names = ['Linear', 'ReLU', 'Softplus', 'Sigmoid', 'Tanh', 'Power-law (p=2)','Exp']
nonlinearities = [lin, relu, softplus, sigmoid, tanh, lambda x: powerlaw(x, p=2),exp]

nnonlinearities = len(nonlinearities)

ntuninglevels = 5
tuninglevels = np.linspace(0, 1.0, ntuninglevels)
# tuninglevels = np.logspace(-2,0.1, ntuninglevels)
stim = np.linspace(-5, 5, 100)

npopcouplings = 5
# popmodulation = np.linspace(0,1,npopmodulations) #simulate different levels of population modulation
popcouplings = np.linspace(0,1,npopcouplings) #simulate different levels of population modulation
# popmodulations = np.logspace(-2,0,npopmodulations) #simulate different levels of population modulation

npoprates = 5
poprates = np.linspace(0,1,npoprates) #simulate different levels of population modulation
clrs_poprate    = get_clr_poprate_bins(npoprates)

for inonlin, nonlinearity in enumerate(nonlinearities):
    fig, axes = plt.subplots(ntuninglevels, npopcouplings, figsize=panel_figsize(npopcouplings,ntuninglevels), sharex=True, sharey=True)

    for ipc, popcoupling in enumerate(popcouplings):
        for ituning, tuning in enumerate(tuninglevels):
            ax = axes[ituning, ipc]
            input = tuning_input(stim, pref=0.0, width=1.0, gain=tuning)
            for ipoprate,poprate in enumerate(poprates):
                popmod = popcoupling * poprate
                
                scaledinput = input * tuning + popmod
                # scaledinput /= np.max(scaledinput) 
                scaledinput *= (operating_range[i,1] -  operating_range[i,0])
                scaledinput += operating_range[i,0]

                responses = simulate_responses(scaledinput, nonlinearity, noise_std=0.2, n_trials=1000)
                
                mean_response = responses.mean(axis=0)
                std_response = responses.std(axis=0)

                ax.plot(stim, mean_response, label='Low', color=clrs_poprate[ipoprate])
                # ax.fill_between(stim, mean_response - std_response, mean_response + std_response, alpha=0.3,
                                # label='±1 Std Dev', color=clrs_poprate[ipoprate])
            plt.suptitle(nonlinearity_names[inonlin])
            # ax.legend(
    plt.tight_layout()
    sns.despine(fig=fig,right=True,top=True,offset=3)
    my_savefig(fig,figdir,f'Simulation_TuningCurve_HeterogeneousPopCoupling_Model_{nonlinearity_names[inonlin]}')

#%% 

def visualize_tuning_curve_with_popcoupling(tuning=1.0, offset=0.0, popmod = 0.3, nonlinearity=sigmoid,operating_range=[-3,3]):
    nstim = 7
    markersize = 75
    clrs = sns.color_palette('gist_rainbow',nstim)
    xmin,xmax = [-4,4]
    x = np.linspace(xmin, xmax, 100)
    x_input = tuning_input(x, pref=0.0, width=1.0, gain=tuning) + offset

    x_stim = np.linspace(xmin, xmax-0.5, nstim)
    x_stim_input = tuning_input(x_stim, pref=0.0, width=1.0, gain=tuning) + offset

    fig, axes = plt.subplots(1, 4, figsize=panel_figsize(4,1))
    ax = axes[0]
    ax.plot(x,x_input,color='black',lw=1.5,linestyle='-')
    ax.plot(x,x_input+popmod,color='black',lw=0.5,linestyle='--')
    ax.plot(x,x_input-popmod,color='black',lw=0.5,linestyle='--')

    sns.scatterplot(x=x_stim, y=x_stim_input,hue=x_stim,palette=clrs,ax=ax,legend=False,s=markersize) 
    ax.set_ylim([-0.05,1.05])
    ax.set_xlabel('Stimulus')
    ax.set_ylabel('Input current')
    ax.set_title('Input current')

    ax =  axes[1]
    x_oprange = np.linspace(operating_range[0],operating_range[1],100)
    y_oprange = nonlinearity(x_oprange)

    ax.plot(x_oprange, y_oprange,color='black',lw=1.5,linestyle='-')

    x_stim_input_med = tuning_input(x_stim, pref=0.0, width=1.0, gain=tuning) + offset
    x_stim_input_med *= (operating_range[1] - operating_range[0])
    x_stim_input_med = x_stim_input_med+operating_range[0]
    y_response_med = nonlinearity(x_stim_input_med)

    x_stim_input_low = tuning_input(x_stim, pref=0.0, width=1.0, gain=tuning) + offset - popmod
    x_stim_input_low *= (operating_range[1] - operating_range[0])
    x_stim_input_low = x_stim_input_low+operating_range[0]
    y_response_low = nonlinearity(x_stim_input_low)

    x_stim_input_high = tuning_input(x_stim, pref=0.0, width=1.0, gain=tuning) + offset + popmod
    x_stim_input_high *= (operating_range[1] - operating_range[0])
    x_stim_input_high = x_stim_input_high+operating_range[0]
    y_response_high = nonlinearity(x_stim_input_high)

    sns.scatterplot(x=x_stim_input_low, y=y_response_low,hue=x_stim,palette=clrs,ax=ax,legend=False,s=markersize)
    sns.scatterplot(x=x_stim_input_high, y=y_response_high,hue=x_stim,palette=clrs,ax=ax,legend=False,s=markersize)

    ax.plot(np.row_stack([x_stim_input_high,x_stim_input_high]),
            np.row_stack([np.zeros(nstim),y_response_high]),
             color='black',lw=0.5,linestyle='-')
    ax.plot(np.row_stack([x_stim_input_low,x_stim_input_low]),
            np.row_stack([np.zeros(nstim),y_response_low]),
             color='black',lw=0.5,linestyle='-')

    ax.plot(np.row_stack([np.ones(nstim)*operating_range[1],x_stim_input_high]),
            np.row_stack([y_response_high,y_response_high]),
             color='black',lw=0.5,linestyle='-')
    ax.plot(np.row_stack([np.ones(nstim)*operating_range[1],x_stim_input_low]),
            np.row_stack([y_response_low,y_response_low]),
             color='black',lw=0.5,linestyle='-')
    
    ax.set_ylim([-0.05,1.05])
    ax.set_xlim(operating_range)
    ax.set_title('Nonlinearity')
    ax.set_xlabel('Input')
    ax.set_ylabel('Output')
    # ax.grid()

    ax = axes[2]
    sns.scatterplot(x=x_stim, y=y_response_med,hue=x_stim,palette=clrs,ax=ax,legend=False,s=markersize)
    sns.scatterplot(x=x_stim, y=y_response_low,hue=x_stim,palette=clrs,ax=ax,legend=False,s=markersize)
    sns.scatterplot(x=x_stim, y=y_response_high,hue=x_stim,palette=clrs,ax=ax,legend=False,s=markersize)
    ax.plot(np.row_stack([x_stim,x_stim]),np.row_stack([y_response_low,y_response_high]),color='black',lw=1.5,linestyle='-')
    ax.set_ylim([-0.05,1.05])
    ax.set_xlabel('Stimulus')
    ax.set_ylabel('Output current')
    ax.set_title('Modulated response')
    # ax.grid()

    ax = axes[3]
    sns.scatterplot(x=y_response_low, y=y_response_high,hue=np.arange(nstim),palette=clrs,s=markersize,ax=ax,legend=False)
    ax.plot([0,1],[0,1],color='black',lw=1.5,linestyle='--')
    ax.set_ylim([-0.05,1.05])
    ax.set_xlim([-0.05,1.05])
    ax.set_xlabel('Low')
    ax.set_ylabel('High')
    ax.set_title('Modulated response')
    plt.tight_layout()
    sns.despine(fig=fig,right=True,top=True,offset=3)
    return fig

#%%
examplename = 'Sigmoid_Additive_Nontuned_Low'
popmod = 0.15
tuning = 0.1
offset = 0.3
nonlinearity = sigmoid
fig = visualize_tuning_curve_with_popcoupling(tuning=tuning, offset=offset, popmod = popmod, 
                                        nonlinearity=nonlinearity, operating_range=[-4,4])

my_savefig(fig,figdir,'Nonlinearity_IO_%s' % (examplename))

#%%
examplename = 'Sigmoid_Additive_Nontuned_High'
popmod = 0.15
tuning = 0.15
offset = 0.5
nonlinearity = sigmoid
fig = visualize_tuning_curve_with_popcoupling(tuning=tuning, offset=offset, popmod = popmod, 
                                        nonlinearity=nonlinearity, operating_range=[-4,4])

my_savefig(fig,figdir,'Nonlinearity_IO_%s' % (examplename))

#%%
examplename = 'Sigmoid_Mult_Tuned_Low'
popmod = 0.15
tuning = 0.4
offset = 0
nonlinearity = sigmoid
fig = visualize_tuning_curve_with_popcoupling(tuning=tuning, offset=offset, popmod = popmod, 
                                        nonlinearity=nonlinearity, operating_range=[-4,4])

my_savefig(fig,figdir,'Nonlinearity_IO_%s' % (examplename))

#%%
examplename = 'Sigmoid_Mult_Tuned_High'
popmod = 0.15
tuning = 0.4
offset = 0.2
nonlinearity = sigmoid
fig = visualize_tuning_curve_with_popcoupling(tuning=tuning, offset=offset, popmod = popmod, 
                                        nonlinearity=nonlinearity, operating_range=[-4,4])

my_savefig(fig,figdir,'Nonlinearity_IO_%s' % (examplename))

#%%
examplename = 'Sigmoid_Curved_Tuned'
popmod = 0.15
tuning = 0.9
offset = 0.1
nonlinearity = sigmoid
fig = visualize_tuning_curve_with_popcoupling(tuning=tuning, offset=offset, popmod = popmod, 
                                        nonlinearity=nonlinearity, operating_range=[-4,4])

my_savefig(fig,figdir,'Nonlinearity_IO_%s' % (examplename))

#%%
nonlinearity_names = ['Linear', 'ReLU', 'Softplus', 'Sigmoid', 'Tanh', 'Power-law (p=2)', 'Exp']
nnonlinearities = len(nonlinearities)

operating_range = np.array([[0,1],
                            [-0.5,1],
                            [-3,3],
                            [-5,5],
                            [-2.5,2.5],
                            [-.5,3],
                            [-.5,2]])
#%%
examplename = 'Exp_Tuned_Additive'
popmod = 0.15
tuning = 0.1
offset = 0.5
nonlinearity = exp
fig = visualize_tuning_curve_with_popcoupling(tuning=tuning, offset=offset, popmod = popmod, 
                                        nonlinearity=nonlinearity, operating_range=[-.5,1])

my_savefig(fig,figdir,'Nonlinearity_IO_%s' % (examplename))

#%%
examplename = 'Exp_Tuned_Multiplicative'
popmod = 0.15
tuning = 0.4
offset = 0.15
nonlinearity = exp
fig = visualize_tuning_curve_with_popcoupling(tuning=tuning, offset=offset, popmod = popmod, 
                                        nonlinearity=nonlinearity, operating_range=[-.5,1])

my_savefig(fig,figdir,'Nonlinearity_IO_%s' % (examplename))

#%%
examplename = 'Powerlaw_Tuned_Additive'
popmod = 0.15
tuning = 0.1
offset = 0.75
nonlinearity = nonlinearities[5]
fig = visualize_tuning_curve_with_popcoupling(tuning=tuning, offset=offset, popmod = popmod, 
                                        nonlinearity=nonlinearity, operating_range=[-.5,1])
my_savefig(fig,figdir,'Nonlinearity_IO_%s' % (examplename))

#%%
examplename = 'Powerlaw_Tuned_Multiplicative'
popmod = 0.15
tuning = 0.6
offset = 0.2
nonlinearity = nonlinearities[5]
fig = visualize_tuning_curve_with_popcoupling(tuning=tuning, offset=offset, popmod = popmod, 
                                        nonlinearity=nonlinearity, operating_range=[-.5,1])
my_savefig(fig,figdir,'Nonlinearity_IO_%s' % (examplename))


