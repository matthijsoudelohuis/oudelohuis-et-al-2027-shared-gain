"""
Population geometry (3D PCA) of synthetic grating data generated with affine models
(multiplicative and/or additive modulation).
"""

#%% 
import os
import numpy as np
import matplotlib.pyplot as plt

from sharedgain.utils.explorefigs import plot_PCA_gratings,plot_PCA_gratings_3D
from sharedgain.utils.plot_lib import * #get all the fixed color schemes
from sharedgain.utils.gain_lib import * 
from sharedgain.utils.params import params
from sharedgain.paths import pipeline_dir

figdir = pipeline_dir('07d_affine_geometry','out','affinemodel')

#%% Show different geometries:
model_ses = generate_affine_data(mult_level=0,add_level=0,noise_level=1)
# fig = plot_PCA_gratings(model_ses)
fig = plot_PCA_gratings_3D(model_ses)
my_savefig(fig=fig,figdir=figdir,filename='pop_geometry_synthetic_affine_onlynoise')

model_ses = generate_affine_data(mult_level=.5,add_level=0,noise_level=1)
# fig = plot_PCA_gratings(model_ses)
fig = plot_PCA_gratings_3D(model_ses)
my_savefig(fig=fig,figdir=figdir,filename='pop_geometry_synthetic_affine_onlymult')

model_ses = generate_affine_data(mult_level=0,add_level=1,noise_level=.3)
# fig = plot_PCA_gratings(model_ses)
fig = plot_PCA_gratings_3D(model_ses)
my_savefig(fig=fig,figdir=figdir,filename='pop_geometry_synthetic_affine_onlyadd')

# model_ses = generate_affine_data(mult_level=.8,add_level=.5,noise_level=1)
# # fig = plot_PCA_gratings(model_ses)
# fig = plot_PCA_gratings_3D(model_ses)
# my_savefig(fig=fig,figdir=figdir,filename='pop_geometry_synthetic_affine_both')
