# -*- coding: utf-8 -*-
"""
Parameters for the analysis
Matthijs Oude Lohuis, 2023, Champalimaud Center
"""
import os
from sharedgain.loaddata.get_data_folder import get_local_drive

params = dict(
            # Output locations: see sharedgain/paths.py (2_pipeline/<script>/out|store, 3_output/)

            calciumversion = 'deconv', #deconv or dF
            t_pre       = -1,         #pre s
            t_post      = 2.17,        #post s
            binsize     = 1/5.35,
            tresp_start = 0, #Time window start for response calculation and analyzing residual activity
            tresp_end   = 1.2,

            popcoupling_version = 'radius_500', # 'allfast','radius_500' or 'radius_1000' or 'radius_2000' or 'radius_3000' or 'radius_4000' or 'radius_5000' or 'radius_6000' or 'radius_7000' or 'radius_8000' or 'radius_9000' or 'radius_10000'
            npopcoupling_bins = 5, #number of bins to use for population coupling calculation
            # popcoupling_bins_labels = ['0-20%','20-40%','40-60%','60-80%','80-100%'], #labels of the npopcoupling_bins percentile bins
            popcoupling_bins_labels = ['low','','medium','','high'], #labels of the npopcoupling_bins percentile bins
            
            npoprate_bins = 5, #number of bins to use for population rate calculation

            # Locomotion: trial classification by mean running speed in the response window
            thr_still   = 0.5, #max running speed for still trials
            thr_moving  = 1,   #min running speed for moving (running) trials

            # Parameters for session and neuron selection:
            filter_nearby = True,
            radius = 50, # distance in um to look for nearby cells
            minnneurons = 10, #minimum number of neurons in labeled or unlabeled population to include session

            lam = 0, #regularization parameter for RRR
            kfold = 5,
            nmodelfits = 100, #number of times to fit RRR, subsampling different neurons
            nStim = 16, #maximum number of stimulus conditions to evaluate (grating orientations)
            nsampleneurons = 100, #number of neurons subsampled per population for PCA/CCA (equalizes population size)
            prePCA_dim = 25, #number of PCA dimensions to reduce each population to before fitting CCA (None = no prePCA)

            # Default figure panel size (cm), used via plot_lib.panel_figsize(ncols,nrows) for every figure:
            panel_width  = 4.0, #four panels with their letters fit on one row of the 183 mm page
            panel_height = 4.0,

            # Default parameters for statistical testing:
            multcomp_method = 'bonferroni', #method for multiple comparisons correction in statistical tests, e.g. 'holm', 'fdr_bh', 'bonferroni'
            )
params
