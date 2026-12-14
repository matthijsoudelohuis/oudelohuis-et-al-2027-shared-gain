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
            npoprate_bins = 5, #number of bins to use for population rate calculation

            # Locomotion: trial classification by mean running speed in the response window
            thr_still   = 0.5, #max running speed for still trials
            thr_moving  = 1,   #min running speed for moving (running) trials

            # Parameters for session and neuron selection:
            filter_nearby = True,
            radius = 50, # distance in um to look for nearby cells
            maxnoiselevel = 20, #maximum noise level to include cell
            minnneurons = 10, #minimum number of neurons in labeled or unlabeled population to include session

            lam = 0, #regularization parameter for RRR
            kfold = 5,
            nmodelfits = 100, #number of times to fit RRR, subsampling different neurons
            nStim = 16, #maximum number of stimulus conditions to evaluate (grating orientations)

            # Default parameters for statistical testing:  
            multcomp_method = 'bonferroni', #method for multiple comparisons correction in statistical tests, e.g. 'holm', 'fdr_bh', 'bonferroni'
            )
params
