# -*- coding: utf-8 -*-
"""
Created on Wed Dec 11 15:25:32 2024

@author: Yihang (Ethan) Zhou


Contact: yihangjoe@foxmail.com
         https://github.com/Y-H-Joe/

================================ description ==================================
相较于0105的更新：
1. 提供选择，是使用最大可能bin的均值，还是使用所有bin的期望值
2. 如果category里有kcat_km，则也能输出（kcat_km log10value = kcat_log10value - km_log10value， confi score=相乘）

使用训练好的 一阶段模型， 和 二阶段模型，进行预测。
输入包含 sequence smiles ph temperature
输出为 ki kcat km
=================================== input =====================================

=================================== output ====================================

================================= parameters ==================================

=================================== example ===================================

=================================== warning ===================================

"""

import argparse
import os
import random
import pickle

import pandas as pd
import numpy as np
import torch
# from huggingface_hub import login
import esm2

from dataset import update_dictionary, get_test_dataloader
from utils import get_test_features, _make_onehot, batch_predict
from modules import ROADMAPnet, load_second_stage_model, load_second_stage_unimodel

# ===========================
#### 参数定义
# ===========================

parser = argparse.ArgumentParser()

## Data and Pre-processing
# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\merged_data\roadmap_combined_data.4thbin_cluster30.random_split_fold1_test_and_val.no_mask.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')

# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\benchmark_data\eitlem_all.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')

# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\yifei\yifei_data_for_testing_roadmap.train_val_test.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')
# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\yifei\yifei_exclude_xiaoqiang_data_for_testing_roadmap.train_val_test.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')

# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\benchmark_data\wenkang_independent_set_cleaned.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')
# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\benchmark_data\wenkang_independent_set_cleaned.extrem_hard.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')

# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\tkadh\tkadh_roadmap.few_shot.train_0.8_fold5_test.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')
# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\tkadh\tkadh_roadmap.few_shot.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')
# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\tkadh\TkADH_existed_in_roadmap.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')
# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\tkadh\etpy_tkadh.double_mutants.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')
# parser.add_argument('--data_dir', type=str, default=[
#                                                     # r"D:\Projects\ROADMAP\data\tkadh\tkadh_roadmap.few_shot.final.v2.train_0.8_fold1_test.csv",
#                                                      # r"D:\Projects\ROADMAP\data\tkadh\tkadh_roadmap.few_shot.final.v2.csv",
#                                                      # r"D:\Projects\ROADMAP\data\tkadh\tkadh.single_mutants.csv",
#                                                      # r"D:\Projects\ROADMAP\data\tkadh\tkadh.single_mutants.double_substrate.csv",
#                                                       ],
                    # help='If is folder, predict all csv files in the folder, if is file, predict the file.')
parser.add_argument('--data_dir', type=str, default=[
    # r"D:\Projects\ROADMAP\data\suhb\suhb.single_mutants.csv",
    # r"D:\Projects\ROADMAP\data\ino1\ino1.single_mutants.csv",
    # r"D:\Projects\ROADMAP\data\petase\petase_need_to_test.csv",

    # r"D:\Projects\ROADMAP\data\xiaofan\LTA.few_shot.csv",
    # r"D:\Projects\ROADMAP\data\xiaofan\nmlta_15_wetlab_results.csv",

    # r"D:/Projects/ROADMAP/data/xiaofan/xiaofan.single_mutants.T25.csv",
    # r"D:\Projects\ROADMAP\data\xiaofan\LTA.few_shot.train_0.8_fold3_test.csv",
    # r"E:\xiaofan.double_mutants.T25.filtered.csv",

    # r"D:\Projects\ROADMAP\data\togt\TOGT_RM1-15.csv",

    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2021\HT_MEK_landscape2021.csv",
    # r"D:\Projects\ROADMAP\data\HT_MEK_landscape2021_2025.train_0.2_fold1_test.csv",

    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2025\HT_MEK_landscape2025.csv",
    # r"D:/Projects/ROADMAP/data/HT-MEK_landscape_2025/HT_MEK_landscape2025.train_0.2_fold5_test.csv",

    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2021\HT_MEK_landscape2021.cMUP.csv",
    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2021\HT_MEK_landscape2021.cMUP.train_0.2_fold1_test.csv",

    # r"D:\Projects\ROADMAP\data\HT_MEK_landscape2021_2025.csv",
    # r"D:\Projects\ROADMAP\data\HT_MEK_landscape2021_2025.train_0.2_fold5_test.csv",

    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2021\HT_MEK_landscape2021.csv",
    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2021\HT_MEK_landscape2021.train_0.8_fold5_test.csv",

    # r"D:\Projects\ROADMAP\data\landscape\PafA_landscape_basic.csv",
    # r"D:\Projects\ROADMAP\data\landscape\PafA_landscape_basic.train_0.5_fold5_test.csv",

    # r"D:\Projects\ROADMAP\data\landscape\PafA_landscape_environmental\HT_MEK_landscape2021.csv",
    # r"D:\Projects\ROADMAP\data\landscape\PafA_landscape_environmental\HT_MEK_landscape2021.cMUP.train_0.5_fold1_test.csv",
    # r"D:\Projects\ROADMAP\data\landscape\PafA_landscape_environmental\HT_MEK_landscape2021.cMUP.csv",

    # r"D:\Projects\ROADMAP\data\tkadh\tkadh_experiment.csv",
    r"D:\Projects\ROADMAP\data\tkadh\tkadh_experiment.11_dots.csv",
                                                      ])


# parser.add_argument('--data_dir', type=str, default=[r"D:\Projects\ROADMAP\data\xiaofan\xiaofan.single_mutants.T30.csv",
#                                                      r"D:\Projects\ROADMAP\data\xiaofan\xiaofan.single_mutants.T25.csv",
#                                                      r"D:\Projects\ROADMAP\data\xiaofan\xiaofan.single_mutants.T40.csv",
#                                                      ],
#                     help='If is folder, predict all csv files in the folder, if is file, predict the file.')

# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\xiaofan\xiaofan_tkadh.single_mutants.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')
# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\xiaofan\xiaofan_roadmap.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')

# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\proteinmpnn\proteinmpnn_roadmap.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')
# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\proteinmpnn\togt_second_round_few_shot.train_0.8_fold5_test.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')
# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\proteinmpnn\togt_second_round_few_shot.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')

# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\xiaoqiang\xiaoqiang_enzyme.multi_chain_pseudo.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')

# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\ino1\ino1.single_mutants.sub123.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')
# parser.add_argument('--data_dir', type=str, default=r"D:\Projects\ROADMAP\data\ino1\ino1.few_shot.csv",  help='If is folder, predict all csv files in the folder, if is file, predict the file.')

parser.add_argument('--protein_col', type=str, default='sequence', help='protein data column')
parser.add_argument('--ligand_col', type=str, default='smiles', help='SMILES data column')
parser.add_argument('--ph_col', type=str, default='ph', help='pH data column')
parser.add_argument('--temp_col', type=str, default='temperature', help='temperature data column')

parser.add_argument('--bin_list', type=str, default=r"D:\Projects\ROADMAP\data\merged_data\roadmap_combined_data_adjusted_bins.3.txt", help='predefined bin splitting list during ROADMAP training.')
parser.add_argument('--ki_num_bins', type=int, default=318, help='number of bins for ki classification')
parser.add_argument('--kcat_num_bins', type=int, default=612, help='number of bins for kcat classification')
parser.add_argument('--km_num_bins', type=int, default=547, help='number of bins for km classification')
parser.add_argument('--kcat_km_num_bins', type=int, default=66, help='number of bins for kcat/km classification')

## dictionary
# parser.add_argument('--prot_dict_dp', type=str, default=r"D:\Projects\ROADMAP\data\protein_roadmap_CL_fillPhT_esm2.pt",  help='protein dict file name')
# parser.add_argument('--prot_dict_dp', type=str, default=r"D:\Projects\ROADMAP\data\tkadh_esm2.pt",  help='protein dict file name')
parser.add_argument('--prot_dict_dp', type=str, default = r"E:\esm2.pt")
# parser.add_argument('--prot_dict_dp', type=str, default=r"D:\Projects\ROADMAP\data\protein_togt_second_round_few_shot_esm2.pt",  help='protein dict file name')
parser.add_argument('--ligand_dict_dp', type=str, default=r"D:\Projects\ROADMAP\data\ligand_roadmap_CL_fillPhT.pt",  help='ligand dict file name')

## first stage model
parser.add_argument('--first_model_path', type=str, default=r"D:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_clustered_all_hardmine.pt", help='path to pre-trained model (the first-stage ROADMAP model)')
# parser.add_argument('--first_model_path', type=str,  default=r"D:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_all_hardmine.pt", help='path to pre-trained model (the first-stage ROADMAP model)')

parser.add_argument('--first_model_hidden_dim',type=int, default=256, help='number of bins for classification')
parser.add_argument('--first_model_out_dim',type=int, default=16, help='number of bins for classification')

parser.add_argument('--model_name', type=str, default='random_forest', choices = ['mlp_torch','mlp','random_forest','elastic_net','decision_tree','gbdt','lr','bayes','knn'], help='mlp_torch or other name')
parser.add_argument('--model_type', type=str, default='bin_transfer', choices=['classifier', 'regressor', 'bin_transfer'], help='classifier: classification task; regressor: regression task; bin_transfer: regression task, but train on bins classification first, then transfer to bin value.')
parser.add_argument('--method', type=str, default='max_bin',  choices=['max_bin', 'all_bin'], help='max_bin: use the bin with maximum probability (current behaviour). all_bin: use the expectation over all bins (probability‑weighted average of bin means).')
parser.add_argument('--unimodel', type=int, default=0, choices=[0,1], help='Whether to train a uni second model (using one-hot to present category).')

parser.add_argument('--use_esm3', type=int, default=0, choices=[0, 1])
parser.add_argument('--use_ROADMAP', type=int, default=1, choices=[0, 1], help='whether to use ROADMAP embeddings, or ESM2/RDkit based embeddings.')

## second stage model

# parser.add_argument('--second_ki_model_path', type=str,
#                     default=r"",
#                     help='path to pre-trained second-stage Ki model')
# parser.add_argument('--second_kcat_model_path', type=str,
#                     default=r"",
#                     help='path to pre-trained second-stage Kcat model')
# parser.add_argument('--second_km_model_path', type=str,
#                     default=r"",
#                     help='path to pre-trained second-stage Km model')

parser.add_argument('--second_ki_model_path', type=str,
                    default=r"D:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_clustered_all_hardmine_bin_transfer_forest\ROADMAP_random_forest_ki.pkl",
                    help='path to pre-trained second-stage Ki model')
parser.add_argument('--second_kcat_model_path', type=str,
                    default=r"D:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_clustered_all_hardmine_bin_transfer_forest\ROADMAP_random_forest_kcat.pkl",
                    help='path to pre-trained second-stage Kcat model')
parser.add_argument('--second_km_model_path', type=str,
                    default=r"D:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_clustered_all_hardmine_bin_transfer_forest\ROADMAP_random_forest_km.pkl",
                    help='path to pre-trained second-stage Km model')


# parser.add_argument('--second_ki_model_path', type=str,
#                     default=r"E:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_clustered_all_hardmine_bin_transfer_forest_xiaofan_fewshot\ROADMAP_random_forest_ki.pkl",
#                     help='path to pre-trained second-stage Ki model')
# parser.add_argument('--second_kcat_model_path', type=str,
#                     default=r"E:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_clustered_all_hardmine_bin_transfer_forest_xiaofan_fewshot\ROADMAP_random_forest_kcat.pkl",
#                     help='path to pre-trained second-stage Kcat model')
# parser.add_argument('--second_km_model_path', type=str,
#                     default=r"E:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_clustered_all_hardmine_bin_transfer_forest_xiaofan_fewshot\ROADMAP_random_forest_km.pkl",
#                     help='path to pre-trained second-stage Km model')

# parser.add_argument('--second_ki_model_path', type=str,
#                     default=r"D:\togt_second_round_few_shot.train_0.8_fold5\ROADMAP_random_forest_ki.pkl",
#                     help='path to pre-trained second-stage Ki model')
# parser.add_argument('--second_kcat_model_path', type=str,
#                     default=r"D:\togt_second_round_few_shot.train_0.8_fold5\ROADMAP_random_forest_kcat.pkl",
#                     help='path to pre-trained second-stage Kcat model')
# parser.add_argument('--second_km_model_path', type=str,
#                     default=r"D:\togt_second_round_few_shot.train_0.8_fold5\ROADMAP_random_forest_km.pkl",
#                     help='path to pre-trained second-stage Km model')

# parser.add_argument('--second_ki_model_path', type=str,
#                     default=r"D:\lta_roadmap.few_shot.sample_weight005.seed5\ROADMAP_random_forest_ki.pkl",
#                     help='path to pre-trained second-stage Ki model')
# parser.add_argument('--second_kcat_model_path', type=str,
#                     default=r"D:\lta_roadmap.few_shot.sample_weight005.seed5\ROADMAP_random_forest_kcat.pkl",
#                     help='path to pre-trained second-stage Kcat model')
# parser.add_argument('--second_km_model_path', type=str,
#                     default=r"D:\lta_roadmap.few_shot.sample_weight005.seed5\ROADMAP_random_forest_km.pkl",
#                     help='path to pre-trained second-stage Km model')

# parser.add_argument('--second_ki_model_path', type=str,
#                     default=r"D:\tkadh_roadmap.few_shot.final.v2.seed5\ROADMAP_random_forest_ki.pkl",
#                     help='path to pre-trained second-stage Ki model')
# parser.add_argument('--second_kcat_model_path', type=str,
#                     default=r"D:\tkadh_roadmap.few_shot.final.v2.seed5\ROADMAP_random_forest_kcat.pkl",
#                     help='path to pre-trained second-stage Kcat model')
# parser.add_argument('--second_km_model_path', type=str,
#                     default=r"D:\tkadh_roadmap.few_shot.final.v2.seed5\ROADMAP_random_forest_km.pkl",
#                     help='path to pre-trained second-stage Km model')

# parser.add_argument('--second_ki_model_path', type=str,
#                     default=r"D:\ino1_roadmap.few_shot.seed5\ROADMAP_random_forest_ki.pkl",
#                     help='path to pre-trained second-stage Ki model')
# parser.add_argument('--second_kcat_model_path', type=str,
#                     default=r"D:\ino1_roadmap.few_shot.seed5\ROADMAP_random_forest_kcat.pkl",
#                     help='path to pre-trained second-stage Kcat model')
# parser.add_argument('--second_km_model_path', type=str,
#                 default=r"D:\ino1_roadmap.few_shot.seed5\ROADMAP_random_forest_km.pkl",
#                     help='path to pre-trained second-stage Km model')

# parser.add_argument('--second_ki_model_path', type=str,
#                     default=r"D:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_clustered_all_hardmine_regressor_forest\ROADMAP_random_forest_ki.pkl",
#                     help='path to pre-trained second-stage Ki model')
# parser.add_argument('--second_kcat_model_path', type=str,
#                     default=r"D:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_clustered_all_hardmine_regressor_forest\ROADMAP_random_forest_kcat.pkl",
#                     help='path to pre-trained second-stage Kcat model')
# parser.add_argument('--second_km_model_path', type=str,
#                     default=r"D:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_clustered_all_hardmine_regressor_forest\ROADMAP_random_forest_km.pkl",
#                     help='path to pre-trained second-stage Km model')

# parser.add_argument('--second_ki_model_path', type=str,
#                     default=r"D:\HT_MEK_landscape2021_2025_few_shot.train_0.2_fold5\ROADMAP_random_forest_ki.pkl",
#                     help='path to pre-trained second-stage Ki model')
# parser.add_argument('--second_kcat_model_path', type=str,
#                     default=r"D:\HT_MEK_landscape2021_2025_few_shot.train_0.2_fold5\ROADMAP_random_forest_kcat.pkl",
#                     help='path to pre-trained second-stage Kcat model')
# parser.add_argument('--second_km_model_path', type=str,
#                     default=r"D:\HT_MEK_landscape2021_2025_few_shot.train_0.2_fold5\ROADMAP_random_forest_km.pkl",
#                     help='path to pre-trained second-stage Km model')

# parser.add_argument('--second_ki_model_path', type=str,
#                     default=r"D:\HT_MEK_landscape2021.train_0.8_fold5\ROADMAP_random_forest_ki.pkl",
#                     help='path to pre-trained second-stage Ki model')
# parser.add_argument('--second_kcat_model_path', type=str,
#                     default=r"D:\HT_MEK_landscape2021.train_0.8_fold5\ROADMAP_random_forest_kcat.pkl",
#                     help='path to pre-trained second-stage Kcat model')
# parser.add_argument('--second_km_model_path', type=str,
#                     default=r"D:\HT_MEK_landscape2021.train_0.8_fold5\ROADMAP_random_forest_km.pkl",
#                     help='path to pre-trained second-stage Km model')

# parser.add_argument('--second_ki_model_path', type=str,
#                     default=r"D:\PafA_landscape_basic.train_0.2_fold5_few_shot_sample_weight005\ROADMAP_random_forest_ki.pkl",
#                     help='path to pre-trained second-stage Ki model')
# parser.add_argument('--second_kcat_model_path', type=str,
#                     default=r"D:\PafA_landscape_basic.train_0.2_fold5_few_shot_sample_weight005\ROADMAP_random_forest_kcat.pkl",
#                     help='path to pre-trained second-stage Kcat model')
# parser.add_argument('--second_km_model_path', type=str,
#                     default=r"D:\PafA_landscape_basic.train_0.2_fold5_few_shot_sample_weight005\ROADMAP_random_forest_km.pkl",
#                     help='path to pre-trained second-stage Km model')

# parser.add_argument('--second_ki_model_path', type=str,
#                     default=r"D:\HT_MEK_landscape2021_cMUP_few_shot.train_0.5_fold1_w1\ROADMAP_random_forest_ki.pkl",
#                     help='path to pre-trained second-stage Ki model')
# parser.add_argument('--second_kcat_model_path', type=str,
#                     default=r"D:\HT_MEK_landscape2021_cMUP_few_shot.train_0.5_fold1_w1\ROADMAP_random_forest_kcat.pkl",
#                     help='path to pre-trained second-stage Kcat model')
# parser.add_argument('--second_km_model_path', type=str,
#                     default=r"D:\HT_MEK_landscape2021_cMUP_few_shot.train_0.5_fold1_w1\ROADMAP_random_forest_km.pkl",
#                     help='path to pre-trained second-stage Km model')

# parser.add_argument('--second_ki_model_path', type=str,
#                     default=r"D:\PafA_landscape_basic.train_0.5_fold5_few_shot_sample_weight1\ROADMAP_random_forest_ki.pkl",
#                     help='path to pre-trained second-stage Ki model')
# parser.add_argument('--second_kcat_model_path', type=str,
#                     default=r"D:\PafA_landscape_basic.train_0.5_fold5_few_shot_sample_weight1\ROADMAP_random_forest_kcat.pkl",
#                     help='path to pre-trained second-stage Kcat model')
# parser.add_argument('--second_km_model_path', type=str,
#                     default=r"D:\PafA_landscape_basic.train_0.5_fold5_few_shot_sample_weight1\ROADMAP_random_forest_km.pkl",
#                     help='path to pre-trained second-stage Km model')

# parser.add_argument('--second_ki_model_path', type=str,
#                     default=r"D:\HT_MEK_landscape2021_cMUP_few_shot.train_0.2_fold1\ROADMAP_random_forest_ki.pkl",
#                     help='path to pre-trained second-stage Ki model')
# parser.add_argument('--second_kcat_model_path', type=str,
#                     default=r"D:\HT_MEK_landscape2021_cMUP_few_shot.train_0.2_fold1\ROADMAP_random_forest_kcat.pkl",
#                     help='path to pre-trained second-stage Kcat model')
# parser.add_argument('--second_km_model_path', type=str,
#                     default=r"D:\HT_MEK_landscape2021_cMUP_few_shot.train_0.2_fold1\ROADMAP_random_forest_km.pkl",
#                     help='path to pre-trained second-stage Km model')

parser.add_argument('--second_uni_model_path', type=str, default=r"", help='path to pre-trained second-stage uni-model')

## others
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--device', type=str, default='cuda:0', help='')
parser.add_argument('--batch_size', type=int, default=20000)

## third model ==> abandon
parser.add_argument('--use_stage3', type=int, default=0, choices=[0,1], help='Whether to use stage-3 model for inference if stage3 models exists.')
parser.add_argument('--stage3_model_dp', type=str, default=r"", help='Where to save final stage-3 model. Default: <result_dir>/ROADMAP_stage3_<name>.pkl')
# parser.add_argument('--stage3_model_dp', type=str, default=r"D:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_clustered_all_hardmine_bin_transfer_forest2\yifei_exclude_xiaoqiang_fold1", help='Where to save final stage-3 model. Default: <result_dir>/ROADMAP_stage3_<name>.pkl')
parser.add_argument('--stage3_model_name', type=str, default='xgboost', choices=['ridge','lr','xgboost','gbrt','rf'], help='Stage-3 model type. xgboost will fallback to gbrt if xgboost not installed.')
parser.add_argument('--stage3_alpha', type=float, default=10.0, help='Regularization strength for ridge/lasso.')
parser.add_argument('--stage3_conf_fallback', type=float, default=0.5, help='Fallback confidence when stage-2 is a regressor (no prob).')
parser.add_argument('--stage3_per_category', type=int, default=1, choices=[0,1], help='Whether the stage 3 model is per category.')

# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\benchmark_data\wenkang_independent_set_cleaned.extrem_hard.roadmap_pred.csv",  help='result folder / output dp')
# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\benchmark_data\wenkang_independent_set_cleaned.extrem_hard.roadmap_pred.fold5.csv",  help='result folder / output dp')
# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\benchmark_data\wenkang_independent_set_cleaned.roadmap_pred.no_cluster.csv",  help='result folder / output dp')
# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\benchmark_data\wenkang_independent_set_cleaned.roadmap_pred.regressor_forest.csv",  help='result folder / output dp')

# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\benchmark_data\roadmap_combined_data.4thbin_cluster30.random_split_fold1_test_and_val.no_mask.roadmap_pred.bst_1st_stage.bin_transfer_forest.no_cluster.csv",  help='result folder / output dp')
# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\benchmark_data\wenkang_data_roadmap.roadmap_pred.bst_1st_stage.regressor_forest.csv",  help='result folder / output dp')
# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\benchmark_data\proteinmpnn_roadmap.roadmap_basemodel.csv",  help='result folder / output dp')

# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\proteinmpnn\togt_second_round_few_shot.fold5.roadmap_pred.csv",  help='result folder / output dp')
# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\proteinmpnn\proteinmpnn_roadmap.round2.0.8.fold1.csv",  help='result folder / output dp')

# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\tkadh\etpy_tkadh.double_mutants.roadmap_basemodel.csv",  help='result folder / output dp')
# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\tkadh\TkADH_existed_in_roadmap.fold1.roadmap_few_shot.csv",  help='result folder / output dp')
# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\tkadh\tkadh_roadmap.few_shot.train_0.8_fold5_test.roadmap_few_shot.csv",  help='result folder / output dp')
# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\tkadh\tkadh.single_mutants.train_0.8_fold1.roadmap_few_shot.csv",  help='result folder / output dp')
# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\tkadh\tkadh_roadmap.few_shot.roadmap_basemodel.csv",  help='result folder / output dp')
# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\tkadh\xiaofan_tkadh.double_mutants.fold2.roadmap_few_shot.csv",  help='result folder / output dp')
# parser.add_argument('--result_dir', type=str, default=[
#                                                         # r"D:\Projects\ROADMAP\data\tkadh\tkadh_roadmap.few_shot.final.v2.train_0.8_fold13_test.roadmap_few_shot.csv",
#                                                        r"D:\Projects\ROADMAP\data\tkadh\tkadh_roadmap.few_shot.final.v2.seed5.roadmap_few_shot.csv",
#                                                        r"D:\Projects\ROADMAP\data\tkadh\tkadh.single_mutants.3rd_round.v2.seed5.roadmap_few_shot.csv",
#                                                        r"D:\Projects\ROADMAP\data\tkadh\tkadh.single_mutants.double_substrate.3rd_round.v2.seed5.roadmap_few_shot.csv",
#                                                         ])

# parser.add_argument('--result_dir', type=str, default=[r"D:\Projects\ROADMAP\data\xiaofan\xiaofan.single_mutants.T30.roadmap_basemodel.csv",
#                                                        r"D:\Projects\ROADMAP\data\xiaofan\xiaofan.single_mutants.T25.roadmap_basemodel.csv",
#                                                        r"D:\Projects\ROADMAP\data\xiaofan\xiaofan.single_mutants.T40.roadmap_basemodel.csv",
#                                                        ])
# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\xiaofan\xiaofan_roadmap.roadmap_few_shot.csv",  help='result folder / output dp')

# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\xiaoqiang\xiaoqiang_enzyme_pseudo.multi_chain_pseudo.train_0.2.roadmap_pred.csv",  help='result folder / output dp')

parser.add_argument('--result_dir', type=str, default=[
    # r"D:\Projects\ROADMAP\data\suhb\suhb.single_mutants.roadmap_basemodel.csv",
    # r"D:\Projects\ROADMAP\data\ino1\ino1.single_mutants.roadmap_basemodel.csv",
    # r"D:\Projects\ROADMAP\data\ino1\ino1.single_mutants.roadmap_few_shot.seed5.csv",
    # r"D:\Projects\ROADMAP\data\petase\petase_need_to_test.roadmap_basemodel.csv",

    # r"D:/Projects/ROADMAP/data/xiaofan/xiaofan.single_mutants.T25.few_shot_seed5.sample_weight005.csv",
    # r"D:\Projects\ROADMAP\data\xiaofan\LTA.few_shot.roadmap_base_model.csv",
    # r"D:\Projects\ROADMAP\data\xiaofan\LTA.few_shot.train_0.8_fold3_test.sample_weight005.csv",
    # r"E:\xiaofan.double_mutants.T25.filtered.few_shot_seed1.sample_weight005.csv"
    # r"D:\Projects\ROADMAP\data\xiaofan\nmlta_15_wetlab_results.roadmap_basemodel.csv",
    # r"D:\Projects\ROADMAP\data\xiaofan\nmlta_15_wetlab_results.roadmap_fewshot.sample_weight005.fold5.csv",

    # r"D:\Projects\ROADMAP\data\togt\TOGT_RM1-15.roadmap_basemodel.csv",
    # r"D:\Projects\ROADMAP\data\togt\TOGT_RM1-15.train_0.8_fold5.roadmap_pred.csv",

    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2021\HT_MEK_landscape2021.roadmap_fewshot.fold5.csv",
    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2021\HT_MEK_landscape2021.roadmap_fewshot.fold1_test.csv",

    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2025\HT_MEK_landscape2025.roadmap_fewshot.fold5.csv",
    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2025\HT_MEK_landscape2025.roadmap_fewshot.fold5_test.csv",

    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2021\HT_MEK_landscape2021.cMUP.roadmap_fewshot.fold1.csv",
    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2021\HT_MEK_landscape2021.cMUP.roadmap_fewshot.fold1_test.csv",

    # r"D:\Projects\ROADMAP\data\HT_MEK_landscape2021_2025.roadmap_fewshot.fold5.csv",
    # r"D:\Projects\ROADMAP\data\HT_MEK_landscape2021_2025.roadmap_fewshot.fold5_test.csv",

    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2021\HT_MEK_landscape2021.roadmap_fewshot_train_0.8_fold5.csv",
    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2021\HT_MEK_landscape2021.roadmap_fewshot_train_0.8_fold5_test.csv",

    # r"D:\Projects\ROADMAP\data\landscape\few_shot_sample_weight1\PafA_landscape_basic.roadmap_fewshot_w1_train_0.5_fold5.csv",
    # r"D:\Projects\ROADMAP\data\landscape\few_shot_sample_weight1\PafA_landscape_basic.roadmap_fewshot_w1_train_0.5_fold5_test.csv",

    # r"D:\Projects\ROADMAP\data\landscape\PafA_landscape_environmental\HT_MEK_landscape2021.cMUP.roadmap_fewshot_w1_train_0.5_fold1.csv",
    # r"D:\Projects\ROADMAP\data\landscape\PafA_landscape_environmental\HT_MEK_landscape2021.cMUP.roadmap_fewshot_w1_train_0.5_fold1_test.csv",

    # r"D:\Projects\ROADMAP\data\HT-MEK_landscape_2021\HT_MEK_landscape2021.roadmap_basemodel.csv",
    # r"D:\Projects\ROADMAP\data\landscape\PafA_landscape_environmental\HT_MEK_landscape2021.cMUP.roadmap_basemodel.csv",

    r"D:\Projects\ROADMAP\data\tkadh\tkadh_experiment.11_dots.roadmap_basemodel.max_bin.csv"

    # r"D:\Projects\ROADMAP\data\tkadh\tkadh_experiment.roadmap_basemodel.all_bin.csv",

                                                       ]

                    ,  help='result folder / output dp')

# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\ino1\ino1.single_mutants.sub123.fewshot.fold5.csv",  help='result folder / output dp')
# parser.add_argument('--result_dir', type=str, default=r"D:\Projects\ROADMAP\data\ino1\ino1.few_shot.train_0.8_fold1.csv",  help='result folder / output dp')

args = parser.parse_args()


def _maybe_load_stage3_model(args, cname=None):
    """
    返回已保存的 stage-3 wrapper（ModelFactory_stage3 对象）或 None。
    优先按类别加载：ROADMAP_stage3_<name>_<cname>.pkl
    否则尝试整体：  ROADMAP_stage3_<name>.pkl
    """
    if not getattr(args, 'use_stage3', 0):
        return None
    # 1) per-category
    if getattr(args, 'stage3_per_category', 1) == 1 and cname is not None:
        cand = f"{args.stage3_model_dp}_stage3_{args.stage3_model_name}_{cname}.pkl"
        if os.path.isfile(cand):
            try:
                with open(cand, 'rb') as f:
                    print(f'[INFO] loading third stage model{cand}')
                    return pickle.load(f)
            except Exception as e:
                print(f"[Stage-3] fail to load {cand}: {e}")
    # 2) unified
    cand2 = args.stage3_model_dp if args.stage3_model_dp else os.path.join(
        args.result_dir, f"ROADMAP_stage3_{args.stage3_model_name}.pkl"
    )
    if os.path.isfile(cand2):
        try:
            with open(cand2, 'rb') as f:
                print(f'[INFO] loading third stage model{cand2}')
                return pickle.load(f)
        except Exception as e:
            print(f"[Stage-3] fail to load {cand2}: {e}")
    return None


# 2) 构造各类 Z = [pred, conf, feat*]，并替换最终数值
def _apply_stage3(wrapper, pred, conf, feat):
    if wrapper is None:
        return pred  # 无 stage3 就保留二阶段
    Z = np.hstack([pred.reshape(-1,1), conf.reshape(-1,1), feat])
    try:
        return wrapper.predict(Z).astype(float)
    except Exception as e:
        print(f"[Stage-3] predict failed: {e}")
        return pred


def run_inference_unimodel(args, data_df, protein_dict, ligand_dict, roadmap_model, uni_model, device):
    """
    使用统一的二阶段模型（unimodel）进行推理：
      - 基础特征来自 ROADMAP 提取的 3 套特征（ki/kcat/km）
      - 对每个目标（Ki/Kcat/Km）分别拼接相应的 one-hot，再送入同一个 uni_model
      - 若 model_type == 'bin_transfer' 且是 sklearn 分类器，会按照各自的 bin_list 做 bins->value
        * PyTorch + bin_transfer 不在本推理脚本里支持（上面 load 时已限制）
    """
    # 1) 读取 bin 边界（用于 bin_transfer）
    bin_list_df = pd.read_csv(args.bin_list, sep='\t', header=None, index_col=0)
    ki_bin_list   = eval(list(bin_list_df.loc['ki'])[0])
    kcat_bin_list = eval(list(bin_list_df.loc['kcat'])[0])
    km_bin_list   = eval(list(bin_list_df.loc['km'])[0])

    # 2) 提特征
    print("[INFO] extracting features via ROADMAPnet (for unimodel)...")
    test_loader = get_test_dataloader(
        args, data_df, protein_dict, ligand_dict, roadmap_model,
        False, device=device, return_category=False, return_y=False
    )
    feats = get_test_features(args, test_loader, return_category=False, return_y=False)
    ki_features_all   = feats['ki_features']     # [N, out_dim]
    kcat_features_all = feats['kcat_features']   # [N, out_dim]
    km_features_all   = feats['km_features']     # [N, out_dim]
    kcat_km_features_all = (kcat_features_all + km_features_all) * 0.5 # coordinate with func get_test_dataloader
    N = len(data_df)

    # 3) 统一模型：对每个目标，拼 onehot 后分别预测
    # Ki
    ki_oh  = _make_onehot(N, 0)
    ki_in  = np.hstack([ki_features_all, ki_oh])
    ki_vals, ki_confs   = batch_predict(args, ki_in, uni_model, ki_bin_list,   args.method, head='ki')

    # Kcat
    kcat_oh = _make_onehot(N, 1)
    kcat_in = np.hstack([kcat_features_all, kcat_oh])
    kcat_vals, kcat_confs = batch_predict(args, kcat_in, uni_model, kcat_bin_list, args.method, head='kcat')

    # Km
    km_oh   = _make_onehot(N, 2)
    km_in   = np.hstack([km_features_all, km_oh])
    km_vals, km_confs   = batch_predict(args, km_in, uni_model, km_bin_list,   args.method, head='km')

    # 5) 衍生：二阶段的 kcat/Km 及其 conf
    s2_kcat_km_pred = kcat_vals - km_vals
    s2_kcat_km_conf = (kcat_confs + km_confs) / 2.0

    # ========= 可选：Stage-3 推理（与 run_inference 一致的最小改动） =========
    if getattr(args, 'use_stage3', 0) == 1:
        # 1) 加载各头的 stage-3 wrapper
        s3_ki   = _maybe_load_stage3_model(args, 'ki')
        s3_kcat = _maybe_load_stage3_model(args, 'kcat')
        s3_km   = _maybe_load_stage3_model(args, 'km')
        s3_kckm = _maybe_load_stage3_model(args, 'kcat_km')  # 可无

        # 2) 用三阶段修正 ki/kcat/km（Z = [pred, conf, feat*]；unimodel 的 feat* 就是 *_features_all）
        ki_vals   = _apply_stage3(s3_ki,   ki_vals,   ki_confs,   ki_features_all)
        kcat_vals = _apply_stage3(s3_kcat, kcat_vals, kcat_confs, kcat_features_all)
        km_vals   = _apply_stage3(s3_km,   km_vals,   km_confs,   km_features_all)

        # 3) kcat_km：优先独立的 stage3_kcat_km，否则用 (kcat_stage3 - km_stage3)
        s3_kcat_km_pred = kcat_vals - km_vals
        if s3_kckm is not None:
            # 四阶段训练/推理时我们用 [s3差值, s2_conf, feat*]，feat* 取一个视角即可（与训练一致）
            Z_kckm = np.hstack([ s3_kcat_km_pred.reshape(-1, 1), s2_kcat_km_conf.reshape(-1, 1), kcat_km_features_all])
            try:
                kcat_km_vals = s3_kckm.predict(Z_kckm).astype(float)
            except Exception as e:
                print(f"[Stage-3] kcat_km predict failed, fallback to diff: {e}")
                kcat_km_vals = s3_kcat_km_pred
        else:
            kcat_km_vals = s3_kcat_km_pred
    else:
        # 没有启用 stage-3 就用二阶段差值
        kcat_km_vals = s2_kcat_km_pred

    # 覆盖最终输出（置信度仍使用二阶段的）
    data_df['Ki_roadmap']        = ki_vals
    data_df['Ki_confidence']     = ki_confs
    data_df['Kcat_roadmap']      = kcat_vals
    data_df['Kcat_confidence']   = kcat_confs
    data_df['Km_roadmap']        = km_vals
    data_df['Km_confidence']     = km_confs
    data_df['Kcat_Km_roadmap']   = kcat_km_vals
    data_df['Kcat_Km_confidence']= s2_kcat_km_conf

    return data_df

    # # 4) 写回 DataFrame
    # data_df['Ki_roadmap']        = ki_vals
    # data_df['Ki_confidence']     = ki_confs
    # data_df['Kcat_roadmap']      = kcat_vals
    # data_df['Kcat_confidence']   = kcat_confs
    # data_df['Km_roadmap']        = km_vals
    # data_df['Km_confidence']     = km_confs

    # # 5) 衍生输出：kcat/Km
    # kcat_km_vals = kcat_vals - km_vals
    # kcat_km_conf = (kcat_confs + km_confs) / 2.0
    # data_df['Kcat_Km_roadmap']   = kcat_km_vals
    # data_df['Kcat_Km_confidence']= kcat_km_conf

    # return data_df


def run_inference(args, data_df, protein_dict, ligand_dict, roadmap_model,
                  ki_model, kcat_model, km_model, device):
    """
    这是推理函数，与原先的训练函数不同：
    1. 不再拆分数据集，直接对 data_df 做推理。
    2. 从 ROADMAPmodel 里提取三种特征：ki_features, kcat_features, km_features
    3. 分类别(ki/kcat/km)调用第二阶段模型(ki_model, kcat_model, km_model)做预测
    4. 若是 bin_transfer，需要将预测bin索引转回具体值
    5. 将预测值写到 data_df 对应行/列中，返回完成后的 data_df
    """
    # 1) 读取 bin_list
    bin_list_df = pd.read_csv(args.bin_list, sep='\t', header=None, index_col=0)
    ki_bin_list = eval(list(bin_list_df.loc['ki'])[0])
    kcat_bin_list = eval(list(bin_list_df.loc['kcat'])[0])
    km_bin_list = eval(list(bin_list_df.loc['km'])[0])

    # 2) 构造 DataLoader 得到蛋白、配体等表征，然后通过 ROADMAPnet 得到 [ki/kcat/km]_features
    print("[INFO] building test DataLoader for inference...")
    test_loader = get_test_dataloader(
        args, data_df, protein_dict, ligand_dict,
        roadmap_model,
        False,
        device=device,
        return_category=False,
        return_y=False
    )

    # 3) 用已有的 `get_test_features` 函数跑一遍，得到三种特征
    #    results_test 结构举例：{
    #       'ki_features':   shape [N, out_dim],
    #       'kcat_features': shape [N, out_dim],
    #       'km_features':   shape [N, out_dim],
    #    }
    print("[INFO] extracting features via ROADMAPnet...")
    results_test = get_test_features(
        args, test_loader,
        return_category=False,
        return_y=False
    )
    ki_features_all = results_test['ki_features']     # shape [N, out_dim]
    kcat_features_all = results_test['kcat_features'] # shape [N, out_dim]
    km_features_all = results_test['km_features']     # shape [N, out_dim]
    kcat_km_features_all = (kcat_features_all + km_features_all) * 0.5 # coordinate with func get_test_dataloader

    N = len(data_df)

    #  准备存储预测结果(三套)
    ki_pred_values     = np.zeros(N, dtype=float)
    ki_confidences     = np.zeros(N, dtype=float)
    kcat_pred_values   = np.zeros(N, dtype=float)
    kcat_confidences   = np.zeros(N, dtype=float)
    km_pred_values     = np.zeros(N, dtype=float)
    km_confidences     = np.zeros(N, dtype=float)

    print("[INFO] begin to predict...")
    ki_pred_values, ki_confidences       = batch_predict(args, ki_features_all,   ki_model,   ki_bin_list, args.method)
    kcat_pred_values, kcat_confidences   = batch_predict(args, kcat_features_all, kcat_model, kcat_bin_list, args.method)
    km_pred_values, km_confidences       = batch_predict(args, km_features_all,   km_model,   km_bin_list, args.method)


    # ------------------------------------------------------------
    # 5) Derived metric: kcat/Km
    # ------------------------------------------------------------
    kcat_km_vals = kcat_pred_values - km_pred_values
    # kcat_km_conf = kcat_confidences * km_confidences
    s2_kcat_km_conf = (kcat_confidences + km_confidences)/2

    # ========= 可选：Stage-3 推理（最小改动） =========
    if getattr(args, 'use_stage3', 0) == 1:
        # 1) per-category 的 stage3 wrapper（若可用）
        s3_ki   = _maybe_load_stage3_model(args, 'ki')
        s3_kcat = _maybe_load_stage3_model(args, 'kcat')
        s3_km   = _maybe_load_stage3_model(args, 'km')
        s3_kckm = _maybe_load_stage3_model(args, 'kcat_km')


        ki_pred_values   = _apply_stage3(s3_ki,   ki_pred_values,   ki_confidences,   ki_features_all)
        kcat_pred_values = _apply_stage3(s3_kcat, kcat_pred_values, kcat_confidences, kcat_features_all)
        km_pred_values   = _apply_stage3(s3_km,   km_pred_values,   km_confidences,   km_features_all)
        s3_kcat_km_pred = kcat_pred_values - km_pred_values

        # 3) kcat_km：优先用独立的 stage3_kcat_km；否则用 kcat_stage3 - km_stage3
        if s3_kckm is not None:
            # 这里 feat* 选一个视角即可，三阶段训练时就是用 feat*（不包含 one-hot）
            Z_kckm = np.hstack([s3_kcat_km_pred.reshape(-1, 1), s2_kcat_km_conf.reshape(-1,1), kcat_km_features_all])
            try:
                kcat_km_vals = s3_kckm.predict(Z_kckm).astype(float)
            except Exception as e:
                print(f"[Stage-3] kcat_km predict failed, fallback to diff: {e}")
                kcat_km_vals = s3_kcat_km_pred
        else:
            kcat_km_vals = s3_kcat_km_pred

    # 将结果写到 data_df 中
    data_df['Ki_roadmap']    = ki_pred_values
    data_df['Ki_confidence']    = ki_confidences
    data_df['Kcat_roadmap']  = kcat_pred_values
    data_df['Kcat_confidence']  = kcat_confidences
    data_df['Km_roadmap']    = km_pred_values
    data_df['Km_confidence']    = km_confidences
    data_df['Kcat_Km_roadmap'] = kcat_km_vals
    data_df['Kcat_Km_confidence'] = s2_kcat_km_conf
    return data_df


# ===========================
#### Main
# ===========================
if __name__ == '__main__':
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if isinstance(args.data_dir, list):
        input_data_list = args.data_dir
    else:
        input_data_list = [args.data_dir]

    if isinstance(args.result_dir, list):
        output_path_list = args.result_dir
        assert len(output_path_list) == len(input_data_list),             f"ERROR: len(result_dir) != len(data_dir): {len(output_path_list)} vs {len(input_data_list)}"
        for out_fp in output_path_list:
            out_dir = os.path.dirname(out_fp)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
    else:
        output_path_list = [args.result_dir] * len(input_data_list)
        if len(input_data_list) == 1:
            out_dir = os.path.dirname(args.result_dir)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
        elif os.path.isdir(args.result_dir):
            os.makedirs(args.result_dir, exist_ok=True)

    # ===========================
    #### Load ESM
    # ===========================
    print("Loading ESM models.")
    # Load ESM2 model
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    esm2_model, esm2_alphabet = esm2.pretrained.esm2_t33_650M_UR50D()
    esm2_model = esm2_model.to(args.device)
    esm2_model.eval()  # Set to evaluation mode
    if args.use_esm3:
        from esm.models.esm3 import ESM3
        from esm.utils.constants.models import ESM3_OPEN_SMALL
        # preapare ESM3 model
        client = ESM3.from_pretrained(ESM3_OPEN_SMALL, device=device)
    else:
        client = None

    # ===========================
    #### Initialize model
    # ===========================
    print("Loading ROADMAP models.")
    roadmap_model = ROADMAPnet(hidden_dim=args.first_model_hidden_dim, out_dim=args.first_model_out_dim,
                       ki_num_bins=args.ki_num_bins, kcat_num_bins=args.kcat_num_bins,
                       km_num_bins=args.km_num_bins, device=device,
                       dtype=torch.float32, use_esm3=args.use_esm3)
    roadmap_model = roadmap_model.to(device)
    # Load checkpoint if available
    assert os.path.exists(args.first_model_path), "ERROR: Cannot find ROADMAP model checkpoint!"
    checkpoint = torch.load(args.first_model_path, weights_only=False)
    roadmap_model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded checkpoint from '{args.first_model_path}'.")

    if not args.use_ROADMAP:
        model = None
    # 需要补充对 ki kcat km model的读取。但是首先要根据args，来判断ki kcat km 是什么类型的model
    print("Loading KI/KCAT/KM models.")

    if args.unimodel:
        print("[INFO] Entering uni-model mode...")
        uni_model = load_second_stage_unimodel(args, device)
        ki_model = kcat_model = km_model = None
    else:
        print("[INFO] Entering multi-model mode...")
        uni_model  = None
        ki_model = load_second_stage_model(args, args.second_ki_model_path, device, category_bins=args.ki_num_bins)
        kcat_model = load_second_stage_model(args, args.second_kcat_model_path, device, category_bins=args.kcat_num_bins)
        km_model = load_second_stage_model(args, args.second_km_model_path, device, category_bins=args.km_num_bins)

    # ===========================
    #### Prepare protein dict and ligand dict
    # ===========================
    print("Loading protein and ligand dict.")
    if os.path.exists(args.prot_dict_dp):
        protein_dict = torch.load(args.prot_dict_dp, weights_only=False)
    else:
        protein_dict = {}

    if os.path.exists(args.ligand_dict_dp):
        ligand_dict = torch.load(args.ligand_dict_dp, weights_only=False)
    else:
        ligand_dict = {}


    # ===========================
    #### Load dataset
    # ===========================
    print("Reading csv files.")
    data_df_list = []
    for data_path, output_path in zip(input_data_list, output_path_list):
        if os.path.isdir(data_path):
            # 若是文件夹，则批量读
            for file_name in os.listdir(data_path):
                if file_name.endswith('.csv'):
                    csv_path = os.path.join(data_path, file_name)
                reader = pd.read_csv(csv_path, chunksize=10000, engine='c')
                chunks = [chunk for chunk in reader]  # 将所有块存入列表
                for chunk in chunks:  # 遍历每块
                    # 在这里对每个块进行处理，比如更新字典
                    protein_dict, ligand_dict = update_dictionary(args, chunk, protein_dict, ligand_dict, esm2_model, esm2_alphabet, client, device)
                if chunks:
                    df = pd.concat(chunks, axis=0)  # 合并当前文件的所有块
                else:
                    df = None
                data_df_list.append((df, file_name, output_path))
        else:
            # 单文件
            df = pd.read_csv(data_path)
            data_df_list.append((df, os.path.basename(data_path).rstrip('.csv'), output_path))

    # final update dict
    print("Updating protein and ligand dict.")
    protein_dict, ligand_dict = update_dictionary(args,
                                pd.concat([df for df, _, _ in data_df_list], axis = 0),
                                protein_dict, ligand_dict,
                                esm2_model, esm2_alphabet, client, device)

    # ===========================
    #### Inference
    # ===========================
    for df, fname, output_path in data_df_list:
        if args.unimodel:
            df_pred = run_inference_unimodel(args, df, protein_dict, ligand_dict, roadmap_model, uni_model, device)
        else:
            df_pred = run_inference(args, df, protein_dict, ligand_dict, roadmap_model,
                              ki_model, kcat_model, km_model, device)
        if os.path.isdir(output_path):
            save_path = os.path.join(output_path,
                         f"{fname}.{os.path.basename(args.first_model_path).rstrip('.pt').rstrip('.pkl')}.ROADMAP_pred.csv")
            # df_pred.to_pickle(save_path)
            df_pred.to_csv(save_path, index = None)
        else:
            save_path = output_path
            out_dir = os.path.dirname(save_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            df_pred.to_csv(save_path, index = None)
        print(f"[INFO] {save_path} saved.")





