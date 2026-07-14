# -*- coding: utf-8 -*-
"""
Created on Wed Dec 11 15:25:32 2024

@author: Yihang (Ethan) Zhou


Contact: yihangjoe@foxmail.com
         https://github.com/Y-H-Joe/

================================ description ==================================
Run EnzyLand inference from CSV inputs. The script accepts absolute or
script-relative paths, updates cached protein/ligand feature dictionaries in
chunks for large files, and writes log10-scale kcat, Km, and kcat/Km
predictions with confidence scores.
=================================== input =====================================

=================================== output ====================================

================================= parameters ==================================

=================================== example ===================================

=================================== warning ===================================

"""

import argparse
import os
import random
import pandas as pd
import numpy as np
import torch
import esm2

from dataset import update_dictionary, get_test_dataloader
from utils import get_test_features, batch_predict
from modules import EnzyLandNet, load_second_stage_model

# ===========================
#### Parameters
# ===========================

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_suffixes = ('.csv', '.csv.zip')


def resolve_path(path):
    if path is None or os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(script_dir, path))

parser = argparse.ArgumentParser(description=("Profile catalytic landscape with EnzyLand. "))

parser.add_argument('--data_dir', type=str, nargs = '+',
                    default=[ r"example\Data_S1_independent_testset.csv.zip",
                             ],
                    help="Input CSV file(s), zipped CSV file(s), or directories containing CSV files."
                    )

## dataset
parser.add_argument("--protein_col", default="sequence",
                    help="Protein sequence column.")
parser.add_argument("--ligand_col", default="smiles",
                    help="Substrate SMILES column.")
parser.add_argument("--ph_col", default="ph",
                    help="pH column.")
parser.add_argument("--temp_col", default="temperature",
                    help="Temperature column in Celsius.")

parser.add_argument("--default_ph", type=float, default=7.0,
                    help="pH used when the input lacks pH.")
parser.add_argument("--default_temperature", type=float, default=30.0,
                    help="Temperature used when the input lacks temperature.")

parser.add_argument('--bin_list', type=str, default=r"EnzyLand_bins.txt",
                    help='Predefined bin boundary file used by EnzyLand.')
parser.add_argument('--kcat_num_bins', type=int, default=612,
                    help='number of bins for kcat classification')
parser.add_argument('--km_num_bins', type=int, default=547,
                    help='number of bins for km classification')

## dictionary
parser.add_argument('--prot_dict_dp', type=str,
                    default=r"dict\protein_dict.pt",
                    help="Cached protein embedding dictionary. It is created or updated as needed.")
parser.add_argument('--ligand_dict_dp', type=str,
                    default=r"dict\ligand_dict.pt",
                    help="Cached ligand feature dictionary. It is created or updated as needed.")

## foundation model
parser.add_argument('--first_model_path', type=str,
                    default=r"ckpt\foundation_model\EnzyLand_foundation_model.pt",
                    help='Path to the first-stage EnzyLand foundation model.')
parser.add_argument('--first_model_hidden_dim', type=int, default=256,
                    help='Hidden dimension of the first-stage EnzyLand model.')
parser.add_argument('--first_model_out_dim', type=int, default=16,
                    help='Output feature dimension of the first-stage EnzyLand model.')
parser.add_argument('--trained_model_out_dim', type=int, default=16,
                    help='Feature dimension used by optional mlp_torch second-stage samplers.')

## sampler
parser.add_argument('--second_kcat_model_path', type=str,
                    # default=r"ckpt\sampler\EnzyLand_random_forest_kcat.pkl",
                    default=r"D:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_clustered_all_hardmine_bin_transfer_forest\ROADMAP_random_forest_kcat.pkl",
                    help='Path to the second-stage Kcat sampler.')
parser.add_argument('--second_km_model_path', type=str,
                    default=r"D:\Projects\ROADMAP\saved_models\checkpoint\best_roadmap_CL_4_fillPhT_1211_4thbin_clustered_all_hardmine_bin_transfer_forest\ROADMAP_random_forest_km.pkl",
                    help='Path to the second-stage Km sampler.')
parser.add_argument('--model_name', type=str, default='random_forest',
                    choices=['mlp_torch', 'mlp', 'random_forest', 'elastic_net',
                             'decision_tree', 'gbdt', 'lr', 'bayes', 'knn'],
                    help="Second-stage sampler model family.")
parser.add_argument('--model_type', type=str, default='bin_transfer',
                    choices=['classifier', 'regressor', 'bin_transfer'],
                    help='Second-stage sampler type.')
parser.add_argument('--method', type=str, default='all_bin',
                    choices=['max_bin', 'all_bin'],
                    help='max_bin: use the most likely bin. all_bin: use the probability-weighted average of all bins.')

## output
parser.add_argument('--result_dir', type=str, nargs='+',
                    default=[r"example\Data_S1_independent_testset.enzyland_pred.csv"],
                    help="Output CSV file(s), or one output directory when multiple input files are used.")

## others
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--device', type=str, default='cuda:0',
                    help='Torch device, for example cuda:0 or cpu.')
parser.add_argument('--batch_size', type=int, default=20000)
parser.add_argument('--read_chunksize', type=int, default=10000,
                    help='Number of input CSV rows read per chunk when updating feature dictionaries.')

args = parser.parse_args()


def run_inference(args,
                  data_df,
                  protein_dict,
                  ligand_dict,
                  enzyland_model,
                  kcat_model,
                  km_model,
                  device):
    """
    Run inference directly on data_df.

    EnzyLand extracts kcat and Km features from the first-stage model, then
    applies second-stage samplers. kcat/Km is derived as log10(kcat)-log10(Km).
    """
    bin_list_df = pd.read_csv(args.bin_list, sep='\t', header=None, index_col=0)
    kcat_bin_list = eval(list(bin_list_df.loc['kcat'])[0])
    km_bin_list = eval(list(bin_list_df.loc['km'])[0])

    print("[INFO] building test DataLoader for inference...")
    test_loader = get_test_dataloader(
        args, data_df, protein_dict, ligand_dict,
        enzyland_model,
        False,
        device=device,
        return_category=False,
        return_y=False
    )

    print("[INFO] extracting features via EnzyLandNet...")
    results_test = get_test_features(
        args, test_loader,
        return_category=False,
        return_y=False
    )
    kcat_features_all = results_test['kcat_features']
    km_features_all = results_test['km_features']

    print("[INFO] begin to predict...")
    kcat_pred_values, kcat_confidences = batch_predict(
        args, kcat_features_all, kcat_model, kcat_bin_list, args.method)
    km_pred_values, km_confidences = batch_predict(
        args, km_features_all, km_model, km_bin_list, args.method)

    data_df['Kcat_EnzyLand'] = kcat_pred_values
    data_df['Kcat_confidence'] = kcat_confidences
    data_df['Km_EnzyLand'] = km_pred_values
    data_df['Km_confidence'] = km_confidences
    data_df['Kcat_Km_EnzyLand'] = kcat_pred_values - km_pred_values
    data_df['Kcat_Km_confidence'] = (kcat_confidences + km_confidences) / 2
    return data_df

# ===========================
#### Main
# ===========================
if __name__ == '__main__':
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ===========================
    #### Data path resolve
    # ===========================
    args.bin_list = resolve_path(args.bin_list)
    args.prot_dict_dp = resolve_path(args.prot_dict_dp)
    args.ligand_dict_dp = resolve_path(args.ligand_dict_dp)
    args.first_model_path = resolve_path(args.first_model_path)
    args.second_kcat_model_path = resolve_path(args.second_kcat_model_path)
    args.second_km_model_path = resolve_path(args.second_km_model_path)

    input_data_list = [resolve_path(data_path) for data_path in args.data_dir]
    result_path_list = [resolve_path(output_path) for output_path in args.result_dir]

    if len(result_path_list) == len(input_data_list):
        output_path_list = result_path_list
    elif len(result_path_list) == 1:
        output_dir = result_path_list[0]
        os.makedirs(output_dir, exist_ok=True)
        output_path_list = []
        for input_path in input_data_list:
            fname = os.path.basename(input_path)
            for suffix in csv_suffixes:
                if fname.endswith(suffix):
                    fname = fname[:-len(suffix)]
                    break
            output_path_list.append(os.path.join(output_dir, f"{fname}.enzyland_pred.csv"))
    else:
        raise ValueError(
            f"[ERROR] len(result_dir) must be 1 or match len(data_dir): "
            f"{len(result_path_list)} vs {len(input_data_list)}"
        )

    for output_path in output_path_list:
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    # ===========================
    #### Load ESM
    # ===========================
    print("[INFO] Loading ESM models.")
    # Load ESM2 model
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.device = str(device)
    esm2_model, esm2_alphabet = esm2.pretrained.esm2_t33_650M_UR50D()
    esm2_model = esm2_model.to(device)
    esm2_model.eval()  # Set to evaluation mode

    # ===========================
    #### Initialize model
    # ===========================
    print("[INFO] Loading EnzyLand models.")
    enzyland_model = EnzyLandNet(hidden_dim=args.first_model_hidden_dim,
                                out_dim=args.first_model_out_dim,
                                kcat_num_bins=args.kcat_num_bins,
                                km_num_bins=args.km_num_bins,
                                device=device,
                                dtype=torch.float32,
                                )
    enzyland_model = enzyland_model.to(device)
    # Load checkpoint if available
    assert os.path.exists(args.first_model_path), "[ERROR] Cannot find EnzyLand model checkpoint!"
    checkpoint = torch.load(args.first_model_path, weights_only=False)
    enzyland_model.load_state_dict(checkpoint['model_state_dict'])
    enzyland_model.eval()
    print(f"[INFO] Loaded checkpoint from '{args.first_model_path}'.")

    print("[INFO] Loading KCAT/KM models.")
    kcat_model = load_second_stage_model(args, args.second_kcat_model_path, device, category_bins=args.kcat_num_bins)
    km_model = load_second_stage_model(args, args.second_km_model_path, device, category_bins=args.km_num_bins)

    # ===========================
    #### Prepare protein dict and ligand dict
    # ===========================
    print("[INFO] Loading protein and ligand dict.")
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
    print("[INFO] Reading files & updating dict.")
    data_df_list = []
    for data_path, output_path in zip(input_data_list, output_path_list):
        if os.path.isdir(data_path):
            for file_name in sorted(os.listdir(data_path)):
                if not file_name.endswith(csv_suffixes):
                    continue
                csv_path = os.path.join(data_path, file_name)
                chunks = []
                reader = pd.read_csv(csv_path, chunksize=args.read_chunksize, engine='c')
                for chunk in reader:
                    missing_cols = [col for col in [args.protein_col, args.ligand_col] if col not in chunk.columns]
                    if missing_cols:
                        raise ValueError(f"[ERROR] {file_name} missing required columns: {missing_cols}")
                    if args.ph_col not in chunk.columns:
                        chunk[args.ph_col] = args.default_ph
                    if args.temp_col not in chunk.columns:
                        chunk[args.temp_col] = args.default_temperature
                    chunk[args.ph_col] = pd.to_numeric(chunk[args.ph_col], errors='coerce').fillna(args.default_ph)
                    chunk[args.temp_col] = pd.to_numeric(chunk[args.temp_col], errors='coerce').fillna(args.default_temperature)
                    protein_dict, ligand_dict = update_dictionary(
                        args, chunk, protein_dict, ligand_dict,
                        esm2_model, esm2_alphabet, device=device)
                    chunks.append(chunk)
                if chunks:
                    df = pd.concat(chunks, axis=0)
                    data_df_list.append((df, file_name, output_path))
        else:
            fname = os.path.basename(data_path)
            chunks = []
            reader = pd.read_csv(data_path, chunksize=args.read_chunksize, engine='c')
            for chunk in reader:
                missing_cols = [col for col in [args.protein_col, args.ligand_col] if col not in chunk.columns]
                if missing_cols:
                    raise ValueError(f"[ERROR] {fname} missing required columns: {missing_cols}")
                if args.ph_col not in chunk.columns:
                    chunk[args.ph_col] = args.default_ph
                if args.temp_col not in chunk.columns:
                    chunk[args.temp_col] = args.default_temperature
                chunk[args.ph_col] = pd.to_numeric(chunk[args.ph_col], errors='coerce').fillna(args.default_ph)
                chunk[args.temp_col] = pd.to_numeric(chunk[args.temp_col], errors='coerce').fillna(args.default_temperature)
                protein_dict, ligand_dict = update_dictionary(
                    args, chunk, protein_dict, ligand_dict,
                    esm2_model, esm2_alphabet, device=device)
                chunks.append(chunk)
            if not chunks:
                raise ValueError(f"[ERROR] {fname} is empty.")
            df = pd.concat(chunks, axis=0)
            data_df_list.append((df, fname, output_path))


    # ===========================
    #### Inference
    # ===========================
    for df, fname, output_path in data_df_list:
        df_pred = run_inference(args, df, protein_dict, ligand_dict, enzyland_model,
                               kcat_model, km_model, device)
        if os.path.isdir(output_path):
            save_path = os.path.join(output_path,
                         f"{fname}.{os.path.basename(args.first_model_path).rstrip('.pt').rstrip('.pkl')}.EnzyLand_pred.csv")
            df_pred.to_csv(save_path, index = None, lineterminator='\n')
        else:
            save_path = output_path
            out_dir = os.path.dirname(save_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            df_pred.to_csv(save_path, index = None, lineterminator='\n')
        print(f"[INFO] {save_path} saved.")







