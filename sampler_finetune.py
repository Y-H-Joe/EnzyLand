# -*- coding: utf-8 -*-
"""
Created on Wed Dec 11 15:25:32 2024

@author: Yihang (Ethan) Zhou

Contact: yihangjoe@foxmail.com
         https://github.com/Y-H-Joe/

================================ description ==================================
Fine-tune the second-stage EnzyLand samplers on a user-provided few-shot data set.
The first-stage EnzyLand model is kept fixed and is used to extract kinetic
features. The public sampler fine-tuning workflow trains the kcat and Km
second-stage samplers; kcat/Km is derived during inference as log10(kcat) -
log10(Km).
=================================== input =====================================

=================================== output ====================================

================================= parameters ==================================

=================================== example ===================================

=================================== warning ===================================

"""

import argparse
import os
from tqdm import tqdm
import random
import pickle

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as Data

import esm2

from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error,\
                            accuracy_score, f1_score
from scipy.stats import pearsonr, spearmanr
from math import sqrt

from dataset import update_dictionary, prepare_feat_added_dataset_and_rag
from utils import category_mapping, plot_scatter_and_metrics, parse_seed_arg, bin2value
from modules import EnzyLandNet, ModelFactory

# ===========================
#### parser definition
# ===========================

parser = argparse.ArgumentParser(description="Fine-tune EnzyLand second-stage samplers.")

## Dataset
parser.add_argument('--train_csv', type=str, default=r"data\EnzyLand_train.csv", help='Training CSV file.')
parser.add_argument('--test_csv', type=str, default=r"data\EnzyLand_test.csv", help='Test CSV file.')
parser.add_argument('--val_csv', type=str, default=r"data\EnzyLand_val.csv", help='Validation CSV file.')
parser.add_argument('--protein_col', type=str, default='sequence', help='Protein sequence column.')
parser.add_argument('--ligand_col', type=str, default='smiles', help='Substrate SMILES column.')
parser.add_argument('--category_col', type=str, default='category', help='Kinetic category column. Only kcat and km are used for sampler fine-tuning.')
parser.add_argument('--ph_col', type=str, default='ph', help='pH column.')
parser.add_argument('--temp_col', type=str, default='temperature', help='Temperature column in Celsius.')
parser.add_argument('--value_col', type=str, default='log10value', help='Measured log10 kinetic value column.')
parser.add_argument('--bin_col', type=str, default='bin', help='Temporary bin-label column used for bin-transfer training.')

## Bin definition
parser.add_argument('--bin_list', type=str, default=r"EnzyLand_bins.txt", help='Predefined EnzyLand bin boundary file.')
parser.add_argument('--kcat_num_bins', type=int, default=612, help='Number of bins for kcat classification.')
parser.add_argument('--km_num_bins', type=int, default=547, help='Number of bins for Km classification.')

## Feature dictionaries and first-stage model
parser.add_argument('--prot_dict_dp', type=str, default=r"dict\protein_dict.pt", help='Protein embedding dictionary.')
parser.add_argument('--ligand_dict_dp', type=str, default=r"dict\ligand_dict.pt", help='Ligand feature dictionary.')
parser.add_argument('--first_model_path', type=str, default=r"ckpt\foundation_model\EnzyLand_foundation_model.pt", help='First-stage EnzyLand checkpoint.')
parser.add_argument('--first_model_hidden_dim', type=int, default=256, help='First-stage hidden dimension.')
parser.add_argument('--first_model_out_dim', type=int, default=16, help='First-stage output feature dimension.')
parser.add_argument('--trained_model_hidden_dim', type=int, default=256, help='Hidden dimension used by optional torch samplers.')
parser.add_argument('--trained_model_out_dim', type=int, default=16, help='Output feature dimension used by optional torch samplers.')

## Second-stage sampler
parser.add_argument('--model_name', type=str, default='random_forest', choices=['mlp_torch', 'mlp', 'random_forest', 'elastic_net', 'decision_tree', 'gbdt', 'lr', 'bayes', 'knn'], help='Second-stage sampler model family.')
parser.add_argument('--model_type', type=str, default='bin_transfer', choices=['classifier', 'regressor', 'bin_transfer'], help='Second-stage sampler type.')
parser.add_argument('--epochs', type=int, default=5000, help='Epochs for mlp_torch samplers.')
parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate for mlp_torch samplers.')
parser.add_argument('--batch_size', type=int, default=20000, help='Batch size for feature extraction and torch training.')

## Few-shot adaptation
parser.add_argument('--use_few_shot', type=int, default=1, choices=[0, 1], help='Append a few-shot CSV to the base training set.')
parser.add_argument('--few_shot_csv', type=str, nargs='+',
                    default=[

                    # r"example\few_shot.csv"

                    r"D:\Projects\ROADMAP\data\nmlta\LTA.few_shot.csv",
                    r"D:\Projects\ROADMAP\data\nmlta\LTA.few_shot.csv",
                    r"D:\Projects\ROADMAP\data\nmlta\LTA.few_shot.csv",
                    r"D:\Projects\ROADMAP\data\nmlta\LTA.few_shot.csv",
                    r"D:\Projects\ROADMAP\data\nmlta\LTA.few_shot.csv",

                    ], help='Few-shot CSV file(s).')
parser.add_argument('--augmented_few_shot_csv', type=str, nargs='+',
                    default=[

                    # r"example\few_shot.augment.csv"

                    r"D:\Projects\ROADMAP\data\nmlta\LTA.few_shot.augment.1.csv",
                    r"D:\Projects\ROADMAP\data\nmlta\LTA.few_shot.augment.2.csv",
                    r"D:\Projects\ROADMAP\data\nmlta\LTA.few_shot.augment.3.csv",
                    r"D:\Projects\ROADMAP\data\nmlta\LTA.few_shot.augment.4.csv",
                    r"D:\Projects\ROADMAP\data\nmlta\LTA.few_shot.augment.5.csv",

                    ], help='Output augmented few-shot CSV file(s).')
parser.add_argument('--few_shot_target_n', type=int, default=-1, help='Target augmented few-shot sample count. <=0 uses the automatic rule.')
parser.add_argument('--few_shot_sample_weight', type=float, default=1.0, help='Few-shot sampling weight relative to base samples.')
parser.add_argument('--mask_rate', type=float, default=0.0, help='Amino-acid masking rate for few-shot augmentation.')
parser.add_argument('--ph_temp_perturb', type=float, default=0.05, help='Relative perturbation range for pH and temperature.')
parser.add_argument('--kcat_y_perturb', type=float, default=0.05, help='Relative perturbation range for kcat labels in linear space.')
parser.add_argument('--km_y_perturb', type=float, default=0.1, help='Relative perturbation range for Km labels in linear space.')

## Output and runtime
parser.add_argument('--result_dir', type=str, nargs='+',
                    default=[
                    # r"outputs\sampler_finetune"

                    r"D:\lta_roadmap.few_shot.seed11",
                    r"D:\lta_roadmap.few_shot.seed21",
                    r"D:\lta_roadmap.few_shot.seed31",
                    r"D:\lta_roadmap.few_shot.seed41",
                    r"D:\lta_roadmap.few_shot.seed51",

                        ], help='Output directory/directories.')
parser.add_argument('--seed', type=parse_seed_arg, default=[42,43,44,45,46], help='One seed, or one seed per few-shot/result pair.')
parser.add_argument('--device', type=str, default='cuda:0', help='Torch device, for example cuda:0 or cpu.')


def set_global_seed(seed):
    seed = int(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_seed_list(seed_arg, n_pairs):
    """
    Resolve seed(s) for each input-output pair.
    If seed_arg is a scalar int, use the same seed for all pairs.
    If seed_arg is a list/tuple of length 1, broadcast it to all pairs.
    If seed_arg is a list/tuple whose length equals n_pairs, map one-to-one.
    Otherwise raise an error.
    """
    if isinstance(seed_arg, (int, np.integer)):
        return [int(seed_arg)] * n_pairs

    if isinstance(seed_arg, (list, tuple)):
        seed_list = [int(x) for x in seed_arg]
        if len(seed_list) == 1:
            return seed_list * n_pairs
        if len(seed_list) == n_pairs:
            return seed_list
        raise ValueError(
            f"[ERROR] Invalid number of seeds: got {len(seed_list)}, but number of input-output pairs is {n_pairs}. "
            f"Use one seed, or one seed per pair."
        )

    raise ValueError(f"[ERROR] Invalid seed type: {type(seed_arg)}")

args = parser.parse_args()



# ===========================
#### few-shot sampling helpers
# ===========================

def _rebalance_few_shot_numpy(args, x_train, y_train, fewshot_mask=None):
    """
    Rebalance training data so that few-shot : base â‰ˆ args.few_shot_sample_weight : 1.
    Default args.few_shot_sample_weight = 1.0 reproduces the current 1:1 setting.
    """
    if fewshot_mask is None:
        return x_train, np.array(y_train)

    fewshot_mask = np.asarray(fewshot_mask, dtype=bool)
    Xf, yf = x_train[fewshot_mask], np.array(y_train)[fewshot_mask]
    Xb, yb = x_train[~fewshot_mask], np.array(y_train)[~fewshot_mask]
    n_f, n_b = len(Xf), len(Xb)

    if n_f == 0 or n_b == 0:
        return x_train, np.array(y_train)

    weight = float(getattr(args, 'few_shot_sample_weight', 1.0))
    target_n_f = max(0, int(round(n_b * weight)))
    rng = np.random.default_rng(args.seed)

    if target_n_f == 0:
        x_train = Xb
        y_train = yb
    else:
        idx_f = rng.integers(0, n_f, size=target_n_f, endpoint=False)
        Xf_rep, yf_rep = Xf[idx_f], yf[idx_f]
        x_train = np.concatenate([Xb, Xf_rep], axis=0)
        y_train = np.concatenate([yb, yf_rep], axis=0)

    perm = rng.permutation(len(x_train))
    x_train = x_train[perm]
    y_train = np.asarray(y_train)[perm]
    return x_train, y_train


def _build_few_shot_batch_iterator(args, X_train, X_train_t, y_train_t, fewshot_mask, batch_size):
    """
    Build a batch iterator with few-shot : base â‰ˆ args.few_shot_sample_weight : 1.
    Default args.few_shot_sample_weight = 1.0 reproduces the current 1:1 setting.
    """
    if fewshot_mask is None:
        fewshot_mask = np.zeros(len(X_train), dtype=bool)

    fs_idx = np.where(np.asarray(fewshot_mask, dtype=bool))[0]
    bg_idx = np.where(~np.asarray(fewshot_mask, dtype=bool))[0]
    rng = np.random.default_rng(args.seed)

    def batch_iterator():
        n = len(X_train)
        if n == 0:
            return
        n_batches = max(1, int(np.ceil(n / batch_size)))
        weight = max(0.0, float(getattr(args, 'few_shot_sample_weight', 1.0)))
        if weight == 0.0:
            fs_batch_size = 0
        else:
            fs_batch_size = int(round(batch_size * weight / (1.0 + weight)))
            if len(fs_idx) > 0 and len(bg_idx) > 0 and batch_size > 1:
                fs_batch_size = min(max(fs_batch_size, 1), batch_size - 1)
        bg_batch_size = batch_size - fs_batch_size

        all_idx = np.arange(n, dtype=int)
        for _ in range(n_batches):
            parts = []
            if fs_batch_size > 0 and len(fs_idx) > 0:
                parts.append(rng.choice(fs_idx, size=fs_batch_size, replace=True))
            if bg_batch_size > 0 and len(bg_idx) > 0:
                parts.append(rng.choice(bg_idx, size=bg_batch_size, replace=True))
            if not parts:
                idx = rng.choice(all_idx, size=min(batch_size, n), replace=(n < batch_size))
            else:
                idx = np.concatenate(parts, axis=0)
                rng.shuffle(idx)
            yield X_train_t[idx], y_train_t[idx]

    return batch_iterator

# ===========================
#### train
# ===========================

def train_regressor_sklearn(args, regressor, x_train, x_test, y_train, y_test,
                            model_dp = '', save=True, fewshot_mask=None):
    """
    """
    # === few-shot weighted rebalancing for sklearn models ===
    x_train, y_train = _rebalance_few_shot_numpy(args, x_train, y_train, fewshot_mask=fewshot_mask)

    regressor.train(x_train, y_train)
    loss_curve = getattr(regressor.model, 'loss_curve_', None)
    y_pred_train = regressor.predict(x_train)
    y_pred_test = regressor.predict(x_test)

    y_train_np = np.array(y_train)
    y_test_np = np.array(y_test)
    y_pred_train_np = np.array(y_pred_train)
    y_pred_test_np = np.array(y_pred_test)
    train_PCC = pearsonr(y_train_np, y_pred_train_np)[0] if len(y_train_np) > 1 else 0.0
    train_SCC = spearmanr(y_train_np, y_pred_train_np)[0] if len(y_train_np) > 1 else 0.0
    test_PCC = pearsonr(y_test_np, y_pred_test_np)[0] if len(y_test_np) > 1 else 0.0
    test_SCC = spearmanr(y_test_np, y_pred_test_np)[0] if len(y_test_np) > 1 else 0.0

    # mse
    train_mse = mean_squared_error(y_train_np, np.array(y_pred_train))
    test_mse = mean_squared_error(y_test_np, y_pred_test_np)
    # rmse
    train_rmse = np.sqrt(train_mse)
    test_rmse = np.sqrt(test_mse)
    # mae
    train_mae = mean_absolute_error(y_train_np, y_pred_train_np)
    test_mae = mean_absolute_error(y_test_np, y_pred_test_np)
    train_r2 = r2_score(y_train_np, y_pred_train_np)
    test_r2 = r2_score(y_test_np, y_pred_test_np)

    if save:
        with open(model_dp, 'wb') as f:
            pickle.dump(regressor.model, f)

    results = {
        'train_MSE': train_mse,
        'test_MSE': test_mse,
        'train_RMSE': train_rmse,
        'test_RMSE': test_rmse,
        'train_SCC': train_SCC,
        'train_PCC': train_PCC,
        'test_SCC': test_SCC,
        'test_PCC': test_PCC,
        'train_R2': train_r2,
        'test_R2': test_r2,
        'train_MAE': train_mae,
        'test_MAE': test_mae,
        'loss_curve': loss_curve
    }

    return results, regressor, y_pred_test_np

def train_regressor_torch(args, regressor, X_train, X_test, y_train, y_test, model_dp='',
                          save=True, log_dp=None, fewshot_mask=None):
    """
    Train a small PyTorch regressor and return final train/test metrics after
    restoring the best checkpoint. The saved model is selected by test loss,
    and reported metrics are computed once more after reloading that best state.
    """
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.device = str(device)
    model = regressor.model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1).to(device)

    batch_iterator = _build_few_shot_batch_iterator(
        args, X_train, X_train_t, y_train_t, fewshot_mask=fewshot_mask, batch_size=args.batch_size
    )

    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1).to(device)

    # train_dataset = Data.TensorDataset(X_train_t, y_train_t)
    # train_loader = Data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    best_test_loss = float('inf')
    best_model_state = None

    for epoch in tqdm(range(args.epochs), leave=False):
        model.train()
        # for Xb, yb in train_loader:
        #     optimizer.zero_grad()
        #     logits = model(Xb)
        #     loss = criterion(logits, yb)
        #     loss.backward()
        #     optimizer.step()
        for Xb, yb in batch_iterator():
            optimizer.zero_grad()
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            test_logits = model(X_test_t)
            test_loss = criterion(test_logits, y_test_t).item()

        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_model_state = model.state_dict()

    if log_dp is not None:
        pass

    model.load_state_dict(best_model_state)
    if save:
        torch.save(model.state_dict(), model_dp)

    model.eval()
    with torch.no_grad():
        # Train final metrics
        train_logits = model(X_train_t)
        train_pred = train_logits.cpu().numpy().flatten()
        y_train_cpu = y_train_t.cpu().numpy().flatten()
        final_train_loss = criterion(train_logits, y_train_t).item()
        final_train_mse = np.mean((y_train_cpu - train_pred) ** 2)
        final_train_rmse = np.sqrt(final_train_mse)
        if len(y_train_cpu) > 1:
            final_train_r2 = r2_score(y_train_cpu, train_pred)
            final_train_mae = mean_absolute_error(y_train_cpu, train_pred)
            final_train_PCC = pearsonr(y_train_cpu, train_pred)[0]
            final_train_SCC = spearmanr(y_train_cpu, train_pred)[0]
        else:
            final_train_r2 = 0.0
            final_train_mae = 0.0
            final_train_PCC = 0.0
            final_train_SCC = 0.0

        # Test final metrics
        test_logits = model(X_test_t)
        final_test_pred = test_logits.cpu().numpy().flatten()
        y_test_cpu = y_test_t.cpu().numpy().flatten()
        final_test_loss = criterion(test_logits, y_test_t).item()
        final_test_mse = np.mean((y_test_cpu - final_test_pred) ** 2)
        final_test_rmse = np.sqrt(final_test_mse)
        if len(y_test_cpu) > 1:
            final_test_r2 = r2_score(y_test_cpu, final_test_pred)
            final_test_mae = mean_absolute_error(y_test_cpu, final_test_pred)
            final_test_PCC = pearsonr(y_test_cpu, final_test_pred)[0]
            final_test_SCC = spearmanr(y_test_cpu, final_test_pred)[0]
        else:
            final_test_r2 = 0.0
            final_test_mae = 0.0
            final_test_PCC = 0.0
            final_test_SCC = 0.0

    final_results = {
        'train_loss': final_train_loss,
        'train_MSE': final_train_mse,
        'train_RMSE': final_train_rmse,
        'train_MAE': final_train_mae,
        'train_R2': final_train_r2,
        'train_PCC': final_train_PCC,
        'train_SCC': final_train_SCC,
        'test_loss': final_test_loss,
        'test_MSE': final_test_mse,
        'test_RMSE': final_test_rmse,
        'test_MAE': final_test_mae,
        'test_R2': final_test_r2,
        'test_PCC': final_test_PCC,
        'test_SCC': final_test_SCC
    }

    return final_results, model, final_test_pred


def train_classifier_sklearn(args, classifier, x_train, x_test, y_train, y_test,
                            save=True, model_dp='', bin_list=None, fewshot_mask=None):
    """
    Train a sklearn classifier sampler.

    For bin_transfer, ACC and F1 are computed on predicted bins. Regression
    metrics are computed after converting true/predicted bins back to
    continuous log10 kinetic values.
    """
    # === few-shot weighted rebalancing for sklearn models ===
    x_train, y_train = _rebalance_few_shot_numpy(args, x_train, y_train, fewshot_mask=fewshot_mask)
    classifier.train(x_train, y_train)
    loss_curve = getattr(classifier.model, 'loss_curve_', None)
    y_pred_train = classifier.predict(x_train)
    y_pred_test = classifier.predict(x_test)
    y_train_np = np.array(y_train)
    y_test_np = np.array(y_test)
    y_pred_train_np = np.array(y_pred_train)
    y_pred_test_np = np.array(y_pred_test)

    # test_proba = classifier.predict_proba(x_test)
    # train_proba = classifier.predict_proba(x_train)  # shape: [N_train, n_classes]
    # train_pred_proba = train_proba[np.arange(len(train_proba)), y_pred_train_np]
    # train_correct = (y_pred_train_np == y_train_np).astype(float)
    # train_brier_score = np.mean((train_pred_proba - train_correct) ** 2)
    # test_pred_proba = test_proba[np.arange(len(test_proba)), y_pred_test_np]
    # test_correct = (y_pred_test_np == y_test_np).astype(float)
    # test_brier_score = np.mean((test_pred_proba - test_correct) ** 2)

    proba_train = None
    proba_test  = None
    if hasattr(classifier.model, "predict_proba"):
        proba_train = classifier.model.predict_proba(x_train)
        proba_test  = classifier.model.predict_proba(x_test)

    if proba_train is not None and proba_test is not None:
        classes = classifier.model.classes_
        y_pred_train_np = y_pred_train_np.astype(classes.dtype, copy=False)
        y_pred_test_np  = y_pred_test_np.astype(classes.dtype,  copy=False)

        class_to_col = {cls: i for i, cls in enumerate(classes)}
        train_cols = np.array([class_to_col.get(c, -1) for c in y_pred_train_np], dtype=int)
        test_cols  = np.array([class_to_col.get(c, -1) for c in y_pred_test_np],  dtype=int)

        train_mask_ok = (train_cols >= 0)
        test_mask_ok  = (test_cols  >= 0)

        train_pred_proba = np.zeros(len(proba_train), dtype=float)
        test_pred_proba  = np.zeros(len(proba_test),  dtype=float)

        train_pred_proba[train_mask_ok] = proba_train[np.arange(len(proba_train))[train_mask_ok], train_cols[train_mask_ok]]
        test_pred_proba[test_mask_ok]   = proba_test [np.arange(len(proba_test ))[test_mask_ok],  test_cols [test_mask_ok]]
    else:
        train_pred_proba = None
        test_pred_proba  = None

    if (train_pred_proba is not None) and (test_pred_proba is not None):
        train_correct = (y_pred_train_np == y_train_np).astype(float)
        test_correct  = (y_pred_test_np  == y_test_np ).astype(float)
        train_brier_score = float(np.mean((train_pred_proba - train_correct) ** 2))
        test_brier_score  = float(np.mean((test_pred_proba  - test_correct ) ** 2))
        confidence_scores = test_pred_proba
    else:
        train_brier_score = None
        test_brier_score  = None
        confidence_scores = None

    if args.model_type == 'bin_transfer':
        # train_acc = accuracy_score(y_train_np, y_pred_train_np)
        # test_acc = accuracy_score(y_test_np, y_pred_test_np)
        # train_f1 = f1_score(y_train_np, y_pred_train_np, average='macro') if len(np.unique(y_train_np)) > 1 else 0.0
        # test_f1 = f1_score(y_test_np, y_pred_test_np, average='macro') if len(np.unique(y_test_np)) > 1 else 0.0

        if bin_list is None:
            raise ValueError("bin_list cannot be None when model_type is 'bin_transfer'.")

        y_train_bins        = y_train_np.astype(np.int64, copy=False)
        y_pred_train_bins   = y_pred_train_np.astype(np.int64, copy=False)
        y_test_bins         = y_test_np.astype(np.int64,  copy=False)
        y_pred_test_bins    = y_pred_test_np.astype(np.int64,  copy=False)

        train_acc = accuracy_score(y_train_bins, y_pred_train_bins)
        test_acc  = accuracy_score(y_test_bins,  y_pred_test_bins)
        train_f1  = f1_score(y_train_bins, y_pred_train_bins, average='macro') if len(np.unique(y_train_bins)) > 1 else 0.0
        test_f1   = f1_score(y_test_bins,  y_pred_test_bins,  average='macro') if len(np.unique(y_test_bins))  > 1 else 0.0


        y_train_value      = bin2value(y_train_bins,      bin_list)
        y_train_pred_value = bin2value(y_pred_train_bins, bin_list)
        y_test_value       = bin2value(y_test_bins,       bin_list)
        y_test_pred_value  = bin2value(y_pred_test_bins,  bin_list)

        train_MSE = mean_squared_error(y_train_value, y_train_pred_value)
        test_MSE = mean_squared_error(y_test_value, y_test_pred_value)
        train_RMSE = sqrt(train_MSE)
        test_RMSE = sqrt(test_MSE)
        if len(y_train_value) > 1:
            train_PCC = pearsonr(y_train_value, y_train_pred_value)[0]
            train_SCC = spearmanr(y_train_value, y_train_pred_value)[0]
            train_R2 = r2_score(y_train_value, y_train_pred_value)
        else:
            train_PCC = 0.0
            train_SCC = 0.0
            train_R2 = 0.0
        if len(y_test_value) > 1:
            test_PCC = pearsonr(y_test_value, y_test_pred_value)[0]
            test_SCC = spearmanr(y_test_value, y_test_pred_value)[0]
            test_R2 = r2_score(y_test_value, y_test_pred_value)
        else:
            test_PCC = 0.0
            test_SCC = 0.0
            test_R2 = 0.0
        results = {
            'train_ACC': train_acc,
            'test_ACC': test_acc,
            'train_F1': train_f1,
            'test_F1': test_f1,
            'train_MSE': train_MSE,
            'test_MSE': test_MSE,
            'train_SCC': train_SCC,
            'train_PCC': train_PCC,
            'test_SCC': test_SCC,
            'test_PCC': test_PCC,
            'train_RMSE': train_RMSE,
            'test_RMSE': test_RMSE,
            'train_R2': train_R2,
            'test_R2': test_R2,
            'loss_curve': loss_curve,
            'train_Brier': train_brier_score,
            'test_Brier': test_brier_score
        }
        y_pred_test_np = y_test_pred_value
    else:
        train_acc = accuracy_score(y_train_np, y_pred_train_np)
        test_acc = accuracy_score(y_test_np, y_pred_test_np)
        train_PCC = pearsonr(y_train_np, y_pred_train_np)[0] if len(y_train_np) > 1 else 0.0
        train_SCC = spearmanr(y_train_np, y_pred_train_np)[0] if len(y_train_np) > 1 else 0.0
        test_PCC = pearsonr(y_test_np, y_pred_test_np)[0] if len(y_test_np) > 1 else 0.0
        test_SCC = spearmanr(y_test_np, y_pred_test_np)[0] if len(y_test_np) > 1 else 0.0
        train_loss = mean_squared_error(y_train_np, y_pred_train_np)
        test_loss = mean_squared_error(y_test_np, y_pred_test_np)
        train_f1 = f1_score(y_train_np, y_pred_train_np, average='macro') if len(np.unique(y_train_np)) > 1 else 0.0
        test_f1 = f1_score(y_test_np, y_pred_test_np, average='macro') if len(np.unique(y_test_np)) > 1 else 0.0
        results = {
            'train_MSE': train_loss,
            'test_MSE': test_loss,
            'train_SCC': train_SCC,
            'train_PCC': train_PCC,
            'test_SCC': test_SCC,
            'test_PCC': test_PCC,
            'train_ACC': train_acc,
            'test_ACC': test_acc,
            'train_F1': train_f1,
            'test_F1': test_f1,
            'loss_curve': loss_curve,
            'train_Brier': train_brier_score,
            'test_Brier': test_brier_score
        }
    if save:
        with open(model_dp, 'wb') as f:
            pickle.dump(classifier.model, f)
    return results, classifier, y_pred_test_np, confidence_scores


def train_classifier_torch(args, classifier, X_train, X_test, y_train, y_test,
                           model_dp='', save=True, log_dp=None, bin_list = None, fewshot_mask=None):
    """
    Train a small PyTorch classifier sampler.

    For bin_transfer, ACC and F1 are computed on predicted bins. Regression
    metrics are computed after converting true/predicted bins back to
    continuous log10 kinetic values. Returned confidence scores are top-1
    softmax probabilities on the test set.
    """
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.device = str(device)
    model = classifier.model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)

    batch_iterator = _build_few_shot_batch_iterator(
        args, X_train, X_train_t, y_train_t, fewshot_mask=fewshot_mask, batch_size=args.batch_size
    )


    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.long).to(device)

    # train_dataset = Data.TensorDataset(X_train_t, y_train_t)
    # train_loader = Data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    best_val_acc = 0.0
    best_model_state = None

    epoch_list = []
    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []
    train_mses = []
    train_sccs = []
    train_pccs = []
    test_mses = []
    test_sccs = []
    test_pccs = []
    train_brier_scores = []
    test_brier_scores = []

    for epoch in tqdm(range(args.epochs), leave=False):
        model.train()
        # for Xb, yb in train_loader:
        #     optimizer.zero_grad()
        #     logits = model(Xb)
        #     loss = criterion(logits, yb)
        #     loss.backward()
        #     optimizer.step()
        for Xb, yb in batch_iterator():
            optimizer.zero_grad()
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            # train metrics
            train_logits = model(X_train_t)
            train_pred = train_logits.argmax(dim=-1)
            train_loss = criterion(train_logits, y_train_t).item()
            train_acc = (train_pred == y_train_t).float().mean().item()

            y_train_cpu = y_train_t.cpu().numpy()
            y_train_pred_cpu = train_pred.cpu().numpy()

            train_probs = torch.softmax(train_logits, dim=-1)  # [batch_size, num_classes]
            train_confidence_scores = torch.max(train_probs, dim=-1)[0].cpu().numpy()
            train_correct_binary = (y_train_pred_cpu == y_train_cpu).astype(np.float32)
            train_brier_score = np.mean((train_confidence_scores - train_correct_binary) ** 2)
            # mse
            train_mse = np.mean((y_train_cpu - y_train_pred_cpu)**2)

            if len(y_train_cpu) > 1:
                train_PCC = pearsonr(y_train_cpu, y_train_pred_cpu)[0]
                train_SCC = spearmanr(y_train_cpu, y_train_pred_cpu)[0]
            else:
                train_PCC = 0.0
                train_SCC = 0.0

            # test metrics
            test_logits = model(X_test_t)
            test_pred = test_logits.argmax(dim=-1)
            test_loss = criterion(test_logits, y_test_t).item()
            test_acc = (test_pred == y_test_t).float().mean().item()

            y_test_cpu = y_test_t.cpu().numpy()
            y_test_pred_cpu = test_pred.cpu().numpy()

            test_pred_probs = torch.softmax(test_logits, dim=-1)
            confidence_scores = torch.max(test_pred_probs, dim=-1)[0].cpu().numpy()
            test_correct_binary = (y_test_pred_cpu == y_test_cpu).astype(np.float32)
            test_brier_score = np.mean((confidence_scores - test_correct_binary) ** 2)
            # mse
            test_mse = np.mean((y_test_cpu - y_test_pred_cpu)**2)

            if len(y_test_cpu) > 1:
                test_PCC = pearsonr(y_test_cpu, y_test_pred_cpu)[0]
                test_SCC = spearmanr(y_test_cpu, y_test_pred_cpu)[0]
            else:
                test_PCC = 0.0
                test_SCC = 0.0

        if test_acc >= best_val_acc:
            best_val_acc = test_acc
            best_model_state = model.state_dict()

        epoch_list.append(epoch)
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        train_mses.append(train_mse)
        train_sccs.append(train_SCC)
        train_pccs.append(train_PCC)
        test_mses.append(test_mse)
        test_sccs.append(test_SCC)
        test_pccs.append(test_PCC)
        train_brier_scores.append(train_brier_score)
        test_brier_scores.append(test_brier_score)

    if log_dp is not None:
        if not os.path.exists(log_dp) or os.path.getsize(log_dp) == 0:
            with open(log_dp, 'a') as f:
                f.write('epoch\ttrain_loss\ttest_loss\ttrain_acc\ttest_acc\ttest_MSE\ttest_SCC\ttest_PCC\train_BS\ttest_BS\n')
        with open(log_dp, 'a') as f:
            for epoch, train_loss, test_loss, train_acc, test_acc, test_mse, test_SCC, test_PCC, train_BS, test_BS in \
                zip(epoch_list, train_losses, test_losses, train_accs, test_accs, test_mses, test_sccs, test_pccs, train_brier_scores, test_brier_scores):
                f.write(f"{epoch+1}\t{train_loss:.4f}\t{test_loss:.4f}\t{train_acc:.4f}\t{test_acc:.4f}\t{test_mse:.4f}\t{test_SCC:.4f}\t{test_PCC:.4f}\t{train_BS}\t{test_BS}\n")

    model.load_state_dict(best_model_state)
    if save:
        torch.save(model.state_dict(), model_dp)

    model.eval()
    with torch.no_grad():
        train_logits = model(X_train_t)
        train_pred = train_logits.argmax(dim=-1)
        train_loss = criterion(train_logits, y_train_t).item()
        train_acc = (train_pred == y_train_t).float().mean().item()
        y_train_cpu = y_train_t.cpu().numpy()
        y_train_pred_cpu = train_pred.cpu().numpy()

        test_logits = model(X_test_t)
        test_pred = test_logits.argmax(dim=-1)
        test_loss = criterion(test_logits, y_test_t).item()
        test_acc = (test_pred == y_test_t).float().mean().item()
        y_test_cpu = y_test_t.cpu().numpy()
        y_test_pred_cpu = test_pred.cpu().numpy()

        train_probs = torch.softmax(train_logits, dim=-1)  # [batch_size, num_classes]
        train_confidence_scores = torch.max(train_probs, dim=-1)[0].cpu().numpy()
        train_correct_binary = (y_train_pred_cpu == y_train_cpu).astype(np.float32)
        train_brier_score = np.mean((train_confidence_scores - train_correct_binary) ** 2)
        test_pred_probs = torch.softmax(test_logits, dim=-1)
        confidence_scores = torch.max(test_pred_probs, dim=-1)[0].cpu().numpy()
        test_correct_binary = (y_test_pred_cpu == y_test_cpu).astype(np.float32)
        test_brier_score = np.mean((confidence_scores - test_correct_binary) ** 2)

        if args.model_type == 'bin_transfer':
            train_f1 = f1_score(y_train_cpu, y_train_pred_cpu, average='macro') if len(np.unique(y_train_cpu)) > 1 else 0.0
            test_f1 = f1_score(y_test_cpu, y_test_pred_cpu, average='macro') if len(np.unique(y_test_cpu)) > 1 else 0.0

            if bin_list is not None:
                y_train_value = bin2value(y_train_cpu, bin_list)
                y_train_pred_value = bin2value(y_train_pred_cpu, bin_list)
                y_test_value = bin2value(y_test_cpu, bin_list)
                y_test_pred_value = bin2value(y_test_pred_cpu, bin_list)
            else:
                raise ValueError("bin_list cannot be None when model_type is 'bin_transfer'.")

            train_mse = np.mean((y_train_value - y_train_pred_value)**2)
            test_mse = np.mean((y_test_value - y_test_pred_value)**2)
            train_rmse = sqrt(train_mse)
            test_rmse = sqrt(test_mse)
            if len(y_train_value) > 1:
                train_pcc = pearsonr(y_train_value, y_train_pred_value)[0]
                train_scc = spearmanr(y_train_value, y_train_pred_value)[0]
                train_r2 = r2_score(y_train_value, y_train_pred_value)
            else:
                train_pcc = 0.0
                train_scc = 0.0
                train_r2 = 0.0

            if len(y_test_value) > 1:
                test_pcc = pearsonr(y_test_value, y_test_pred_value)[0]
                test_scc = spearmanr(y_test_value, y_test_pred_value)[0]
                test_r2 = r2_score(y_test_value, y_test_pred_value)
            else:
                test_pcc = 0.0
                test_scc = 0.0
                test_r2 = 0.0

            final_results = {
                'train_ACC': train_acc,
                'test_ACC': test_acc,
                'train_F1': train_f1,
                'test_F1': test_f1,
                'train_MSE': train_mse,
                'test_MSE': test_mse,
                'train_SCC': train_scc,
                'test_SCC': test_scc,
                'train_PCC': train_pcc,
                'test_PCC': test_pcc,
                'train_RMSE': train_rmse,
                'test_RMSE': test_rmse,
                'train_R2': train_r2,
                'test_R2': test_r2,
                'train_Brier': train_brier_score,
                'test_Brier': test_brier_score
            }

            y_test_pred_cpu = y_test_pred_value
        else:
            train_mse = np.mean((y_train_cpu - y_train_pred_cpu)**2)
            if len(y_train_cpu) > 1:
                train_PCC = pearsonr(y_train_cpu, y_train_pred_cpu)[0]
                train_SCC = spearmanr(y_train_cpu, y_train_pred_cpu)[0]
            else:
                train_PCC = 0.0
                train_SCC = 0.0
            train_f1 = f1_score(y_train_cpu, y_train_pred_cpu, average='macro') if len(np.unique(y_train_cpu)) > 1 else 0.0

            test_mse = np.mean((y_test_cpu - y_test_pred_cpu)**2)
            if len(y_test_cpu) > 1:
                test_PCC = pearsonr(y_test_cpu, y_test_pred_cpu)[0]
                test_SCC = spearmanr(y_test_cpu, y_test_pred_cpu)[0]
            else:
                test_PCC = 0.0
                test_SCC = 0.0
            test_f1 = f1_score(y_test_cpu, y_test_pred_cpu, average='macro') if len(np.unique(y_test_cpu)) > 1 else 0.0

            final_results = {
                'train_ACC': train_acc,
                'test_ACC': test_acc,
                'train_MSE': train_mse,
                'test_MSE': test_mse,
                'train_SCC': train_SCC,
                'test_SCC': test_SCC,
                'train_PCC': train_PCC,
                'test_PCC': test_PCC,
                'train_F1': train_f1,
                'test_F1': test_f1,
                'train_Brier': train_brier_score,
                'test_Brier': test_brier_score
            }

    return final_results, model, y_test_pred_cpu, confidence_scores

# ===========================
#### utils
# ===========================

def update_df_value2bin_v2(args, category_mapping, df, kcat_bin_list, km_bin_list):
    """
    Add bin labels for the public kcat/Km sampler workflow.

    Rows from other kinetic categories are left untouched and skipped by
    run_experiment. The category column may contain either string labels or the
    integer category codes used internally after feature generation.
    """
    mask_kcat = (df[args.category_col] == 'kcat') | (df[args.category_col] == category_mapping['kcat'])
    mask_km = (df[args.category_col] == 'km') | (df[args.category_col] == category_mapping['km'])
    if args.model_type in ['bin_transfer', 'classifier']:
        if args.bin_col not in df.columns:
            df[args.bin_col] = np.nan
        df.loc[mask_kcat, args.bin_col] = np.digitize(df.loc[mask_kcat, args.value_col], kcat_bin_list)
        df.loc[mask_km, args.bin_col] = np.digitize(df.loc[mask_km, args.value_col], km_bin_list)
        df.loc[mask_kcat | mask_km, args.bin_col] = df.loc[mask_kcat | mask_km, args.bin_col].astype(int)
    return mask_kcat.values, mask_km.values


# ===========================
#### few shot
# ===========================

def _mask_sequence(seq: str, mask_rate: float, rng: np.random.Generator) -> str:
    """
    """
    if not isinstance(seq, str) or len(seq) == 0:
        return seq
    legal = set("ARNDCEQGHILKMFPSTWYV")
    idxs = [i for i, ch in enumerate(seq) if ch in legal]
    if not idxs:
        return seq
    k = max(1, int(round(len(idxs) * mask_rate)))
    sel = set(rng.choice(idxs, size=min(k, len(idxs)), replace=False))
    out = []
    i = 0
    while i < len(seq):
        if i in sel:
            out.append("<mask>")
            i += 1
        else:
            out.append(seq[i])
            i += 1
    return "".join(out)

def _perturb_relative(x, max_ratio: float, rng: np.random.Generator):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return x
        u = rng.uniform(-max_ratio, max_ratio)
        return float(x) * (1.0 + float(u))
    except Exception:
        return x

def _perturb_log10value_via_linear(log10_value, max_ratio: float, rng: np.random.Generator):
    try:
        if log10_value is None or (isinstance(log10_value, float) and np.isnan(log10_value)):
            return log10_value
        linear_value = 10 ** float(log10_value)
        u = rng.uniform(-max_ratio, max_ratio)
        perturbed_value = max(linear_value * (1.0 + float(u)), 1e-300)
        return float(np.log10(perturbed_value))
    except Exception:
        return log10_value

def _decide_target_n(n0: int) -> int:
    """
    Automatic fallback target when args.few_shot_target_n <= 0.
    """
    if n0 < 20:
        return 500
    if n0 < 50:
        return 1000
    if n0 < 100:
        return 2500
    if n0 < 10000:
        return 10000
    return n0

def augment_few_shot(args, few_shot_df: pd.DataFrame, output) -> pd.DataFrame:
    """
    """
    rng = np.random.default_rng(args.seed)
    src = few_shot_df.reset_index(drop=True).copy()
    n0 = len(src)
    if n0 == 0:
        raise ValueError("few_shot_df is empty; cannot augment.")

    target_n = args.few_shot_target_n if (getattr(args, "few_shot_target_n", -1) and \
                                          args.few_shot_target_n > 0) else _decide_target_n(n0)

    out_parts = [src]

    add_n = target_n - n0
    if add_n > 0:
        take_idx = rng.integers(low=0, high=n0, size=add_n, endpoint=False)
        aug = src.iloc[take_idx].reset_index(drop=True).copy()

        seq_col = args.protein_col
        ph_col = args.ph_col
        t_col  = args.temp_col
        y_col = args.value_col

        seqs  = aug[seq_col].tolist()  if seq_col in aug.columns else None
        phs   = aug[ph_col].tolist()   if ph_col  in aug.columns else None
        temps = aug[t_col].tolist()    if t_col   in aug.columns else None
        ys    = aug[y_col].tolist()     if y_col   in aug.columns else None
        cats  = aug[args.category_col].tolist() if args.category_col in aug.columns else None

        for i in range(len(aug)):
            if seqs is not None:
                per_rate = float(rng.uniform(0.0, float(args.mask_rate)))
                seqs[i] = _mask_sequence(str(seqs[i]), per_rate, rng)

            if phs is not None:
                phs[i] = _perturb_relative(phs[i], float(args.ph_temp_perturb), rng)
            if temps is not None:
                temps[i] = _perturb_relative(temps[i], float(args.ph_temp_perturb), rng)
            if ys is not None:
                y_perturb_ratio = 0.0
                if cats is not None:
                    cat_i = cats[i]
                    if cat_i == 'kcat' or cat_i == category_mapping.get('kcat'):
                        y_perturb_ratio = float(args.kcat_y_perturb)
                    elif cat_i == 'km' or cat_i == category_mapping.get('km'):
                        y_perturb_ratio = float(args.km_y_perturb)
                if y_perturb_ratio > 0:
                    ys[i] = _perturb_log10value_via_linear(ys[i], y_perturb_ratio, rng)

        if seqs is not None:  aug[seq_col] = seqs
        if phs is not None:   aug[ph_col]  = phs
        if temps is not None: aug[t_col]   = temps
        if ys is not None:    aug[y_col]   = ys

        out_parts.append(aug)

    out_df = pd.concat(out_parts, axis=0, ignore_index=True)

    dirpath = os.path.dirname(getattr(args, "augmented_few_shot_csv", ""))
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
    out_df.to_csv(output, index=False)

    return out_df


# ===========================
#### run
# ===========================
def run_experiment(args, tr, train_df, test_df, protein_dict, ligand_dict, model, device):
    # ===========================
    # Bin transfer
    # ===========================
    bin_list = pd.read_csv(args.bin_list, sep='\t', header=None, index_col=0)
    kcat_bin_list = eval(list(bin_list.loc['kcat'])[0])
    km_bin_list = eval(list(bin_list.loc['km'])[0])

    mask_kcat_train, mask_km_train = update_df_value2bin_v2(args, category_mapping, train_df, kcat_bin_list, km_bin_list)
    mask_kcat_test, mask_km_test = update_df_value2bin_v2(args, category_mapping, test_df, kcat_bin_list, km_bin_list)

    fs_mask_train = train_df['is_few_shot'].values if 'is_few_shot' in train_df.columns else np.zeros(len(train_df), dtype=bool)

    feature_cols = [col for col in train_df.columns if col.startswith('feat')]
    if len(feature_cols) == 0:
        raise ValueError("[ERROR] No feature columns found. Run prepare_feat_added_dataset_and_rag before sampler training.")
    train_features = train_df[feature_cols].values
    test_features = test_df[feature_cols].values

    original_y_test = test_df[args.value_col]
    if args.model_type in ['classifier', 'bin_transfer']:
        y_train = train_df[args.bin_col]
        y_test = test_df[args.bin_col]
    else:
        y_train = train_df[args.value_col]
        y_test = test_df[args.value_col]

    metrics = {}
    y_test_list = []
    y_pred_list = []
    confi_score_list = []

    def train_one_sampler(category_name, train_mask, test_mask, class_num, category_bin_list):
        if np.sum(train_mask) == 0 or np.sum(test_mask) == 0:
            print(f"[WARN] Skip {category_name}: no train/test rows for this category.")
            return

        category_train_features = train_features[train_mask]
        category_test_features = test_features[test_mask]
        category_y_train = y_train[train_mask].values
        category_y_test = y_test[test_mask].values
        category_fs_mask = fs_mask_train[train_mask]

        print(f"[INFO] Starting training {category_name} based model")
        category_model = ModelFactory(args.model_type, args.model_name, class_num,
                                      category_train_features.shape[1], seed=args.seed)
        model_path = os.path.join(args.result_dir, f'EnzyLand_{args.model_name}_{category_name}.pkl')
        log_path = os.path.join(args.result_dir, f'EnzyLand_{args.model_name}_{category_name}_train.log')

        if args.model_name != 'mlp_torch':
            if args.model_type == 'regressor':
                results, _, y_pred = train_regressor_sklearn(
                    args, category_model,
                    category_train_features, category_test_features,
                    category_y_train, category_y_test,
                    save=True, model_dp=model_path,
                    fewshot_mask=category_fs_mask)
            else:
                results, _, y_pred, conf = train_classifier_sklearn(
                    args, category_model,
                    category_train_features, category_test_features,
                    category_y_train, category_y_test,
                    save=True, model_dp=model_path,
                    bin_list=category_bin_list,
                    fewshot_mask=category_fs_mask)
                confi_score_list.append(conf)
        else:
            if args.model_type == 'regressor':
                model_path = os.path.join(args.result_dir, f'EnzyLand_{args.model_name}_{category_name}.pt')
                results, _, y_pred = train_regressor_torch(
                    args, category_model,
                    category_train_features, category_test_features,
                    category_y_train, category_y_test,
                    save=True, model_dp=model_path,
                    log_dp=log_path,
                    fewshot_mask=category_fs_mask)
            else:
                model_path = os.path.join(args.result_dir, f'EnzyLand_{args.model_name}_{category_name}.pt')
                results, _, y_pred, conf = train_classifier_torch(
                    args, category_model,
                    category_train_features, category_test_features,
                    category_y_train, category_y_test,
                    save=True, model_dp=model_path,
                    log_dp=log_path,
                    bin_list=category_bin_list,
                    fewshot_mask=category_fs_mask)
                confi_score_list.append(conf)

        metrics[category_name] = results
        y_test_list.append(original_y_test[test_mask])
        y_pred_list.append(y_pred)

    train_one_sampler('kcat', mask_kcat_train, mask_kcat_test, args.kcat_num_bins, kcat_bin_list)
    train_one_sampler('km', mask_km_train, mask_km_test, args.km_num_bins, km_bin_list)

    assert len(metrics) > 0, "[Error] No kcat or km rows are available for sampler training."

    scatter_path = os.path.join(args.result_dir, f"{args.model_name}_scatter_train_ratio_{tr}.pdf")
    calibration_path = os.path.join(args.result_dir, f"{args.model_name}_calibration_train_ratio_{tr}.pdf")
    try:
        plot_scatter_and_metrics(
            y_test_list, y_pred_list, confi_score_list, metrics,
            args.model_name, scatter_path, calibration_path,
            category_names=tuple(metrics.keys()))
    except Exception as e:
        print(f"plot_scatter_and_metrics error: {e}")
    return metrics

# ===========================
#### Main
# ===========================
if __name__ == '__main__':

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
    enzyland_model = EnzyLandNet(hidden_dim=args.first_model_hidden_dim,
                                 out_dim=args.first_model_out_dim,
                                 kcat_num_bins=args.kcat_num_bins,
                                 km_num_bins=args.km_num_bins,
                                 device=device,
                                 dtype=torch.float32)
    enzyland_model = enzyland_model.to(device)
    # Load checkpoint if available
    assert os.path.exists(args.first_model_path), "[ERROR] Cannot find EnzyLand model checkpoint!"
    checkpoint = torch.load(args.first_model_path, weights_only=False)
    enzyland_model.load_state_dict(checkpoint['model_state_dict'] , strict=False)
    enzyland_model.eval()
    print(f"[INFO] Loaded checkpoint from '{args.first_model_path}'.")

    # ===========================
    #### Prepare protein dict and ligand dict
    # ===========================
    print("[INFO] Loading protein and ligand dict.")
    if os.path.exists(args.prot_dict_dp):
        protein_dict = torch.load(args.prot_dict_dp, weights_only=False)
    else:
        print("[WARN] Cannot find protein dict, build from scratch, will take longer time.")
        protein_dict = {}

    if os.path.exists(args.ligand_dict_dp):
        ligand_dict = torch.load(args.ligand_dict_dp, weights_only=False)
    else:
        print("[WARN] Cannot find ligand dict, build from scratch, will take longer time.")
        ligand_dict = {}

    result_dirs = args.result_dir
    augmented_few_shot_csvs = args.augmented_few_shot_csv
    ori_train_csv = args.train_csv
    pair_count = len(list(zip(args.few_shot_csv, augmented_few_shot_csvs, result_dirs)))
    seed_list = resolve_seed_list(args.seed, pair_count)
    for pair_idx, (few_shot_csv, augmented_few_shot_csv, result_dir) in enumerate(zip(args.few_shot_csv, augmented_few_shot_csvs, result_dirs)):
        args.seed = int(seed_list[pair_idx])
        set_global_seed(args.seed)
        args.train_csv = ori_train_csv
        train_df = pd.read_csv(args.train_csv)
        test_df = pd.read_csv(args.test_csv)
        val_df = pd.read_csv(args.val_csv)
        args.augmented_few_shot_csv = augmented_few_shot_csv
        args.result_dir = result_dir
        os.makedirs(result_dir, exist_ok=True)
        if args.use_few_shot:
            if os.path.isfile(few_shot_csv):
                print("[INFO] Find few shot file! Enter in few shot learning mode!")
                few_shot_df = pd.read_csv(few_shot_csv)
                selected_cols = [
                    args.protein_col, args.ligand_col, args.category_col,
                    args.ph_col, args.temp_col, args.value_col
                ]
                few_shot_df = few_shot_df[selected_cols]
                train_df = train_df[selected_cols]
                augmented_few = augment_few_shot(args, few_shot_df, output=augmented_few_shot_csv)
                augmented_few['is_few_shot'] = 1
                train_df['is_few_shot']   = 0
                train_df = pd.concat([train_df, augmented_few], axis=0, ignore_index=True)
                new_train_csv = args.train_csv.rstrip('.csv') + '.add_few_shot.csv'
                train_df.to_csv(new_train_csv, index=None)
                args.train_csv = new_train_csv
            else:
                raise ValueError("Cannot find few_shot csv! Exit.")

        print("[INFO] Updating dictionary...")
        protein_dict, ligand_dict = update_dictionary(args, pd.concat([train_df, test_df, val_df], axis=0),
                                protein_dict, ligand_dict,
                                esm2_model, esm2_alphabet, device=device)

        # ===========================
        #### Initialize dataset
        # ===========================
        print("[INFO] Adding features to dataset.")
        prepare_feat_added_dataset_and_rag(args, enzyland_model, protein_dict,
                                           ligand_dict, esm2_model, esm2_alphabet,
                                           result_dir = result_dir)

        # ===========================
        #### Load dataset
        # ===========================
        print("[INFO] Reading dataset files.")
        train_out_dp = os.path.join(result_dir, os.path.basename(args.train_csv).rstrip('.csv') + '.add_feat.pkl')
        test_out_dp = os.path.join(result_dir, os.path.basename(args.test_csv).rstrip('.csv') + '.add_feat.pkl')
        val_out_dp = os.path.join(result_dir, os.path.basename(args.val_csv).rstrip('.csv') + '.add_feat.pkl')

        train_df = pd.read_pickle(train_out_dp)
        test_df = pd.read_pickle(test_out_dp)
        for _, row in train_df.iterrows():
            category = category_mapping.get(row[args.category_col], row[args.category_col])
            train_df.at[_, args.category_col] = category
        for _, row in test_df.iterrows():
            category = category_mapping.get(row[args.category_col], row[args.category_col])
            test_df.at[_, args.category_col] = category


        # ===========================
        #### Train
        # ===========================
        train_ratio = round(train_df.shape[0] / (train_df.shape[0] + test_df.shape[0] + val_df.shape[0]), 2)
        run_experiment(args, train_ratio, train_df, test_df, protein_dict, ligand_dict, enzyland_model, device)

        # ===========================
        #### Clean
        # ===========================
        if os.path.isfile(few_shot_csv):
            if args.train_csv.endswith('.add_few_shot.csv'):
                os.remove(args.train_csv)
                os.remove(train_out_dp)
                os.remove(test_out_dp)
                os.remove(val_out_dp)

