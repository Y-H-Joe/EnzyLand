# -*- coding: utf-8 -*-
"""
Utility functions used by EnzyLand inference and sampler fine-tuning.
"""
import ast

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm


# ========================
# Basic config
# ========================
category_mapping = {'ki': 0, 'kcat': 1, 'km': 2, 'kcat_km': 3}


def parse_seed_arg(v):
    """Parse an integer seed or a Python-style list/tuple of integer seeds."""
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (list, tuple)):
        return [int(x) for x in v]

    s = str(v).strip()
    try:
        parsed = ast.literal_eval(s)
    except Exception:
        return int(s)

    if isinstance(parsed, (int, np.integer)):
        return int(parsed)
    if isinstance(parsed, (list, tuple)):
        return [int(x) for x in parsed]
    raise ValueError(f"Invalid --seed value: {v}")


# ========================
#### Feature extraction
# ========================

def get_test_features(args, test_loader, return_category=False, return_y=False):
    ki_features = []
    kcat_features = []
    km_features = []
    kcat_km_features = []
    category = []
    y = []
    original_y = []

    for batch in tqdm(test_loader, desc="extracting features"):
        ki_features.append(batch['ki'].detach().cpu().numpy())
        kcat_features.append(batch['kcat'].detach().cpu().numpy())
        km_features.append(batch['km'].detach().cpu().numpy())
        if 'kcat_km' in batch:
            kcat_km_features.append(batch['kcat_km'].detach().cpu().numpy())

        if return_category and 'category' in batch:
            category.extend(batch['category'])
        if return_y and 'y' in batch:
            y.extend(batch['y'].detach().cpu().numpy() if torch.is_tensor(batch['y']) else batch['y'])
        if return_y and 'original_y' in batch:
            original_y.extend(batch['original_y'].detach().cpu().numpy()
                              if torch.is_tensor(batch['original_y']) else batch['original_y'])

    results = {
        'ki_features': np.concatenate(ki_features, axis=0),
        'kcat_features': np.concatenate(kcat_features, axis=0),
        'km_features': np.concatenate(km_features, axis=0),
    }
    if kcat_km_features:
        results['kcat_km_features'] = np.concatenate(kcat_km_features, axis=0)
    if return_category:
        results['category'] = category
    if return_y:
        results['y'] = np.asarray(y)
        if original_y:
            results['original_y'] = np.asarray(original_y)
    return results


# ========================
#### Plotting
# ========================

def _to_numpy_list(values):
    out = []
    for value in values:
        if value is None:
            out.append(np.array([]))
        elif torch.is_tensor(value):
            out.append(value.detach().cpu().numpy())
        else:
            out.append(np.asarray(value))
    return out


def plot_scatter_and_metrics(y_test_list, y_pred_list, confi_score_list, metrics_dict,
                             model_name, scatter_path, calibration_path,
                             category_names=('kcat', 'km'), correctness_threshold=0.05):
    """Save scatter and calibration plots matching the original training script.

    The scatter plot prints all metrics returned by the sampler training
    function. The calibration plot treats a prediction as correct when its
    absolute log10 error is within ``correctness_threshold``.
    """
    y_test_list = _to_numpy_list(y_test_list)
    y_pred_list = _to_numpy_list(y_pred_list)
    confi_score_list = _to_numpy_list(confi_score_list)

    valid_keys = [k for k in category_names if k in metrics_dict]
    y_test_list = [y for k, y in zip(category_names, y_test_list) if k in valid_keys]
    y_pred_list = [y for k, y in zip(category_names, y_pred_list) if k in valid_keys]

    if len(valid_keys) == 0:
        return

    titles = [k.upper() for k in valid_keys]
    fig, axes = plt.subplots(1, len(valid_keys), figsize=(6 * len(valid_keys), 6), squeeze=False)
    axes = axes[0]
    fig.suptitle(f"{model_name} prediction scatter", fontsize=16)

    for i, key in enumerate(valid_keys):
        y_test = np.asarray(y_test_list[i], dtype=float)
        y_pred = np.asarray(y_pred_list[i], dtype=float)
        mask = np.isfinite(y_test) & np.isfinite(y_pred)
        y_test = y_test[mask]
        y_pred = y_pred[mask]
        ax = axes[i]

        if len(y_test) > 1:
            fit = np.polyfit(y_test, y_pred, 1)
            fit_fn = np.poly1d(fit)
            ax.plot(y_test, fit_fn(y_test), 'r-', linewidth=1.0)

        ax.scatter(y_test, y_pred, alpha=0.6, edgecolors='k', label='values')
        ax.set_xlabel('y_test')
        ax.set_ylabel('y_pred')
        ax.set_title(f'{titles[i]} scatter')

        metrics_text_lines = []
        for metric_name, metric_value in metrics_dict[key].items():
            if isinstance(metric_value, (int, float, np.integer, np.floating)) and np.isfinite(metric_value):
                metrics_text_lines.append(f"{metric_name}: {metric_value:.4f}")
            else:
                metrics_text_lines.append(f"{metric_name}: {metric_value}")
        ax.text(0.05, 0.95, "\n".join(metrics_text_lines), transform=ax.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax.set_axisbelow(True)
        ax.grid(True)

    plt.tight_layout()
    plt.subplots_adjust(top=0.85)
    plt.savefig(scatter_path)
    plt.close()

    if len(confi_score_list) > 0:
        conf_by_key = [conf for k, conf in zip(valid_keys, confi_score_list)]
        fig2, axes2 = plt.subplots(1, len(conf_by_key), figsize=(6 * len(conf_by_key), 6), squeeze=False)
        axes2 = axes2[0]
        fig2.suptitle(f"{model_name} Calibration Curve", fontsize=16)

        for i, key in enumerate(valid_keys[:len(conf_by_key)]):
            ax2 = axes2[i]
            confidence_i = np.asarray(conf_by_key[i], dtype=float)
            y_test_i = np.asarray(y_test_list[i], dtype=float)
            y_pred_i = np.asarray(y_pred_list[i], dtype=float)
            mask = np.isfinite(confidence_i) & np.isfinite(y_test_i) & np.isfinite(y_pred_i)
            confidence_i = confidence_i[mask]
            y_test_i = y_test_i[mask]
            y_pred_i = y_pred_i[mask]
            if len(confidence_i) == 0:
                continue

            correctness = (np.abs(y_pred_i - y_test_i) <= correctness_threshold).astype(float)
            num_bins = 10
            bins = np.linspace(0.0, 1.0, num_bins + 1)
            bin_indices = np.digitize(confidence_i, bins) - 1
            fraction_positives = []
            mean_confidences = []
            for b in range(num_bins):
                in_bin = (bin_indices == b)
                if np.any(in_bin):
                    fraction_positives.append(np.mean(correctness[in_bin]))
                    mean_confidences.append(np.mean(confidence_i[in_bin]))
                else:
                    fraction_positives.append(np.nan)
                    mean_confidences.append(np.nan)

            ax2.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
            ax2.plot(mean_confidences, fraction_positives, 'o-', label='Reliability')
            ax2.set_xlim([0.0, 1.0])
            ax2.set_ylim([0.0, 1.05])
            ax2.set_xlabel('Mean predicted confidence')
            ax2.set_ylabel('Fraction of positives')
            ax2.set_title(f"{key.upper()} calibration")
            ax2.legend()
            ax2.set_axisbelow(True)
            ax2.grid(True)

        plt.tight_layout()
        plt.subplots_adjust(top=0.82)
        plt.savefig(calibration_path)
        plt.close()


def plot_metrics_trend(train_ratios, trend_metrics, model_name, save_path, x_label, title):
    """Dynamically plot every metric returned by each sampler."""
    regressors = []
    for item in trend_metrics:
        regressors += list(item.keys())
    regressors = sorted(set(regressors))

    all_metrics = set()
    for entry in trend_metrics:
        for reg in regressors:
            try:
                all_metrics.update(entry[reg].keys())
            except Exception:
                pass
    all_metrics = sorted(list(all_metrics))
    if len(regressors) == 0 or len(all_metrics) == 0:
        return

    fig, axes = plt.subplots(len(regressors), len(all_metrics),
                             figsize=(6 * len(all_metrics), 6 * len(regressors)),
                             squeeze=False)
    fig.suptitle(title, fontsize=16)

    data = {reg: {metric: [] for metric in all_metrics} for reg in regressors}
    for entry in trend_metrics:
        for reg in regressors:
            for metric in all_metrics:
                try:
                    data[reg][metric].append(entry[reg].get(metric, None))
                except Exception:
                    data[reg][metric].append(None)

    for i, reg in enumerate(regressors):
        for j, metric in enumerate(all_metrics):
            ax = axes[i][j]
            x = []
            y = []
            for tr, val in zip(train_ratios, data[reg][metric]):
                if val is not None and isinstance(val, (int, float, np.integer, np.floating)) and np.isfinite(val):
                    x.append(tr)
                    y.append(val)
            if len(x) > 0:
                ax.plot(x, y, marker='o', label=metric)
                ax.legend()
            ax.set_title(f'{reg.upper()} - {metric}')
            ax.set_xlabel(x_label)
            if j == 0:
                ax.set_ylabel('Value')
            ax.grid(True)

    plt.tight_layout()
    plt.subplots_adjust(top=0.9)
    plt.savefig(save_path)
    plt.close()


# ==================
#### Prediction
# ==================

def bin2value(bin_indices, bin_list):
    """Convert bin indices to scalar midpoint values."""
    values = []
    for b in bin_indices:
        if b == 0:
            val = bin_list[0]
        elif b == len(bin_list):
            val = bin_list[-1]
        else:
            val = (bin_list[b - 1] + bin_list[b]) / 2
        values.append(val)
    return np.array(values)


def _expected_value_from_probs(probs: torch.Tensor, bin_list):
    """Expectation over all bins for the all_bin method."""
    device = probs.device
    num_bins = probs.shape[-1]
    bin_values = torch.tensor(bin2value(np.arange(num_bins), bin_list),
                              dtype=probs.dtype,
                              device=device)
    return (probs * bin_values).sum(dim=-1)


def batch_predict(args, features_array, model, bin_list, method='max_bin', head=None):
    """Predict values and confidence scores from first-stage features."""
    B = features_array.shape[0]

    if model is None:
        return np.array([None] * B), np.array([None] * B)

    if args.model_name.lower() == 'mlp_torch':
        model.eval()
        preds_value = np.zeros(B, dtype=float)
        preds_conf = np.zeros(B, dtype=float) if args.model_type in ['classifier', 'bin_transfer'] else np.full(B, np.nan)

        bs = args.batch_size
        for start in tqdm(range(0, B, bs), desc="predicting"):
            end = min(start + bs, B)
            feat_t = torch.tensor(features_array[start:end], dtype=torch.float32, device=args.device)
            with torch.no_grad():
                raw_out = model(feat_t)
                logits = raw_out[head] if isinstance(raw_out, dict) else raw_out
            if args.model_type in ['classifier', 'bin_transfer']:
                probs = torch.softmax(logits, dim=-1)
                max_prob, bin_idx = probs.max(dim=-1)
                if method == 'all_bin':
                    val_arr = _expected_value_from_probs(probs, bin_list).cpu().numpy()
                else:
                    val_arr = bin2value(bin_idx.cpu().numpy(), bin_list) if args.model_type == 'bin_transfer' else bin_idx.cpu().numpy().astype(float)
                preds_value[start:end] = val_arr
                preds_conf[start:end] = max_prob.cpu().numpy()
            else:
                preds_value[start:end] = logits.squeeze(-1).cpu().numpy()
        return preds_value, preds_conf

    if args.model_type in ['classifier', 'bin_transfer']:
        if method == 'all_bin' and hasattr(model, 'predict_proba'):
            prob_arr = model.predict_proba(features_array)
            max_prob = prob_arr.max(axis=1)
            val_vector = bin2value(np.arange(prob_arr.shape[1]), bin_list)
            expected_vals = (prob_arr * val_vector).sum(axis=1)
            preds_value = expected_vals if args.model_type == 'bin_transfer' else np.argmax(prob_arr, axis=1).astype(float)
            return preds_value, max_prob

        bin_or_val = model.predict(features_array).astype(int)
        if hasattr(model, 'predict_proba'):
            prob_arr = model.predict_proba(features_array)
            conf_vals = prob_arr[np.arange(len(bin_or_val)), bin_or_val]
        else:
            conf_vals = np.full(B, np.nan)
        pred_values = bin2value(bin_or_val, bin_list) if args.model_type == 'bin_transfer' else bin_or_val.astype(float)
        return pred_values, conf_vals

    val_arr = model.predict(features_array)
    conf_arr = np.full(B, np.nan)
    return val_arr, conf_arr