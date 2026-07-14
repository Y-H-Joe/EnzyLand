# -*- coding: utf-8 -*-
"""
Core EnzyLand model modules and second-stage sampler loaders.
"""
import os
import pickle

import numpy as np
import torch
import torch.nn as nn

from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB


# ==================
#### Sampler Models
# ==================

class SimpleLinearClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim=64, drop_out=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(p=drop_out)

    def forward(self, x):
        x = self.dropout(self.ln1(self.fc1(x)))
        x = torch.relu(x)
        x = self.dropout(self.ln2(self.fc2(x)))
        x = torch.relu(x)
        return self.fc3(x)


class SimpleLinearRegressor(nn.Module):
    def __init__(self, input_dim, num_classes=1, hidden_dim=64, drop_out=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(p=drop_out)

    def forward(self, x):
        x = self.dropout(self.ln1(self.fc1(x)))
        x = torch.relu(x)
        x = self.dropout(self.ln2(self.fc2(x)))
        x = torch.relu(x)
        return self.fc3(x)


class ModelFactory:
    def __init__(self, model_type, model_name, class_num, input_dim, seed=42, args=None):
        self.args = args
        self.model_name = model_name
        self.seed = seed
        self.class_num = class_num
        self.model = self._get_model(model_type, class_num, input_dim)

    def _get_model(self, model_type, class_num, input_dim):
        if model_type == 'multihead':
            hidden = self.args.trained_model_hidden_dim
            ki_C = self.args.ki_num_bins
            kcat_C = self.args.kcat_num_bins
            km_C = self.args.km_num_bins
            kcat_km_C = self.args.kcat_km_num_bins

            class MultiHeadClassifier(nn.Module):
                def __init__(self, in_dim, hid, C_ki, C_kcat, C_km, C_kcatkm):
                    super().__init__()
                    self.trunk = nn.Sequential(
                        nn.Linear(in_dim, hid),
                        nn.ReLU(inplace=True),
                        nn.Dropout(0.1),
                    )
                    self.head_ki = nn.Linear(hid, C_ki)
                    self.head_kcat = nn.Linear(hid, C_kcat)
                    self.head_km = nn.Linear(hid, C_km)
                    self.head_kcat_km = nn.Linear(hid, C_kcatkm)

                def forward(self, x):
                    z = self.trunk(x)
                    return {
                        'ki': self.head_ki(z),
                        'kcat': self.head_kcat(z),
                        'km': self.head_km(z),
                        'kcat_km': self.head_kcat_km(z)
                    }
            return MultiHeadClassifier(input_dim, hidden, ki_C, kcat_C, km_C, kcat_km_C)

        if model_type == 'regressor':
            if self.model_name.lower() == 'mlp_torch':
                return SimpleLinearRegressor(input_dim)
            if self.model_name.lower() == 'mlp':
                return MLPRegressor(random_state=self.seed, max_iter=500)
            if self.model_name.lower() == 'random_forest':
                return RandomForestRegressor(random_state=self.seed, n_estimators=300, max_depth=20)
            if self.model_name.lower() == 'elastic_net':
                return ElasticNet(random_state=self.seed)
            if self.model_name.lower() == 'decision_tree':
                return DecisionTreeRegressor(random_state=self.seed)
            if self.model_name.lower() == 'gbdt':
                return GradientBoostingRegressor(random_state=self.seed)
            raise ValueError(f"Unknown model name: {self.model_name}")

        if model_type in ['classifier', 'bin_transfer']:
            if self.model_name.lower() == 'mlp_torch':
                return SimpleLinearClassifier(input_dim, class_num)
            if self.model_name.lower() == 'mlp':
                return MLPClassifier(random_state=self.seed, hidden_layer_sizes=(class_num,), max_iter=500)
            if self.model_name.lower() == 'random_forest':
                return RandomForestClassifier(random_state=self.seed, n_estimators=100, max_depth=15,
                                              min_samples_split=10, min_samples_leaf=5)
            if self.model_name.lower() == 'knn':
                return KNeighborsClassifier()
            if self.model_name.lower() == 'lr':
                return LogisticRegression(random_state=self.seed, max_iter=500)
            if self.model_name.lower() == 'bayes':
                return GaussianNB()
            raise ValueError(f"Unknown model name: {self.model_name}")

        raise ValueError(f"Unknown model type: {model_type}")

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        return self.model.predict(X_test)

    def predict_proba(self, X_test):
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_test)
        return None


# ==================
#### EnzyLand Foundation Model
# ==================

class Track(nn.Module):
    def __init__(self, input_dim, hidden_dim, out_dim, device, dtype, drop_out):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim, dtype=dtype, device=device)
        self.ln1 = nn.LayerNorm(hidden_dim, dtype=dtype, device=device)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, dtype=dtype, device=device)
        self.ln2 = nn.LayerNorm(hidden_dim, dtype=dtype, device=device)
        self.fc3 = nn.Linear(hidden_dim, out_dim, dtype=dtype, device=device)
        self.dropout = nn.Dropout(p=drop_out)

    def forward(self, x):
        x = self.dropout(self.ln1(self.fc1(x)))
        x = torch.relu(x)
        x = self.dropout(self.ln2(self.fc2(x)))
        x = torch.relu(x)
        return self.fc3(x)


class EnzyLandNet(nn.Module):
    def __init__(self,
                 hidden_dim,
                 out_dim,
                 kcat_num_bins,
                 km_num_bins,
                 device,
                 dtype,
                 drop_out=0.1,
                 ph_emb_dim=16,
                 temp_emb_dim=16,
                 kcat_km_num_bins=0):
        super().__init__()
        self.hidden_dim1 = hidden_dim
        self.out_dim = out_dim
        self.device = device
        self.dtype = dtype
        self.kcat_km_num_bins = kcat_km_num_bins

        self.protein_feat_dim = 1280
        self.ligand_feat_dim = 188

        self.ph_emb = nn.Linear(1, ph_emb_dim, dtype=dtype, device=device)
        self.temp_emb = nn.Linear(1, temp_emb_dim, dtype=dtype, device=device)
        self.input_dim = self.protein_feat_dim + self.ligand_feat_dim + ph_emb_dim + temp_emb_dim

        self.ki_track = Track(self.input_dim, hidden_dim, out_dim, drop_out=drop_out, dtype=dtype, device=device)
        self.kcat_track = Track(self.input_dim, hidden_dim, out_dim, drop_out=drop_out, dtype=dtype, device=device)
        self.km_track = Track(self.input_dim, hidden_dim, out_dim, drop_out=drop_out, dtype=dtype, device=device)

        self.ki_classifier = nn.Linear(out_dim, 318, dtype=dtype, device=device)
        self.kcat_classifier = nn.Linear(out_dim, kcat_num_bins, dtype=dtype, device=device)
        self.km_classifier = nn.Linear(out_dim, km_num_bins, dtype=dtype, device=device)

    def forward(self, protein_feat, ligand_feat, ph, temp, return_regr_feat=False, return_share_ly_feat=False):
        ph_emb = self.ph_emb(ph)
        temp_emb = self.temp_emb(temp)
        x = torch.cat([protein_feat, ligand_feat, ph_emb, temp_emb], dim=-1)

        ki_features = self.ki_track(x)
        kcat_features = self.kcat_track(x)
        km_features = self.km_track(x)
        return ki_features, kcat_features, km_features


# ========================
#### Load modules
# ========================

def load_second_stage_model(args, model_path, device, category_bins):
    """Load a torch or sklearn second-stage sampler."""
    assert os.path.exists(model_path), f"[Warning] model_path={model_path} not found. Return None."

    if args.model_name.lower() == 'mlp_torch':
        if args.model_type in ['classifier', 'bin_transfer']:
            model = SimpleLinearClassifier(input_dim=args.trained_model_out_dim,
                                           num_classes=category_bins)
        else:
            model = SimpleLinearRegressor(input_dim=args.trained_model_out_dim)
        state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()
        return model

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model