# -*- coding: utf-8 -*-
"""
Dataset and feature-preparation utilities used by EnzyLand inference and sampler fine-tuning.
"""
import math
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from rdkit import Chem
from rdkit.Chem import MACCSkeys, Descriptors

# =====================================
#### Protein Feature Extraction Function
# =====================================

def get_esm2_embeddings(model, alphabet, sequences, device, truncation_seq_length=1022):
    """Return mean ESM2 embeddings for a list of protein sequences."""
    batch_converter = alphabet.get_batch_converter()
    results = {}

    def _get_single_chain_embedding(chain_seq):
        seq = chain_seq.replace("<mask>", "*")
        valid_len = len(seq)
        if valid_len > truncation_seq_length:
            interval = truncation_seq_length // 2
            num_chunks = math.ceil(valid_len / interval)
            representations = []
            for j in range(num_chunks):
                start = j * interval
                end = min((j + 1) * interval, valid_len)
                chunk_seq = seq[start:end].replace("*", "<mask>")
                _, _, batch_tokens = batch_converter([("0", chunk_seq)])
                batch_tokens = batch_tokens.to(device)
                with torch.no_grad():
                    out = model(batch_tokens, repr_layers=[33])
                chunk_len = end - start
                chunk_repr = out["representations"][33][0][1:chunk_len + 1].cpu()
                representations.append(chunk_repr)
            full_representation = torch.cat(representations, dim=0)[:valid_len]
        else:
            seq = seq.replace("*", "<mask>")
            _, _, batch_tokens = batch_converter([("0", seq)])
            batch_tokens = batch_tokens.to(device)
            with torch.no_grad():
                out = model(batch_tokens, repr_layers=[33])
            full_representation = out["representations"][33][0][1:valid_len + 1].cpu()
        return full_representation.mean(dim=0)

    for i, seq in enumerate(sequences):
        chains = [s for s in str(seq).split(";") if s != ""]
        seen = set()
        unique_chains = []
        for chain in chains:
            if chain not in seen:
                seen.add(chain)
                unique_chains.append(chain)
        chain_embeddings = [_get_single_chain_embedding(chain) for chain in unique_chains]
        results[str(i)] = {"mean_representation": torch.stack(chain_embeddings, dim=0).mean(dim=0)}
    return results


# ==================================
#### Ligand Feature Extraction Function
# ==================================

def atom_features(atom):
    """Generate atom-level features with basic and extended properties."""
    features = [
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetTotalNumHs(),
        atom.GetImplicitValence(),
        atom.GetFormalCharge(),
        int(atom.GetIsAromatic()),
        int(atom.GetHybridization()),
        int(atom.IsInRing()),
        atom.GetMass(),
        atom.GetNumRadicalElectrons(),
        atom.GetTotalValence(),
        atom.GetNumExplicitHs(),
        int(atom.HasProp('_ChiralityPossible')),
        {
            Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW: 1,
            Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW: 2,
            Chem.rdchem.ChiralType.CHI_UNSPECIFIED: 0
        }.get(atom.GetChiralTag(), 0)
    ]
    return np.array(features, dtype=float)


def get_molecular_fingerprint_features(mol):
    """Generate 166 MACCS fingerprint features."""
    maccs = MACCSkeys.GenMACCSKeys(mol)
    return np.array(list(maccs), dtype=float)[1:]


def get_physicochemical_properties(mol):
    """Calculate eight physicochemical descriptors using RDKit."""
    properties = [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.RingCount(mol),
        Descriptors.FractionCSP3(mol)
    ]
    return np.array(properties, dtype=float)


def get_ligand_features(smiles_list):
    """Generate 188-dimensional ligand features for a list of SMILES strings."""
    ligand_features = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None or mol.GetNumAtoms() == 0:
            ligand_features.append(torch.zeros(188, dtype=torch.float32))
            continue
        atom_features_array = np.array([atom_features(atom) for atom in mol.GetAtoms()])
        atom_features_mean = atom_features_array.mean(axis=0)
        fingerprint_features = get_molecular_fingerprint_features(mol)
        physicochemical_features = get_physicochemical_properties(mol)
        combined_features = np.concatenate([atom_features_mean, fingerprint_features, physicochemical_features])
        ligand_features.append(torch.tensor(combined_features, dtype=torch.float32))
    return torch.stack(ligand_features)


# ======================
#### Dictionary updates
# ======================

def update_dictionary(args, df, prot_dict, ligand_dict, esm_model, esm_alphabet,
                      device='cpu',
                      output_ligand_dict_dp=None, output_prot_dict_dp=None):
    """Update cached protein and ligand feature dictionaries for rows in df."""
    protein_list = [p for p in df[args.protein_col].dropna().astype(str).unique().tolist()
                    if p not in prot_dict]
    if protein_list:
        embeddings = get_esm2_embeddings(esm_model, esm_alphabet, protein_list, device)
        for i, protein in enumerate(protein_list):
            prot_dict[protein] = embeddings[str(i)]["mean_representation"].float().cpu()

    ligand_list = [s for s in df[args.ligand_col].dropna().astype(str).unique().tolist()
                   if s not in ligand_dict]
    if ligand_list:
        ligand_features = get_ligand_features(ligand_list)
        for ligand, feature in zip(ligand_list, ligand_features):
            ligand_dict[ligand] = feature.float().cpu()

    torch.save(prot_dict, output_prot_dict_dp or args.prot_dict_dp)
    torch.save(ligand_dict, output_ligand_dict_dp or args.ligand_dict_dp)
    return prot_dict, ligand_dict


# ======================
#### Dataset and DataLoader
# ======================

class TestDataset(Dataset):
    def __init__(self, args, data_df, protein_dict, ligand_dict, model, device,
                 return_category=False, return_y=False):
        self.args = args
        self.data_df = data_df.reset_index(drop=True)
        self.protein_dict = protein_dict
        self.ligand_dict = ligand_dict
        if model is not None:
            self.model = model.to(device)
            self.model.eval()
        else:
            self.model = None
        self.device = device
        self.dtype = torch.float32
        self.return_category = return_category
        self.return_y = return_y

        self.protein_seqs = self.data_df[args.protein_col].astype(str).tolist()
        self.ligand_smiles = self.data_df[args.ligand_col].astype(str).tolist()
        self.ph_values = pd.to_numeric(self.data_df[args.ph_col], errors='coerce').fillna(7.0).tolist()
        self.temp_values = pd.to_numeric(self.data_df[args.temp_col], errors='coerce').fillna(30.0).tolist()
        if return_category:
            self.category_values = self.data_df[args.category_col].tolist()
        if return_y:
            self.y_values = self.data_df[args.value_col].tolist()

    def __len__(self):
        return self.data_df.shape[0]

    def __getitem__(self, idx):
        protein_seq = self.protein_seqs[idx]
        ligand_smi = self.ligand_smiles[idx]
        ph = self.ph_values[idx]
        temp = self.temp_values[idx]

        protein_feat = self.protein_dict[protein_seq].to(self.device, dtype=self.dtype).unsqueeze(0)
        ligand_feat = self.ligand_dict[ligand_smi].to(self.device, dtype=self.dtype).unsqueeze(0)
        ph_tensor = torch.tensor([[ph]], dtype=self.dtype, device=self.device)
        temp_tensor = torch.tensor([[temp]], dtype=self.dtype, device=self.device)

        if self.model is not None:
            with torch.no_grad():
                ki_features, kcat_features, km_features = self.model(protein_feat, ligand_feat, ph_tensor, temp_tensor)
        else:
            base_feat = torch.cat([protein_feat, ligand_feat, ph_tensor, temp_tensor], dim=1)
            ki_features = kcat_features = km_features = base_feat

        result = {
            'ki': ki_features.squeeze(0).squeeze(0),
            'kcat': kcat_features.squeeze(0).squeeze(0),
            'km': km_features.squeeze(0).squeeze(0),
        }
        if self.return_category:
            result['category'] = self.category_values[idx]
        if self.return_y:
            result['y'] = torch.tensor(self.y_values[idx], dtype=self.dtype)
        return result


def get_test_dataloader(args, test_df, protein_dict, ligand_dict, model, shuffle,
                        device, return_category=False, return_y=False):
    """Create the inference DataLoader used by prediction and feature export."""
    test_dataset = TestDataset(args, test_df, protein_dict, ligand_dict, model,
                               device, return_category, return_y)
    return torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=shuffle)


# ======================
#### Feature export for sampler fine-tuning
# ======================

def add_feat2csv(args, model, input_dp, output_dp, protein_dict, ligand_dict, esm2_model, esm2_alphabet):
    """Add public EnzyLand first-stage features to a CSV and save a pickle DataFrame.

    The public sampler fine-tuning script trains kcat and Km samplers only.
    Therefore kcat rows receive kcat features, Km rows receive Km features,
    and other categories are kept in the output but ignored during training.
    """
    df = pd.read_csv(input_dp)
    if args.ph_col not in df.columns:
        df[args.ph_col] = 7.0
    if args.temp_col not in df.columns:
        df[args.temp_col] = 30.0
    df[args.category_col] = df[args.category_col].astype(str).str.lower().str.replace('/', '_')

    protein_dict, ligand_dict = update_dictionary(args, df, protein_dict, ligand_dict,
                                                  esm2_model, esm2_alphabet,
                                                  device=getattr(args, 'device', 'cpu'))
    loader = get_test_dataloader(args, df, protein_dict, ligand_dict, model,
                                 shuffle=False, device=getattr(args, 'device', 'cpu'),
                                 return_category=True, return_y=False)

    feature_rows = []
    categories = []
    for batch in tqdm(loader, desc=f"adding features: {os.path.basename(input_dp)}"):
        cats = batch['category']
        for i, cat in enumerate(cats):
            cat_key = str(cat).lower().replace('/', '_')
            if cat_key == 'kcat':
                feat = batch['kcat'][i]
            elif cat_key == 'km':
                feat = batch['km'][i]
            else:
                feat = torch.zeros_like(batch['kcat'][i])
            feature_rows.append(feat.detach().cpu().numpy())
            categories.append(cat_key)

    feat_arr = np.asarray(feature_rows, dtype=np.float32)
    for j in range(feat_arr.shape[1]):
        df[f'feat{j}'] = feat_arr[:, j]
    df[args.category_col] = categories
    df.to_pickle(output_dp)
    return output_dp


def update_df_value2bin(args, df, ki_bin_list, kcat_bin_list, km_bin_list, kcat_km_bin_list):
    """Compatibility helper retained for older workflows."""
    bin_lists = {
        'ki': ki_bin_list,
        'kcat': kcat_bin_list,
        'km': km_bin_list,
        'kcat_km': kcat_km_bin_list,
    }
    df[args.bin_col] = np.nan
    for cat, bins in bin_lists.items():
        mask = df[args.category_col].astype(str).str.lower().str.replace('/', '_') == cat
        if mask.any():
            df.loc[mask, args.bin_col] = np.digitize(df.loc[mask, args.value_col].values, bins)
    return df


def prepare_feat_added_dataset_and_rag(args, model, protein_dict, ligand_dict, esm2_model, esm2_alphabet, result_dir=None):
    """Create feature-added train/test/validation pickle files for sampler fine-tuning."""
    result_dir = result_dir or args.result_dir
    os.makedirs(result_dir, exist_ok=True)

    for input_dp in [args.train_csv, args.test_csv, args.val_csv]:
        output_dp = os.path.join(result_dir, os.path.basename(input_dp).rstrip('.csv') + '.add_feat.pkl')
        if os.path.isfile(output_dp) and os.path.getmtime(output_dp) >= os.path.getmtime(input_dp):
            print(f"[INFO] Use cached feature file: {output_dp}")
            continue
        add_feat2csv(args, model, input_dp, output_dp, protein_dict, ligand_dict, esm2_model, esm2_alphabet)
