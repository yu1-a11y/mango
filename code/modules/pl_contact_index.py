"""Read the verified, chain-separated 6 A PL token pair index."""

import os
from pathlib import Path

import numpy as np
import torch


_CACHE = {}


def contact_index_path():
    value = os.environ.get("PL_CONTACT_INDEX", "").strip()
    return Path(value) if value else None


def contact_pairs(sample_id, primary_target, mol_type, token_count):
    path = contact_index_path()
    if path is None:
        raise RuntimeError("PL_CONTACT_INDEX is required for interface PL pooling")
    key = str(path.resolve())
    if key not in _CACHE:
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as archive:
            keys = archive["keys"].astype(str).tolist()
            indices = archive["indices"].astype(np.int64)
            masks = archive["masks"].astype(bool)
            features = archive["features"].astype(np.float32) if "features" in archive else None
        if len(keys) != len(set(keys)) or indices.shape[:3] != masks.shape or indices.shape[-1] != 2:
            raise ValueError("Invalid PL contact index")
        if features is not None and features.shape[:3] != masks.shape:
            raise ValueError("Invalid PL chemical contact features")
        _CACHE[key] = ({name: i for i, name in enumerate(keys)}, indices, masks, features)
    lookup, indices, masks, features = _CACHE[key]
    sample_id = str(sample_id)
    primary_target = str(primary_target)
    suffix = f"_{primary_target}"
    if sample_id.endswith(suffix):
        sample_id = sample_id[:-len(suffix)]
    sample_key = f"{sample_id}_{primary_target}"
    if sample_key not in lookup:
        raise KeyError(f"No validated PL contact index for {sample_key}")
    index = lookup[sample_key]
    pair_indices, pair_masks = indices[index], masks[index]
    valid = pair_indices[pair_masks]
    if len(valid) == 0 or valid.min() < 0 or valid.max() >= token_count:
        raise ValueError(f"PL contact token range invalid for {sample_key}")
    if np.any(np.asarray(mol_type)[valid[:, 0]] != 0) or np.any(np.asarray(mol_type)[valid[:, 1]] != 3):
        raise ValueError(f"PL contact protein/ligand token roles invalid for {sample_key}")
    if features is None:
        raise ValueError("PL contact index has no chemical features")
    return (torch.from_numpy(pair_indices.copy()).long(),
            torch.from_numpy(pair_masks.copy()).bool(),
            torch.from_numpy(features[index].copy()).float())
