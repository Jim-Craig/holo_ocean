"""Dataset loader & standardized splits for Superconductivity Critical Temp (21,263 samples)."""
import csv
import os

import numpy as np
import torch


def _default_dir():
    exp_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    codebase_root = os.path.abspath(os.path.join(exp_root, "..", "..", ".."))
    return os.path.join(codebase_root, "superconductivty+data")


def load_superconductivity(args, device):
    """Load Mod1 (81 experimental features) + Mod2 (86 elemental formula features), target critical_temp."""
    data_dir = getattr(args, "data_dir", None) or _default_dir()
    p_train = os.path.join(data_dir, "train.csv")
    p_elem = os.path.join(data_dir, "unique_m.csv")

    with open(p_train, "r", newline="") as f:
        r = csv.reader(f)
        next(r)
        arr1 = np.asarray(list(r), dtype=np.float32)

    with open(p_elem, "r", newline="") as f:
        r = csv.reader(f)
        next(r)
        # Drop last 'material' string column
        arr2 = np.asarray([row[:-1] for row in r], dtype=np.float32)

    if len(arr1) != len(arr2):
        raise ValueError(f"Row mismatch between train.csv ({len(arr1)}) and unique_m.csv ({len(arr2)})")

    x1 = arr1[:, :-1]                                                          # 81 experimental props
    x2 = arr2[:, :-1]                                                          # 86 chemical formula counts
    y = arr1[:, -1]                                                            # critical_temp in [0, 185]

    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(y))
    # Exact MoNIG paper split sizes: 10,633 train / 4,000 val / 6,600 test
    tr_idx = perm[:10633]
    va_idx = perm[10633:14633]
    te_idx = perm[14633:21233]

    def _fit_transform(feat, idx_tr, idx_va, idx_te):
        mu = feat[idx_tr].mean(axis=0, keepdims=True)
        sd = feat[idx_tr].std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-6, 1.0, sd)                                      # guard zero-variance element cols
        return (feat[idx_tr] - mu) / sd, (feat[idx_va] - mu) / sd, (feat[idx_te] - mu) / sd

    x1_tr, x1_va, x1_te = _fit_transform(x1, tr_idx, va_idx, te_idx)
    x2_tr, x2_va, x2_te = _fit_transform(x2, tr_idx, va_idx, te_idx)

    if getattr(args, "raw_target", False):
        y_shift, y_scale = 0.0, 1.0
        y_mean_raw = float(y[tr_idx].mean())
    else:
        y_shift = float(y[tr_idx].mean())
        y_scale = float(max(y[tr_idx].std(), 1e-6))
        y_mean_raw = 0.0

    y_tr = ((y[tr_idx] - y_shift) / y_scale).astype(np.float32)
    y_va = ((y[va_idx] - y_shift) / y_scale).astype(np.float32)
    y_te = ((y[te_idx] - y_shift) / y_scale).astype(np.float32)

    print(f"Superconductivity loaded: train={len(tr_idx)} val={len(va_idx)} test={len(te_idx)} | "
          f"d1={x1.shape[1]}, d2={x2.shape[1]} | raw_target={getattr(args, 'raw_target', False)}")

    return {
        "d1": x1.shape[1],
        "d2": x2.shape[1],
        "x1_tr": torch.from_numpy(x1_tr).to(device),
        "x2_tr": torch.from_numpy(x2_tr).to(device),
        "y_tr": torch.from_numpy(y_tr).to(device),
        "x1_va": torch.from_numpy(x1_va).to(device),
        "x2_va": torch.from_numpy(x2_va).to(device),
        "y_va": torch.from_numpy(y_va).to(device),
        "x1_te": torch.from_numpy(x1_te).to(device),
        "x2_te": torch.from_numpy(x2_te).to(device),
        "y_te": torch.from_numpy(y_te).to(device),
        "y_scale": y_scale,
        "y_shift": y_shift,
        "init_gamma": y_mean_raw,
    }
