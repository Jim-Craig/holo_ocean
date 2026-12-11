"""Dataset loader & standardized splits for CT Slices Relative Axial Location (53,500 x 386)."""
import csv
import os

import numpy as np
import torch


def _default_csv_path():
    # EXPERIMENT/CT_Slices/dataset.py -> Codebase/relative+location+of+ct+slices+on+axial+axis/
    exp_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    codebase_root = os.path.abspath(os.path.join(exp_root, "..", "..", ".."))
    return os.path.join(codebase_root, "relative+location+of+ct+slices+on+axial+axis", "slice_localization_data.csv")


def load_ct_slices(args, device):
    """Load CT Slices CSV into Mod1 (240 bone attrs), Mod2 (144 air attrs), target [0, 180]."""
    csv_path = getattr(args, "csv", None) or _default_csv_path()
    with open(csv_path, "r", newline="") as f:
        r = csv.reader(f)
        next(r)
        arr = np.asarray(list(r), dtype=np.float32)

    patient_ids = arr[:, 0].astype(np.int64)
    x1 = arr[:, 1:241]                                                         # 240 bone structure attrs
    x2 = arr[:, 241:385]                                                       # 144 air inclusion attrs
    y = arr[:, 385]                                                            # axial location in [0, 180]

    rng = np.random.RandomState(args.seed)
    n_total = len(y)
    if getattr(args, "patient_split", False):
        # Strict patient-disjoint split (~50% train, ~19% val, ~31% test)
        pats = np.unique(patient_ids)
        rng.shuffle(pats)
        n_p = len(pats)
        p_tr = set(pats[: int(0.50 * n_p)])
        p_va = set(pats[int(0.50 * n_p) : int(0.69 * n_p)])
        tr_idx = np.where(np.isin(patient_ids, list(p_tr)))[0]
        va_idx = np.where(np.isin(patient_ids, list(p_va)))[0]
        te_idx = np.where(~np.isin(patient_ids, list(p_tr | p_va)))[0]
    else:
        # Exact MoNIG Section 5.3 sample split: 26,750 / 10,000 / 16,750
        perm = rng.permutation(n_total)
        tr_idx = perm[:26750]
        va_idx = perm[26750:36750]
        te_idx = perm[36750:]

    def _fit_transform(feat, idx_tr, idx_va, idx_te):
        mu = feat[idx_tr].mean(axis=0, keepdims=True)
        sd = feat[idx_tr].std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-6, 1.0, sd)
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

    print(f"CT Slices loaded: train={len(tr_idx)} val={len(va_idx)} test={len(te_idx)} | "
          f"d1={x1.shape[1]}, d2={x2.shape[1]} | patient_split={getattr(args, 'patient_split', False)} | "
          f"raw_target={getattr(args, 'raw_target', False)}")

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
