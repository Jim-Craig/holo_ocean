"""Shared 1D tabular evidential fusion modules, baselines, OOD AUROC evaluator, and runner.

Supports side-by-side comparison on tabular multimodal datasets (e.g. CT Slices, Superconductivity):
  - Mod1_NIG / Mod2_NIG         : Unimodal Normal-Inverse-Gamma (Amini et al., 2020)
  - GS_DF / GS_IF               : Heteroscedastic Gaussian NLL (Data / Intermediate Fusion)
  - EVD_DF / EVD_IF             : Single NIG Evidential baseline (Data / Intermediate Fusion)
  - MoNIG / MoNIG_Pseudo        : Closed-form NIG summation (Ma et al., NeurIPS 2021)
  - Dirichlet_Log / Ratio       : Section 5/5.1 Uncertainty-derived Dirichlet NIG Mixture (+ Pseudo)
  - Softmax_Gate                : Learned MLP gating baseline (Section 7 ablation)
"""
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP_ROOT = os.path.dirname(_HERE)
_MM_DIR = os.path.join(_EXP_ROOT, "training", "multi-modal fusion")
if _MM_DIR not in sys.path:
    sys.path.insert(0, _MM_DIR)

from evidential_nig import compute_nig_uncertainties, nig_nll_loss, nig_reg_loss


# ---------------------------------------------------------------- 1D Evidential Heads & Fusion
class TabularNIGHead(nn.Module):
    """Maps a (B, D) embedding vector to NIG parameters (gamma, nu, alpha, beta)."""

    def __init__(self, in_dim, init_gamma=0.0, eps=1e-4):
        super().__init__()
        self.eps = float(eps)
        self.gamma_proj = nn.Linear(in_dim, 1)
        self.evid_proj = nn.Linear(in_dim, 3)

        nn.init.normal_(self.gamma_proj.weight, std=1e-3)
        nn.init.constant_(self.gamma_proj.bias, float(init_gamma))
        nn.init.normal_(self.evid_proj.weight, std=1e-3)
        with torch.no_grad():
            self.evid_proj.bias.copy_(torch.tensor([0.5, 0.5, -1.5]))

    def forward(self, h):
        gamma = self.gamma_proj(h)[:, 0]                                       # (B,)
        ev = self.evid_proj(h)
        nu = F.softplus(ev[:, 0]) + self.eps                                   # nu > 0
        alpha = F.softplus(ev[:, 1]) + 1.0 + self.eps                          # alpha > 1
        beta = F.softplus(ev[:, 2]) + self.eps                                 # beta > 0
        return gamma, nu, alpha, beta


class MoNIG1DFusion(nn.Module):
    """Exact closed-form M-modality NIG summation (Ma et al., NeurIPS 2021)."""

    def __init__(self, eps=1e-4):
        super().__init__()
        self.eps = float(eps)

    def forward(self, params_list, feats_list=None):
        gammas = torch.stack([p[0].float() for p in params_list], dim=1)       # (B, M)
        nus = torch.stack([p[1].float() for p in params_list], dim=1).clamp(min=self.eps)
        alphas = torch.stack([p[2].float() for p in params_list], dim=1).clamp(min=1.0 + self.eps)
        betas = torch.stack([p[3].float() for p in params_list], dim=1).clamp(min=self.eps)

        M = gammas.shape[1]
        nu_mix = nus.sum(dim=1)
        gamma_mix = (nus * gammas).sum(dim=1) / nu_mix
        alpha_mix = alphas.sum(dim=1) + 0.5 * (M - 1)
        conflict = 0.5 * (nus * (gammas - gamma_mix.unsqueeze(1)) ** 2).sum(dim=1)
        beta_mix = betas.sum(dim=1) + conflict

        weights = nus / nu_mix.unsqueeze(1)
        ua, ue = compute_nig_uncertainties(nus, alphas, betas)
        ua_mix, ue_mix = compute_nig_uncertainties(nu_mix, alpha_mix, beta_mix)

        return {
            "gamma_mix": gamma_mix,
            "nu_mix": nu_mix,
            "alpha_mix": alpha_mix,
            "beta_mix": beta_mix,
            "weights": weights,
            "ua": ua,
            "ue": ue,
            "ua_mix": ua_mix,
            "ue_mix": ue_mix,
            "conflict": conflict,
            "gammas": gammas,
            "nus": nus,
            "alphas": alphas,
            "betas": betas,
        }


class Dirichlet1DFusion(nn.Module):
    """1D tabular Section 5/5.1 uncertainty-derived Dirichlet mixture (or softmax gating)."""

    def __init__(self, feat_dims, gating="dirichlet", unc_norm="log", init_lambda_a=1.0,
                 init_lambda_e=1.0, learn_lambdas=True, eps=1e-6):
        super().__init__()
        self.gating = gating
        self.unc_norm = unc_norm
        self.eps = float(eps)
        M = len(feat_dims)

        def _inv_softplus(val):
            v = max(float(val), 1e-3)
            return math.log(math.expm1(v)) if v < 20.0 else v

        if gating == "dirichlet":
            self.raw_lambda_a = nn.Parameter(
                torch.tensor(_inv_softplus(init_lambda_a), dtype=torch.float32),
                requires_grad=bool(learn_lambdas),
            )
            self.raw_lambda_e = nn.Parameter(
                torch.tensor(_inv_softplus(init_lambda_e), dtype=torch.float32),
                requires_grad=bool(learn_lambdas),
            )
            self.mod_bias = nn.Parameter(torch.zeros(1, M), requires_grad=bool(learn_lambdas))
        elif gating == "softmax":
            tot_dim = sum(feat_dims)
            self.gate_mlp = nn.Sequential(
                nn.Linear(tot_dim, max(32, tot_dim // 2)),
                nn.ReLU(inplace=True),
                nn.Linear(max(32, tot_dim // 2), M),
            )
        else:
            raise ValueError(f"Unknown gating mode: {gating}")

    def forward(self, params_list, feats_list=None):
        gammas = torch.stack([p[0].float() for p in params_list], dim=1)       # (B, M)
        nus = torch.stack([p[1].float() for p in params_list], dim=1)
        alphas = torch.stack([p[2].float() for p in params_list], dim=1)
        betas = torch.stack([p[3].float() for p in params_list], dim=1)

        ua, ue = compute_nig_uncertainties(nus, alphas, betas)

        if self.gating == "dirichlet":
            la = F.softplus(self.raw_lambda_a)
            le = F.softplus(self.raw_lambda_e)
            if self.unc_norm == "log":
                log_ua = torch.log(ua + self.eps).clamp(-12.0, 12.0)
                log_ue = torch.log(ue + self.eps).clamp(-12.0, 12.0)
                log_r = -(la * log_ua + le * log_ue) + self.mod_bias
            elif self.unc_norm == "ratio":
                ua_tilde = ua / (ua.sum(dim=1, keepdim=True) + self.eps)
                ue_tilde = ue / (ue.sum(dim=1, keepdim=True) + self.eps)
                log_r = -(la * ua_tilde + le * ue_tilde)
            else:
                raise ValueError(f"Unknown unc_norm mode: {self.unc_norm}")
            weights = torch.softmax(log_r, dim=1)
        else:
            logits = self.gate_mlp(torch.cat(feats_list, dim=1)).float()
            weights = torch.softmax(logits, dim=1)

        gamma_mix = (weights * gammas).sum(dim=1)
        # Law of Total Variance for mixture of NIGs (captures disagreement under OOD single-mod corruption)
        ua_mix = (weights * ua).sum(dim=1)
        ue_mix = (weights * ue).sum(dim=1) + (weights * (gammas - gamma_mix.unsqueeze(1)) ** 2).sum(dim=1)

        return {
            "gamma_mix": gamma_mix,
            "weights": weights,
            "ua": ua,
            "ue": ue,
            "ua_mix": ua_mix,
            "ue_mix": ue_mix,
            "gammas": gammas,
            "nus": nus,
            "alphas": alphas,
            "betas": betas,
        }


# ---------------------------------------------------------------- Tabular Model Wrappers
class UnimodalNIGNet(nn.Module):
    """Single-modality or concatenated-feature EVD NIG baseline."""

    def __init__(self, encoder, enc_dim, mod_selector="concat", init_gamma=0.0):
        super().__init__()
        self.encoder = encoder
        self.head = TabularNIGHead(enc_dim, init_gamma=init_gamma)
        self.mod_selector = mod_selector

    def _select(self, x1, x2):
        if self.mod_selector == "mod1":
            return x1
        if self.mod_selector == "mod2":
            return x2
        if self.mod_selector == "concat":
            return torch.cat([x1, x2], dim=1)
        raise ValueError(self.mod_selector)

    def forward(self, x1, x2):
        h = self.encoder(self._select(x1, x2))
        g, n, a, b = self.head(h)
        ua, ue = compute_nig_uncertainties(n, a, b)
        return {
            "gamma_mix": g, "nu_mix": n, "alpha_mix": a, "beta_mix": b,
            "ua_mix": ua, "ue_mix": ue,
        }


class DualEVDIFNet(nn.Module):
    """Intermediate-fusion EVD baseline: encode each modality -> concat hidden -> single NIG head."""

    def __init__(self, enc1, enc2, h_dim1, h_dim2, post_dim=64, init_gamma=0.0):
        super().__init__()
        self.enc1 = enc1
        self.enc2 = enc2
        self.joint = nn.Sequential(nn.Linear(h_dim1 + h_dim2, post_dim), nn.ReLU(inplace=True))
        self.head = TabularNIGHead(post_dim, init_gamma=init_gamma)

    def forward(self, x1, x2):
        h = self.joint(torch.cat([self.enc1(x1), self.enc2(x2)], dim=1))
        g, n, a, b = self.head(h)
        ua, ue = compute_nig_uncertainties(n, a, b)
        return {
            "gamma_mix": g, "nu_mix": n, "alpha_mix": a, "beta_mix": b,
            "ua_mix": ua, "ue_mix": ue,
        }


class GaussianTabularNet(nn.Module):
    """Heteroscedastic Gaussian NLL baseline (GS DF or GS IF)."""

    def __init__(self, enc1, enc2=None, in_dim=64, init_gamma=0.0):
        super().__init__()
        self.enc1 = enc1
        self.enc2 = enc2
        self.head = nn.Linear(in_dim, 2)
        nn.init.normal_(self.head.weight, std=1e-3)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([float(init_gamma), 0.0]))

    def forward(self, x1, x2):
        if self.enc2 is None:
            h = self.enc1(torch.cat([x1, x2], dim=1))
        else:
            h = torch.cat([self.enc1(x1), self.enc2(x2)], dim=1)
        out = self.head(h)
        mu = out[:, 0]
        var = F.softplus(out[:, 1]) + 1e-4
        return {"gamma_mix": mu, "var": var, "ua_mix": var, "ue_mix": var}


class MultiModalTabularFusionNet(nn.Module):
    """Dual-branch (plus optional Pseudo-modality) NIG fusion net for MoNIG, Dirichlet, or Softmax."""

    def __init__(self, enc1, enc2, dim1, dim2, fusion_module, pseudo_enc=None, pseudo_dim=None, init_gamma=0.0):
        super().__init__()
        self.enc1 = enc1
        self.enc2 = enc2
        self.pseudo_enc = pseudo_enc
        self.head1 = TabularNIGHead(dim1, init_gamma=init_gamma)
        self.head2 = TabularNIGHead(dim2, init_gamma=init_gamma)
        self.head_p = TabularNIGHead(pseudo_dim, init_gamma=init_gamma) if pseudo_enc is not None else None
        self.fusion = fusion_module

    def forward(self, x1, x2):
        h1 = self.enc1(x1)
        h2 = self.enc2(x2)
        params = [self.head1(h1), self.head2(h2)]
        feats = [h1, h2]
        if self.pseudo_enc is not None:
            hp = self.pseudo_enc(torch.cat([h1, h2], dim=1))
            params.append(self.head_p(hp))
            feats.append(hp)
        return self.fusion(params, feats_list=feats)


def make_mlp(in_dim, hidden_dims, dropout=0.0):
    """Build a standard ReLU MLP feature extractor ending at hidden_dims[-1]."""
    layers = []
    cur = int(in_dim)
    for h in hidden_dims:
        layers.append(nn.Linear(cur, int(h)))
        layers.append(nn.ReLU(inplace=True))
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        cur = int(h)
    return nn.Sequential(*layers), cur


def build_tabular_models(data, args, device=None):
    """Construct all comparison models with identical MLP capacity for any 2-modality dataset."""
    d1, d2 = data["d1"], data["d2"]
    hidden = [int(x) for x in args.hidden]
    drop = float(args.dropout)
    ig = float(data["init_gamma"])

    def _enc1():
        return make_mlp(d1, hidden, dropout=drop)

    def _enc2():
        return make_mlp(d2, hidden, dropout=drop)

    def _pseudo(h1_dim, h2_dim):
        p_dim = hidden[-1]
        return nn.Sequential(nn.Linear(h1_dim + h2_dim, p_dim), nn.ReLU(inplace=True)), p_dim

    specs = []

    e1, h1d = _enc1()
    specs.append(("Mod1_NIG", "single_nig", UnimodalNIGNet(e1, h1d, mod_selector="mod1", init_gamma=ig)))
    e2, h2d = _enc2()
    specs.append(("Mod2_NIG", "single_nig", UnimodalNIGNet(e2, h2d, mod_selector="mod2", init_gamma=ig)))

    edf_g, hdf_g = make_mlp(d1 + d2, hidden, dropout=drop)
    specs.append(("GS_DF", "gaussian", GaussianTabularNet(edf_g, enc2=None, in_dim=hdf_g, init_gamma=ig)))
    ei1_g, hi1_g = _enc1(); ei2_g, hi2_g = _enc2()
    specs.append(("GS_IF", "gaussian", GaussianTabularNet(ei1_g, enc2=ei2_g, in_dim=hi1_g + hi2_g, init_gamma=ig)))

    edf_e, hdf_e = make_mlp(d1 + d2, hidden, dropout=drop)
    specs.append(("EVD_DF", "single_nig", UnimodalNIGNet(edf_e, hdf_e, mod_selector="concat", init_gamma=ig)))
    ei1_e, hi1_e = _enc1(); ei2_e, hi2_e = _enc2()
    specs.append(("EVD_IF", "single_nig", DualEVDIFNet(ei1_e, ei2_e, hi1_e, hi2_e, post_dim=hidden[-1], init_gamma=ig)))

    m1, mh1 = _enc1(); m2, mh2 = _enc2()
    specs.append(("MoNIG", "monig", MultiModalTabularFusionNet(m1, m2, mh1, mh2, MoNIG1DFusion(), init_gamma=ig)))

    mp1, mph1 = _enc1(); mp2, mph2 = _enc2(); mp_p, mph_p = _pseudo(mph1, mph2)
    specs.append(("MoNIG_Pseudo", "monig", MultiModalTabularFusionNet(
        mp1, mp2, mph1, mph2, MoNIG1DFusion(), pseudo_enc=mp_p, pseudo_dim=mph_p, init_gamma=ig,
    )))

    dl1, dlh1 = _enc1(); dl2, dlh2 = _enc2()
    specs.append(("Dirichlet_Log", "dirichlet", MultiModalTabularFusionNet(
        dl1, dl2, dlh1, dlh2,
        Dirichlet1DFusion([dlh1, dlh2], gating="dirichlet", unc_norm="log"),
        init_gamma=ig,
    )))

    dlp1, dlph1 = _enc1(); dlp2, dlph2 = _enc2(); dlp_p, dlph_p = _pseudo(dlph1, dlph2)
    specs.append(("Dirichlet_Log_Pseudo", "dirichlet", MultiModalTabularFusionNet(
        dlp1, dlp2, dlph1, dlph2,
        Dirichlet1DFusion([dlph1, dlph2, dlph_p], gating="dirichlet", unc_norm="log"),
        pseudo_enc=dlp_p, pseudo_dim=dlph_p, init_gamma=ig,
    )))

    dr1, drh1 = _enc1(); dr2, drh2 = _enc2()
    specs.append(("Dirichlet_Ratio", "dirichlet", MultiModalTabularFusionNet(
        dr1, dr2, drh1, drh2,
        Dirichlet1DFusion([drh1, drh2], gating="dirichlet", unc_norm="ratio"),
        init_gamma=ig,
    )))

    sm1, smh1 = _enc1(); sm2, smh2 = _enc2()
    specs.append(("Softmax_Gate", "dirichlet", MultiModalTabularFusionNet(
        sm1, sm2, smh1, smh2,
        Dirichlet1DFusion([smh1, smh2], gating="softmax"),
        init_gamma=ig,
    )))

    return specs


# ---------------------------------------------------------------- Losses
def compute_tabular_loss(model_kind, y, fout, aux_weight=0.5, lambda_r=0.01, l1_weight=0.0):
    """Compute scalar training loss and diagnostic stats dict for any tabular model kind."""
    y = y.float()

    if model_kind == "gaussian":
        var = fout["var"].float().clamp(min=1e-5)
        nll = (0.5 * math.log(2.0 * math.pi) + 0.5 * torch.log(var) + 0.5 * ((y - fout["gamma_mix"].float()) ** 2) / var).mean()
        return nll, {"mix_nll": float(nll.item()), "reg": 0.0, "aux_nll": 0.0, "l1_mix": 0.0}

    if model_kind == "single_nig":
        nll = nig_nll_loss(y, fout["gamma_mix"], fout["nu_mix"], fout["alpha_mix"], fout["beta_mix"]).mean()
        reg = nig_reg_loss(y, fout["gamma_mix"], fout["nu_mix"], fout["alpha_mix"]).mean()
        total = nll + float(lambda_r) * reg
        if l1_weight > 0.0:
            l1 = torch.abs(y - fout["gamma_mix"].float()).mean()
            total = total + float(l1_weight) * l1
            l1_val = float(l1.item())
        else:
            l1_val = 0.0
        return total, {"mix_nll": float(nll.item()), "reg": float(reg.item()), "aux_nll": 0.0, "l1_mix": l1_val}

    gammas = fout["gammas"]
    nus = fout["nus"]
    alphas = fout["alphas"]
    betas = fout["betas"]
    M = gammas.shape[1]

    nll_list = [nig_nll_loss(y, gammas[:, j], nus[:, j], alphas[:, j], betas[:, j]) for j in range(M)]
    reg_list = [nig_reg_loss(y, gammas[:, j], nus[:, j], alphas[:, j]) for j in range(M)]
    nll_stack = torch.stack(nll_list, dim=1)                                   # (B, M)
    reg_stack = torch.stack(reg_list, dim=1)                                   # (B, M)

    if model_kind == "monig":
        mix_nll = nig_nll_loss(y, fout["gamma_mix"], fout["nu_mix"], fout["alpha_mix"], fout["beta_mix"]).mean()
        mix_reg = nig_reg_loss(y, fout["gamma_mix"], fout["nu_mix"], fout["alpha_mix"]).mean()
        aux_nll = nll_stack.sum(dim=1).mean()
        aux_reg = reg_stack.sum(dim=1).mean()
        reg_term = mix_reg + float(aux_weight) * aux_reg
        total = mix_nll + float(aux_weight) * aux_nll + float(lambda_r) * reg_term
    elif model_kind == "dirichlet":
        log_w = torch.log(fout["weights"].clamp(min=1e-7))
        mix_nll = (-torch.logsumexp(log_w - nll_stack, dim=1)).mean()
        aux_nll = nll_stack.mean(dim=1).mean()
        reg_term = reg_stack.mean(dim=1).mean()
        total = mix_nll + float(aux_weight) * aux_nll + float(lambda_r) * reg_term
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    l1_val = 0.0
    if l1_weight > 0.0:
        l1 = torch.abs(y - fout["gamma_mix"].float()).mean()
        total = total + float(l1_weight) * l1
        l1_val = float(l1.item())

    return total, {
        "mix_nll": float(mix_nll.item()),
        "aux_nll": float(aux_nll.item()),
        "reg": float(reg_term.item()),
        "l1_mix": l1_val,
    }


# ---------------------------------------------------------------- Metrics & OOD Evaluation
def compute_auroc(y_true, y_score):
    """Exact rank-based AUROC (Mann-Whitney U) without requiring scikit-learn."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    # Replace NaNs/Infs defensively
    y_score = np.nan_to_num(y_score, nan=0.0, posinf=1e12, neginf=-1e12)

    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score, kind="mergesort")
    sorted_s = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)

    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j

    pos_rank_sum = ranks[y_true == 1].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def predict_tabular(model, x1, x2, y_scale=1.0, y_shift=0.0, batch_size=1024):
    """Run inference over GPU/CPU tensors and return dict of numpy arrays."""
    model.eval()
    preds, uas, ues = [], [], []
    n = x1.shape[0]
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        fout = model(x1[s:e], x2[s:e])
        preds.append((fout["gamma_mix"].float() * y_scale + y_shift).cpu())
        uas.append((fout["ua_mix"].float() * (y_scale ** 2)).cpu())
        ues.append((fout["ue_mix"].float() * (y_scale ** 2)).cpu())
    return {
        "pred": torch.cat(preds).numpy(),
        "au": torch.cat(uas).numpy(),
        "eu": torch.cat(ues).numpy(),
    }


@torch.no_grad()
def evaluate_ood(model, x1_test, x2_test, y_scale=1.0, y_shift=0.0, seed=0):
    """Evaluate OOD detection AUROC across Mod1, Mod2, RandMod, AllMod at eps in {0.1, 0.5}."""
    rng = np.random.RandomState(seed + 101)
    n = x1_test.shape[0]
    n_ood = n // 2
    ood_idx = rng.choice(n, size=n_ood, replace=False)
    labels = np.zeros(n, dtype=np.int64)
    labels[ood_idx] = 1
    ood_mask = torch.from_numpy(labels == 1).to(x1_test.device)
    rand_mod1 = torch.from_numpy(rng.rand(n) < 0.5).to(x1_test.device)

    noise1 = torch.from_numpy(rng.randn(*x1_test.shape).astype(np.float32)).to(x1_test.device)
    noise2 = torch.from_numpy(rng.randn(*x2_test.shape).astype(np.float32)).to(x2_test.device)

    out = {}
    for cond in ("Mod1", "Mod2", "RandMod", "AllMod"):
        out[cond] = {}
        for eps in (0.1, 0.5):
            cx1 = x1_test.clone()
            cx2 = x2_test.clone()
            if cond == "Mod1":
                cx1[ood_mask] += eps * noise1[ood_mask]
            elif cond == "Mod2":
                cx2[ood_mask] += eps * noise2[ood_mask]
            elif cond == "RandMod":
                m1 = ood_mask & rand_mod1
                m2 = ood_mask & ~rand_mod1
                cx1[m1] += eps * noise1[m1]
                cx2[m2] += eps * noise2[m2]
            elif cond == "AllMod":
                cx1[ood_mask] += eps * noise1[ood_mask]
                cx2[ood_mask] += eps * noise2[ood_mask]

            res = predict_tabular(model, cx1, cx2, y_scale=y_scale, y_shift=y_shift)
            out[cond][str(eps)] = {
                "au_auroc": compute_auroc(labels, res["au"]),
                "eu_auroc": compute_auroc(labels, res["eu"]),
            }
    return out


# ---------------------------------------------------------------- Training Driver & Plots
def train_single_model(name, model, model_kind, data, args, device):
    """Train one tabular model on preloaded GPU/CPU tensors and evaluate clean RMSE + OOD AUROC."""
    x1_tr, x2_tr, y_tr = data["x1_tr"], data["x2_tr"], data["y_tr"]
    x1_va, x2_va, y_va = data["x1_va"], data["x2_va"], data["y_va"]
    x1_te, x2_te, y_te = data["x1_te"], data["x2_te"], data["y_te"]
    y_scale, y_shift = data["y_scale"], data["y_shift"]

    y_va_raw = (y_va.cpu().numpy() * y_scale + y_shift)
    y_te_raw = (y_te.cpu().numpy() * y_scale + y_shift)

    # Separate lr for Dirichlet fusion reliability params and unfrozen pretrained backbones
    has_pretrained = bool(getattr(model, "_has_pretrained_backbones", False))
    backbone_lr = float(getattr(args, "backbone_lr", args.lr))
    fusion_params, bb_params, main_params = [], [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith("fusion.") and any(k in pname for k in ("raw_lambda", "mod_bias")):
            fusion_params.append(p)
        elif has_pretrained and pname.startswith(("enc1.", "enc2.", "encoder.")):
            bb_params.append(p)
        else:
            main_params.append(p)

    param_groups = []
    if main_params:
        param_groups.append({"params": main_params, "lr": args.lr, "weight_decay": args.weight_decay})
    if bb_params:
        param_groups.append({"params": bb_params, "lr": backbone_lr, "weight_decay": args.weight_decay})
    if fusion_params:
        param_groups.append({"params": fusion_params, "lr": args.fusion_lr, "weight_decay": 0.0})

    opt = torch.optim.Adam(param_groups)
    n_tr = x1_tr.shape[0]
    bs = min(args.batch_size, n_tr)

    best_score = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    no_imp = 0
    history = []

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for fm in getattr(model, "_frozen_modules", ()):
            fm.eval()
        perm = torch.randperm(n_tr, device=device)
        tr_loss_sum, tr_mix_sum, tr_reg_sum, nb = 0.0, 0.0, 0.0, 0

        for s in range(0, n_tr, bs):
            idx = perm[s:s + bs]
            fout = model(x1_tr[idx], x2_tr[idx])
            loss, stats = compute_tabular_loss(
                model_kind, y_tr[idx], fout,
                aux_weight=args.aux_weight, lambda_r=args.lambda_r, l1_weight=args.l1_weight,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            tr_mix_sum += stats["mix_nll"]
            tr_reg_sum += stats["reg"]
            nb += 1

        model.eval()
        with torch.no_grad():
            va_loss_sum, va_nb = 0.0, 0
            va_preds = []
            for s in range(0, x1_va.shape[0], 1024):
                e = min(x1_va.shape[0], s + 1024)
                vf = model(x1_va[s:e], x2_va[s:e])
                vl, _ = compute_tabular_loss(
                    model_kind, y_va[s:e], vf,
                    aux_weight=args.aux_weight, lambda_r=args.lambda_r, l1_weight=args.l1_weight,
                )
                va_loss_sum += float(vl.item())
                va_preds.append((vf["gamma_mix"].float() * y_scale + y_shift).cpu())
                va_nb += 1
            va_loss = va_loss_sum / max(va_nb, 1)
            va_pred_np = torch.cat(va_preds).numpy()
            va_rmse = float(np.sqrt(np.mean((va_pred_np - y_va_raw) ** 2)))

        rec = {
            "epoch": epoch,
            "train_loss": tr_loss_sum / max(nb, 1),
            "train_mix_nll": tr_mix_sum / max(nb, 1),
            "train_reg": tr_reg_sum / max(nb, 1),
            "val_loss": va_loss,
            "val_rmse": va_rmse,
        }
        if hasattr(model, "fusion") and hasattr(model.fusion, "raw_lambda_a"):
            rec["lambda_a"] = float(F.softplus(model.fusion.raw_lambda_a).item())
            rec["lambda_e"] = float(F.softplus(model.fusion.raw_lambda_e).item())
        history.append(rec)

        sel_score = va_rmse if args.select_by == "rmse" else va_loss
        if sel_score < best_score - 1e-6:
            best_score = sel_score
            best_epoch = epoch
            no_imp = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1

        if args.patience > 0 and no_imp >= args.patience:
            break

    elapsed = time.time() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    va_res = predict_tabular(model, x1_va, x2_va, y_scale=y_scale, y_shift=y_shift)
    te_res = predict_tabular(model, x1_te, x2_te, y_scale=y_scale, y_shift=y_shift)
    val_rmse = float(np.sqrt(np.mean((va_res["pred"] - y_va_raw) ** 2)))
    test_rmse = float(np.sqrt(np.mean((te_res["pred"] - y_te_raw) ** 2)))
    test_mae = float(np.mean(np.abs(te_res["pred"] - y_te_raw)))
    ood = evaluate_ood(model, x1_te, x2_te, y_scale=y_scale, y_shift=y_shift, seed=args.seed)

    print(f"[{name:20s}] ep={best_epoch:3d}/{len(history):3d}  val_RMSE={val_rmse:7.4f}  "
          f"test_RMSE={test_rmse:7.4f}  test_MAE={test_mae:7.4f}  ({elapsed:.1f}s)")
    return {
        "name": name,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "val_rmse": val_rmse,
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "ood": ood,
        "history": history,
    }


def print_paper_tables(dataset_title, results):
    """Print RMSE and OOD AUROC tables formatted like Ma et al. (NeurIPS 2021) Tables 1-4."""
    print(f"\n{'=' * 78}")
    print(f"{dataset_title} — Clean Regression Accuracy (RMSE lower better, MAE)")
    print(f"{'=' * 78}")
    print(f"{'Model':<22} {'Val RMSE':>10} {'Test RMSE':>11} {'Test MAE':>10} {'Best Ep':>9}")
    print("-" * 66)
    for r in results:
        print(f"{r['name']:<22} {r['val_rmse']:10.4f} {r['test_rmse']:11.4f} {r['test_mae']:10.4f} {r['best_epoch']:9d}")

    print(f"\n{'=' * 78}")
    print(f"{dataset_title} — OOD Detection AUROC (higher better, eps in {{0.1, 0.5}})")
    print(f"{'=' * 78}")
    header = f"{'Model':<20} {'Cond':<8} {'eps':>4} {'AU-AUROC':>10} {'EU-AUROC':>10}"
    for cond in ("Mod1", "Mod2", "RandMod", "AllMod"):
        print(f"\n-- Corruption: {cond} --")
        print(header)
        for eps in ("0.1", "0.5"):
            for r in results:
                o = r["ood"][cond][eps]
                print(f"{r['name']:<20} {cond:<8} {eps:>4} {o['au_auroc']:10.4f} {o['eu_auroc']:10.4f}")


def save_tabular_plots(dataset_title, results, out_dir):
    """Save clean RMSE comparison, training curves, and OOD AUROC heatmaps/bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    names = [r["name"] for r in results]
    rmses = [r["test_rmse"] for r in results]

    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    y_pos = np.arange(len(names))
    axs[0].barh(y_pos, rmses, color="steelblue")
    axs[0].set_yticks(y_pos); axs[0].set_yticklabels(names, fontsize=9)
    axs[0].invert_yaxis()
    axs[0].set_xlabel("Test RMSE (lower is better)")
    axs[0].set_title(f"{dataset_title}: Clean Test RMSE")
    axs[0].grid(True, axis="x", alpha=0.3)
    for i, v in enumerate(rmses):
        axs[0].text(v, i, f" {v:.3f}", va="center", fontsize=8)

    for r in results:
        if any(k in r["name"] for k in ("MoNIG", "Dirichlet", "EVD_IF", "Softmax")):
            ep = [h["epoch"] for h in r["history"]]
            vr = [h["val_rmse"] for h in r["history"]]
            axs[1].plot(ep, vr, label=r["name"], lw=1.8)
    axs[1].set_title(f"{dataset_title}: Validation RMSE Trajectory")
    axs[1].set_xlabel("Epoch"); axs[1].set_ylabel("Val RMSE")
    axs[1].grid(True, alpha=0.3); axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "rmse_comparison.png"), dpi=130)
    plt.close(fig)

    # OOD AUROC comparison plot for eps = 0.5 across all 4 conditions (AU & EU)
    conds = ("Mod1", "Mod2", "RandMod", "AllMod")
    fig2, axs2 = plt.subplots(2, 2, figsize=(14, 9))
    x = np.arange(len(names))
    w = 0.36
    for ax, cond in zip(axs2.ravel(), conds):
        au_vals = [r["ood"][cond]["0.5"]["au_auroc"] for r in results]
        eu_vals = [r["ood"][cond]["0.5"]["eu_auroc"] for r in results]
        ax.bar(x - w / 2, au_vals, w, label="AU-AUROC", color="tab:blue")
        ax.bar(x + w / 2, eu_vals, w, label="EU-AUROC", color="tab:orange")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0.35, 1.02)
        ax.axhline(0.5, color="k", ls=":", lw=1.0)
        ax.set_title(f"OOD Detection AUROC (eps=0.5, {cond})")
        ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
    fig2.suptitle(f"{dataset_title}: OOD Detection Performance", fontsize=13)
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, "ood_auroc_eps05.png"), dpi=130)
    plt.close(fig2)


def _pretrain_single_branch(tag, enc, enc_dim, x_tr, y_tr, x_va, y_va_raw, x_te, y_te_raw, data, args, device):
    """Stage 1: attach a scalar regression head to enc, train with MSE/L1, then return (enc_state, head_w, head_b)."""
    head = nn.Linear(enc_dim, 1).to(device)
    nn.init.normal_(head.weight, std=1e-3)
    nn.init.constant_(head.bias, float(data["init_gamma"]))
    reg_net = nn.Sequential(enc, head).to(device)

    opt = torch.optim.Adam(reg_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    epochs = int(getattr(args, "pretrain_epochs", None) or args.epochs)
    loss_kind = getattr(args, "pretrain_loss", "mse")
    y_scale, y_shift = data["y_scale"], data["y_shift"]
    n_tr = x_tr.shape[0]
    bs = min(args.batch_size, n_tr)

    best_rmse = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in reg_net.state_dict().items()}
    best_ep, no_imp = 0, 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        reg_net.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s:s + bs]
            pred = reg_net(x_tr[idx])[:, 0]
            loss = F.l1_loss(pred, y_tr[idx]) if loss_kind == "l1" else F.mse_loss(pred, y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reg_net.parameters(), 5.0)
            opt.step()

        reg_net.eval()
        with torch.no_grad():
            va_preds = [(reg_net(x_va[s:min(x_va.shape[0], s + 1024)])[:, 0] * y_scale + y_shift).cpu()
                        for s in range(0, x_va.shape[0], 1024)]
            va_rmse = float(np.sqrt(np.mean((torch.cat(va_preds).numpy() - y_va_raw) ** 2)))

        if va_rmse < best_rmse - 1e-6:
            best_rmse = va_rmse
            best_ep = ep
            no_imp = 0
            best_state = {k: v.detach().cpu().clone() for k, v in reg_net.state_dict().items()}
        else:
            no_imp += 1
        if args.patience > 0 and no_imp >= args.patience:
            break

    reg_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    reg_net.eval()
    with torch.no_grad():
        te_preds = [(reg_net(x_te[s:min(x_te.shape[0], s + 1024)])[:, 0] * y_scale + y_shift).cpu()
                    for s in range(0, x_te.shape[0], 1024)]
        te_rmse = float(np.sqrt(np.mean((torch.cat(te_preds).numpy() - y_te_raw) ** 2)))

    print(f"[Stage1 {tag:12s}] loss={loss_kind} ep={best_ep:3d}/{ep:3d}  "
          f"val_RMSE={best_rmse:7.4f}  test_RMSE={te_rmse:7.4f}  ({time.time() - t0:.1f}s)")
    return {
        "enc_state": {k: v.detach().cpu().clone() for k, v in enc.state_dict().items()},
        "head_w": head.weight.detach().cpu().clone(),
        "head_b": head.bias.detach().cpu().clone(),
        "val_rmse": best_rmse,
        "test_rmse": te_rmse,
    }


def pretrain_unimodal_backbones(data, args, device, out_dir):
    """Stage 1: pretrain Mod1 and Mod2 encoders independently with temporary scalar heads."""
    hidden = [int(x) for x in args.hidden]
    drop = float(args.dropout)
    y_scale, y_shift = data["y_scale"], data["y_shift"]
    y_va_raw = data["y_va"].cpu().numpy() * y_scale + y_shift
    y_te_raw = data["y_te"].cpu().numpy() * y_scale + y_shift

    _seed_everything(args.seed)
    enc1, h1 = make_mlp(data["d1"], hidden, dropout=drop)
    b1 = _pretrain_single_branch(
        "Mod1_Reg", enc1, h1, data["x1_tr"], data["y_tr"], data["x1_va"], y_va_raw, data["x1_te"], y_te_raw, data, args, device
    )
    _seed_everything(args.seed)
    enc2, h2 = make_mlp(data["d2"], hidden, dropout=drop)
    b2 = _pretrain_single_branch(
        "Mod2_Reg", enc2, h2, data["x2_tr"], data["y_tr"], data["x2_va"], y_va_raw, data["x2_te"], y_te_raw, data, args, device
    )
    bundle = {"mod1": b1, "mod2": b2, "hidden": hidden, "dropout": drop}
    ckpt_path = os.path.join(out_dir, "pretrained_backbones.pt")
    torch.save(bundle, ckpt_path)
    print(f"saved Stage-1 pretrained backbones -> {ckpt_path}")
    return bundle


def _load_head_init(nig_head, b):
    with torch.no_grad():
        nig_head.gamma_proj.weight.copy_(b["head_w"].to(nig_head.gamma_proj.weight.device))
        nig_head.gamma_proj.bias.copy_(b["head_b"].to(nig_head.gamma_proj.bias.device))


def apply_pretrained_backbones(name, model, bundle, freeze_backbones=False):
    """Stage 2: inject Stage-1 enc1/enc2 weights (dropping scalar heads) and optionally freeze."""
    b1, b2 = bundle["mod1"], bundle["mod2"]
    frozen = []
    if isinstance(model, UnimodalNIGNet):
        if model.mod_selector == "mod1":
            model.encoder.load_state_dict(b1["enc_state"])
            _load_head_init(model.head, b1)
            frozen.append(model.encoder)
        elif model.mod_selector == "mod2":
            model.encoder.load_state_dict(b2["enc_state"])
            _load_head_init(model.head, b2)
            frozen.append(model.encoder)
        else:
            return model  # DF concat has no unimodal encoder
    elif isinstance(model, DualEVDIFNet):
        model.enc1.load_state_dict(b1["enc_state"])
        model.enc2.load_state_dict(b2["enc_state"])
        frozen.extend([model.enc1, model.enc2])
    elif isinstance(model, GaussianTabularNet):
        if model.enc2 is None:
            return model  # GS_DF has no unimodal encoder
        model.enc1.load_state_dict(b1["enc_state"])
        model.enc2.load_state_dict(b2["enc_state"])
        frozen.extend([model.enc1, model.enc2])
    elif isinstance(model, MultiModalTabularFusionNet):
        model.enc1.load_state_dict(b1["enc_state"])
        model.enc2.load_state_dict(b2["enc_state"])
        _load_head_init(model.head1, b1)
        _load_head_init(model.head2, b2)
        frozen.extend([model.enc1, model.enc2])

    model._has_pretrained_backbones = True
    if freeze_backbones:
        for mod in frozen:
            for p in mod.parameters():
                p.requires_grad_(False)
            mod.eval()
        model._frozen_modules = tuple(frozen)
    return model


def add_common_tabular_args(ap):
    """Register shared CLI options across tabular dataset runners (CT Slices, Superconductivity)."""
    ap.add_argument("--models", nargs="*", default=None, help="Subset of model names to run")
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 128, 64])
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fusion-lr", type=float, default=1e-2)
    ap.add_argument("--backbone-lr", type=float, default=1e-4,
                    help="Learning rate for pretrained enc1/enc2 when unfrozen in Stage 2 (default: 1e-4)")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--lambda-r", type=float, default=0.01)
    ap.add_argument("--l1-weight", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--select-by", default="loss", choices=["rmse", "loss"])
    ap.add_argument("--raw-target", action="store_true", help="Train on unstandardized target units")
    ap.add_argument("--pretrain-backbones", action="store_true",
                    help="Stage 1: pretrain Mod1 & Mod2 MLPs with scalar regression heads before Stage 2 fusion")
    ap.add_argument("--load-backbones", default=None,
                    help="Load existing Stage-1 pretrained_backbones.pt instead of re-running Stage 1")
    ap.add_argument("--pretrain-epochs", type=int, default=None,
                    help="Stage-1 epochs per modality (defaults to --epochs)")
    ap.add_argument("--pretrain-loss", default="mse", choices=["mse", "l1"],
                    help="Stage-1 unimodal regression loss (default: mse)")
    ap.add_argument("--freeze-backbones", action="store_true",
                    help="Stage 2: freeze pretrained enc1 & enc2 and train only NIG heads + fusion")
    ap.add_argument("--seed", type=int, default=0)


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_tabular_suite(dataset_title, load_data_fn, build_models_fn, args, out_dir):
    """Shared train -> evaluate -> print tables -> save json/plots driver."""
    _seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out_dir, exist_ok=True)
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    data = load_data_fn(args, device)

    bundle = None
    if getattr(args, "load_backbones", None):
        bundle = torch.load(args.load_backbones, map_location="cpu", weights_only=False)
        print(f"loaded Stage-1 pretrained backbones from {args.load_backbones} (freeze={args.freeze_backbones})")
    elif getattr(args, "pretrain_backbones", False):
        bundle = pretrain_unimodal_backbones(data, args, device, out_dir)
    elif getattr(args, "freeze_backbones", False):
        raise SystemExit("--freeze-backbones requires --pretrain-backbones or --load-backbones <path.pt>")

    _seed_everything(args.seed)
    model_specs = build_models_fn(data, args, device)

    selected = set(args.models) if args.models else None
    results = []
    for name, model_kind, model in model_specs:
        if selected is not None and name not in selected:
            continue
        if bundle is not None:
            apply_pretrained_backbones(name, model, bundle, freeze_backbones=args.freeze_backbones)
        _seed_everything(args.seed)
        res = train_single_model(name, model.to(device), model_kind, data, args, device)
        results.append(res)

    print_paper_tables(dataset_title, results)
    save_tabular_plots(dataset_title, results, out_dir)
    # Strip per-epoch history into separate file to keep results.json crisp
    summary = [{k: v for k, v in r.items() if k != "history"} for r in results]
    json.dump(summary, open(os.path.join(out_dir, "results.json"), "w"), indent=2)
    json.dump({r["name"]: r["history"] for r in results}, open(os.path.join(out_dir, "histories.json"), "w"), indent=2)
    print(f"\nsaved {out_dir}/results.json, histories.json, rmse_comparison.png, ood_auroc_eps05.png")
