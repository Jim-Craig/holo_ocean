"""Evidential Normal-Inverse-Gamma (NIG) multi-modal depth fusion math & modules.

Implements Sections 3, 4, 5, 5.1, 6, and 7 of:
  "Uncertainty-Aware Multi-Modal Fusion for Underwater Depth Estimation" (Godwin Khalko)

Key equations implemented:
  - NIG parameter constraints (Sec 3.2): nu > 0, alpha > 1, beta > 0
  - Aleatoric uncertainty (Sec 3.1):      U_a = beta / (alpha - 1)
  - Epistemic uncertainty (Sec 3.2):      U_e = beta / (nu * (alpha - 1))
  - Student-t NLL loss (Sec 3):           Omega = beta * (1 + nu)
  - Evidence regularizer (Sec 4):         L_R = |y - gamma| * (2 * nu + alpha)
  - Cross-modality normalization (Sec 6): U_tilde_j = U_j / (sum_k U_k + eps)
  - Reliability & Dirichlet weights (5):  r_j = exp(-lambda_a * U_a_tilde_j - lambda_e * U_e_tilde_j)
                                          E[pi_j | x] = delta_j / sum_k delta_k
  - Mixture modality NLL loss (Sec 5.1):  -log sum_j E[pi_j | x] * p_j(y | x)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NIGHead(nn.Module):
    """Maps a (B, C, H, W) decoder feature map to NIG parameters (gamma, nu, alpha, beta)."""

    def __init__(self, in_ch=32, init_head=None, init_gamma=math.log(8.0), eps=1e-4):
        super().__init__()
        self.eps = float(eps)
        # Residual feature adapter so frozen pretrained features can adapt smoothly to NIG outputs
        self.refine = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
        )
        self.gamma_proj = nn.Conv2d(in_ch, 1, 1)
        self.evid_proj = nn.Conv2d(in_ch, 3, 1)

        if init_head is not None:
            with torch.no_grad():
                self.gamma_proj.weight.copy_(init_head.weight)
                self.gamma_proj.bias.copy_(init_head.bias)
        else:
            nn.init.normal_(self.gamma_proj.weight, std=1e-3)
            nn.init.constant_(self.gamma_proj.bias, float(init_gamma))

        nn.init.normal_(self.evid_proj.weight, std=1e-3)
        nn.init.constant_(self.refine[1].weight, 0.1)
        # Initialize raw (nu, alpha, beta) to moderate initial evidence (~1, ~2, ~0.2)
        with torch.no_grad():
            self.evid_proj.bias.copy_(torch.tensor([0.5, 0.5, -1.5]))

    def forward(self, feat):
        h = feat + self.refine(feat)
        gamma = self.gamma_proj(h)[:, 0]                                       # (B, H, W)
        ev = self.evid_proj(h)
        nu = F.softplus(ev[:, 0]) + self.eps                                   # nu > 0
        alpha = F.softplus(ev[:, 1]) + 1.0 + self.eps                          # alpha > 1
        beta = F.softplus(ev[:, 2]) + self.eps                                 # beta > 0
        return gamma, nu, alpha, beta


def compute_nig_uncertainties(nu, alpha, beta):
    """Compute aleatoric (Sec 3.1) and epistemic (Sec 3.2) uncertainties from NIG parameters."""
    denom = (alpha - 1.0).clamp(min=1e-4)
    u_aleatoric = beta / denom
    u_epistemic = beta / (nu.clamp(min=1e-4) * denom)
    return u_aleatoric, u_epistemic


def nig_nll_loss(y, gamma, nu, alpha, beta):
    """Exact Student-t negative log-likelihood per pixel (Sec 3), computed in float32."""
    y = y.float()
    gamma = gamma.float()
    nu = nu.float().clamp(min=1e-4)
    alpha = alpha.float().clamp(min=1.0 + 1e-4)
    beta = beta.float().clamp(min=1e-4)

    omega = beta * (1.0 + nu)
    err2 = (y - gamma) ** 2
    nll = (
        0.5 * torch.log(math.pi / nu)
        - alpha * torch.log(omega)
        + (alpha + 0.5) * torch.log(err2 * nu + omega)
        + torch.lgamma(alpha)
        - torch.lgamma(alpha + 0.5)
    )
    return nll


def nig_reg_loss(y, gamma, nu, alpha):
    """Evidence regularization loss per pixel (Sec 4): |y - gamma| * (2 * nu + alpha)."""
    return torch.abs(y.float() - gamma.float()) * (2.0 * nu.float() + alpha.float())


class UncertaintyDirichletFusion(nn.Module):
    """Multi-modal NIG mixture fusion with uncertainty-derived Dirichlet expected weights (Sec 5 & 5.1)."""

    def __init__(self, in_ch=32, gating="dirichlet", unc_norm="log", init_lambda_a=1.0,
                 init_lambda_e=1.0, learn_lambdas=True, eps=1e-6):
        super().__init__()
        self.gating = gating
        self.unc_norm = unc_norm
        self.eps = float(eps)

        # Store raw parameters such that softplus(raw) == init_lambda
        def _inv_softplus(val):
            v = max(float(val), 1e-3)
            return math.log(math.expm1(v)) if v < 20.0 else v

        if gating == "dirichlet":
            la = torch.tensor(_inv_softplus(init_lambda_a), dtype=torch.float32)
            le = torch.tensor(_inv_softplus(init_lambda_e), dtype=torch.float32)
            self.raw_lambda_a = nn.Parameter(la, requires_grad=bool(learn_lambdas))
            self.raw_lambda_e = nn.Parameter(le, requires_grad=bool(learn_lambdas))
            # Per-modality log-reliability bias c_j (handles Sec 6 scale differences in log mode)
            self.mod_bias = nn.Parameter(torch.zeros(1, 2, 1, 1), requires_grad=bool(learn_lambdas))
        elif gating == "softmax":
            # Sec 7 baseline comparison: ordinary learned softmax gating over concatenated features
            self.gate_conv = nn.Sequential(
                nn.Conv2d(2 * in_ch, in_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_ch, 2, 1),
            )
        else:
            raise ValueError(f"Unknown gating mode: {gating}")

    def forward(self, params_list, feats_list=None, in_beam_mask=None):
        """Combine M modalities' (gamma, nu, alpha, beta) into mixture weights and fused prediction.

        If `in_beam_mask` (bool (H, W) or (B, H, W)) is provided, Sonar (modality 1) receives zero
        mixture weight outside the geometric 40-deg sonar beam (zero ground-truth depth used).
        """
        gammas = torch.stack([p[0].float() for p in params_list], dim=1)
        nus = torch.stack([p[1].float() for p in params_list], dim=1)
        alphas = torch.stack([p[2].float() for p in params_list], dim=1)
        betas = torch.stack([p[3].float() for p in params_list], dim=1)

        ua, ue = compute_nig_uncertainties(nus, alphas, betas)

        if self.gating == "dirichlet":
            la = F.softplus(self.raw_lambda_a)
            le = F.softplus(self.raw_lambda_e)

            if self.unc_norm == "log":
                # Point 1: Unbounded log-uncertainty gating + modality calibration bias (no weight floor)
                log_ua = torch.log(ua + self.eps).clamp(-12.0, 12.0)
                log_ue = torch.log(ue + self.eps).clamp(-12.0, 12.0)
                log_r = -(la * log_ua + le * log_ue) + self.mod_bias
            elif self.unc_norm == "ratio":
                # Legacy bounded cross-modality normalization per pixel
                ua_tilde = ua / (ua.sum(dim=1, keepdim=True) + self.eps)
                ue_tilde = ue / (ue.sum(dim=1, keepdim=True) + self.eps)
                log_r = -(la * ua_tilde + le * ue_tilde)
            else:
                raise ValueError(f"Unknown unc_norm mode: {self.unc_norm}")

            # Point 4: Mask Sonar outside the physical 40-deg beam wedge before softmax
            if in_beam_mask is not None:
                bm = in_beam_mask.to(device=log_r.device, dtype=torch.bool)
                if bm.ndim == 2:
                    bm = bm.unsqueeze(0).expand(log_r.shape[0], -1, -1)
                rgb_logit = log_r[:, 0:1]
                son_logit = torch.where(bm.unsqueeze(1), log_r[:, 1:2], torch.full_like(rgb_logit, -1e4))
                log_r = torch.cat([rgb_logit, son_logit], dim=1)

            weights = torch.softmax(log_r, dim=1)
            if in_beam_mask is not None:
                # Exact zero weight outside the beam (1.0 RGB, 0.0 Sonar)
                bm_f = bm.unsqueeze(1).to(weights.dtype)
                weights = torch.cat([1.0 - bm_f * (1.0 - weights[:, 0:1]), bm_f * weights[:, 1:2]], dim=1)
        else:
            assert feats_list is not None and len(feats_list) == 2
            logits = self.gate_conv(torch.cat(feats_list, dim=1)).float()
            if in_beam_mask is not None:
                bm = in_beam_mask.to(device=logits.device, dtype=torch.bool)
                if bm.ndim == 2:
                    bm = bm.unsqueeze(0).expand(logits.shape[0], -1, -1)
                logits = torch.cat([
                    logits[:, 0:1],
                    torch.where(bm.unsqueeze(1), logits[:, 1:2], torch.full_like(logits[:, 0:1], -1e4)),
                ], dim=1)
            weights = torch.softmax(logits, dim=1)

        gamma_mix = torch.sum(weights * gammas, dim=1)
        return {
            "gamma_mix": gamma_mix,
            "weights": weights,
            "ua": ua,
            "ue": ue,
            "gammas": gammas,
            "nus": nus,
            "alphas": alphas,
            "betas": betas,
        }


def compute_multimodal_loss(y, valid, fusion_out, loss_mode="mixture_only", aux_weight=0.5,
                            reg_mode="none", lambda_r=0.01, l1_weight=0.0):
    """Compute Section 5.1 mixture NLL loss + optional individual losses, regularizer, and fused L1.

    Returns (scalar_total_loss, stats_dict) averaged over `valid` pixels.
    """
    y = y.float()
    gammas = fusion_out["gammas"]      # (B, M, H, W)
    nus = fusion_out["nus"]
    alphas = fusion_out["alphas"]
    betas = fusion_out["betas"]
    weights = fusion_out["weights"]    # (B, M, H, W), sums to 1 over M

    M = gammas.shape[1]
    nlls = []
    regs = []
    for j in range(M):
        nll_j = nig_nll_loss(y, gammas[:, j], nus[:, j], alphas[:, j], betas[:, j])
        reg_j = nig_reg_loss(y, gammas[:, j], nus[:, j], alphas[:, j])
        nlls.append(nll_j)
        regs.append(reg_j)

    nll_stack = torch.stack(nlls, dim=1)                                       # (B, M, H, W)
    reg_stack = torch.stack(regs, dim=1)                                       # (B, M, H, W)

    # Sec 5.1: -log sum_j E[pi_j | x] * p_j(y | x) = -logsumexp_j(log(w_j) - NLL_j)
    log_w = torch.log(weights.clamp(min=1e-7))
    mix_nll_map = -torch.logsumexp(log_w - nll_stack, dim=1)                   # (B, H, W)

    mix_nll = mix_nll_map[valid].mean()
    total = mix_nll

    # Point 3: Direct L1 supervision on fused prediction gamma_mix
    l1_val = 0.0
    if l1_weight > 0.0:
        l1_term = torch.abs(y - fusion_out["gamma_mix"].float())[valid].mean()
        total = total + float(l1_weight) * l1_term
        l1_val = float(l1_term.item())

    aux_nll_val = 0.0
    if loss_mode == "full" and aux_weight > 0.0:
        aux_nll = nll_stack.mean(dim=1)[valid].mean()
        total = total + float(aux_weight) * aux_nll
        aux_nll_val = float(aux_nll.item())

    reg_val = 0.0
    if reg_mode != "none" and lambda_r > 0.0:
        if reg_mode == "equal":
            reg_term = reg_stack.mean(dim=1)[valid].mean()
        elif reg_mode == "mixture":
            reg_term = (weights * reg_stack).sum(dim=1)[valid].mean()
        else:
            raise ValueError(f"Unknown reg_mode: {reg_mode}")
        total = total + float(lambda_r) * reg_term
        reg_val = float(reg_term.item())

    return total, {
        "mix_nll": float(mix_nll.item()),
        "l1_mix": l1_val,
        "aux_nll": aux_nll_val,
        "reg": reg_val,
        "rgb_nll": float(nll_stack[:, 0][valid].mean().item()),
        "son_nll": float(nll_stack[:, 1][valid].mean().item()),
        "rgb_reg": float(reg_stack[:, 0][valid].mean().item()),
        "son_reg": float(reg_stack[:, 1][valid].mean().item()),
    }
