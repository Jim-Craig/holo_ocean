"""Train and evaluate Uncertainty-Aware Multi-Modal NIG Depth Fusion (RGB + Imaging Sonar).

Uses the pretrained RGB (UNetDepth) and Sonar (SonarUNetDepth) encoders/decoders as
feature extractors, attaches 4-parameter Normal-Inverse-Gamma (NIG) heads to each
modality, computes pixel-wise aleatoric & epistemic uncertainties, and fuses both
modalities via Section 5 / 5.1 uncertainty-weighted Dirichlet mixture likelihood.

Usage examples (from EXPERIMENT/ in caves_venv):
  # Stage 1: Frozen backbones + Section 5.1 mixture loss only
  python "training/multi-modal fusion/train_evidential_fusion.py" \
    --train ../../../Data/Training/*/ --val ../../../Data/Validation/*/ --test ../../../Data/Test/*/ \
    --rgb-ckpt Old_training/baseline_rgb/best.pt --sonar-ckpt Old_training/baseline_sonar/best.pt \
    --freeze-backbones --loss-mode mixture_only --reg-mode none --out fusion_nig_frozen

  # Stage 2: Unfrozen fine-tuning + full 3-term loss (mixture NLL + RGB NLL+reg + Sonar NLL+reg)
  python "training/multi-modal fusion/train_evidential_fusion.py" \
    --train ../../../Data/Training/*/ --val ../../../Data/Validation/*/ --test ../../../Data/Test/*/ \
    --rgb-ckpt Old_training/baseline_rgb/best.pt --sonar-ckpt Old_training/baseline_sonar/best.pt \
    --loss-mode full --aux-weight 0.5 --reg-mode equal --lambda-r 0.01 \
    --backbone-lr 3e-5 --lr 3e-4 --out fusion_nig_full
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
_TRAINING_DIR = os.path.dirname(_HERE)
_EXP_ROOT = os.path.dirname(_TRAINING_DIR)
for _p in (_HERE, _TRAINING_DIR, os.path.join(_EXP_ROOT, "inspection"), os.path.join(_EXP_ROOT, "recording")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Alignment import camera_sonar_geometry
from evidential_nig import NIGHead, UncertaintyDirichletFusion, compute_multimodal_loss
from fusion_data import DepthSonarDataset
from train_baseline import Meter, UNetDepth, print_table, update_regions
from train_sonar_baseline import SonarUNetDepth


def expand_specs(specs):
    """Expand wildcard globs in run lists (handles both PowerShell and Bash)."""
    out = []
    for sp in specs:
        run_part, ref_part = (sp.split("@", 1) if "@" in sp else (sp, None))
        matches = sorted(glob.glob(run_part))
        if matches:
            for m in matches:
                if os.path.isdir(m):
                    out.append(f"{m}@{ref_part}" if ref_part else m)
        else:
            out.append(sp)
    return out


class EvidentialMultiModalNet(nn.Module):
    """Dual-backbone RGB + Sonar feature extractors with NIG heads & Dirichlet mixture fusion."""

    def __init__(self, rgb_net, sonar_net, gating="dirichlet", unc_norm="log", init_lambda_a=1.0,
                 init_lambda_e=1.0, learn_lambdas=True, freeze_backbones=True, in_beam_mask=None):
        super().__init__()
        self.rgb_net = rgb_net
        self.sonar_net = sonar_net
        self.freeze_backbones = bool(freeze_backbones)

        self.rgb_nig = NIGHead(in_ch=32, init_head=rgb_net.head)
        self.sonar_nig = NIGHead(in_ch=32, init_head=sonar_net.head)
        self.fusion = UncertaintyDirichletFusion(
            in_ch=32,
            gating=gating,
            unc_norm=unc_norm,
            init_lambda_a=init_lambda_a,
            init_lambda_e=init_lambda_e,
            learn_lambdas=learn_lambdas,
        )
        if in_beam_mask is not None:
            self.register_buffer("in_beam_mask", in_beam_mask.bool())
        else:
            self.in_beam_mask = None

        if self.freeze_backbones:
            for net in (self.rgb_net, self.sonar_net):
                for p in net.parameters():
                    p.requires_grad_(False)
                net.eval()

    def train(self, mode=True):
        super().train(mode)
        # Keep BatchNorm stats frozen when backbones are frozen
        if self.freeze_backbones:
            self.rgb_net.eval()
            self.sonar_net.eval()
        return self

    def _extract_rgb_features(self, x):
        m = self.rgb_net
        img = x
        x = (x - m.mean) / m.std
        s0 = m.stem(x)
        s1 = m.l1(m.pool(s0))
        s2 = m.l2(s1)
        s3 = m.l3(s2)
        s4 = m.l4(s3)

        def up(a, skip):
            return torch.cat([F.interpolate(a, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1)

        y = m.d4(up(s4, s3))
        y = m.d3(up(y, s2))
        y = m.d2(up(y, s1))
        y = m.d1(up(y, s0))
        return m.d0(up(y, img))                                                # (B, 32, H, W)

    def _extract_sonar_features(self, sonar, out_size):
        m = self.sonar_net
        s0 = m.stem(sonar)
        s1 = m.l1(m.pool(s0))
        s2 = m.l2(s1)
        s3 = m.l3(s2)
        s4 = m.l4(s3)

        def up(a, skip):
            return torch.cat([F.interpolate(a, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1)

        y = m.d4(up(s4, s3))
        y = m.d3(up(y, s2))
        y = m.d2(up(y, s1))
        y = m.d1(up(y, s0))
        y = F.interpolate(y, size=out_size, mode="bilinear", align_corners=False)
        sonar_res = F.interpolate(sonar, size=out_size, mode="bilinear", align_corners=False)
        return m.d0(torch.cat([y, sonar_res], 1))                              # (B, 32, H, W)

    def forward(self, rgb, sonar):
        out_size = rgb.shape[-2:]
        if self.freeze_backbones:
            with torch.no_grad():
                f_rgb = self._extract_rgb_features(rgb)
                f_son = self._extract_sonar_features(sonar, out_size=out_size)
        else:
            f_rgb = self._extract_rgb_features(rgb)
            f_son = self._extract_sonar_features(sonar, out_size=out_size)

        p_rgb = self.rgb_nig(f_rgb)
        p_son = self.sonar_nig(f_son)
        return self.fusion([p_rgb, p_son], feats_list=[f_rgb, f_son], in_beam_mask=self.in_beam_mask)


def load_pretrained_backbones(rgb_ckpt, sonar_ckpt, device):
    """Load and validate pretrained UNetDepth (RGB) and SonarUNetDepth (Sonar) checkpoints."""
    ck_r = torch.load(rgb_ckpt, map_location=device, weights_only=False)
    if "stem_conv.weight" in ck_r["model"]:
        raise ValueError(
            f"Checkpoint {rgb_ckpt} is a SonarUNetDepth (1-channel) checkpoint, not an RGB UNetDepth checkpoint."
        )
    rgb_net = UNetDepth(ck_r["encoder"], pretrained=False).to(device)
    rgb_net.load_state_dict(ck_r["model"])

    ck_s = torch.load(sonar_ckpt, map_location=device, weights_only=False)
    if "stem_conv.weight" not in ck_s["model"]:
        raise ValueError(
            f"Checkpoint {sonar_ckpt} is an RGB UNetDepth (3-channel) checkpoint, not a SonarUNetDepth checkpoint."
        )
    sonar_net = SonarUNetDepth(ck_s["encoder"], pretrained=False).to(device)
    sonar_net.load_state_dict(ck_s["model"])

    return rgb_net, sonar_net, ck_r["encoder"], ck_s["encoder"]


@torch.no_grad()
def evaluate(model, loader, device, args):
    model.eval()
    meter = Meter()
    sums = {
        "loss": 0.0, "mix_nll": 0.0, "aux_nll": 0.0, "reg": 0.0, "l1_mix": 0.0,
        "rgb_nll": 0.0, "son_nll": 0.0, "rgb_reg": 0.0, "son_reg": 0.0,
        "ua_rgb": 0.0, "ua_son": 0.0, "ue_rgb": 0.0, "ue_son": 0.0,
        "w_son_echo": 0.0, "w_son_out": 0.0,
    }
    n_batches, n_echo, n_out = 0, 0, 0

    for batch in loader:
        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            fout = model(batch["rgb"], batch["sonar"])

        valid = batch["valid"] & (batch["depth"] <= args.max_depth)
        if valid.any():
            tgt = torch.log(batch["depth"].clamp(min=0.3))
            loss, stats = compute_multimodal_loss(
                tgt, valid, fout,
                loss_mode=args.loss_mode,
                aux_weight=args.aux_weight,
                reg_mode=args.reg_mode,
                lambda_r=args.lambda_r,
                l1_weight=args.l1_weight,
            )
            sums["loss"] += float(loss.item())
            for k in ("mix_nll", "aux_nll", "reg", "l1_mix", "rgb_nll", "son_nll", "rgb_reg", "son_reg"):
                sums[k] += stats[k]
            sums["ua_rgb"] += float(fout["ua"][:, 0][valid].mean().item())
            sums["ua_son"] += float(fout["ua"][:, 1][valid].mean().item())
            sums["ue_rgb"] += float(fout["ue"][:, 0][valid].mean().item())
            sums["ue_son"] += float(fout["ue"][:, 1][valid].mean().item())
            n_batches += 1

            # Track average sonar mixture weight inside beam vs outside beam
            w_son = fout["weights"][:, 1]
            ib_e = batch["supported"] & valid
            ob = valid & ~batch["in_beam"]
            if ib_e.any():
                sums["w_son_echo"] += float(w_son[ib_e].mean().item())
                n_echo += 1
            if ob.any():
                sums["w_son_out"] += float(w_son[ob].mean().item())
                n_out += 1

        pred = torch.exp(fout["gamma_mix"].float().clamp(-3.0, 5.0))
        update_regions(meter, pred, batch, valid)

    n_b = max(n_batches, 1)
    return meter.table(), {
        "val_loss": sums["loss"] / n_b,
        "val_mix_nll": sums["mix_nll"] / n_b,
        "val_aux_nll": sums["aux_nll"] / n_b,
        "val_reg": sums["reg"] / n_b,
        "val_l1_mix": sums["l1_mix"] / n_b,
        "val_rgb_nll": sums["rgb_nll"] / n_b,
        "val_son_nll": sums["son_nll"] / n_b,
        "val_rgb_reg": sums["rgb_reg"] / n_b,
        "val_son_reg": sums["son_reg"] / n_b,
        "ua_rgb": sums["ua_rgb"] / n_b,
        "ua_son": sums["ua_son"] / n_b,
        "ue_rgb": sums["ue_rgb"] / n_b,
        "ue_son": sums["ue_son"] / n_b,
        "w_sonar_echo": sums["w_son_echo"] / max(n_echo, 1),
        "w_sonar_out": sums["w_son_out"] / max(n_out, 1),
    }


def save_diagnostic_plots(history, out_dir, best_epoch=None):
    """Save per-term loss curves (diagnostics.png) and Dirichlet/uncertainty plots (dirichlet_params.png)."""
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]

    def _plot_if_present(ax, key, label, **kw):
        vals = [h.get(key) for h in history]
        if any(v is not None for v in vals):
            pts = [(e, v) for e, v in zip(epochs, vals) if v is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], label=label, **kw)

    # 1. Losses & Validation Depth Metrics
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    _plot_if_present(axs[0, 0], "train_loss", "train_loss", lw=2)
    _plot_if_present(axs[0, 0], "val_loss", "val_loss", lw=2)
    _plot_if_present(axs[0, 0], "train_mix_nll", "train_mix_nll", ls="--")
    _plot_if_present(axs[0, 0], "val_mix_nll", "val_mix_nll", ls="--")
    axs[0, 0].set_title("Total & Mixture NLL Loss")
    axs[0, 0].set_xlabel("Epoch"); axs[0, 0].set_ylabel("Loss")
    axs[0, 0].grid(True, alpha=0.3); axs[0, 0].legend(fontsize=8)

    _plot_if_present(axs[0, 1], "train_rgb_nll", "train_rgb_nll", lw=2)
    _plot_if_present(axs[0, 1], "val_rgb_nll", "val_rgb_nll", lw=2)
    _plot_if_present(axs[0, 1], "train_son_nll", "train_son_nll", ls="--", lw=2)
    _plot_if_present(axs[0, 1], "val_son_nll", "val_son_nll", ls="--", lw=2)
    axs[0, 1].set_title("Individual Modality NLLs (RGB vs Sonar)")
    axs[0, 1].set_xlabel("Epoch"); axs[0, 1].set_ylabel("NLL")
    axs[0, 1].grid(True, alpha=0.3); axs[0, 1].legend(fontsize=8)

    _plot_if_present(axs[1, 0], "train_reg", "train_reg", lw=2)
    _plot_if_present(axs[1, 0], "val_reg", "val_reg", lw=2)
    _plot_if_present(axs[1, 0], "train_rgb_reg", "train_rgb_reg", ls=":")
    _plot_if_present(axs[1, 0], "train_son_reg", "train_son_reg", ls=":")
    _plot_if_present(axs[1, 0], "train_l1_mix", "train_l1_mix", ls="--")
    _plot_if_present(axs[1, 0], "val_l1_mix", "val_l1_mix", ls="--")
    axs[1, 0].set_title("Evidence Regularization & Fused L1")
    axs[1, 0].set_xlabel("Epoch"); axs[1, 0].set_ylabel("Value")
    axs[1, 0].grid(True, alpha=0.3); axs[1, 0].legend(fontsize=8)

    _plot_if_present(axs[1, 1], "val_absrel", "val_absrel (lower better)", color="tab:red", lw=2)
    _plot_if_present(axs[1, 1], "val_delta1", "val_delta1 (higher better)", color="tab:green", lw=2)
    if best_epoch is not None:
        axs[1, 1].axvline(best_epoch, color="k", ls=":", lw=1.2, label=f"best epoch ({best_epoch})")
    axs[1, 1].set_title("Validation Depth Metrics")
    axs[1, 1].set_xlabel("Epoch"); axs[1, 1].set_ylabel("Metric")
    axs[1, 1].grid(True, alpha=0.3)
    ax_r = axs[1, 1].twinx()
    _plot_if_present(ax_r, "val_rmse_m", "val_rmse (m)", color="tab:blue", ls="--", lw=1.6)
    ax_r.set_ylabel("RMSE (m)", color="tab:blue")
    h1, l1 = axs[1, 1].get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    if h1 or h2:
        axs[1, 1].legend(h1 + h2, l1 + l2, fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "diagnostics.png"), dpi=130)
    plt.close(fig)

    # 2. Learnable Dirichlet Parameters, Uncertainties & Region Weights
    fig2, axs2 = plt.subplots(2, 2, figsize=(13, 9))
    _plot_if_present(axs2[0, 0], "lambda_a", "lambda_a (aleatoric weight)", lw=2)
    _plot_if_present(axs2[0, 0], "lambda_e", "lambda_e (epistemic weight)", lw=2)
    _plot_if_present(axs2[0, 0], "bias_son_rgb", "bias_son_rgb (log-norm offset)", ls="--", lw=2)
    axs2[0, 0].set_title("Learnable Dirichlet Reliability Parameters")
    axs2[0, 0].set_xlabel("Epoch"); axs2[0, 0].set_ylabel("Parameter Value")
    axs2[0, 0].grid(True, alpha=0.3); axs2[0, 0].legend(fontsize=8)

    _plot_if_present(axs2[0, 1], "ua_rgb", "U_aleatoric (RGB)", lw=2)
    _plot_if_present(axs2[0, 1], "ua_son", "U_aleatoric (Sonar)", lw=2)
    axs2[0, 1].set_title("Mean Aleatoric Uncertainty (Validation)")
    axs2[0, 1].set_xlabel("Epoch"); axs2[0, 1].set_ylabel("beta / (alpha - 1)")
    axs2[0, 1].grid(True, alpha=0.3); axs2[0, 1].legend(fontsize=8)

    _plot_if_present(axs2[1, 0], "ue_rgb", "U_epistemic (RGB)", lw=2)
    _plot_if_present(axs2[1, 0], "ue_son", "U_epistemic (Sonar)", lw=2)
    axs2[1, 0].set_title("Mean Epistemic Uncertainty (Validation)")
    axs2[1, 0].set_xlabel("Epoch"); axs2[1, 0].set_ylabel("beta / (nu * (alpha - 1))")
    axs2[1, 0].grid(True, alpha=0.3); axs2[1, 0].legend(fontsize=8)

    _plot_if_present(axs2[1, 1], "w_son_echo", "E[pi_sonar] in beam (echo)", color="tab:orange", lw=2)
    _plot_if_present(axs2[1, 1], "w_son_out", "E[pi_sonar] outside beam", color="tab:red", ls="--", lw=2)
    if any("w_son_echo" in h for h in history):
        axs2[1, 1].plot(epochs, [1.0 - h["w_son_echo"] for h in history if "w_son_echo" in h],
                        color="tab:blue", lw=1.6, alpha=0.8, label="E[pi_rgb] in beam (echo)")
    if best_epoch is not None:
        axs2[1, 1].axvline(best_epoch, color="k", ls=":", lw=1.2, label=f"best epoch ({best_epoch})")
    axs2[1, 1].set_title("Dirichlet Expected Weights E[pi_j | x]")
    axs2[1, 1].set_xlabel("Epoch"); axs2[1, 1].set_ylabel("Weight [0, 1]")
    axs2[1, 1].set_ylim(-0.02, 1.02)
    axs2[1, 1].grid(True, alpha=0.3); axs2[1, 1].legend(fontsize=8)

    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, "dirichlet_params.png"), dpi=130)
    plt.close(fig2)


def make_loader(specs, args, train):
    specs = expand_specs(specs)
    ds = DepthSonarDataset(
        specs, size=args.size, with_sonar=True, align_sonar=True,
        thr=args.thr, tol=args.tol, train=train, max_per_run=args.max_per_run,
    )
    return DataLoader(
        ds, batch_size=args.batch_size, shuffle=train, num_workers=args.workers, drop_last=train,
        pin_memory=torch.cuda.is_available(), persistent_workers=args.workers > 0,
    )


def parse():
    ap = argparse.ArgumentParser(description="Train Uncertainty-Aware NIG Multi-Modal Fusion (RGB + Sonar)")
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--eval-only", default=None, help="saved fusion checkpoint (.pt) to evaluate")
    ap.add_argument("--plot-only", default=None, help="existing history.json path to generate diagnostics.png & dirichlet_params.png")
    ap.add_argument("--rgb-ckpt", default="Old_training/baseline_rgb/best.pt", help="pretrained RGB UNetDepth checkpoint")
    ap.add_argument("--sonar-ckpt", default="Old_training/baseline_sonar/best.pt", help="pretrained SonarUNetDepth checkpoint")
    ap.add_argument("--out", default="fusion_nig")

    # Backbone & Loss Configuration (Sections 3, 4, 5, 7)
    ap.add_argument("--freeze-backbones", action="store_true",
                    help="Freeze pretrained RGB & Sonar encoders/decoders; train only NIG heads + fusion lambdas")
    ap.add_argument("--loss-mode", default="mixture_only", choices=["mixture_only", "full"],
                    help="'mixture_only' = Sec 5.1 loss only; 'full' = Sec 5.1 + individual RGB & Sonar NLL/reg losses")
    ap.add_argument("--aux-weight", type=float, default=0.5,
                    help="Weight on individual modality losses when --loss-mode full (default: 0.5)")
    ap.add_argument("--reg-mode", default="none", choices=["none", "equal", "mixture"],
                    help="Section 4/7 evidence regularizer mode: none, equal, or mixture-weighted (default: none)")
    ap.add_argument("--lambda-r", type=float, default=0.01,
                    help="Evidence regularization coefficient lambda_R from Sec 4 (default: 0.01)")
    ap.add_argument("--gating", default="dirichlet", choices=["dirichlet", "softmax"],
                    help="Section 5/7 gating: uncertainty Dirichlet weights vs learned softmax (default: dirichlet)")
    ap.add_argument("--unc-norm", default="log", choices=["log", "ratio"],
                    help="Uncertainty scaling for Dirichlet weights: 'log' (unbounded log-uncertainty + bias) or 'ratio' (default: log)")
    ap.add_argument("--l1-weight", type=float, default=0.5,
                    help="Direct L1 log-depth loss weight on fused prediction gamma_mix (0 to disable, default: 0.5)")
    ap.add_argument("--no-beam-mask", action="store_true",
                    help="Disable physical 40-deg sonar beam mask outside the sonar wedge (enabled by default)")
    ap.add_argument("--init-lambda-a", type=float, default=1.0, help="Initial aleatoric weight lambda_a (default: 1.0)")
    ap.add_argument("--init-lambda-e", type=float, default=1.0, help="Initial epistemic weight lambda_e (default: 1.0)")
    ap.add_argument("--fix-lambdas", action="store_true", help="Keep lambda_a and lambda_e fixed instead of learning them")

    # Training Hyperparameters
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4, help="Learning rate for NIG heads")
    ap.add_argument("--fusion-lr", type=float, default=1e-2,
                    help="Learning rate for Dirichlet fusion parameters lambda_a, lambda_e, mod_bias (weight_decay=0, default: 1e-2)")
    ap.add_argument("--backbone-lr", type=float, default=3e-5, help="Learning rate for unfrozen backbones (default: 3e-5)")
    ap.add_argument("--size", type=int, nargs=2, default=[240, 320], metavar=("H", "W"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--thr", type=float, default=0.02)
    ap.add_argument("--tol", type=int, default=2)
    ap.add_argument("--max-depth", type=float, default=40.0)
    ap.add_argument("--max-per-run", type=int, default=None)
    ap.add_argument("--best-metric", default="val_loss",
                    choices=["val_loss", "val_mix_nll", "val_absrel", "val_rmse_m", "val_delta1"],
                    help="Validation metric used to save best.pt (default: val_loss)")
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--min-delta", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    if args.plot_only:
        hist = json.load(open(args.plot_only))
        out_dir = os.path.dirname(os.path.abspath(args.plot_only))
        save_diagnostic_plots(hist, out_dir)
        print(f"saved {out_dir}/diagnostics.png and dirichlet_params.png")
        return

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location=device, weights_only=False)
        cfg = ck.get("config", {})
        rgb_net = UNetDepth(ck["rgb_encoder"], pretrained=False).to(device)
        sonar_net = SonarUNetDepth(ck["sonar_encoder"], pretrained=False).to(device)
        in_beam_mask = ck["model"].get("in_beam_mask")
        model = EvidentialMultiModalNet(
            rgb_net, sonar_net,
            gating=cfg.get("gating", args.gating),
            unc_norm=cfg.get("unc_norm", "ratio" if "fusion.mod_bias" not in ck["model"] else args.unc_norm),
            freeze_backbones=True,
            in_beam_mask=in_beam_mask,
        ).to(device)
        model.load_state_dict(ck["model"])
        args.size = ck.get("size", args.size)
        results = {}
        for name, specs in (("val", args.val), ("test", args.test)):
            if specs:
                tab, info = evaluate(model, make_loader(specs, args, False), device, args)
                results[name] = tab
                print_table(f"{name}: {' '.join(expand_specs(specs))} (val_loss={info['val_loss']:.4f}, mix_nll={info['val_mix_nll']:.4f})", tab)
        json.dump(results, open(os.path.join(args.out, "results.json"), "w"), indent=2)
        return

    if not args.train:
        raise SystemExit("give --train runs (or --eval-only)")

    train_loader = make_loader(args.train, args, True)
    val_loader = make_loader(args.val, args, False) if args.val else None

    in_beam_mask = None
    if not args.no_beam_mask:
        sample_meta = train_loader.dataset.items[0][3]
        geom = camera_sonar_geometry(args.size[0], args.size[1], sample_meta, flip_azimuth=True)
        in_beam_mask = torch.from_numpy(geom["in_beam_angles"])

    rgb_net, sonar_net, rgb_enc, son_enc = load_pretrained_backbones(args.rgb_ckpt, args.sonar_ckpt, device)
    model = EvidentialMultiModalNet(
        rgb_net, sonar_net,
        gating=args.gating,
        unc_norm=args.unc_norm,
        init_lambda_a=args.init_lambda_a,
        init_lambda_e=args.init_lambda_e,
        learn_lambdas=not args.fix_lambdas,
        freeze_backbones=args.freeze_backbones,
        in_beam_mask=in_beam_mask,
    ).to(device)

    print(f"backbones: frozen={args.freeze_backbones} ({rgb_enc} + {son_enc}) | loss_mode={args.loss_mode} | "
          f"reg_mode={args.reg_mode} (lambda_r={args.lambda_r}) | gating={args.gating} ({args.unc_norm}) | "
          f"l1_weight={args.l1_weight} | beam_mask={not args.no_beam_mask}")
    print(f"train samples: {len(train_loader.dataset)}   val: {len(val_loader.dataset) if val_loader else 0}")

    head_params = list(model.rgb_nig.parameters()) + list(model.sonar_nig.parameters())
    fusion_params = [p for p in model.fusion.parameters() if p.requires_grad]
    param_groups = [{"params": head_params, "lr": args.lr, "weight_decay": 1e-4}]
    if fusion_params:
        param_groups.append({"params": fusion_params, "lr": args.fusion_lr, "weight_decay": 0.0})
    if not args.freeze_backbones:
        bb_params = [p for p in list(model.rgb_net.parameters()) + list(model.sonar_net.parameters()) if p.requires_grad]
        param_groups.append({"params": bb_params, "lr": args.backbone_lr, "weight_decay": 1e-4})

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * len(train_loader)))

    higher_better = (val_loader is not None and args.best_metric == "val_delta1")
    history, best = [], (-float("inf") if higher_better else float("inf"))
    best_epoch = None
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        tr_sums = {
            "loss": 0.0, "mix_nll": 0.0, "aux_nll": 0.0, "reg": 0.0, "l1_mix": 0.0,
            "rgb_nll": 0.0, "son_nll": 0.0, "rgb_reg": 0.0, "son_reg": 0.0,
        }
        n_batches = 0
        for batch in train_loader:
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            valid = batch["valid"] & (batch["depth"] <= args.max_depth)
            if valid.sum() == 0:
                continue
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                fout = model(batch["rgb"], batch["sonar"])
            tgt = torch.log(batch["depth"].clamp(min=0.3))
            loss, stats = compute_multimodal_loss(
                tgt, valid, fout,
                loss_mode=args.loss_mode,
                aux_weight=args.aux_weight,
                reg_mode=args.reg_mode,
                lambda_r=args.lambda_r,
                l1_weight=args.l1_weight,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tr_sums["loss"] += float(loss.item())
            for k in ("mix_nll", "aux_nll", "reg", "l1_mix", "rgb_nll", "son_nll", "rgb_reg", "son_reg"):
                tr_sums[k] += stats[k]
            n_batches += 1

        nb = max(n_batches, 1)
        rec = {
            "epoch": epoch,
            "train_loss": tr_sums["loss"] / nb,
            "train_mix_nll": tr_sums["mix_nll"] / nb,
            "train_rgb_nll": tr_sums["rgb_nll"] / nb,
            "train_son_nll": tr_sums["son_nll"] / nb,
            "train_aux_nll": tr_sums["aux_nll"] / nb,
            "train_reg": tr_sums["reg"] / nb,
            "train_rgb_reg": tr_sums["rgb_reg"] / nb,
            "train_son_reg": tr_sums["son_reg"] / nb,
            "train_l1_mix": tr_sums["l1_mix"] / nb,
            "seconds": time.time() - t0,
        }
        if args.gating == "dirichlet":
            rec["lambda_a"] = float(F.softplus(model.fusion.raw_lambda_a).item())
            rec["lambda_e"] = float(F.softplus(model.fusion.raw_lambda_e).item())
            if model.fusion.unc_norm == "log":
                b = model.fusion.mod_bias.detach().view(-1)
                rec["bias_son_rgb"] = float((b[1] - b[0]).item())

        if val_loader:
            tab, info = evaluate(model, val_loader, device, args)
            rec.update({
                "val_loss": info["val_loss"],
                "val_mix_nll": info["val_mix_nll"],
                "val_rgb_nll": info["val_rgb_nll"],
                "val_son_nll": info["val_son_nll"],
                "val_aux_nll": info["val_aux_nll"],
                "val_reg": info["val_reg"],
                "val_rgb_reg": info["val_rgb_reg"],
                "val_son_reg": info["val_son_reg"],
                "val_l1_mix": info["val_l1_mix"],
                "val_absrel": tab["all valid pixels"]["absrel"],
                "val_rmse_m": tab["all valid pixels"]["rmse_m"],
                "val_delta1": tab["all valid pixels"]["delta1"],
                "ua_rgb": info["ua_rgb"],
                "ua_son": info["ua_son"],
                "ue_rgb": info["ue_rgb"],
                "ue_son": info["ue_son"],
                "w_son_echo": info["w_sonar_echo"],
                "w_son_out": info["w_sonar_out"],
            })
            score = rec[args.best_metric]
            metric_used = args.best_metric
        else:
            score = rec["train_loss"]
            metric_used = "train_loss"

        is_best = (score > best + args.min_delta) if higher_better else (score < best - args.min_delta)
        history.append(rec)
        print_keys = ("epoch", "train_loss", "train_mix_nll", "train_rgb_nll", "train_son_nll", "train_reg",
                      "val_loss", "val_mix_nll", "val_rgb_nll", "val_son_nll", "val_reg",
                      "val_absrel", "val_rmse_m", "val_delta1", "lambda_a", "lambda_e", "w_son_echo", "w_son_out")
        print("  ".join(f"{k} {rec[k]:.4f}" if isinstance(rec[k], float) else f"{k} {rec[k]}"
                        for k in print_keys if k in rec) + ("  *best" if is_best else ""))

        ck = {
            "model": model.state_dict(),
            "rgb_encoder": rgb_enc,
            "sonar_encoder": son_enc,
            "size": list(args.size),
            "max_depth": args.max_depth,
            "epoch": epoch,
            "metric": metric_used,
            "score": float(score),
            "config": vars(args),
        }
        torch.save(ck, os.path.join(args.out, "last.pt"))
        if is_best:
            best = score
            best_epoch = epoch
            no_improve = 0
            torch.save(ck, os.path.join(args.out, "best.pt"))
        else:
            no_improve += 1
        if args.save_every > 0 and epoch % args.save_every == 0:
            torch.save(ck, os.path.join(args.out, f"epoch_{epoch:03d}.pt"))
        json.dump(history, open(os.path.join(args.out, "history.json"), "w"), indent=2)
        save_diagnostic_plots(history, args.out, best_epoch=best_epoch)

        if val_loader is not None and args.patience > 0 and no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch}: {metric_used} did not improve for {args.patience} consecutive epochs.")
            break

    ck = torch.load(os.path.join(args.out, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"\nbest checkpoint from epoch {ck['epoch']} ({ck.get('metric', 'score')}={ck.get('score', float('nan')):.4f})")

    results = {}
    for name, specs in (("val", args.val), ("test", args.test)):
        if specs:
            tab, info = evaluate(model, make_loader(specs, args, False), device, args)
            results[name] = tab
            print_table(
                f"{name}: {' '.join(expand_specs(specs))} "
                f"(val_loss={info['val_loss']:.4f}, mix_nll={info['val_mix_nll']:.4f}, "
                f"w_son_echo={info['w_sonar_echo']:.3f}, w_son_out={info['w_sonar_out']:.3f})",
                tab,
            )
    json.dump(results, open(os.path.join(args.out, "results.json"), "w"), indent=2)
    print(f"\nsaved {args.out}/best.pt, last.pt, history.json, results.json, diagnostics.png, dirichlet_params.png")


if __name__ == "__main__":
    main()
