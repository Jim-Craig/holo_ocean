"""MoNIG (Mixture of Normal-Inverse-Gamma) multi-modal depth fusion benchmark (Ma et al., NeurIPS 2021).

Implements the exact closed-form NIG summation operator (NIG_rgb (+) NIG_son) from:
  "Trustworthy Multimodal Regression with Mixture of Normal-Inverse Gamma Distributions"

Usage (from EXPERIMENT/ in caves_venv):
  python Benchmarks/monig_fusion.py \
    --train ../../../Data/Training/*/ --val ../../../Data/Validation/*/ --test ../../../Data/Test/*/ \
    --rgb-ckpt baseline_rgb/best.pt --sonar-ckpt baseline_sonar/best.pt \
    --out bench_monig
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP_ROOT = os.path.dirname(_HERE)
_MM_DIR = os.path.join(_EXP_ROOT, "training", "multi-modal fusion")
for _p in (_HERE, _MM_DIR, os.path.join(_EXP_ROOT, "training"), os.path.join(_EXP_ROOT, "inspection"),
           os.path.join(_EXP_ROOT, "recording")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Alignment import camera_sonar_geometry
from evidential_nig import compute_nig_uncertainties, nig_nll_loss, nig_reg_loss
from train_baseline import Meter, print_table, update_regions
from train_evidential_fusion import (
    EvidentialMultiModalNet,
    expand_specs,
    load_pretrained_backbones,
    make_loader,
)


class MoNIGFusion(nn.Module):
    """Exact closed-form NIG summation (Ma et al., NeurIPS 2021) for M=2 modalities."""

    def __init__(self, eps=1e-4):
        super().__init__()
        self.eps = float(eps)

    def forward(self, params_list, feats_list=None, in_beam_mask=None):
        g1, n1, a1, b1 = [t.float() for t in params_list[0]]
        g2, n2, a2, b2 = [t.float() for t in params_list[1]]

        n1 = n1.clamp(min=self.eps)
        n2 = n2.clamp(min=self.eps)
        a1 = a1.clamp(min=1.0 + self.eps)
        a2 = a2.clamp(min=1.0 + self.eps)
        b1 = b1.clamp(min=self.eps)
        b2 = b2.clamp(min=self.eps)

        # NIG_1 (+) NIG_2 closed-form parameter pooling
        nu_sum = n1 + n2
        gamma_sum = (n1 * g1 + n2 * g2) / nu_sum
        alpha_sum = a1 + a2 + 0.5
        conflict = 0.5 * (n1 * n2 / nu_sum) * (g1 - g2) ** 2
        beta_sum = b1 + b2 + conflict

        w_rgb = n1 / nu_sum
        w_son = n2 / nu_sum

        if in_beam_mask is not None:
            bm = in_beam_mask.to(device=g1.device, dtype=torch.bool)
            if bm.ndim == 2:
                bm = bm.unsqueeze(0).expand_as(g1)
            gamma_mix = torch.where(bm, gamma_sum, g1)
            nu_mix = torch.where(bm, nu_sum, n1)
            alpha_mix = torch.where(bm, alpha_sum, a1)
            beta_mix = torch.where(bm, beta_sum, b1)
            w_rgb = torch.where(bm, w_rgb, torch.ones_like(w_rgb))
            w_son = torch.where(bm, w_son, torch.zeros_like(w_son))
            conflict = torch.where(bm, conflict, torch.zeros_like(conflict))
        else:
            gamma_mix, nu_mix, alpha_mix, beta_mix = gamma_sum, nu_sum, alpha_sum, beta_sum

        ua_1, ue_1 = compute_nig_uncertainties(n1, a1, b1)
        ua_2, ue_2 = compute_nig_uncertainties(n2, a2, b2)
        ua_mix, ue_mix = compute_nig_uncertainties(nu_mix, alpha_mix, beta_mix)

        return {
            "gamma_mix": gamma_mix,
            "nu_mix": nu_mix,
            "alpha_mix": alpha_mix,
            "beta_mix": beta_mix,
            "conflict": conflict,
            "weights": torch.stack([w_rgb, w_son], dim=1),
            "ua": torch.stack([ua_1, ua_2], dim=1),
            "ue": torch.stack([ue_1, ue_2], dim=1),
            "ua_mix": ua_mix,
            "ue_mix": ue_mix,
            "gammas": torch.stack([g1, g2], dim=1),
            "nus": torch.stack([n1, n2], dim=1),
            "alphas": torch.stack([a1, a2], dim=1),
            "betas": torch.stack([b1, b2], dim=1),
        }


class MoNIGMultiModalNet(EvidentialMultiModalNet):
    """Dual-backbone RGB + Sonar extractors with NIG heads & MoNIG summation fusion."""

    def __init__(self, rgb_net, sonar_net, freeze_backbones=False, in_beam_mask=None):
        super().__init__(
            rgb_net,
            sonar_net,
            gating="dirichlet",
            learn_lambdas=False,
            freeze_backbones=freeze_backbones,
            in_beam_mask=in_beam_mask,
        )
        # Replace Dirichlet fusion module with parameter-free MoNIG summation
        self.fusion = MoNIGFusion()


def compute_monig_loss(y, valid, fout, aux_weight=1.0, reg_mode="all", lambda_r=0.01, l1_weight=0.0):
    """Compute Ma et al. (2021) MoNIG loss: fused NIG loss + auxiliary per-modality NIG losses."""
    y = y.float()
    gammas = fout["gammas"]
    nus = fout["nus"]
    alphas = fout["alphas"]
    betas = fout["betas"]

    mix_nll_map = nig_nll_loss(y, fout["gamma_mix"], fout["nu_mix"], fout["alpha_mix"], fout["beta_mix"])
    mix_reg_map = nig_reg_loss(y, fout["gamma_mix"], fout["nu_mix"], fout["alpha_mix"])
    rgb_nll_map = nig_nll_loss(y, gammas[:, 0], nus[:, 0], alphas[:, 0], betas[:, 0])
    son_nll_map = nig_nll_loss(y, gammas[:, 1], nus[:, 1], alphas[:, 1], betas[:, 1])
    rgb_reg_map = nig_reg_loss(y, gammas[:, 0], nus[:, 0], alphas[:, 0])
    son_reg_map = nig_reg_loss(y, gammas[:, 1], nus[:, 1], alphas[:, 1])

    mix_nll = mix_nll_map[valid].mean()
    mix_reg = mix_reg_map[valid].mean()
    rgb_nll = rgb_nll_map[valid].mean()
    son_nll = son_nll_map[valid].mean()
    rgb_reg = rgb_reg_map[valid].mean()
    son_reg = son_reg_map[valid].mean()

    total = mix_nll
    aux_nll = rgb_nll + son_nll
    if aux_weight > 0.0:
        total = total + float(aux_weight) * aux_nll

    if reg_mode == "all" and lambda_r > 0.0:
        reg_term = mix_reg + (float(aux_weight) * (rgb_reg + son_reg) if aux_weight > 0.0 else 0.0)
        total = total + float(lambda_r) * reg_term
        reg_val = float(reg_term.item())
    elif reg_mode == "mix_only" and lambda_r > 0.0:
        total = total + float(lambda_r) * mix_reg
        reg_val = float(mix_reg.item())
    elif reg_mode == "none" or lambda_r <= 0.0:
        reg_val = 0.0
    else:
        raise ValueError(f"Unknown reg_mode: {reg_mode}")

    l1_val = 0.0
    if l1_weight > 0.0:
        l1_term = torch.abs(y - fout["gamma_mix"].float())[valid].mean()
        total = total + float(l1_weight) * l1_term
        l1_val = float(l1_term.item())

    conflict_val = float(fout["conflict"][valid].mean().item())
    return total, {
        "mix_nll": float(mix_nll.item()),
        "aux_nll": float(aux_nll.item()) if aux_weight > 0.0 else 0.0,
        "reg": reg_val,
        "mix_reg": float(mix_reg.item()),
        "rgb_nll": float(rgb_nll.item()),
        "son_nll": float(son_nll.item()),
        "rgb_reg": float(rgb_reg.item()),
        "son_reg": float(son_reg.item()),
        "l1_mix": l1_val,
        "conflict": conflict_val,
    }


@torch.no_grad()
def evaluate(model, loader, device, args):
    model.eval()
    meter = Meter()
    keys = ("mix_nll", "aux_nll", "reg", "mix_reg", "rgb_nll", "son_nll", "rgb_reg", "son_reg", "l1_mix", "conflict")
    sums = {k: 0.0 for k in ("loss",) + keys + ("ua_rgb", "ua_son", "ua_mix", "ue_rgb", "ue_son", "ue_mix",
                                               "nu_rgb", "nu_son", "nu_mix", "w_son_echo", "w_son_out")}
    n_batches, n_echo, n_out = 0, 0, 0

    for batch in loader:
        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            fout = model(batch["rgb"], batch["sonar"])

        valid = batch["valid"] & (batch["depth"] <= args.max_depth)
        if valid.any():
            tgt = torch.log(batch["depth"].clamp(min=0.3))
            loss, stats = compute_monig_loss(
                tgt, valid, fout,
                aux_weight=args.aux_weight,
                reg_mode=args.reg_mode,
                lambda_r=args.lambda_r,
                l1_weight=args.l1_weight,
            )
            sums["loss"] += float(loss.item())
            for k in keys:
                sums[k] += stats[k]
            sums["ua_rgb"] += float(fout["ua"][:, 0][valid].mean().item())
            sums["ua_son"] += float(fout["ua"][:, 1][valid].mean().item())
            sums["ua_mix"] += float(fout["ua_mix"][valid].mean().item())
            sums["ue_rgb"] += float(fout["ue"][:, 0][valid].mean().item())
            sums["ue_son"] += float(fout["ue"][:, 1][valid].mean().item())
            sums["ue_mix"] += float(fout["ue_mix"][valid].mean().item())
            sums["nu_rgb"] += float(fout["nus"][:, 0][valid].mean().item())
            sums["nu_son"] += float(fout["nus"][:, 1][valid].mean().item())
            sums["nu_mix"] += float(fout["nu_mix"][valid].mean().item())
            n_batches += 1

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
    out = {f"val_{k}": sums[k] / n_b for k in ("loss",) + keys}
    for k in ("ua_rgb", "ua_son", "ua_mix", "ue_rgb", "ue_son", "ue_mix", "nu_rgb", "nu_son", "nu_mix"):
        out[k] = sums[k] / n_b
    out["w_sonar_echo"] = sums["w_son_echo"] / max(n_echo, 1)
    out["w_sonar_out"] = sums["w_son_out"] / max(n_out, 1)
    return meter.table(), out


def save_monig_plots(history, out_dir, best_epoch=None):
    """Save loss curves (diagnostics.png) and MoNIG parameter/uncertainty plots (monig_params.png)."""
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]

    def _plot(ax, key, label, **kw):
        pts = [(h["epoch"], h[key]) for h in history if h.get(key) is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], label=label, **kw)

    def _legend(ax):
        h, l = ax.get_legend_handles_labels()
        if h:
            ax.legend(fontsize=8)

    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    _plot(axs[0, 0], "train_loss", "train_loss", lw=2)
    _plot(axs[0, 0], "val_loss", "val_loss", lw=2)
    _plot(axs[0, 0], "train_mix_nll", "train_mix_nll", ls="--")
    _plot(axs[0, 0], "val_mix_nll", "val_mix_nll", ls="--")
    axs[0, 0].set_title("MoNIG Total & Fused Mixture NLL")
    axs[0, 0].set_xlabel("Epoch"); axs[0, 0].set_ylabel("Loss")
    axs[0, 0].grid(True, alpha=0.3); _legend(axs[0, 0])

    _plot(axs[0, 1], "train_rgb_nll", "train_rgb_nll", lw=2)
    _plot(axs[0, 1], "val_rgb_nll", "val_rgb_nll", lw=2)
    _plot(axs[0, 1], "train_son_nll", "train_son_nll", ls="--", lw=2)
    _plot(axs[0, 1], "val_son_nll", "val_son_nll", ls="--", lw=2)
    axs[0, 1].set_title("Individual Modality NLLs (RGB vs Sonar)")
    axs[0, 1].set_xlabel("Epoch"); axs[0, 1].set_ylabel("NLL")
    axs[0, 1].grid(True, alpha=0.3); _legend(axs[0, 1])

    _plot(axs[1, 0], "train_reg", "train_reg", lw=2)
    _plot(axs[1, 0], "val_reg", "val_reg", lw=2)
    _plot(axs[1, 0], "train_conflict", "train_conflict", ls=":")
    _plot(axs[1, 0], "val_conflict", "val_conflict", ls=":")
    _plot(axs[1, 0], "train_l1_mix", "train_l1_mix", ls="--")
    _plot(axs[1, 0], "val_l1_mix", "val_l1_mix", ls="--")
    axs[1, 0].set_title("Evidence Regularization, Conflict Penalty & L1")
    axs[1, 0].set_xlabel("Epoch"); axs[1, 0].set_ylabel("Value")
    axs[1, 0].grid(True, alpha=0.3); _legend(axs[1, 0])

    _plot(axs[1, 1], "val_absrel", "val_absrel (lower better)", color="tab:red", lw=2)
    _plot(axs[1, 1], "val_delta1", "val_delta1 (higher better)", color="tab:green", lw=2)
    if best_epoch is not None:
        axs[1, 1].axvline(best_epoch, color="k", ls=":", lw=1.2, label=f"best epoch ({best_epoch})")
    axs[1, 1].set_title("Validation Depth Metrics")
    axs[1, 1].set_xlabel("Epoch"); axs[1, 1].set_ylabel("Metric")
    axs[1, 1].grid(True, alpha=0.3)
    ax_r = axs[1, 1].twinx()
    _plot(ax_r, "val_rmse_m", "val_rmse (m)", color="tab:blue", ls="--", lw=1.6)
    ax_r.set_ylabel("RMSE (m)", color="tab:blue")
    h1, l1 = axs[1, 1].get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    if h1 or h2:
        axs[1, 1].legend(h1 + h2, l1 + l2, fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "diagnostics.png"), dpi=130)
    plt.close(fig)

    fig2, axs2 = plt.subplots(2, 2, figsize=(13, 9))
    _plot(axs2[0, 0], "nu_rgb", "nu_rgb (RGB confidence)", lw=2)
    _plot(axs2[0, 0], "nu_son", "nu_son (Sonar confidence)", lw=2)
    _plot(axs2[0, 0], "nu_mix", "nu_mix (Fused)", ls="--", lw=2)
    axs2[0, 0].set_title("MoNIG Mean Confidence Parameter (nu)")
    axs2[0, 0].set_xlabel("Epoch"); axs2[0, 0].set_ylabel("Mean nu")
    axs2[0, 0].grid(True, alpha=0.3); _legend(axs2[0, 0])

    _plot(axs2[0, 1], "ua_rgb", "U_a (RGB)", lw=2)
    _plot(axs2[0, 1], "ua_son", "U_a (Sonar)", lw=2)
    _plot(axs2[0, 1], "ua_mix", "U_a (Fused MoNIG)", ls="--", lw=2)
    axs2[0, 1].set_title("Mean Aleatoric Uncertainty (Validation)")
    axs2[0, 1].set_xlabel("Epoch"); axs2[0, 1].set_ylabel("beta / (alpha - 1)")
    axs2[0, 1].grid(True, alpha=0.3); _legend(axs2[0, 1])

    _plot(axs2[1, 0], "ue_rgb", "U_e (RGB)", lw=2)
    _plot(axs2[1, 0], "ue_son", "U_e (Sonar)", lw=2)
    _plot(axs2[1, 0], "ue_mix", "U_e (Fused MoNIG)", ls="--", lw=2)
    axs2[1, 0].set_title("Mean Epistemic Uncertainty (Validation)")
    axs2[1, 0].set_xlabel("Epoch"); axs2[1, 0].set_ylabel("beta / (nu * (alpha - 1))")
    axs2[1, 0].grid(True, alpha=0.3); _legend(axs2[1, 0])

    _plot(axs2[1, 1], "w_son_echo", "w_sonar = nu_son/(nu_rgb+nu_son) in beam", color="tab:orange", lw=2)
    _plot(axs2[1, 1], "w_son_out", "w_sonar outside beam", color="tab:red", ls="--", lw=2)
    if any("w_son_echo" in h for h in history):
        axs2[1, 1].plot(epochs, [1.0 - h["w_son_echo"] for h in history if "w_son_echo" in h],
                        color="tab:blue", lw=1.6, alpha=0.8, label="w_rgb in beam (echo)")
    if best_epoch is not None:
        axs2[1, 1].axvline(best_epoch, color="k", ls=":", lw=1.2, label=f"best epoch ({best_epoch})")
    axs2[1, 1].set_title("Effective MoNIG Precision Weights nu_j / sum(nu)")
    axs2[1, 1].set_xlabel("Epoch"); axs2[1, 1].set_ylabel("Weight [0, 1]")
    axs2[1, 1].set_ylim(-0.02, 1.02)
    axs2[1, 1].grid(True, alpha=0.3); _legend(axs2[1, 1])

    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, "monig_params.png"), dpi=130)
    plt.close(fig2)


def parse():
    ap = argparse.ArgumentParser(description="Train & evaluate MoNIG Multi-Modal Fusion (Ma et al., NeurIPS 2021)")
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--eval-only", default=None, help="saved MoNIG checkpoint (.pt) to evaluate")
    ap.add_argument("--plot-only", default=None, help="existing history.json path to regenerate plots")
    ap.add_argument("--rgb-ckpt", default="baseline_rgb/best.pt", help="pretrained RGB UNetDepth checkpoint")
    ap.add_argument("--sonar-ckpt", default="baseline_sonar/best.pt", help="pretrained SonarUNetDepth checkpoint")
    ap.add_argument("--out", default="bench_monig")

    ap.add_argument("--freeze-backbones", action="store_true", help="Freeze pretrained RGB & Sonar encoders/decoders")
    ap.add_argument("--aux-weight", type=float, default=1.0,
                    help="Weight on RGB + Sonar individual NIG losses (Ma et al. 2021 default: 1.0)")
    ap.add_argument("--reg-mode", default="all", choices=["all", "mix_only", "none"],
                    help="Evidence regularizer mode: all (fused + modalities), mix_only, or none")
    ap.add_argument("--lambda-r", type=float, default=0.01, help="Evidence regularization weight (default: 0.01)")
    ap.add_argument("--l1-weight", type=float, default=0.0, help="Optional direct L1 log-depth weight (default: 0.0)")
    ap.add_argument("--no-beam-mask", action="store_true",
                    help="Disable physical 40-deg sonar beam mask outside the sonar wedge")

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4, help="Learning rate for NIG heads")
    ap.add_argument("--backbone-lr", type=float, default=3e-5, help="Learning rate for unfrozen backbones")
    ap.add_argument("--size", type=int, nargs=2, default=[240, 320], metavar=("H", "W"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--thr", type=float, default=0.02)
    ap.add_argument("--tol", type=int, default=2)
    ap.add_argument("--max-depth", type=float, default=40.0)
    ap.add_argument("--max-per-run", type=int, default=None)
    ap.add_argument("--best-metric", default="val_absrel",
                    choices=["val_loss", "val_mix_nll", "val_absrel", "val_rmse_m", "val_delta1"])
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
        save_monig_plots(hist, out_dir)
        print(f"saved {out_dir}/diagnostics.png and monig_params.png")
        return

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location=device, weights_only=False)
        cfg = ck.get("config", {})
        rgb_net, sonar_net, _, _ = load_pretrained_backbones(
            cfg.get("rgb_ckpt", args.rgb_ckpt), cfg.get("sonar_ckpt", args.sonar_ckpt), device
        )
        in_beam_mask = ck["model"].get("in_beam_mask")
        model = MoNIGMultiModalNet(
            rgb_net, sonar_net, freeze_backbones=True, in_beam_mask=in_beam_mask,
        ).to(device)
        model.load_state_dict(ck["model"])
        for name, specs in (("val", args.val), ("test", args.test)):
            if specs:
                tab, info = evaluate(model, make_loader(specs, args, False), device, args)
                print_table(
                    f"{name}: {' '.join(expand_specs(specs))} "
                    f"(val_loss={info['val_loss']:.4f}, mix_nll={info['val_mix_nll']:.4f}, "
                    f"w_son_echo={info['w_sonar_echo']:.3f}, w_son_out={info['w_sonar_out']:.3f})",
                    tab,
                )
        return

    if not args.train:
        raise SystemExit("Pass --train <run_dirs...> or --eval-only <ckpt.pt> or --plot-only <history.json>")

    train_loader = make_loader(args.train, args, True)
    val_loader = make_loader(args.val, args, False) if args.val else None

    rgb_net, sonar_net, rgb_enc, son_enc = load_pretrained_backbones(args.rgb_ckpt, args.sonar_ckpt, device)

    in_beam_mask = None
    if not args.no_beam_mask:
        first_run = expand_specs(args.train)[0].split("@", 1)[0]
        meta = json.load(open(os.path.join(first_run, "meta.json")))
        geom = camera_sonar_geometry(args.size[0], args.size[1], meta, flip_azimuth=True)
        in_beam_mask = torch.from_numpy(geom["in_beam_angles"])

    model = MoNIGMultiModalNet(
        rgb_net, sonar_net, freeze_backbones=args.freeze_backbones, in_beam_mask=in_beam_mask,
    ).to(device)

    print(f"MoNIG backbones: frozen={args.freeze_backbones} ({rgb_enc} + {son_enc}) | "
          f"aux_weight={args.aux_weight} | reg_mode={args.reg_mode} (lambda_r={args.lambda_r}) | "
          f"l1_weight={args.l1_weight} | beam_mask={not args.no_beam_mask}")
    print(f"train samples: {len(train_loader.dataset)}   val: {len(val_loader.dataset) if val_loader else 0}")

    head_params = list(model.rgb_nig.parameters()) + list(model.sonar_nig.parameters())
    param_groups = [{"params": head_params, "lr": args.lr, "weight_decay": 1e-4}]
    if not args.freeze_backbones:
        bb_params = [p for p in list(model.rgb_net.parameters()) + list(model.sonar_net.parameters()) if p.requires_grad]
        param_groups.append({"params": bb_params, "lr": args.backbone_lr, "weight_decay": 1e-4})

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * len(train_loader)))

    higher_better = (val_loader is not None and args.best_metric == "val_delta1")
    history, best = [], (-float("inf") if higher_better else float("inf"))
    best_epoch, no_improve = None, 0
    track_keys = ("mix_nll", "aux_nll", "reg", "mix_reg", "rgb_nll", "son_nll", "rgb_reg", "son_reg",
                  "l1_mix", "conflict")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        tr_sums = {k: 0.0 for k in ("loss",) + track_keys}
        n_batches = 0

        for batch in train_loader:
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            valid = batch["valid"] & (batch["depth"] <= args.max_depth)
            if valid.sum() == 0:
                continue
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                fout = model(batch["rgb"], batch["sonar"])
            tgt = torch.log(batch["depth"].clamp(min=0.3))
            loss, stats = compute_monig_loss(
                tgt, valid, fout,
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
            for k in track_keys:
                tr_sums[k] += stats[k]
            n_batches += 1

        nb = max(n_batches, 1)
        rec = {"epoch": epoch, "train_loss": tr_sums["loss"] / nb, "seconds": time.time() - t0}
        for k in track_keys:
            rec[f"train_{k}"] = tr_sums[k] / nb

        if val_loader:
            tab, info = evaluate(model, val_loader, device, args)
            rec.update({
                **{k: info[k] for k in info if k.startswith("val_") or k in
                   ("ua_rgb", "ua_son", "ua_mix", "ue_rgb", "ue_son", "ue_mix", "nu_rgb", "nu_son", "nu_mix")},
                "val_absrel": tab["all valid pixels"]["absrel"],
                "val_rmse_m": tab["all valid pixels"]["rmse_m"],
                "val_delta1": tab["all valid pixels"]["delta1"],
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
        print_keys = ("epoch", "train_loss", "train_mix_nll", "train_rgb_nll", "train_son_nll", "train_conflict",
                      "val_loss", "val_mix_nll", "val_absrel", "val_rmse_m", "val_delta1", "w_son_echo", "w_son_out")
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
        save_monig_plots(history, args.out, best_epoch=best_epoch)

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
    print(f"\nsaved {args.out}/best.pt, last.pt, history.json, results.json, diagnostics.png, monig_params.png")


if __name__ == "__main__":
    main()
