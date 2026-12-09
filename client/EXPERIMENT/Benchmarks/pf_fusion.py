"""Particle Filter (Sequential Monte Carlo) multi-modal depth fusion benchmark.

Maintains M depth hypotheses (particles) per pixel, propagating them sequentially via
SE(3) pose warping + transition spread + multi-peak proposal injection, and weighting
each particle by:
  1) RGB baseline likelihood around UNetDepth prediction
  2) Direct multi-modal ImagingSonar column likelihood sampled at each particle's
     hypothesized slant range r = d * ray_factor(v, u) inside son_grid (R_b x W)

This naturally resolves multi-return ambiguities (e.g. kelp/fish in front of seabed).

Usage:
    python Benchmarks/pf_fusion.py --train ../../../Data/Training/*/ --val ../../../Data/Validation/*/ --test ../../../Data/Test/*/ --rgb-ckpt baseline_rgb/best.pt --out bench_pf
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusion_common import make_base_parser, run_benchmark, warp_depth_frame


class ParticleDepthFusion(nn.Module):
    """Differentiable per-pixel Particle Filter with direct multi-modal sonar echo likelihood."""

    def __init__(self, n_particles=24, has_sonar_net=False):
        super().__init__()
        self.n_particles = int(n_particles)
        self.has_sonar_net = has_sonar_net

        # Proposal spread & temporal weighting
        self.log_sigma_rgb = nn.Parameter(torch.tensor(-1.4))
        self.log_sigma_prop = nn.Parameter(torch.tensor(-1.5))
        self.lambda_rgb = nn.Parameter(torch.tensor(1.5))
        self.lambda_son = nn.Parameter(torch.tensor(2.0))
        self.lambda_temp = nn.Parameter(torch.tensor(0.8))
        self.echo_baseline = nn.Parameter(torch.tensor(0.05))
        self.a_rgb = nn.Parameter(torch.tensor(1.0))
        self.b_rgb = nn.Parameter(torch.tensor(0.0))

        # Fixed stratified offsets in [-1, 1] for deterministic differentiable sampling
        offsets = torch.linspace(-1.6, 1.6, self.n_particles)
        self.register_buffer("offsets", offsets.view(self.n_particles, 1, 1))
        if has_sonar_net:
            self.lambda_son_net = nn.Parameter(torch.tensor(0.5))

    def _sample_sonar_likelihood(self, cand_d, ray_factor, in_ang, son_grid, r_min, r_max):
        """Evaluate continuous acoustic echo intensity at each particle's slant range (M, H, W)."""
        M, H, W = cand_d.shape
        r_part = cand_d * ray_factor.unsqueeze(0)                              # (M, H, W)
        in_r = (r_part >= r_min) & (r_part <= r_max) & in_ang.unsqueeze(0)

        # Normalize (u, r) to [-1, 1] for grid_sample on (1, 1, R_b, W)
        y_norm = 2.0 * ((r_part - r_min) / max(r_max - r_min, 1e-3)) - 1.0
        u_coords = torch.linspace(-1.0, 1.0, W, device=cand_d.device, dtype=torch.float32)
        x_norm = u_coords.view(1, 1, W).expand(M, H, W)

        grid = torch.stack([x_norm, y_norm.clamp(-1.0, 1.0)], dim=-1)          # (M, H, W, 2)
        grid_flat = grid.reshape(1, M * H, W, 2)
        sampled = F.grid_sample(son_grid[None, None], grid_flat, mode="bilinear",
                                padding_mode="zeros", align_corners=True)
        echo = sampled.view(M, H, W)
        return torch.where(in_r, echo, torch.zeros_like(echo))

    def forward_sequence(self, seq, device, t0=0, t1=None, state=None, rgb_log_seq=None, son_log_seq=None):
        n_frames, H, W = seq["grad"].shape
        t1 = n_frames if t1 is None else min(n_frames, t1)
        preds = []
        ray_factor = seq["ray_factor"].to(device=device, dtype=torch.float32)
        in_ang = seq["in_ang"].to(device=device)
        r_min, r_max = seq["r_min"], seq["r_max"]

        sig_rgb = torch.exp(self.log_sigma_rgb)
        sig_prop = torch.exp(self.log_sigma_prop)
        w_rgb = F.softplus(self.lambda_rgb)
        w_son = F.softplus(self.lambda_son)
        w_tmp = F.softplus(self.lambda_temp)
        echo_base = torch.sigmoid(self.echo_baseline) * 0.25

        d_prev = state[0] if state is not None else None
        m_rgb = self.n_particles // 2
        m_prop = self.n_particles - m_rgb

        for t in range(t0, t1):

            rgb_log = rgb_log_seq[t - t0] if rgb_log_seq is not None else seq["rgb_log"][t].to(device=device, dtype=torch.float32)
            x_rgb = self.a_rgb * rgb_log + self.b_rgb
            son_grid = seq["son_grid"][t].to(device=device, dtype=torch.float32)

            # ---- 1. Particle Proposal (RGB cloud + Motion-warped / wide exploration cloud) ----
            cand_rgb = x_rgb.unsqueeze(0) + sig_rgb * self.offsets[:m_rgb]     # (m_rgb, H, W)
            if d_prev is None:
                cand_prop = x_rgb.unsqueeze(0) + (2.0 * sig_prop) * self.offsets[m_rgb:]
                has_temp = False
                x_warp = x_rgb
                valid_w = torch.zeros((H, W), dtype=torch.bool, device=device)
            else:
                T_rel = seq["T_rel"][t].to(device=device, dtype=torch.float32)
                d_warp, valid_w, _ = warp_depth_frame(d_prev, T_rel, seq["fov_deg"])
                x_warp = torch.log(d_warp.clamp(min=0.3))
                center_p = torch.where(valid_w, x_warp, x_rgb)
                cand_prop = center_p.unsqueeze(0) + sig_prop * torch.linspace(-1.8, 1.8, m_prop, device=device).view(m_prop, 1, 1)
                has_temp = True

            particles_log = torch.cat([cand_rgb, cand_prop], dim=0).clamp(-3.0, 4.8)  # (M, H, W)
            particles_d = torch.exp(particles_log)

            # ---- 2. Multi-Modal Particle Importance Weighting ----
            log_w = -w_rgb * torch.abs(particles_log - x_rgb.unsqueeze(0))

            echo = self._sample_sonar_likelihood(particles_d, ray_factor, in_ang, son_grid, r_min, r_max)
            # Only boost particles inside beam where sonar actually sees returns above noise floor
            beam_has_echo = (son_grid.max(dim=0).values > 0.08)[None, :].expand(H, W) & in_ang
            son_score = torch.where(beam_has_echo.unsqueeze(0), echo - echo_base, torch.zeros_like(echo))
            log_w = log_w + w_son * son_score

            if has_temp:
                temp_pen = torch.where(valid_w.unsqueeze(0), torch.abs(particles_log - x_warp.unsqueeze(0)), torch.zeros_like(log_w))
                log_w = log_w - w_tmp * temp_pen

            if self.has_sonar_net and (son_log_seq is not None or seq["son_net_log"] is not None):
                x_sn = son_log_seq[t - t0] if son_log_seq is not None else seq["son_net_log"][t].to(device=device, dtype=torch.float32)
                log_w = log_w - F.softplus(self.lambda_son_net) * torch.abs(particles_log - x_sn.unsqueeze(0))

            # ---- 3. Soft Resampling / Posterior MMSE Estimate ----
            weights = torch.softmax(log_w, dim=0)                              # (M, H, W)
            x_est = torch.sum(weights * particles_log, dim=0)
            d_est = torch.exp(x_est.clamp(-3.0, 4.8))

            preds.append(d_est)
            d_prev = d_est

        return torch.stack(preds, dim=0), (d_prev,)


def main():
    ap = make_base_parser("Particle Filter RGB+Sonar depth fusion", "bench_pf")
    ap.add_argument("--n-particles", type=int, default=24, help="depth particles per pixel (default: 24)")
    args = ap.parse_args()
    run_benchmark(args, lambda has_sonar_net: ParticleDepthFusion(n_particles=args.n_particles, has_sonar_net=has_sonar_net), "pf")


if __name__ == "__main__":
    main()
