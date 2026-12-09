"""Linear Kalman Filter (KF) multi-modal depth fusion benchmark.

Sequentially predicts depth & variance from frame t-1 via 3D camera motion (PoseSensor),
then performs two linear Kalman measurement updates:
  1) RGB baseline log-depth prediction (baseline_rgb/best.pt)
  2) Azimuth-aligned ImagingSonar range-derived depth (and optional sonar_ckpt)

Noise covariances (Q, R_rgb, R_son) and linear sensor calibrations are trained on --train,
selected on --val, and evaluated on --test with the exact same region metrics.

Usage:
    python Benchmarks/kf_fusion.py --train ../../../Data/Training/*/ --val ../../../Data/Validation/*/ --test ../../../Data/Test/*/ --rgb-ckpt baseline_rgb/best.pt --out bench_kf
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusion_common import build_sonar_depth_prior, make_base_parser, run_benchmark, warp_depth_frame


class KalmanDepthFusion(nn.Module):
    """Differentiable per-pixel Linear Kalman Filter in log-depth space."""

    def __init__(self, has_sonar_net=False):
        super().__init__()
        self.has_sonar_net = has_sonar_net
        # Process noise parameters (in log-depth variance units)
        self.log_q0 = nn.Parameter(torch.tensor(-4.0))
        self.log_q_motion = nn.Parameter(torch.tensor(-2.5))
        self.log_p_init = nn.Parameter(torch.tensor(-1.5))

        # Measurement noise variances
        self.log_r_rgb = nn.Parameter(torch.tensor(-3.2))
        self.log_r_son = nn.Parameter(torch.tensor(-3.6))

        # Linear sensor calibrations & sonar blend
        self.a_rgb = nn.Parameter(torch.tensor(1.0))
        self.b_rgb = nn.Parameter(torch.tensor(0.0))
        self.a_son = nn.Parameter(torch.tensor(1.0))
        self.b_son = nn.Parameter(torch.tensor(0.0))
        self.w_peak_vs_first = nn.Parameter(torch.tensor(1.0))
        self.echo_gate = nn.Parameter(torch.tensor(0.08))
        if has_sonar_net:
            self.log_r_son_net = nn.Parameter(torch.tensor(-2.4))

    def forward_sequence(self, seq, device, t0=0, t1=None, state=None, rgb_log_seq=None, son_log_seq=None):
        n_frames, H, W = seq["grad"].shape
        t1 = n_frames if t1 is None else min(n_frames, t1)
        preds = []

        q0 = torch.exp(self.log_q0)
        q_mot = torch.exp(self.log_q_motion)
        p_init = torch.exp(self.log_p_init)
        r_rgb = torch.exp(self.log_r_rgb)
        r_son_base = torch.exp(self.log_r_son)
        alpha_pf = torch.sigmoid(self.w_peak_vs_first)
        gate_thr = F.softplus(self.echo_gate)

        x_prev, P_prev = state if state is not None else (None, None)

        for t in range(t0, t1):

            rgb_log = rgb_log_seq[t - t0] if rgb_log_seq is not None else seq["rgb_log"][t].to(device=device, dtype=torch.float32)
            z_rgb = self.a_rgb * rgb_log + self.b_rgb

            # ---- 1. Kalman Predict ----
            if x_prev is None:
                x_pred = z_rgb
                P_pred = p_init.expand(H, W).clone()
            else:
                T_rel = seq["T_rel"][t].to(device=device, dtype=torch.float32)
                d_prev = torch.exp(x_prev.clamp(-3.0, 4.5))
                d_warp, valid_w, step_m = warp_depth_frame(d_prev, T_rel, seq["fov_deg"])
                P_warp, _, _ = warp_depth_frame(P_prev, T_rel, seq["fov_deg"])

                x_warp = torch.log(d_warp.clamp(min=0.3))
                x_pred = torch.where(valid_w, x_warp, z_rgb)
                P_step = P_warp + q0 + q_mot * step_m
                P_pred = torch.where(valid_w, P_step, p_init)

            # ---- 2. Kalman Update (RGB observation) ----
            k_rgb = P_pred / (P_pred + r_rgb)
            x_est = x_pred + k_rgb * (z_rgb - x_pred)
            P_est = (1.0 - k_rgb) * P_pred

            # ---- 3. Kalman Update (Aligned Sonar echo observation) ----
            d_peak, d_first, conf, has_echo, _, _, _ = build_sonar_depth_prior(seq, t, device)
            z_son_raw = alpha_pf * torch.log(d_peak.clamp(min=0.3)) + (1.0 - alpha_pf) * torch.log(d_first.clamp(min=0.3))
            z_son = self.a_son * z_son_raw + self.b_son

            # Soft echo gate: low confidence -> huge R_son (effectively skips update cleanly)
            gate = torch.sigmoid(15.0 * (conf - gate_thr)) * has_echo.float()
            r_son_px = r_son_base / (gate.clamp(min=1e-4) ** 2)
            k_son = P_est / (P_est + r_son_px)
            x_est = x_est + k_son * (z_son - x_est)
            P_est = (1.0 - k_son) * P_est

            if self.has_sonar_net and (son_log_seq is not None or seq["son_net_log"] is not None):
                z_snet = son_log_seq[t - t0] if son_log_seq is not None else seq["son_net_log"][t].to(device=device, dtype=torch.float32)
                r_sn = torch.exp(self.log_r_son_net)
                k_sn = P_est / (P_est + r_sn)
                x_est = x_est + k_sn * (z_snet - x_est)
                P_est = (1.0 - k_sn) * P_est

            preds.append(torch.exp(x_est.clamp(-3.0, 4.8)))
            x_prev, P_prev = x_est, P_est

        return torch.stack(preds, dim=0), (x_prev, P_prev)


def main():
    ap = make_base_parser("Linear Kalman Filter RGB+Sonar depth fusion", "bench_kf")
    args = ap.parse_args()
    run_benchmark(args, lambda has_sonar_net: KalmanDepthFusion(has_sonar_net=has_sonar_net), "kf")


if __name__ == "__main__":
    main()
