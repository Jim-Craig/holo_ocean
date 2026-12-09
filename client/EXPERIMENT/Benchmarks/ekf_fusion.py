"""Extended Kalman Filter (EKF) multi-modal depth fusion benchmark.

Models per-pixel log-depth x_t = log(d_t) with:
  1) Nonlinear SE(3) perspective Jacobian covariance propagation:
         F_t = d_prev / d_warp,   P_{t|t-1} = F_t^2 * P_warp + Q(motion)
  2) Heteroscedastic RGB observation covariance conditioned on image gradient & depth
  3) Nonlinear Euclidean slant-range sonar observation h(x) = exp(x) * ray_factor(v, u),
     analytical Jacobian H = h(x), and soft Mahalanobis innovation gating to reject
     out-of-elevation echoes (e.g. seabed returns behind foreground pier columns).

Usage:
    python Benchmarks/ekf_fusion.py --train ../../../Data/Training/*/ --val ../../../Data/Validation/*/ --test ../../../Data/Test/*/ --rgb-ckpt baseline_rgb/best.pt --out bench_ekf
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusion_common import build_sonar_depth_prior, make_base_parser, run_benchmark, warp_depth_frame


class ExtendedKalmanDepthFusion(nn.Module):
    """Differentiable per-pixel Extended Kalman Filter with nonlinear range Jacobian & outlier gating."""

    def __init__(self, has_sonar_net=False):
        super().__init__()
        self.has_sonar_net = has_sonar_net
        # Nonlinear process noise & prior
        self.log_q0 = nn.Parameter(torch.tensor(-4.2))
        self.log_q_motion = nn.Parameter(torch.tensor(-2.4))
        self.log_p_init = nn.Parameter(torch.tensor(-1.5))

        # Heteroscedastic RGB observation noise: sigma^2 * exp(alpha_grad * grad + alpha_depth * (x - 2))
        self.log_r_rgb0 = nn.Parameter(torch.tensor(-3.2))
        self.alpha_grad = nn.Parameter(torch.tensor(0.5))
        self.alpha_depth = nn.Parameter(torch.tensor(0.2))
        self.a_rgb = nn.Parameter(torch.tensor(1.0))
        self.b_rgb = nn.Parameter(torch.tensor(0.0))

        # Nonlinear sonar slant-range observation noise & Mahalanobis gate
        self.log_r_son0 = nn.Parameter(torch.tensor(-0.5))
        self.beta_conf = nn.Parameter(torch.tensor(1.5))
        self.beta_el = nn.Parameter(torch.tensor(0.4))
        self.log_mahal_scale = nn.Parameter(torch.tensor(1.2))
        self.w_peak_vs_first = nn.Parameter(torch.tensor(1.0))
        self.r_bias = nn.Parameter(torch.tensor(0.0))

        if has_sonar_net:
            self.log_r_son_net = nn.Parameter(torch.tensor(-2.4))

    def forward_sequence(self, seq, device, t0=0, t1=None, state=None, rgb_log_seq=None, son_log_seq=None):
        n_frames, H, W = seq["grad"].shape
        t1 = n_frames if t1 is None else min(n_frames, t1)
        preds = []

        q0 = torch.exp(self.log_q0)
        q_mot = torch.exp(self.log_q_motion)
        p_init = torch.exp(self.log_p_init)
        r_rgb0 = torch.exp(self.log_r_rgb0)
        r_son0 = torch.exp(self.log_r_son0)
        mahal_thr = torch.exp(self.log_mahal_scale)
        alpha_pf = torch.sigmoid(self.w_peak_vs_first)

        x_prev, P_prev = state if state is not None else (None, None)

        for t in range(t0, t1):

            rgb_log = rgb_log_seq[t - t0] if rgb_log_seq is not None else seq["rgb_log"][t].to(device=device, dtype=torch.float32)
            grad = seq["grad"][t].to(device=device, dtype=torch.float32)
            z_rgb = self.a_rgb * rgb_log + self.b_rgb

            # ---- 1. EKF Nonlinear Predict with Perspective Jacobian F_t ----
            if x_prev is None:
                x_pred = z_rgb
                P_pred = p_init.expand(H, W).clone()
            else:
                T_rel = seq["T_rel"][t].to(device=device, dtype=torch.float32)
                d_prev = torch.exp(x_prev.clamp(-3.0, 4.5))
                d_warp, valid_w, step_m = warp_depth_frame(d_prev, T_rel, seq["fov_deg"])
                P_warp, _, _ = warp_depth_frame(P_prev, T_rel, seq["fov_deg"])
                d_prev_warp, _, _ = warp_depth_frame(d_prev, T_rel, seq["fov_deg"])

                # Jacobian of log(z_cur) w.r.t. log(z_prev): F ≈ clamp(d_prev / d_cur, 0.5, 2.0)
                F_jac = (d_prev_warp / d_warp.clamp(min=0.3)).clamp(0.5, 2.0)
                x_warp = torch.log(d_warp.clamp(min=0.3))
                x_pred = torch.where(valid_w, x_warp, z_rgb)
                P_step = (F_jac * F_jac) * P_warp + q0 + q_mot * step_m
                P_pred = torch.where(valid_w, P_step, p_init)

            # ---- 2. EKF Update: Heteroscedastic RGB ----
            r_rgb = r_rgb0 * torch.exp((self.alpha_grad * grad + self.alpha_depth * (z_rgb - 2.0)).clamp(-3.0, 4.0))
            k_rgb = P_pred / (P_pred + r_rgb)
            x_est = x_pred + k_rgb * (z_rgb - x_pred)
            P_est = (1.0 - k_rgb) * P_pred

            # ---- 3. EKF Nonlinear Update: Slant-Range Sonar h(x) = exp(x) * ray_factor ----
            d_peak, d_first, conf, has_echo, _, ray_factor, norm_el = build_sonar_depth_prior(seq, t, device)
            r_meas = (alpha_pf * d_peak + (1.0 - alpha_pf) * d_first) * ray_factor + self.r_bias

            d_hat = torch.exp(x_est.clamp(-3.0, 4.5))
            h_x = d_hat * ray_factor
            H_jac = h_x                                                         # dh/dx = exp(x) * ray_factor

            # Noise rises near beam elevation edges (norm_el -> 1) and low acoustic confidence
            r_son = r_son0 * torch.exp((F.softplus(self.beta_el) * norm_el - F.softplus(self.beta_conf) * conf).clamp(-3.0, 5.0))
            r_son = torch.where(has_echo, r_son, torch.full_like(r_son, 1e6))

            innov = r_meas - h_x
            S_innov = (H_jac * H_jac) * P_est + r_son
            mahal2 = (innov * innov) / S_innov.clamp(min=1e-4)

            # Soft Huber/Mahalanobis outlier gate: down-weight conflicting out-of-elevation echoes
            gate_w = torch.where(has_echo, mahal_thr / (mahal_thr + mahal2), torch.zeros_like(mahal2))
            S_gated = (H_jac * H_jac) * P_est + r_son / gate_w.clamp(min=1e-5)
            K_son = (P_est * H_jac) / S_gated.clamp(min=1e-5)

            x_est = (x_est + K_son * innov).clamp(-3.0, 4.8)
            P_est = ((1.0 - K_son * H_jac) * P_est).clamp(min=1e-5, max=10.0)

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
    ap = make_base_parser("Extended Kalman Filter RGB+Sonar depth fusion", "bench_ekf")
    args = ap.parse_args()
    run_benchmark(args, lambda has_sonar_net: ExtendedKalmanDepthFusion(has_sonar_net=has_sonar_net), "ekf")


if __name__ == "__main__":
    main()
