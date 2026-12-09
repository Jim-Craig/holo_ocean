"""Graph-Based SLAM (Temporal-Spatial Factor Graph) multi-modal depth fusion benchmark.

Solves a dense quadratic factor graph per frame t linked temporally across the trajectory:
  E(x_t) = w_rgb * (x_t - z_rgb)^2
         + w_son * conf * (x_t - z_son)^2                         (in_beam echo factors)
         + w_temp * m_warp * (x_t - x_{t-1->t})^2                 (SE(3) pose factors)
         + sum_{q in N4(p)} w_sp * exp(-gamma*|dI|) * (x_p - x_q)^2  (edge-aware spatial factors)

Solved globally via K weighted Jacobi / Gauss-Newton iterations so reliable acoustic
range measurements propagate smoothly across surfaces into no-echo / outside-beam areas
while stopping cleanly at RGB visual object edges.

Usage:
    python Benchmarks/graph_slam_fusion.py --train ../../../Data/Training/*/ --val ../../../Data/Validation/*/ --test ../../../Data/Test/*/ --rgb-ckpt baseline_rgb/best.pt --out bench_graph_slam
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusion_common import build_sonar_depth_prior, make_base_parser, run_benchmark, warp_depth_frame


class GraphSLAMDepthFusion(nn.Module):
    """Differentiable Temporal-Spatial Factor Graph depth solver."""

    def __init__(self, n_iters=14, has_sonar_net=False):
        super().__init__()
        self.n_iters = int(n_iters)
        self.has_sonar_net = has_sonar_net

        # Factor weights (positive via softplus/exp)
        self.log_w_rgb = nn.Parameter(torch.tensor(0.0))
        self.log_w_son = nn.Parameter(torch.tensor(0.5))
        self.log_w_temp = nn.Parameter(torch.tensor(-0.6))
        self.log_w_spatial = nn.Parameter(torch.tensor(-0.2))
        self.edge_gamma = nn.Parameter(torch.tensor(2.0))
        self.echo_gate = nn.Parameter(torch.tensor(0.08))

        # Sensor bias/scale calibrations
        self.a_rgb = nn.Parameter(torch.tensor(1.0))
        self.b_rgb = nn.Parameter(torch.tensor(0.0))
        self.a_son = nn.Parameter(torch.tensor(1.0))
        self.b_son = nn.Parameter(torch.tensor(0.0))
        self.w_peak_vs_first = nn.Parameter(torch.tensor(1.0))

        if has_sonar_net:
            self.log_w_son_net = nn.Parameter(torch.tensor(-0.8))

    def _solve_factor_graph(self, rhs_unary, diag_unary, grad, x_init):
        """Solve (diag_unary + L_spatial) x = rhs_unary using damped Jacobi relaxation."""
        w_sp = torch.exp(self.log_w_spatial)
        gamma = F.softplus(self.edge_gamma)

        # 4-neighbor RGB-edge-guided conductance weights (H, W)
        dh = 0.5 * (grad[:, 1:] + grad[:, :-1])
        dv = 0.5 * (grad[1:, :] + grad[:-1, :])
        wh = w_sp * torch.exp(-gamma * dh)                                     # (H, W-1)
        wv = w_sp * torch.exp(-gamma * dv)                                     # (H-1, W)

        w_left = F.pad(wh, (1, 0))
        w_right = F.pad(wh, (0, 1))
        w_up = F.pad(wv, (0, 0, 1, 0))
        w_down = F.pad(wv, (0, 0, 0, 1))

        denom = (diag_unary + w_left + w_right + w_up + w_down).clamp(min=1e-4)
        x = x_init
        for _ in range(self.n_iters):
            nb_sum = (
                w_left * F.pad(x[:, :-1], (1, 0))
                + w_right * F.pad(x[:, 1:], (0, 1))
                + w_up * F.pad(x[:-1, :], (0, 0, 1, 0))
                + w_down * F.pad(x[1:, :], (0, 0, 0, 1))
            )
            x_gs = (rhs_unary + nb_sum) / denom
            x = 0.75 * x_gs + 0.25 * x
        return x

    def forward_sequence(self, seq, device, t0=0, t1=None, state=None, rgb_log_seq=None, son_log_seq=None):
        n_frames, H, W = seq["grad"].shape
        t1 = n_frames if t1 is None else min(n_frames, t1)
        preds = []

        w_rgb = torch.exp(self.log_w_rgb)
        w_son_base = torch.exp(self.log_w_son)
        w_temp = torch.exp(self.log_w_temp)
        gate_thr = F.softplus(self.echo_gate)
        alpha_pf = torch.sigmoid(self.w_peak_vs_first)

        x_prev = state[0] if state is not None else None
        for t in range(t0, t1):

            rgb_log = rgb_log_seq[t - t0] if rgb_log_seq is not None else seq["rgb_log"][t].to(device=device, dtype=torch.float32)
            grad = seq["grad"][t].to(device=device, dtype=torch.float32)
            z_rgb = self.a_rgb * rgb_log + self.b_rgb

            # ---- 1. Unary RGB Factor ----
            rhs = w_rgb * z_rgb
            diag = w_rgb.expand(H, W).clone()

            # ---- 2. Unary Sonar Echo Factor ----
            d_peak, d_first, conf, has_echo, _, _, norm_el = build_sonar_depth_prior(seq, t, device)
            z_son_raw = alpha_pf * torch.log(d_peak.clamp(min=0.3)) + (1.0 - alpha_pf) * torch.log(d_first.clamp(min=0.3))
            z_son = self.a_son * z_son_raw + self.b_son

            gate = torch.sigmoid(15.0 * (conf - gate_thr)) * has_echo.float()
            w_son_px = w_son_base * gate * (1.2 - 0.5 * norm_el).clamp(min=0.2)
            rhs = rhs + w_son_px * z_son
            diag = diag + w_son_px

            if self.has_sonar_net and (son_log_seq is not None or seq["son_net_log"] is not None):
                z_sn = son_log_seq[t - t0] if son_log_seq is not None else seq["son_net_log"][t].to(device=device, dtype=torch.float32)
                w_sn = torch.exp(self.log_w_son_net)
                rhs = rhs + w_sn * z_sn
                diag = diag + w_sn

            # ---- 3. Temporal SE(3) Pose Factor ----
            if x_prev is not None:
                T_rel = seq["T_rel"][t].to(device=device, dtype=torch.float32)
                d_prev = torch.exp(x_prev.clamp(-3.0, 4.5))
                d_warp, valid_w, step_m = warp_depth_frame(d_prev, T_rel, seq["fov_deg"])
                x_warp = torch.log(d_warp.clamp(min=0.3))
                w_t_px = torch.where(valid_w, w_temp / (1.0 + 0.5 * step_m), torch.zeros_like(diag))
                rhs = rhs + w_t_px * x_warp
                diag = diag + w_t_px

            # ---- 4. Global Factor-Graph Optimization (Spatial + Unary + Temporal) ----
            x_est = self._solve_factor_graph(rhs, diag, grad, z_rgb).clamp(-3.0, 4.8)
            preds.append(torch.exp(x_est))
            x_prev = x_est

        return torch.stack(preds, dim=0), (x_prev,)


def main():
    ap = make_base_parser("Graph-based SLAM (Factor Graph) RGB+Sonar depth fusion", "bench_graph_slam")
    ap.add_argument("--iters", type=int, default=14, help="factor graph relaxation iterations per frame (default: 14)")
    args = ap.parse_args()
    run_benchmark(args, lambda has_sonar_net: GraphSLAMDepthFusion(n_iters=args.iters, has_sonar_net=has_sonar_net), "graph_slam")


if __name__ == "__main__":
    main()
