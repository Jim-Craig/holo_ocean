"""Shared sequence loading, geometry warping, and evaluation utilities for Benchmarks/.

All benchmark models in Benchmarks/ fuse:
  1. Pretrained RGB baseline depth predictions (from UNetDepth, e.g. baseline_rgb/best.pt)
  2. Depth-free azimuth-aligned ImagingSonar cues (from Alignment.py, plus optional SonarUNetDepth)
  3. Inter-frame 3D camera motion computed from PoseSensor

Ground-truth depth and sonar_masks are strictly reserved for training loss & evaluation (no test leakage).
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

_EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("training", "inspection", "recording"):
    _p = os.path.join(_EXP_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rig
from Alignment import align_sonar_azimuth_to_camera, camera_sonar_geometry, parse_rig_calibration
from run_io import depth_of, list_samples
from sonar_masks import compute_masks
from train_baseline import BANDS, Meter, UNetDepth, print_table, update_regions
from train_sonar_baseline import SonarUNetDepth


def expand_specs(specs):
    """Expand any wildcard globs inside run spec lists (handles PowerShell & Bash uniformly)."""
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


def load_base_models(rgb_ckpt, sonar_ckpt, device, unfreeze=False):
    """Load RGB (required) and optional Sonar baseline U-Nets (frozen or fine-tunable)."""
    ck_r = torch.load(rgb_ckpt, map_location=device, weights_only=False)
    if "stem_conv.weight" in ck_r["model"]:
        raise ValueError(f"{rgb_ckpt} is a SonarUNetDepth checkpoint, not an RGB UNetDepth checkpoint.")
    rgb_net = UNetDepth(ck_r["encoder"], pretrained=False).to(device).eval()
    rgb_net.load_state_dict(ck_r["model"])
    for p in rgb_net.parameters():
        p.requires_grad_(bool(unfreeze))

    sonar_net = None
    son_enc = None
    if sonar_ckpt:
        ck_s = torch.load(sonar_ckpt, map_location=device, weights_only=False)
        if "stem_conv.weight" not in ck_s["model"]:
            raise ValueError(f"{sonar_ckpt} is an RGB UNetDepth checkpoint, not a SonarUNetDepth checkpoint.")
        son_enc = ck_s["encoder"]
        sonar_net = SonarUNetDepth(son_enc, pretrained=False).to(device).eval()
        sonar_net.load_state_dict(ck_s["model"])
        for p in sonar_net.parameters():
            p.requires_grad_(bool(unfreeze))
    return rgb_net, sonar_net, ck_r["encoder"], son_enc


def _cam_world_pose(pose_4x4, meta):
    """Compute 4x4 T_world_from_cam (camera axes: x right, y down, z optical forward)."""
    T = np.asarray(pose_4x4, dtype=np.float64)
    R_frd_w = T[:3, :3]  # columns: forward, right, down in world
    O_w = T[:3, 3]

    cam_flu = np.asarray(meta.get("camera", {}).get("location", rig.CAM_LOC), dtype=np.float64)
    cam_frd = np.array([cam_flu[0], -cam_flu[1], -cam_flu[2]], dtype=np.float64)
    O_cam_w = O_w + R_frd_w @ cam_frd

    tilt = np.radians(float(meta.get("tilt_deg", rig.TILT_DEG)))
    ct, st = np.cos(tilt), np.sin(tilt)
    # Columns are camera [right, down, optical] expressed in agent FRD coords
    R_frd_cam = np.array([
        [0.0, -st, ct],
        [1.0, 0.0, 0.0],
        [0.0, ct,  st],
    ], dtype=np.float64)
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, :3] = R_frd_w @ R_frd_cam
    T_wc[:3, 3] = O_cam_w
    return T_wc


@torch.no_grad()
def prepare_run_sequences(specs, size=(240, 320), rgb_net=None, sonar_net=None, device="cpu",
                          thr=0.02, tol=2, max_per_run=None, sonar_bins=96, batch_size=16, unfreeze=False):
    """Load ordered per-run sequences with cached features (frozen) or lightweight raw inputs (unfrozen)."""
    specs = expand_specs(specs)
    H, W = int(size[0]), int(size[1])
    sequences = []

    for spec in specs:
        run, ref = (spec.split("@", 1) if "@" in spec else (spec, None))
        files = list_samples(run)
        meta = json.load(open(os.path.join(run, "meta.json")))
        cal = parse_rig_calibration(meta)
        geom = camera_sonar_geometry(H, W, meta, flip_azimuth=True)

        if ref:
            ref_files = list_samples(ref)
            ref_meta = json.load(open(os.path.join(ref, "meta.json")))
            if len(ref_files) != len(files):
                raise ValueError(f"{run} has {len(files)} samples vs {ref} ({len(ref_files)})")
        else:
            ref_files, ref_meta = [None] * len(files), None

        idxs = list(range(len(files)))
        if max_per_run and len(idxs) > max_per_run:
            idxs = np.linspace(0, len(idxs) - 1, max_per_run).round().astype(int).tolist()

        # Static camera-sonar geometry tensors for this run (no ground truth used)
        ray_factor = torch.from_numpy(geom["ray_factor"]).to(torch.float16)                  # (H, W)
        in_ang = torch.from_numpy(geom["in_beam_angles"])                                    # (H, W) bool
        norm_el = torch.from_numpy(
            np.where(geom["in_beam_angles"], np.abs(geom["el_deg"]) / max(cal["el_deg"] * 0.5, 1e-3), 1.0)
        ).to(torch.float16)

        n_s = len(idxs)
        rgb_buf = torch.empty((n_s, 3, H, W), dtype=torch.uint8 if unfreeze else torch.float32)
        son_raw_buf = []
        depth_list, valid_list, ib_list, sup_list = [], [], [], []
        grad_list, son_peak_list, son_first_list, son_conf_list, son_grid_list = [], [], [], [], []
        T_rel_list = []
        T_wc_prev = None

        r_axis = np.linspace(cal["r_min"], cal["r_max"], cal["n_r"], dtype=np.float32)

        for k, si in enumerate(idxs):
            d = np.load(files[si])
            rgb_np = d["rgb"]
            dep_np = depth_of(d).astype(np.float32)
            son_np = d["sonar"].astype(np.float32)

            if ref_files[si] is not None:
                dr = np.load(ref_files[si])
                masks = compute_masks(depth_of(dr).astype(np.float32), dr["sonar"], ref_meta, thr, tol)
            else:
                masks = compute_masks(dep_np, son_np, meta, thr, tol)

            rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_np)).permute(2, 0, 1).float() / 255.0
            rgb_t = F.interpolate(rgb_t[None], size=(H, W), mode="bilinear", align_corners=False, antialias=True)[0]
            if unfreeze:
                rgb_buf[k] = (rgb_t * 255.0).round().clamp(0, 255).to(torch.uint8)
            else:
                rgb_buf[k] = rgb_t

            # RGB spatial gradient magnitude (contrast / edge indicator, depth-free)
            gray = 0.299 * rgb_t[0] + 0.587 * rgb_t[1] + 0.114 * rgb_t[2]
            gx = F.pad(torch.abs(gray[:, 1:] - gray[:, :-1]), (0, 1))
            gy = F.pad(torch.abs(gray[1:, :] - gray[:-1, :]), (0, 0, 0, 1))
            grad_list.append(torch.sqrt(gx * gx + gy * gy).to(torch.float16))

            dep_t = F.interpolate(torch.from_numpy(dep_np)[None, None], size=(H, W), mode="nearest")[0, 0]
            depth_list.append(dep_t.to(torch.float16))

            for m_arr, dst in ((masks["valid"], valid_list), (masks["in_beam"], ib_list), (masks["supported"], sup_list)):
                mt = F.interpolate(torch.from_numpy(m_arr)[None, None].float(), size=(H, W), mode="nearest")[0, 0] > 0.5
                dst.append(mt)

            # Depth-free azimuth-aligned sonar cues
            son_lin = align_sonar_azimuth_to_camera(son_np, meta, out_width=W, apply_sqrt=False)
            if sonar_net is not None:
                son_sq = np.sqrt(np.clip(son_lin, 0.0, None))
                son_raw_buf.append(son_sq.astype(np.float16 if unfreeze else np.float32))

            peak_idx = np.argmax(son_lin, axis=0)
            peak_val = np.max(son_lin, axis=0)
            above = son_lin > thr
            has_e = np.any(above, axis=0)
            first_idx = np.argmax(above, axis=0)

            son_peak_list.append(torch.from_numpy(np.where(has_e, r_axis[peak_idx], 0.0)).to(torch.float16))
            son_first_list.append(torch.from_numpy(np.where(has_e, r_axis[first_idx], 0.0)).to(torch.float16))
            son_conf_list.append(torch.from_numpy(np.sqrt(np.clip(peak_val, 0.0, None))).to(torch.float16))

            son_down = align_sonar_azimuth_to_camera(son_np, meta, out_width=W, out_ranges=sonar_bins, apply_sqrt=True)
            son_grid_list.append(torch.from_numpy(son_down).to(torch.float16))

            T_wc = _cam_world_pose(d["pose"], meta)
            if T_wc_prev is None:
                T_rel = np.eye(4, dtype=np.float32)
            else:
                # Transform a 3D point in prev cam frame -> cur cam frame: T_cur_world^-1 @ T_prev_world
                T_rel = (np.linalg.inv(T_wc) @ T_wc_prev).astype(np.float32)
            T_rel_list.append(torch.from_numpy(T_rel))
            T_wc_prev = T_wc

        if unfreeze:
            rgb_raw = rgb_buf
            son_raw = torch.from_numpy(np.stack(son_raw_buf, axis=0)) if son_raw_buf else None
            rgb_log_cached = None
            son_log_cached = None
        else:
            # Batched frozen UNet inference for RGB (and optional Sonar)
            rgb_log_preds = []
            son_log_preds = []
            for s0 in range(0, n_s, batch_size):
                xb = rgb_buf[s0:s0 + batch_size].to(device)
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                    out_r = rgb_net(xb).float().clamp(-3.0, 5.0)
                rgb_log_preds.append(out_r.cpu().to(torch.float16))

                if sonar_net is not None:
                    sb = torch.from_numpy(np.stack(son_raw_buf[s0:s0 + batch_size], axis=0))[:, None].to(device)
                    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                        out_s = sonar_net(sb, out_size=(H, W)).float().clamp(-3.0, 5.0)
                    son_log_preds.append(out_s.cpu().to(torch.float16))
            del rgb_buf, son_raw_buf
            rgb_raw = None
            son_raw = None
            rgb_log_cached = torch.cat(rgb_log_preds, dim=0)
            son_log_cached = torch.cat(son_log_preds, dim=0) if son_log_preds else None

        sequences.append({
            "name": os.path.basename(run.rstrip("/\\")),
            "n_frames": n_s,
            "H": H, "W": W,
            "fov_deg": cal["fov_deg"],
            "r_min": cal["r_min"], "r_max": cal["r_max"],
            "ray_factor": ray_factor,
            "in_ang": in_ang,
            "norm_el": norm_el,
            "rgb_raw": rgb_raw,
            "son_raw": son_raw,
            "rgb_log": rgb_log_cached,                                                 # (N, H, W) or None
            "son_net_log": son_log_cached,                                             # (N, H, W) or None
            "grad": torch.stack(grad_list, dim=0),                                     # (N, H, W)
            "depth": torch.stack(depth_list, dim=0),                                   # (N, H, W)
            "valid": torch.stack(valid_list, dim=0),
            "in_beam": torch.stack(ib_list, dim=0),
            "supported": torch.stack(sup_list, dim=0),
            "son_peak_r": torch.stack(son_peak_list, dim=0),                           # (N, W)
            "son_first_r": torch.stack(son_first_list, dim=0),                         # (N, W)
            "son_conf": torch.stack(son_conf_list, dim=0),                             # (N, W)
            "son_grid": torch.stack(son_grid_list, dim=0),                             # (N, R_b, W)
            "T_rel": torch.stack(T_rel_list, dim=0),                                   # (N, 4, 4)
        })

    return sequences


def compute_chunk_preds(seq, t0, t1, rgb_net, sonar_net, device, training=False, use_grad_ckpt=False):
    """Return (rgb_log_chunk, son_log_chunk) for [t0:t1], running live backbones if unfrozen."""
    if seq["rgb_log"] is not None:
        rgb_chunk = seq["rgb_log"][t0:t1].to(device=device, dtype=torch.float32)
        son_chunk = seq["son_net_log"][t0:t1].to(device=device, dtype=torch.float32) if seq["son_net_log"] is not None else None
        return rgb_chunk, son_chunk

    xb = seq["rgb_raw"][t0:t1].to(device=device, dtype=torch.float32) / 255.0
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        if training and use_grad_ckpt:
            out_r = grad_checkpoint(rgb_net, xb, use_reentrant=False)
        else:
            out_r = rgb_net(xb)
    rgb_chunk = out_r.float().clamp(-3.0, 5.0)

    son_chunk = None
    if sonar_net is not None and seq["son_raw"] is not None:
        sb = seq["son_raw"][t0:t1].to(device=device, dtype=torch.float32)[:, None]
        H, W = seq["H"], seq["W"]
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            if training and use_grad_ckpt:
                out_s = grad_checkpoint(lambda s_in: sonar_net(s_in, out_size=(H, W)), sb, use_reentrant=False)
            else:
                out_s = sonar_net(sb, out_size=(H, W))
        son_chunk = out_s.float().clamp(-3.0, 5.0)

    return rgb_chunk, son_chunk


# ---------------------------------------------------------------- 3D temporal depth warping
def warp_depth_frame(prev_depth, T_cur_from_prev, fov_deg):
    """Reproject previous frame's planar depth map into the current camera frame via SE(3) motion.

    Returns (warped_depth (H, W), warped_valid (H, W) bool, trans_step_m float).
    Uses backward/forward bilinear grid lookup approximated via splatting onto nearest pixels
    + local hole check for fast differentiable temporal prediction on GPU.
    """
    H, W = prev_depth.shape
    device = prev_depth.device
    trans_step = float(torch.linalg.norm(T_cur_from_prev[:3, 3]).item())
    if trans_step > 4.0:
        # Teleport / discontinuity guard
        return prev_depth, torch.zeros((H, W), dtype=torch.bool, device=device), trans_step

    f = (W * 0.5) / math.tan(math.radians(fov_deg * 0.5))
    v = torch.arange(H, device=device, dtype=torch.float32)[:, None].expand(H, W)
    u = torch.arange(W, device=device, dtype=torch.float32)[None, :].expand(H, W)
    xn = (u - W * 0.5) / f
    yn = (v - H * 0.5) / f
    z0 = prev_depth.float().clamp(min=0.3, max=45.0)
    P_prev = torch.stack([xn * z0, yn * z0, z0], dim=-1)  # (H, W, 3)

    R = T_cur_from_prev[:3, :3]
    t = T_cur_from_prev[:3, 3]
    P_cur = P_prev @ R.T + t.view(1, 1, 3)
    z_cur = P_cur[..., 2]
    u_cur = W * 0.5 + f * (P_cur[..., 0] / z_cur.clamp(min=0.25))
    v_cur = H * 0.5 + f * (P_cur[..., 1] / z_cur.clamp(min=0.25))

    in_bounds = (z_cur > 0.35) & (z_cur < 45.0) & (u_cur >= 0.0) & (u_cur <= W - 1.0) & (v_cur >= 0.0) & (v_cur <= H - 1.0)
    ui = torch.round(u_cur).long().clamp(0, W - 1)
    vi = torch.round(v_cur).long().clamp(0, H - 1)

    flat_idx = vi[in_bounds] * W + ui[in_bounds]
    warped = torch.zeros(H * W, device=device, dtype=torch.float32)
    counts = torch.zeros(H * W, device=device, dtype=torch.float32)
    # Soft z-weighted accumulation (closer points get higher weight to respect occlusion)
    vals = z_cur[in_bounds]
    w_z = 1.0 / vals.clamp(min=0.5)
    warped.scatter_add_(0, flat_idx, vals * w_z)
    counts.scatter_add_(0, flat_idx, w_z)

    warped = warped.view(H, W)
    counts = counts.view(H, W)
    has_val = counts > 0
    out_d = torch.where(has_val, warped / counts.clamp(min=1e-6), torch.zeros_like(warped))
    return out_d, has_val, trans_step


def build_sonar_depth_prior(seq, t_idx, device):
    """Compute depth-free sonar planar depth estimates (peak_d, first_d, echo_conf, in_beam_ang, ray_factor)."""
    ray = seq["ray_factor"].to(device=device, dtype=torch.float32)
    in_ang = seq["in_ang"].to(device=device)
    norm_el = seq["norm_el"].to(device=device, dtype=torch.float32)
    r_peak = seq["son_peak_r"][t_idx].to(device=device, dtype=torch.float32)[None, :].expand_as(ray)
    r_first = seq["son_first_r"][t_idx].to(device=device, dtype=torch.float32)[None, :].expand_as(ray)
    conf = seq["son_conf"][t_idx].to(device=device, dtype=torch.float32)[None, :].expand_as(ray)

    has_echo = in_ang & (r_peak > 0.3)
    d_peak = torch.where(has_echo, (r_peak / ray).clamp(min=0.3, max=45.0), torch.zeros_like(ray))
    d_first = torch.where(has_echo, (r_first / ray).clamp(min=0.3, max=45.0), torch.zeros_like(ray))
    return d_peak, d_first, conf, has_echo, in_ang, ray, norm_el


# ---------------------------------------------------------------- shared CLI + training/eval driver
def make_base_parser(description, default_out):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--eval-only", default=None, help="saved benchmark checkpoint (.pt) to evaluate")
    ap.add_argument("--rgb-ckpt", default="baseline_rgb/best.pt", help="pretrained RGB baseline checkpoint")
    ap.add_argument("--sonar-ckpt", default=None, help="optional pretrained Sonar baseline checkpoint")
    ap.add_argument("--out", default=default_out)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--unfreeze-backbones", action="store_true",
                    help="Fine-tune pretrained RGB & Sonar U-Net feature extractors jointly with fusion")
    ap.add_argument("--backbone-lr", type=float, default=1e-5,
                    help="Learning rate for unfrozen RGB/Sonar U-Nets (default: 1e-5)")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="Enable gradient checkpointing on unfrozen backbones to cut VRAM usage")
    ap.add_argument("--size", type=int, nargs=2, default=[240, 320], metavar=("H", "W"))
    ap.add_argument("--thr", type=float, default=0.02)
    ap.add_argument("--tol", type=int, default=2)
    ap.add_argument("--max-depth", type=float, default=40.0)
    ap.add_argument("--max-per-run", type=int, default=None)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--chunk-len", type=int, default=None,
                    help="truncated BPTT frames per step (default: 24 frozen, 8 unfrozen)")
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def evaluate_model_on_sequences(model, sequences, device, max_depth, rgb_net=None, sonar_net=None, chunk_len=16):
    """Evaluate a sequential fusion model across all runs and return (Meter table, l1_log_loss)."""
    model.eval()
    meter = Meter()
    loss_sum, loss_n = 0.0, 0
    with torch.no_grad():
        for seq in sequences:
            n_f = seq["n_frames"]
            state = None
            pred_chunks = []
            step = n_f if seq["rgb_log"] is not None else chunk_len
            for t0 in range(0, n_f, step):
                t1 = min(n_f, t0 + step)
                rgb_c, son_c = compute_chunk_preds(seq, t0, t1, rgb_net, sonar_net, device, training=False)
                preds_c, state = model.forward_sequence(seq, device, t0=t0, t1=t1, state=state,
                                                        rgb_log_seq=rgb_c, son_log_seq=son_c)
                pred_chunks.append(preds_c)
            preds = torch.cat(pred_chunks, dim=0)
            gt = seq["depth"].to(device=device, dtype=torch.float32)
            valid = seq["valid"].to(device=device) & (gt <= max_depth)
            in_beam = seq["in_beam"].to(device=device)
            supported = seq["supported"].to(device=device)

            pred_c = preds.clamp(min=0.3, max=150.0)
            if valid.any():
                l1 = (torch.log(pred_c) - torch.log(gt.clamp(min=0.3))).abs()[valid].mean().item()
                loss_sum += float(l1)
                loss_n += 1

            batch = {"depth": gt, "in_beam": in_beam, "supported": supported}
            update_regions(meter, pred_c, batch, valid)
    return meter.table(), loss_sum / max(loss_n, 1)


def run_benchmark(args, build_model_fn, ckpt_tag):
    """Shared train / validate / checkpoint / early-stop / test driver for Benchmarks/*."""
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    if args.chunk_len is None:
        args.chunk_len = 8 if args.unfreeze_backbones else 24
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    rgb_net, sonar_net, rgb_enc, son_enc = load_base_models(
        args.rgb_ckpt, args.sonar_ckpt, device, unfreeze=args.unfreeze_backbones
    )
    model = build_model_fn(has_sonar_net=(sonar_net is not None)).to(device)

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "rgb_net" in ck:
            rgb_net.load_state_dict(ck["rgb_net"])
        if sonar_net is not None and "sonar_net" in ck:
            sonar_net.load_state_dict(ck["sonar_net"])
        use_live = ("rgb_net" in ck)
        results = {}
        for name, specs in (("val", args.val), ("test", args.test)):
            if specs:
                seqs = prepare_run_sequences(specs, args.size, rgb_net, sonar_net, device,
                                             args.thr, args.tol, args.max_per_run, unfreeze=use_live)
                tab, loss_v = evaluate_model_on_sequences(model, seqs, device, args.max_depth, rgb_net, sonar_net)
                results[name] = tab
                print_table(f"{name}: {' '.join(expand_specs(specs))} (l1_log_loss={loss_v:.4f})", tab)
        json.dump(results, open(os.path.join(args.out, "results.json"), "w"), indent=2)
        return

    if not args.train:
        raise SystemExit("give --train runs (or --eval-only)")

    print(f"Preparing sequences (unfreeze_backbones={args.unfreeze_backbones}, chunk_len={args.chunk_len})...")
    train_seqs = prepare_run_sequences(args.train, args.size, rgb_net, sonar_net, device,
                                       args.thr, args.tol, args.max_per_run, unfreeze=args.unfreeze_backbones)
    val_seqs = prepare_run_sequences(args.val, args.size, rgb_net, sonar_net, device,
                                     args.thr, args.tol, args.max_per_run, unfreeze=args.unfreeze_backbones) if args.val else []
    print(f"train sequences: {len(train_seqs)} ({sum(s['n_frames'] for s in train_seqs)} frames) | "
          f"val sequences: {len(val_seqs)} ({sum(s['n_frames'] for s in val_seqs)} frames)")

    param_groups = [{"params": model.parameters(), "lr": args.lr, "weight_decay": 0.0}]
    if args.unfreeze_backbones:
        bb_params = [p for p in rgb_net.parameters() if p.requires_grad]
        if sonar_net is not None:
            bb_params += [p for p in sonar_net.parameters() if p.requires_grad]
        param_groups.append({"params": bb_params, "lr": args.backbone_lr, "weight_decay": 1e-4})
        opt = torch.optim.AdamW(param_groups)
    else:
        opt = torch.optim.Adam(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    history, best, no_improve = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        # Keep backbone BatchNorm running stats frozen during small contiguous chunks
        rgb_net.eval()
        if sonar_net is not None:
            sonar_net.eval()

        order = np.random.permutation(len(train_seqs))
        loss_sum, n_chunks = 0.0, 0
        for idx_s in order:
            seq = train_seqs[int(idx_s)]
            n_f = seq["n_frames"]
            state = None
            for t0 in range(0, n_f, args.chunk_len):
                t1 = min(n_f, t0 + args.chunk_len)
                rgb_c, son_c = compute_chunk_preds(
                    seq, t0, t1, rgb_net, sonar_net, device, training=True, use_grad_ckpt=args.grad_ckpt
                )
                preds, state = model.forward_sequence(
                    seq, device, t0=t0, t1=t1, state=state, rgb_log_seq=rgb_c, son_log_seq=son_c
                )
                gt = seq["depth"][t0:t1].to(device=device, dtype=torch.float32)
                valid = seq["valid"][t0:t1].to(device=device) & (gt <= args.max_depth)
                if valid.any():
                    loss = (torch.log(preds.clamp(min=0.3)) - torch.log(gt.clamp(min=0.3))).abs()[valid].mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in param_groups for p in g["params"]], 2.0
                    )
                    opt.step()
                    loss_sum += float(loss.item())
                    n_chunks += 1
                if state is not None:
                    state = tuple(s.detach() for s in state)
        sched.step()

        rec = {"epoch": epoch, "train_loss": loss_sum / max(n_chunks, 1)}
        if val_seqs:
            tab, val_loss = evaluate_model_on_sequences(model, val_seqs, device, args.max_depth, rgb_net, sonar_net)
            rec["val_loss"] = val_loss
            rec["val_absrel"] = tab["all valid pixels"]["absrel"]
            rec["val_rmse_m"] = tab["all valid pixels"]["rmse_m"]
            rec["val_delta1"] = tab["all valid pixels"]["delta1"]
            score = val_loss
        else:
            score = rec["train_loss"]

        is_best = score < best
        history.append(rec)
        print("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items())
              + ("  *best" if is_best else ""))

        ck = {"model": model.state_dict(), "type": ckpt_tag, "epoch": epoch, "score": float(score),
              "rgb_ckpt": args.rgb_ckpt, "sonar_ckpt": args.sonar_ckpt,
              "rgb_encoder": rgb_enc, "sonar_encoder": son_enc, "unfreeze_backbones": args.unfreeze_backbones}
        if args.unfreeze_backbones:
            ck["rgb_net"] = rgb_net.state_dict()
            if sonar_net is not None:
                ck["sonar_net"] = sonar_net.state_dict()
        torch.save(ck, os.path.join(args.out, "last.pt"))
        if is_best:
            best = score
            no_improve = 0
            torch.save(ck, os.path.join(args.out, "best.pt"))
        else:
            no_improve += 1
        if args.save_every > 0 and epoch % args.save_every == 0:
            torch.save(ck, os.path.join(args.out, f"epoch_{epoch:03d}.pt"))
        json.dump(history, open(os.path.join(args.out, "history.json"), "w"), indent=2)

        if val_seqs and args.patience > 0 and no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch}: val_loss did not improve for {args.patience} epochs.")
            break

    ck = torch.load(os.path.join(args.out, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    if "rgb_net" in ck:
        rgb_net.load_state_dict(ck["rgb_net"])
    if sonar_net is not None and "sonar_net" in ck:
        sonar_net.load_state_dict(ck["sonar_net"])
    print(f"\nbest {ckpt_tag} checkpoint from epoch {ck['epoch']} (score={ck['score']:.4f})")

    results = {}
    for name, specs in (("val", args.val), ("test", args.test)):
        if specs:
            seqs = val_seqs if (name == "val" and val_seqs) else prepare_run_sequences(
                specs, args.size, rgb_net, sonar_net, device, args.thr, args.tol, args.max_per_run,
                unfreeze=args.unfreeze_backbones,
            )
            tab, loss_v = evaluate_model_on_sequences(model, seqs, device, args.max_depth, rgb_net, sonar_net)
            results[name] = tab
            print_table(f"{name}: {' '.join(expand_specs(specs))} (l1_log_loss={loss_v:.4f})", tab)
    json.dump(results, open(os.path.join(args.out, "results.json"), "w"), indent=2)
    print(f"\nsaved {args.out}/best.pt, last.pt, history.json, results.json")
