"""Camera <-> Imaging Sonar geometric alignment for multi-modal depth fusion & verification.

Why alignment is needed before fusing RGB and Sonar encoder features:
  1. Different vertical axes : Camera rows = vertical elevation angle; Sonar rows = 3D slant range (m).
  2. Left-right mirror       : HoloOcean ImagingSonar column 0 is rightmost (+az), whereas RGB column 0 is leftmost (-az).
  3. Perspective vs polar    : Camera columns scale as tan(az), while sonar columns scale linearly in az.
  4. Partial beam overlap    : Camera vertical FOV (~73.7 deg) exceeds sonar elevation wedge (40 deg).

This module provides:
  - Depth-free alignment helpers (safe for inference & dual-encoder training):
      * camera_sonar_geometry(...)         : static (H, W) beam mask, ray factor, angles & column map
      * align_sonar_azimuth_to_camera(...) : un-mirrors & perspective-warps sonar columns to match RGB width
      * make_camera_aligned_sonar_maps(...): depth-free (C, H, W) sonar priors (peak range, energy, range bands, beam mask)
      * ColumnCrossAttentionFusion         : optional PyTorch module fusing (B, C, H_f, W_f) RGB & (B, C, R_f, W_f) Sonar
  - Offline verification & visualization (uses run_io.py for both s*.npz and frame_*.npz):
      * project_camera_to_sonar(...)       : projects depth points to sonar (r, az) bins & scores F1 overlap
      * depth_guided_sonar_to_camera(...)  : paints exact sonar echoes onto RGB using depth for visual check
      * CLI: python Alignment.py <run_folder> [sample_idx] [--every N] [--sweep] [--no-show]
"""
import argparse
import functools
import json
import os
import sys

_EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("training", "inspection", "recording"):
    _p = os.path.join(_EXP_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from run_io import depth_of, list_samples

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None


# ---------------------------------------------------------------- calibration & geometry
def _rot_xyz_deg(rx, ry, rz):
    """Rotation matrix Rz @ Ry @ Rx in camera axes (x right, y down, z forward)."""
    a, b, c = np.radians([rx, ry, rz])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0.0, np.sin(b)], [0.0, 1.0, 0.0], [-np.sin(b), 0.0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0.0], [np.sin(c), np.cos(c), 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def parse_rig_calibration(meta):
    """Extract normalized camera and sonar calibration parameters from a run's meta.json."""
    so = meta["sonar"]
    w_img, h_img = meta.get("image_size", [640, 480])
    fov_deg = float(meta.get("fov_deg", 90.0))
    n_r, n_az = [int(x) for x in so["bins"]]
    off = meta.get("sonar_minus_camera", {})
    t_flu = np.asarray(off.get("translation_m", [0.0, 0.0, 0.0]), dtype=np.float64)
    r_deg = np.asarray(off.get("rotation_deg", [0.0, 0.0, 0.0]), dtype=np.float64)

    # Convert agent FLU translation [fwd, left, up] -> tilted camera axes [right, down, optical]
    tilt = np.radians(float(meta.get("tilt_deg", 20.0)))
    t_frd = np.array([t_flu[0], -t_flu[1], -t_flu[2]], dtype=np.float64)
    ct, st = np.cos(tilt), np.sin(tilt)
    t_cam = np.array([
        t_frd[1],
        -st * t_frd[0] + ct * t_frd[2],
        ct * t_frd[0] + st * t_frd[2],
    ], dtype=np.float64)

    # Agent [roll, pitch(+down), yaw(+CCW/left)] -> camera rotations [right(+down pitch), down(-yaw), fwd(+roll)]
    R_sonar_cam = _rot_xyz_deg(r_deg[1], -r_deg[2], r_deg[0])

    return {
        "W": int(w_img),
        "H": int(h_img),
        "fov_deg": fov_deg,
        "r_min": float(so["r_min"]),
        "r_max": float(so["r_max"]),
        "az_deg": float(so["azimuth_deg"]),
        "el_deg": float(so["elevation_deg"]),
        "n_r": n_r,
        "n_az": n_az,
        "t_cam": t_cam,
        "R_sonar_cam": R_sonar_cam,
    }


@functools.lru_cache(maxsize=16)
def _cached_geometry(H, W, fov_deg, az_total, el_total, n_az, flip_azimuth, rot_key):
    f = (W / 2.0) / np.tan(np.radians(fov_deg / 2.0))
    v, u = np.mgrid[0:H, 0:W]
    xn = (u - W / 2.0) / f
    yn = (v - H / 2.0) / f
    ray = np.sqrt(1.0 + xn ** 2 + yn ** 2).astype(np.float32)

    if rot_key == (0.0, 0.0, 0.0):
        xs, ys, zs = xn, yn, np.ones_like(xn)
    else:
        R = _rot_xyz_deg(rot_key[1], -rot_key[2], rot_key[0])
        dirs = np.stack([xn, yn, np.ones_like(xn)], axis=-1) @ R
        xs, ys, zs = dirs[..., 0], dirs[..., 1], dirs[..., 2]

    az = np.degrees(np.arctan2(xs, zs)).astype(np.float32)                 # + = right of optical axis
    el = np.degrees(np.arctan2(ys, np.hypot(xs, zs))).astype(np.float32)   # + = below optical axis
    in_beam_angles = (np.abs(az) <= az_total / 2.0) & (np.abs(el) <= el_total / 2.0)

    az_signed = -az if flip_azimuth else az
    col_float = ((az_signed + az_total / 2.0) / az_total * (n_az - 1)).astype(np.float32)
    col_idx = np.rint(col_float).astype(np.int32).clip(0, n_az - 1)
    return {
        "az_deg": az,
        "el_deg": el,
        "ray_factor": ray,
        "in_beam_angles": in_beam_angles,
        "col_float": col_float,
        "col_idx": col_idx,
    }


def camera_sonar_geometry(H, W, meta, flip_azimuth=True):
    """Static (H, W) camera-to-sonar angular mapping (zero ground-truth depth used)."""
    cal = parse_rig_calibration(meta)
    r_deg = tuple(float(x) for x in meta.get("sonar_minus_camera", {}).get("rotation_deg", [0.0, 0.0, 0.0]))
    return _cached_geometry(
        int(H), int(W), cal["fov_deg"], cal["az_deg"], cal["el_deg"], cal["n_az"], bool(flip_azimuth), r_deg
    )


@functools.lru_cache(maxsize=16)
def _azimuth_col_curve(out_width, fov_deg, az_total, n_az, flip_azimuth, yaw_offset_deg):
    """1D continuous mapping from camera column u in [0, out_width) to sonar azimuth bin index."""
    f = (out_width / 2.0) / np.tan(np.radians(fov_deg / 2.0))
    u = np.arange(out_width, dtype=np.float32)
    xn = (u - out_width / 2.0) / f
    az = np.degrees(np.arctan2(xn, 1.0)) - float(yaw_offset_deg)
    valid = np.abs(az) <= (az_total * 0.5)
    az_signed = -az if flip_azimuth else az
    col_f = ((az_signed + az_total * 0.5) / az_total * (n_az - 1)).astype(np.float32)
    return col_f, valid


# ---------------------------------------------------------------- depth-free alignment for fusion
def align_sonar_azimuth_to_camera(sonar, meta, out_width=None, out_ranges=None, flip_azimuth=True, apply_sqrt=False):
    """Un-mirror and perspective-warp sonar columns so column x aligns 1:1 with RGB column x.

    Accepts NumPy (n_r, n_az) / (C, n_r, n_az) or PyTorch (B, n_r, n_az) / (B, C, n_r, n_az) tensors.
    Uses ONLY static camera/sonar calibration (zero ground-truth depth required).
    """
    cal = parse_rig_calibration(meta)
    w_out = int(out_width if out_width is not None else cal["W"])
    yaw_off = float(meta.get("sonar_minus_camera", {}).get("rotation_deg", [0.0, 0.0, 0.0])[2])
    col_f, valid_u = _azimuth_col_curve(w_out, cal["fov_deg"], cal["az_deg"], cal["n_az"], bool(flip_azimuth), yaw_off)

    if torch is not None and isinstance(sonar, torch.Tensor):
        orig_ndim = sonar.ndim
        x = sonar.float()
        if orig_ndim == 2:
            x = x[None, None]
        elif orig_ndim == 3:
            x = x[:, None]
        if apply_sqrt:
            x = torch.sqrt(torch.clamp(x, min=0.0))

        b, _, n_r, n_az = x.shape
        r_out = int(out_ranges if out_ranges is not None else n_r)

        # Normalized [-1, 1] grid for torch.nn.functional.grid_sample (align_corners=True)
        gx = torch.from_numpy(2.0 * col_f / max(n_az - 1, 1) - 1.0).to(device=x.device, dtype=x.dtype)
        gy = torch.linspace(-1.0, 1.0, r_out, device=x.device, dtype=x.dtype)
        grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
        out = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)

        mask_u = torch.from_numpy(valid_u).to(device=x.device).view(1, 1, 1, w_out)
        out = out * mask_u.to(out.dtype)
        if orig_ndim == 2:
            return out[0, 0]
        if orig_ndim == 3:
            return out[:, 0]
        return out

    # NumPy path: (n_r, n_az) or (C, n_r, n_az)
    arr = np.asarray(sonar, dtype=np.float32)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[None]
    if apply_sqrt:
        arr = np.sqrt(np.clip(arr, 0.0, None))

    _, n_r, n_az = arr.shape
    col_c = np.clip(col_f, 0.0, n_az - 1.0)
    c0 = np.floor(col_c).astype(np.int32)
    c1 = np.minimum(c0 + 1, n_az - 1)
    wt = (col_c - c0).astype(np.float32)[None, None, :]
    aligned = arr[:, :, c0] * (1.0 - wt) + arr[:, :, c1] * wt
    aligned[:, :, ~valid_u] = 0.0

    if out_ranges is not None and int(out_ranges) != n_r:
        r_idx = np.linspace(0, n_r - 1, int(out_ranges), dtype=np.float32)
        r0 = np.floor(r_idx).astype(np.int32)
        r1 = np.minimum(r0 + 1, n_r - 1)
        wr = (r_idx - r0).astype(np.float32)[None, :, None]
        aligned = aligned[:, r0, :] * (1.0 - wr) + aligned[:, r1, :] * wr

    return aligned[0] if squeeze else aligned


def make_camera_aligned_sonar_maps(sonar, meta, size=None, flip_azimuth=True, thr=0.02, n_bands=4):
    """Build depth-free (C, H, W) sonar summary maps aligned to RGB pixel space (H, W).

    Channels returned (C = 4 + n_bands):
      0: in_beam_angles        (1.0 inside sonar azimuth & elevation wedge, 0.0 outside)
      1: norm_elevation_deg    (vertical angle within beam in [-1, 1], 0 outside)
      2: peak_echo_range_norm  (column-wise strongest echo slant range / r_max, broadcast down column)
      3: first_echo_range_norm (column-wise nearest echo > thr slant range / r_max)
      4..4+n_bands-1: mean sqrt(sonar) energy in each equal range band along that camera column.
    """
    cal = parse_rig_calibration(meta)
    H, W = (int(size[0]), int(size[1])) if size is not None else (cal["H"], cal["W"])
    geom = camera_sonar_geometry(H, W, meta, flip_azimuth=flip_azimuth)
    aligned = align_sonar_azimuth_to_camera(sonar, meta, out_width=W, flip_azimuth=flip_azimuth, apply_sqrt=False)
    n_r = aligned.shape[0]
    r_axis = np.linspace(cal["r_min"], cal["r_max"], n_r, dtype=np.float32)[:, None]

    # Column-wise peak & nearest-return summaries (1, W)
    peak_idx = np.argmax(aligned, axis=0)
    peak_val = np.max(aligned, axis=0)
    peak_rng = np.where(peak_val > thr, r_axis[peak_idx, 0] / cal["r_max"], 0.0).astype(np.float32)

    above = aligned > thr
    has_echo = np.any(above, axis=0)
    first_idx = np.argmax(above, axis=0)
    first_rng = np.where(has_echo, r_axis[first_idx, 0] / cal["r_max"], 0.0).astype(np.float32)

    in_b = geom["in_beam_angles"].astype(np.float32)
    el_norm = np.where(geom["in_beam_angles"], geom["el_deg"] / max(cal["el_deg"] * 0.5, 1e-3), 0.0).astype(np.float32)

    chans = [
        in_b,
        el_norm,
        np.broadcast_to(peak_rng[None, :], (H, W)) * in_b,
        np.broadcast_to(first_rng[None, :], (H, W)) * in_b,
    ]

    sq = np.sqrt(np.clip(aligned, 0.0, None))
    edges = np.linspace(0, n_r, int(n_bands) + 1, dtype=int)
    for b0, b1 in zip(edges[:-1], edges[1:]):
        band_e = np.mean(sq[b0:b1, :], axis=0)
        chans.append(np.broadcast_to(band_e[None, :], (H, W)) * in_b)

    return np.stack(chans, axis=0).astype(np.float32)


if nn is not None:
    class ColumnCrossAttentionFusion(nn.Module):
        """Fuse (B, C_rgb, H_f, W_f) RGB features with azimuth-aligned (B, C_son, R_f, W_f) Sonar features.

        For each horizontal azimuth column x in [0, W_f), every vertical RGB location y attends over
        the R_f range bins of that same sonar column x.
        """

        def __init__(self, c_rgb, c_son, d_model=128, n_heads=4, max_range_bins=64):
            super().__init__()
            assert d_model % n_heads == 0
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.q_proj = nn.Conv2d(c_rgb, d_model, 1)
            self.kv_proj = nn.Conv2d(c_son, 2 * d_model, 1)
            self.range_pos = nn.Parameter(torch.zeros(1, c_son, max_range_bins, 1))
            self.out_proj = nn.Sequential(
                nn.Conv2d(c_rgb + d_model, c_rgb, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_rgb),
                nn.ReLU(inplace=True),
            )

        def forward(self, f_rgb, f_son):
            b, _, h, w = f_rgb.shape
            _, cs, r_len, w_s = f_son.shape
            if w_s != w:
                f_son = F.interpolate(f_son, size=(r_len, w), mode="bilinear", align_corners=False)

            pos = F.interpolate(self.range_pos, size=(r_len, 1), mode="bilinear", align_corners=False)
            f_son = f_son + pos

            # Q: (B, W, Heads, H, D), K/V: (B, W, Heads, R, D)
            q = self.q_proj(f_rgb).view(b, self.n_heads, self.d_head, h, w).permute(0, 4, 1, 3, 2)
            kv = self.kv_proj(f_son).view(b, 2, self.n_heads, self.d_head, r_len, w)
            k = kv[:, 0].permute(0, 4, 1, 3, 2)
            v = kv[:, 1].permute(0, 4, 1, 3, 2)

            attn = torch.softmax((q @ k.transpose(-2, -1)) / (self.d_head ** 0.5), dim=-1)
            ctx = (attn @ v).permute(0, 2, 4, 3, 1).reshape(b, -1, h, w)
            return self.out_proj(torch.cat([f_rgb, ctx], dim=1))


# ---------------------------------------------------------------- offline verification & visualization
def depth_guided_sonar_to_camera(depth, sonar, meta, flip_azimuth=True, max_depth=50.0):
    """Offline diagnostic: sample sonar echo intensity at each camera pixel's known 3D (r, az) bin."""
    cal = parse_rig_calibration(meta)
    H, W = depth.shape
    geom = camera_sonar_geometry(H, W, meta, flip_azimuth=flip_azimuth)
    r = depth.astype(np.float32) * geom["ray_factor"]
    valid = (depth > 0.3) & (depth < max_depth) & geom["in_beam_angles"] & (r >= cal["r_min"]) & (r <= cal["r_max"])
    row = np.rint((r - cal["r_min"]) / (cal["r_max"] - cal["r_min"]) * (cal["n_r"] - 1)).astype(np.int32)
    ok = valid & (row >= 0) & (row < cal["n_r"])
    sampled = np.zeros((H, W), dtype=np.float32)
    sampled[ok] = sonar[row[ok], geom["col_idx"][ok]]
    return sampled, ok


def project_camera_to_sonar(depth, meta, t_cam=None, R_sonar_cam=None, flip_azimuth=True, stride=2, max_depth=50.0):
    """Project depth-camera surface points into sonar (n_r, n_az) occupancy bins."""
    cal = parse_rig_calibration(meta)
    t_cam = cal["t_cam"] if t_cam is None else np.asarray(t_cam, dtype=np.float64)
    R_sc = cal["R_sonar_cam"] if R_sonar_cam is None else np.asarray(R_sonar_cam, dtype=np.float64)

    H, W = depth.shape
    f = (W / 2.0) / np.tan(np.radians(cal["fov_deg"] / 2.0))
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[::stride, ::stride].astype(np.float64)
    ok = (z > 0.3) & (z < max_depth)
    xn, yn = (u - W / 2.0) / f, (v - H / 2.0) / f
    P = np.stack([xn[ok] * z[ok], yn[ok] * z[ok], z[ok]], axis=1)
    Ps = (P - t_cam) @ R_sc

    r = np.linalg.norm(Ps, axis=1)
    az = np.degrees(np.arctan2(Ps[:, 0], Ps[:, 2]))
    el = np.degrees(np.arctan2(Ps[:, 1], np.hypot(Ps[:, 0], Ps[:, 2])))
    in_b = (r >= cal["r_min"]) & (r <= cal["r_max"]) & (np.abs(az) <= cal["az_deg"] / 2.0) & (np.abs(el) <= cal["el_deg"] / 2.0)

    az_signed = -az[in_b] if flip_azimuth else az[in_b]
    row = np.rint((r[in_b] - cal["r_min"]) / (cal["r_max"] - cal["r_min"]) * (cal["n_r"] - 1)).astype(int)
    col = np.rint((az_signed + cal["az_deg"] / 2.0) / cal["az_deg"] * (cal["n_az"] - 1)).astype(int)
    keep = (row >= 0) & (row < cal["n_r"]) & (col >= 0) & (col < cal["n_az"])
    occ = np.zeros((cal["n_r"], cal["n_az"]), dtype=bool)
    occ[row[keep], col[keep]] = True
    return occ


def _dilate_bool(mask, rad=1):
    if rad <= 0:
        return mask
    p = np.pad(mask, rad)
    out = np.zeros_like(mask)
    h, w = mask.shape
    for dy in range(2 * rad + 1):
        for dx in range(2 * rad + 1):
            out |= p[dy:dy + h, dx:dx + w]
    return out


def score_alignment(files, meta, t_cam=None, R_sonar_cam=None, flip_azimuth=True, thr=0.01):
    """Compute mean F1 overlap between depth-predicted occupancy and actual sonar echoes inside camera FOV."""
    cal = parse_rig_calibration(meta)
    az_lim = min(cal["az_deg"] * 0.5, cal["fov_deg"] * 0.5 - 5.0)
    c0 = int(round((cal["az_deg"] * 0.5 - az_lim) / cal["az_deg"] * (cal["n_az"] - 1)))
    c1 = cal["n_az"] - c0
    scores = []
    for fn in files:
        d = np.load(fn)
        occ = _dilate_bool(project_camera_to_sonar(depth_of(d), meta, t_cam=t_cam, R_sonar_cam=R_sonar_cam, flip_azimuth=flip_azimuth), 1)
        son = d["sonar"] > thr
        o_sub, s_sub = occ[:, c0:c1], son[:, c0:c1]
        tp = int((o_sub & s_sub).sum())
        if tp == 0:
            scores.append(0.0)
        else:
            p = tp / max(int(o_sub.sum()), 1)
            r = tp / max(int(s_sub.sum()), 1)
            scores.append(2.0 * p * r / (p + r))
    return float(np.mean(scores)) if scores else 0.0


def _sonar_fan(arr, meta, flip_azimuth=True, size=360):
    cal = parse_rig_calibration(meta)
    r_min, r_max, az_deg = cal["r_min"], cal["r_max"], cal["az_deg"]
    n_r, n_az = cal["n_r"], cal["n_az"]
    half = np.deg2rad(az_deg) / 2.0
    X, Y = np.meshgrid(np.linspace(-r_max * np.sin(half), r_max * np.sin(half), size), np.linspace(r_max, 0, size))
    R, TH = np.hypot(X, Y), np.arctan2(X, Y)
    ri = np.rint((R - r_min) / (r_max - r_min) * (n_r - 1)).astype(int)
    ai = np.rint((TH + half) / (2 * half) * (n_az - 1)).astype(int)
    if flip_azimuth:
        ai = n_az - 1 - ai
    ok = (ri >= 0) & (ri < n_r) & (ai >= 0) & (ai < n_az)
    out = np.zeros((size, size), dtype=np.float32)
    out[ok] = arr[ri[ok], ai[ok]]
    return out, [-r_max * np.sin(half), r_max * np.sin(half), 0, r_max]


def main():
    ap = argparse.ArgumentParser(description="Verify & visualize Camera <-> ImagingSonar alignment")
    ap.add_argument("run", help="Recorded run folder (s*.npz or frame_*.npz)")
    ap.add_argument("idx", nargs="?", type=int, default=0, help="Sample index to visualize (default: 0)")
    ap.add_argument("--every", type=int, default=5, help="Stride over samples for F1 alignment score (default: 5)")
    ap.add_argument("--thr", type=float, default=0.01, help="Sonar echo threshold (default: 0.01)")
    ap.add_argument("--sweep", action="store_true", help="Also run 6-DoF extrinsic parameter sweep")
    ap.add_argument("--no-show", action="store_true", help="Save PNG without opening interactive window")
    args = ap.parse_args()

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = json.load(open(os.path.join(args.run, "meta.json")))
    files = list_samples(args.run)
    sample_idx = min(max(args.idx, 0), len(files) - 1)
    cal = parse_rig_calibration(meta)

    eval_files = files[:: max(1, args.every)]
    f1_flip = score_alignment(eval_files, meta, flip_azimuth=True, thr=args.thr)
    f1_noflip = score_alignment(eval_files, meta, flip_azimuth=False, thr=args.thr)
    best_flip = f1_flip >= f1_noflip

    print(f"Run: {args.run} ({len(files)} samples, checking {len(eval_files)})")
    print(f"Calibration: FOV={cal['fov_deg']} deg | Sonar Az={cal['az_deg']} deg El={cal['el_deg']} deg Range=[{cal['r_min']}, {cal['r_max']}] m")
    print(f"F1 overlap score: flipped (col 0 = right) = {f1_flip:.3f} | unflipped = {f1_noflip:.3f} -> flip_azimuth={best_flip}")

    d = np.load(files[sample_idx])
    rgb, depth, sonar = d["rgb"], depth_of(d).astype(np.float32), d["sonar"].astype(np.float32)

    # 1. Depth-free azimuth alignment + camera-space sonar maps
    aligned_sonar = align_sonar_azimuth_to_camera(sonar, meta, flip_azimuth=best_flip, apply_sqrt=True)
    fusion_maps = make_camera_aligned_sonar_maps(sonar, meta, flip_azimuth=best_flip, thr=args.thr)

    # 2. Depth-guided overlay (verification only)
    echo_on_cam, in_ok = depth_guided_sonar_to_camera(depth, sonar, meta, flip_azimuth=best_flip)
    ov = rgb.astype(np.float32).copy()
    echo_strength = np.clip(np.sqrt(echo_on_cam) / 0.55, 0.0, 1.0)
    ov[in_ok, 0] = ov[in_ok, 0] * (1.0 - 0.55 * echo_strength[in_ok]) + 255.0 * (0.55 * echo_strength[in_ok])
    ov[in_ok, 1] = ov[in_ok, 1] * (1.0 - 0.25 * echo_strength[in_ok]) + 180.0 * (0.25 * echo_strength[in_ok])

    # Draw sonar elevation wedge boundaries onto overlay
    in_b = fusion_maps[0] > 0.5
    edge = in_b ^ _dilate_bool(in_b, 1)
    ov[edge] = np.array([0.0, 230.0, 255.0], dtype=np.float32)

    fan_img, ext = _sonar_fan(sonar, meta, flip_azimuth=best_flip)
    occ_fan, _ = _sonar_fan(project_camera_to_sonar(depth, meta, flip_azimuth=best_flip).astype(np.float32), meta, flip_azimuth=best_flip)

    fig, axs = plt.subplots(2, 3, figsize=(16, 9))
    axs[0, 0].imshow(rgb)
    axs[0, 0].set_title(f"RGB (sample #{sample_idx})")
    axs[0, 0].axis("off")

    axs[0, 1].imshow(ov.astype(np.uint8))
    axs[0, 1].set_title("RGB + Depth-Guided Sonar Overlay\n(cyan = 40 deg beam wedge, orange = sonar echo)")
    axs[0, 1].axis("off")

    axs[0, 2].imshow(np.ma.masked_equal(fusion_maps[2] * cal["r_max"], 0.0), cmap="plasma", vmin=cal["r_min"], vmax=cal["r_max"])
    axs[0, 2].set_title("Depth-Free Aligned Peak-Echo Range (m)\n(mapped to RGB columns for fusion)")
    axs[0, 2].axis("off")

    axs[1, 0].imshow(np.sqrt(np.clip(sonar, 0, None)), cmap="gray", aspect="auto")
    axs[1, 0].set_title(f"Raw Sonar (row=range, col 0=right)\nF1={f1_flip:.3f}")
    axs[1, 0].set_xlabel("Azimuth bin"); axs[1, 0].set_ylabel("Range bin")

    axs[1, 1].imshow(aligned_sonar, cmap="gray", aspect="auto")
    axs[1, 1].set_title("Azimuth-Aligned Sonar (col = RGB x-pixel)\n(left-right fixed + tan(az) warped)")
    axs[1, 1].set_xlabel("Camera u column (0..W-1)"); axs[1, 1].set_ylabel("Range bin")

    fan_vis = np.zeros((*fan_img.shape, 3), dtype=np.float32)
    fan_vis[..., 1] = np.clip(np.sqrt(fan_img) / 0.6, 0.0, 1.0)
    fan_vis[..., 0] = 0.55 * occ_fan
    fan_vis[..., 2] = 0.55 * occ_fan
    axs[1, 2].imshow(np.clip(fan_vis, 0, 1), extent=ext)
    axs[1, 2].set_title("Sonar Fan (green) vs Depth Projection (magenta)\n(white = aligned overlap)")
    axs[1, 2].set_xlabel("Cross-range (m)"); axs[1, 2].set_ylabel("Range (m)")

    plt.tight_layout()
    out_png = os.path.join(args.run, f"alignment_{sample_idx:05d}.png")
    fig.savefig(out_png, dpi=120)
    print(f"Saved {out_png}")

    if args.sweep:
        names = ["tx_right (m)", "ty_down (m)", "tz_fwd (m)", "pitch_cam (deg)", "yaw_cam (deg)", "roll_cam (deg)"]
        grids = [np.linspace(-1.0, 1.0, 17)] * 3 + [np.linspace(-6.0, 6.0, 17)] * 3
        base = score_alignment(eval_files, meta, flip_azimuth=best_flip, thr=args.thr)
        print(f"\n6-DoF extrinsic sweep (baseline F1 at nominal pose = {base:.3f}):")
        for i, (nm, g) in enumerate(zip(names, grids)):
            vals = []
            for v in g:
                p6 = np.zeros(6)
                p6[i] = v
                t_cand = cal["t_cam"] + p6[:3]
                R_cand = cal["R_sonar_cam"] @ _rot_xyz_deg(*p6[3:])
                vals.append(score_alignment(eval_files, meta, t_cam=t_cand, R_sonar_cam=R_cand, flip_azimuth=best_flip, thr=args.thr))
            vals = np.array(vals)
            print(f"  {nm:<16} best={g[vals.argmax()]:+6.2f}  best_F1={vals.max():.3f}  nominal_F1={base:.3f}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
