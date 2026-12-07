"""Multi-species 3D Marine Ecosystem Simulator for HoloOcean (RGB + Depth + ImagingSonar).

Simulates both schooling reef/pelagic fish and larger marine megafauna & benthic life:
  - Whales (humpback, orca)          - Sharks (reef shark, great white, hammerhead)
  - Dolphins (bottlenose)            - Manta rays & stingrays
  - Sea turtles                      - Octopuses (8 undulating arms near seabed/pier)
  - Jellyfish (pulsing bell + arms)  - Schooling fish (sardine, snapper, kelp bass, reef gold, clownfish, blue tang)

All creatures swim in 3D world space with species-specific behaviors (vertical fluke
waves for cetaceans, lateral S-waves for sharks/fish, wing flapping for rays/turtles,
tentacle undulation for octopuses, pulsing bells for jellyfish), obey seabed occlusion via
DepthCam, blend with underwater turbidity/lighting/caustics, and generate size-consistent
acoustic echoes in ImagingSonar.
"""
import numpy as np
import rig


TURBIDITY_PRESETS = {
    "clean":    {"density": 0.2, "depth": 6.0, "color": (0.35, 0.55, 0.85)},
    "moderate": {"density": 1.0, "depth": 3.0, "color": (0.25, 0.55, 0.50)},
    "turbid":   {"density": 2.2, "depth": 1.5, "color": (0.20, 0.45, 0.35)},
    "murky":    {"density": 3.5, "depth": 0.8, "color": (0.30, 0.40, 0.25)},
}

WATER_COLOR_PRESETS = {
    "coastal":   (0.08, 0.35, 0.30),
    "harbor":    (0.25, 0.35, 0.20),
    "deep_blue": (0.02, 0.15, 0.45),
    "clear":     (0.05, 0.25, 0.50),
}


FISH_SPECIES = {
    "sardine": {
        "back": np.array([48.0, 82.0, 128.0], dtype=np.float32),
        "belly": np.array([190.0, 208.0, 218.0], dtype=np.float32),
        "fin": np.array([95.0, 118.0, 140.0], dtype=np.float32),
        "stripe": np.array([135.0, 182.0, 206.0], dtype=np.float32),
        "len_range": (0.20, 0.32), "h_ratio": 0.23, "w_ratio": 0.11, "pattern": "stripe",
    },
    "snapper": {
        "back": np.array([156.0, 92.0, 58.0], dtype=np.float32),
        "belly": np.array([216.0, 196.0, 182.0], dtype=np.float32),
        "fin": np.array([194.0, 120.0, 72.0], dtype=np.float32),
        "stripe": np.array([222.0, 168.0, 96.0], dtype=np.float32),
        "len_range": (0.28, 0.44), "h_ratio": 0.31, "w_ratio": 0.14, "pattern": "stripe",
    },
    "kelp_bass": {
        "back": np.array([74.0, 96.0, 56.0], dtype=np.float32),
        "belly": np.array([175.0, 182.0, 152.0], dtype=np.float32),
        "fin": np.array([92.0, 108.0, 68.0], dtype=np.float32),
        "stripe": np.array([50.0, 66.0, 40.0], dtype=np.float32),
        "len_range": (0.30, 0.48), "h_ratio": 0.29, "w_ratio": 0.15, "pattern": "bars",
    },
    "reef_gold": {
        "back": np.array([210.0, 162.0, 38.0], dtype=np.float32),
        "belly": np.array([235.0, 212.0, 98.0], dtype=np.float32),
        "fin": np.array([224.0, 182.0, 56.0], dtype=np.float32),
        "stripe": np.array([42.0, 45.0, 50.0], dtype=np.float32),
        "len_range": (0.22, 0.36), "h_ratio": 0.35, "w_ratio": 0.13, "pattern": "bars",
    },
    "clownfish": {
        "back": np.array([232.0, 102.0, 28.0], dtype=np.float32),
        "belly": np.array([228.0, 118.0, 38.0], dtype=np.float32),
        "fin": np.array([240.0, 130.0, 42.0], dtype=np.float32),
        "stripe": np.array([242.0, 244.0, 245.0], dtype=np.float32),
        "len_range": (0.16, 0.25), "h_ratio": 0.36, "w_ratio": 0.15, "pattern": "clown",
    },
    "blue_tang": {
        "back": np.array([24.0, 82.0, 198.0], dtype=np.float32),
        "belly": np.array([38.0, 105.0, 212.0], dtype=np.float32),
        "fin": np.array([242.0, 208.0, 38.0], dtype=np.float32),
        "stripe": np.array([18.0, 22.0, 32.0], dtype=np.float32),
        "len_range": (0.22, 0.32), "h_ratio": 0.42, "w_ratio": 0.12, "pattern": "tang",
    },
}


WILDLIFE_SPECIES = {
    "humpback_whale": {
        "kind": "whale", "len_range": (6.5, 10.5), "h_ratio": 0.20, "w_ratio": 0.22,
        "speed_range": (0.85, 1.35), "alt_range": (4.0, 9.5), "dist_range": (11.0, 22.0),
        "back": np.array([42.0, 56.0, 74.0], dtype=np.float32),
        "belly": np.array([162.0, 174.0, 184.0], dtype=np.float32),
        "accent": np.array([218.0, 224.0, 228.0], dtype=np.float32),
        "acoustic_gain": 1.65,
    },
    "orca": {
        "kind": "whale", "len_range": (4.8, 7.2), "h_ratio": 0.22, "w_ratio": 0.21,
        "speed_range": (1.10, 1.70), "alt_range": (3.2, 8.0), "dist_range": (9.0, 18.0),
        "back": np.array([22.0, 26.0, 32.0], dtype=np.float32),
        "belly": np.array([232.0, 236.0, 238.0], dtype=np.float32),
        "accent": np.array([236.0, 240.0, 242.0], dtype=np.float32),
        "acoustic_gain": 1.50,
    },
    "great_white": {
        "kind": "shark", "len_range": (2.6, 4.2), "h_ratio": 0.21, "w_ratio": 0.19,
        "speed_range": (0.95, 1.55), "alt_range": (2.0, 6.0), "dist_range": (6.5, 16.0),
        "back": np.array([74.0, 88.0, 104.0], dtype=np.float32),
        "belly": np.array([216.0, 222.0, 226.0], dtype=np.float32),
        "accent": np.array([58.0, 70.0, 84.0], dtype=np.float32),
        "acoustic_gain": 1.30,
    },
    "reef_shark": {
        "kind": "shark", "len_range": (1.6, 2.5), "h_ratio": 0.18, "w_ratio": 0.17,
        "speed_range": (0.85, 1.40), "alt_range": (1.4, 5.0), "dist_range": (5.5, 13.5),
        "back": np.array([98.0, 108.0, 112.0], dtype=np.float32),
        "belly": np.array([208.0, 212.0, 210.0], dtype=np.float32),
        "accent": np.array([32.0, 36.0, 40.0], dtype=np.float32),
        "acoustic_gain": 1.15,
    },
    "dolphin": {
        "kind": "dolphin", "len_range": (1.8, 2.7), "h_ratio": 0.21, "w_ratio": 0.18,
        "speed_range": (1.20, 1.95), "alt_range": (2.2, 7.5), "dist_range": (5.5, 15.0),
        "back": np.array([84.0, 108.0, 136.0], dtype=np.float32),
        "belly": np.array([208.0, 212.0, 218.0], dtype=np.float32),
        "accent": np.array([145.0, 164.0, 182.0], dtype=np.float32),
        "acoustic_gain": 1.35,
    },
    "manta_ray": {
        "kind": "ray", "len_range": (1.5, 2.8), "h_ratio": 0.12, "w_ratio": 1.35,
        "speed_range": (0.55, 1.00), "alt_range": (0.7, 3.2), "dist_range": (5.0, 14.0),
        "back": np.array([34.0, 44.0, 58.0], dtype=np.float32),
        "belly": np.array([218.0, 224.0, 228.0], dtype=np.float32),
        "accent": np.array([150.0, 165.0, 180.0], dtype=np.float32),
        "acoustic_gain": 1.15,
    },
    "sea_turtle": {
        "kind": "turtle", "len_range": (0.85, 1.30), "h_ratio": 0.28, "w_ratio": 0.72,
        "speed_range": (0.40, 0.75), "alt_range": (1.2, 5.2), "dist_range": (4.5, 12.0),
        "back": np.array([92.0, 108.0, 52.0], dtype=np.float32),
        "belly": np.array([196.0, 184.0, 128.0], dtype=np.float32),
        "accent": np.array([142.0, 112.0, 48.0], dtype=np.float32),
        "acoustic_gain": 1.05,
    },
    "octopus": {
        "kind": "octopus", "len_range": (0.85, 1.45), "h_ratio": 0.34, "w_ratio": 0.55,
        "speed_range": (0.22, 0.48), "alt_range": (0.35, 1.4), "dist_range": (4.0, 11.0),
        "back": np.array([162.0, 74.0, 52.0], dtype=np.float32),
        "belly": np.array([204.0, 134.0, 108.0], dtype=np.float32),
        "accent": np.array([218.0, 168.0, 122.0], dtype=np.float32),
        "acoustic_gain": 0.85,
    },
    "jellyfish": {
        "kind": "jellyfish", "len_range": (0.35, 0.65), "h_ratio": 0.85, "w_ratio": 0.58,
        "speed_range": (0.12, 0.28), "alt_range": (2.0, 8.5), "dist_range": (3.8, 11.5),
        "back": np.array([178.0, 198.0, 238.0], dtype=np.float32),
        "belly": np.array([218.0, 152.0, 192.0], dtype=np.float32),
        "accent": np.array([232.0, 212.0, 245.0], dtype=np.float32),
        "acoustic_gain": 0.38,
    },
}


# ---------------------------------------------------------------- analytic ray primitives
def _ray_ellipsoid(o, d, center, radii, rot_local=None):
    """Vectorized ray-ellipsoid intersection in creature-local coords. Returns t_hit (inf if miss) & local normals."""
    oc = o - np.asarray(center, dtype=np.float32)
    r = np.asarray(radii, dtype=np.float32)
    if rot_local is not None:
        R = np.asarray(rot_local, dtype=np.float32)
        oc_r = R.T @ oc
        d_r = d @ R
    else:
        oc_r = oc
        d_r = d

    ox, oy, oz = oc_r[0] / r[0], oc_r[1] / r[1], oc_r[2] / r[2]
    dx, dy, dz = d_r[..., 0] / r[0], d_r[..., 1] / r[1], d_r[..., 2] / r[2]
    qa = dx * dx + dy * dy + dz * dz
    qb = 2.0 * (ox * dx + oy * dy + oz * dz)
    qc = ox * ox + oy * oy + oz * oz - 1.0
    disc = qb * qb - 4.0 * qa * qc
    hit = disc > 0.0
    t_out = np.full(d.shape[:-1], np.inf, dtype=np.float32)
    if not np.any(hit):
        return t_out, None
    t0 = (-qb[hit] - np.sqrt(disc[hit])) / (2.0 * qa[hit])
    ok = t0 > 0.35
    if not np.any(ok):
        return t_out, None
    idx_hit = np.flatnonzero(hit)[ok]
    t_vals = t0[ok].astype(np.float32)
    t_out.ravel()[idx_hit] = t_vals

    # Surface normal in rotated local frame -> creature local frame
    d_hit = d_r.reshape(-1, 3)[idx_hit]
    p_hit = oc_r[None, :] + t_vals[:, None] * d_hit
    n_loc = p_hit / (r[None, :] ** 2)
    n_loc /= np.linalg.norm(n_loc, axis=1, keepdims=True) + 1e-6
    if rot_local is not None:
        n_loc = n_loc @ R.T
    return t_out, (idx_hit, n_loc)


def _ray_capsule(o, d, p0, p1, radius):
    """Vectorized ray-capsule intersection in creature-local coords. Returns t_hit & hit normals."""
    p0 = np.asarray(p0, dtype=np.float32)
    p1 = np.asarray(p1, dtype=np.float32)
    ba = p1 - p0
    baba = float(np.dot(ba, ba))
    if baba < 1e-8:
        return _ray_ellipsoid(o, d, p0, [radius, radius, radius])

    oa = o - p0
    d_flat = d.reshape(-1, 3)
    bard = d_flat @ ba
    baoa = float(np.dot(ba, oa))
    r2 = float(radius * radius)

    a = baba - (bard * bard) / baba
    # Exact capsule quadratic using projection along ba
    # Work directly with Inigo Quilez analytical ray-capsule intersection
    b = baba * (d_flat @ oa) - baoa * bard
    c = baba * float(np.dot(oa, oa)) - baoa * baoa - r2 * baba
    # a_iq = baba * |d|^2 - bard^2
    dd = np.sum(d_flat * d_flat, axis=1)
    a_iq = baba * dd - bard * bard
    h = b * b - a_iq * c

    t_out = np.full(d.shape[:-1], np.inf, dtype=np.float32)
    t_flat = np.full(len(d_flat), np.inf, dtype=np.float32)

    valid_cyl = (h > 0.0) & (np.abs(a_iq) > 1e-7)
    if np.any(valid_cyl):
        t_c = (-b[valid_cyl] - np.sqrt(h[valid_cyl])) / a_iq[valid_cyl]
        y_c = baoa + t_c * bard[valid_cyl]
        in_seg = (t_c > 0.35) & (y_c >= 0.0) & (y_c <= baba)
        if np.any(in_seg):
            t_flat[np.flatnonzero(valid_cyl)[in_seg]] = t_c[in_seg]

    # Endcap spheres at p0 and p1
    for cap in (p0, p1):
        oc = o - cap
        bc = d_flat @ oc
        cc = float(np.dot(oc, oc)) - r2
        hc = bc * bc - dd * cc
        hit_s = hc > 0.0
        if np.any(hit_s):
            ts = (-bc[hit_s] - np.sqrt(hc[hit_s])) / dd[hit_s]
            ok_s = ts > 0.35
            if np.any(ok_s):
                idx_s = np.flatnonzero(hit_s)[ok_s]
                t_flat[idx_s] = np.minimum(t_flat[idx_s], ts[ok_s])

    hit_mask = np.isfinite(t_flat)
    if not np.any(hit_mask):
        return t_out, None
    idx_hit = np.flatnonzero(hit_mask)
    t_vals = t_flat[idx_hit].astype(np.float32)
    t_out.ravel()[idx_hit] = t_vals

    p_hit = o[None, :] + t_vals[:, None] * d_flat[idx_hit]
    pa = p_hit - p0[None, :]
    proj = np.clip((pa @ ba) / baba, 0.0, 1.0)[:, None]
    n_loc = pa - proj * ba[None, :]
    n_loc /= np.linalg.norm(n_loc, axis=1, keepdims=True) + 1e-6
    return t_out, (idx_hit, n_loc)


def _rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]], dtype=np.float32)


def _rot_z(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _rot_x(deg):
    a = np.radians(deg)
    return np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]], dtype=np.float32)


# ---------------------------------------------------------------- unified marine ecosystem simulator
class MarineEcosystemSimulator:
    """Simulates schooling fish and diverse 3D marine wildlife across RGB, Depth, and ImagingSonar."""

    def __init__(self, with_fish=True, with_wildlife=False, n_fish=48, n_schools=4,
                 seabed_z=-19.1, seed=None):
        self.rng = np.random.default_rng(seed)
        self.with_fish = bool(with_fish)
        self.with_wildlife = bool(with_wildlife)
        self.seabed_z = float(seabed_z)
        self.min_z = self.seabed_z + 0.35
        self.max_z = -1.2
        self.t_sim = 0.0
        self.configured = False

        # Sensor calibration matching rig.py / sonar_masks.py
        self.H = int(rig.H)
        self.W = int(rig.W)
        self.fov_deg = float(rig.FOV_DEG)
        self.f = (self.W / 2.0) / np.tan(np.radians(self.fov_deg / 2.0))
        self.tilt_rad = np.radians(rig.TILT_DEG)
        self.cam_loc_frd = np.array([rig.CAM_LOC[0], -rig.CAM_LOC[1], -rig.CAM_LOC[2]], dtype=np.float64)

        so_flu = np.array(rig.SONAR_OFFSET, dtype=np.float64)
        so_frd = np.array([so_flu[0], -so_flu[1], -so_flu[2]], dtype=np.float64)
        ct, st = np.cos(self.tilt_rad), np.sin(self.tilt_rad)
        self.sonar_t_cam = np.array([
            so_frd[1],
            -st * so_frd[0] + ct * so_frd[2],
            ct * so_frd[0] + st * so_frd[2],
        ], dtype=np.float64)
        rx, ry, rz = np.radians(rig.SONAR_ROT_OFFSET)
        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        self.R_sonar_cam = (Rz @ Ry @ Rx).T

        self.r_min = float(rig.SONAR["RangeMin"])
        self.r_max = float(rig.SONAR["RangeMax"])
        self.az_deg = float(rig.SONAR["Azimuth"])
        self.el_deg = float(rig.SONAR["Elevation"])
        self.n_r = int(rig.SONAR["RangeBins"])
        self.n_az = int(rig.SONAR["AzimuthBins"])
        self.flip_az = True

        # Schooling fish state
        self.n_fish = max(0, int(n_fish)) if self.with_fish else 0
        self.n_schools = max(1, min(int(n_schools), max(1, self.n_fish)))
        self.manual_recycle = False

        # Wildlife state (list of dicts for megafauna / benthic / pelagic creatures)
        self.wildlife = []

    def configure_area(self, start_xyz, start_yaw_deg, waypoints=None, session="pier"):
        """Populate patrolling fish schools and marine wildlife along the survey area."""
        start_xyz = np.asarray(start_xyz, dtype=np.float64)
        yaw_rad = np.radians(start_yaw_deg)
        fwd = np.array([np.cos(yaw_rad), np.sin(yaw_rad), 0.0])
        self.manual_recycle = not bool(waypoints)

        # ---- 1) Schooling Fish ----
        if self.n_fish > 0:
            if session == "kelp":
                sp_pool = ["kelp_bass", "snapper", "blue_tang", "clownfish", "reef_gold"]
            elif session == "seabed":
                sp_pool = ["sardine", "snapper", "kelp_bass", "blue_tang"]
            else:
                sp_pool = ["snapper", "sardine", "reef_gold", "kelp_bass", "clownfish", "blue_tang"]

            anchors = []
            p0 = start_xyz + fwd * 6.5 + np.array([0.0, 0.0, self.rng.uniform(-1.0, 0.6)])
            p0[2] = np.clip(p0[2], self.min_z + 0.6, self.max_z - 0.5)
            anchors.append(p0)

            if waypoints:
                wp_arr = np.asarray([w[:3] for w in waypoints], dtype=np.float64)
                idxs = np.linspace(0, len(wp_arr) - 1, max(1, self.n_schools - 1), dtype=int)
                for idx in idxs[: max(0, self.n_schools - 1)]:
                    p = wp_arr[idx] + self.rng.uniform([-2.5, -2.5, -1.0], [2.5, 2.5, 0.8])
                    p[2] = np.clip(p[2], self.min_z + 0.5, self.max_z - 0.5)
                    anchors.append(p)
            else:
                for k in range(1, self.n_schools):
                    ang = yaw_rad + self.rng.uniform(-0.9, 0.9) + (k - 1) * 0.65
                    dist = self.rng.uniform(9.0, 18.0)
                    p = start_xyz + np.array([dist * np.cos(ang), dist * np.sin(ang), self.rng.uniform(-1.5, 1.0)])
                    p[2] = np.clip(p[2], self.min_z + 0.5, self.max_z - 0.5)
                    anchors.append(p)

            self.school_anchors = np.asarray(anchors[: self.n_schools], dtype=np.float64)
            self.school_orbit_r = self.rng.uniform(2.2, 4.5, size=self.n_schools)
            self.school_orbit_w = self.rng.uniform(0.14, 0.28, size=self.n_schools) * self.rng.choice([-1.0, 1.0], size=self.n_schools)
            self.school_phase = self.rng.uniform(0.0, 2 * np.pi, size=self.n_schools)
            self.school_species = [sp_pool[k % len(sp_pool)] for k in range(self.n_schools)]

            self.fish_school = np.zeros(self.n_fish, dtype=np.int32)
            self.pos = np.zeros((self.n_fish, 3), dtype=np.float64)
            self.vel = np.zeros((self.n_fish, 3), dtype=np.float64)
            self.wander = np.zeros((self.n_fish, 3), dtype=np.float64)
            self.length = np.zeros(self.n_fish, dtype=np.float64)
            self.h_ratio = np.zeros(self.n_fish, dtype=np.float64)
            self.w_ratio = np.zeros(self.n_fish, dtype=np.float64)
            self.tail_phase = np.zeros(self.n_fish, dtype=np.float64)
            self.tail_freq = np.zeros(self.n_fish, dtype=np.float64)
            self.base_speed = np.zeros(self.n_fish, dtype=np.float64)
            self.back_col = np.zeros((self.n_fish, 3), dtype=np.float32)
            self.belly_col = np.zeros((self.n_fish, 3), dtype=np.float32)
            self.fin_col = np.zeros((self.n_fish, 3), dtype=np.float32)
            self.stripe_col = np.zeros((self.n_fish, 3), dtype=np.float32)
            self.fish_pattern = []

            for i in range(self.n_fish):
                k = i % self.n_schools
                self.fish_school[i] = k
                sp_name = self.school_species[k]
                sp = FISH_SPECIES[sp_name]
                self.length[i] = self.rng.uniform(*sp["len_range"])
                self.h_ratio[i] = sp["h_ratio"] * self.rng.uniform(0.92, 1.08)
                self.w_ratio[i] = sp["w_ratio"] * self.rng.uniform(0.92, 1.08)
                self.base_speed[i] = self.rng.uniform(0.45, 0.90)
                self.tail_phase[i] = self.rng.uniform(0.0, 2 * np.pi)
                self.tail_freq[i] = 10.0 + 12.0 * self.base_speed[i]
                tint = self.rng.uniform(0.90, 1.10, size=3).astype(np.float32)
                self.back_col[i] = np.clip(sp["back"] * tint, 0, 255)
                self.belly_col[i] = np.clip(sp["belly"] * tint, 0, 255)
                self.fin_col[i] = np.clip(sp["fin"] * tint, 0, 255)
                self.stripe_col[i] = np.clip(sp["stripe"] * tint, 0, 255)
                self.fish_pattern.append(sp["pattern"])

                self.pos[i] = self.school_anchors[k] + self.rng.normal([0.0, 0.0, 0.0], [1.4, 1.4, 0.45])
                self.pos[i, 2] = np.clip(self.pos[i, 2], self.min_z + 0.2, self.max_z)
                h0 = self.rng.uniform(0.0, 2 * np.pi)
                self.vel[i] = self.base_speed[i] * np.array([np.cos(h0), np.sin(h0), self.rng.uniform(-0.08, 0.08)])

        # ---- 2) Large Marine Wildlife & Benthic Ecosystem ----
        self.wildlife = []
        if self.with_wildlife:
            roster = [
                ("humpback_whale", 1),
                ("orca", 1),
                ("great_white", 1),
                ("reef_shark", 2),
                ("dolphin", 3),
                ("manta_ray", 2),
                ("sea_turtle", 2),
                ("octopus", 2),
                ("jellyfish", 7),
            ]
            wp_centers = [np.asarray(w[:3], dtype=np.float64) for w in waypoints] if waypoints else [start_xyz]
            # Place early hero encounters ahead of start_xyz plus along the route
            c_idx = 0
            for sp_name, count in roster:
                spec = WILDLIFE_SPECIES[sp_name]
                for j in range(count):
                    L = float(self.rng.uniform(*spec["len_range"]))
                    spd = float(self.rng.uniform(*spec["speed_range"]))
                    alt = float(self.rng.uniform(*spec["alt_range"]))
                    z_target = np.clip(self.seabed_z + alt, self.min_z + 0.2, self.max_z - 0.3)

                    if c_idx == 0 and sp_name in ("dolphin", "reef_shark", "sea_turtle"):
                        base = start_xyz
                        ang = yaw_rad + self.rng.uniform(-0.35, 0.35)
                        dist = self.rng.uniform(6.0, 10.0)
                    else:
                        base = wp_centers[(c_idx + j) % len(wp_centers)]
                        ang = yaw_rad + self.rng.uniform(-1.1, 1.1) if c_idx < 4 else self.rng.uniform(-np.pi, np.pi)
                        dist = self.rng.uniform(*spec["dist_range"])

                    anchor = np.array([base[0] + dist * np.cos(ang), base[1] + dist * np.sin(ang), z_target], dtype=np.float64)
                    # Whales & sharks sweep wide loops; dolphins swim in pods; octopuses & rays stay near seabed
                    orbit_r = float(self.rng.uniform(5.0, 11.0) if spec["kind"] in ("whale", "shark", "dolphin")
                                    else self.rng.uniform(1.5, 4.5))
                    orbit_dir = float(self.rng.choice([-1.0, 1.0]))
                    ph0 = float(self.rng.uniform(0.0, 2 * np.pi))
                    pos0 = anchor + np.array([orbit_r * np.cos(ph0), orbit_r * np.sin(ph0), 0.0])
                    tang = orbit_dir * np.array([-np.sin(ph0), np.cos(ph0), 0.0])

                    tint = self.rng.uniform(0.92, 1.08, size=3).astype(np.float32)
                    self.wildlife.append({
                        "species": sp_name,
                        "kind": spec["kind"],
                        "L": L,
                        "H": L * spec["h_ratio"],
                        "W": L * spec["w_ratio"],
                        "speed": spd,
                        "pos": pos0,
                        "vel": tang * spd,
                        "anchor": anchor,
                        "orbit_r": orbit_r,
                        "orbit_w": orbit_dir * (spd / max(orbit_r, 1.5)),
                        "orbit_phase": ph0,
                        "anim_phase": float(self.rng.uniform(0.0, 2 * np.pi)),
                        "anim_freq": float(2.0 + 4.5 * spd / max(L ** 0.5, 0.6)),
                        "back": np.clip(spec["back"] * tint, 0, 255),
                        "belly": np.clip(spec["belly"] * tint, 0, 255),
                        "accent": np.clip(spec["accent"] * tint, 0, 255),
                        "acoustic_gain": float(spec["acoustic_gain"]),
                    })
                    c_idx += 1

        self.configured = True

    def step(self, dt, auv_pose=None):
        """Advance schooling fish & marine wildlife dynamics by dt seconds."""
        if not self.configured or dt <= 0:
            return
        self.t_sim += dt

        auv_pos = np.asarray(auv_pose[:3, 3], dtype=np.float64) if auv_pose is not None else None
        auv_fwd = np.asarray(auv_pose[:3, 0], dtype=np.float64) if auv_pose is not None else None

        # ---- 1) Step Schooling Fish ----
        if self.n_fish > 0:
            if self.manual_recycle and auv_pos is not None:
                for k in range(self.n_schools):
                    if np.linalg.norm(self.school_anchors[k] - auv_pos) > 32.0:
                        ang = np.arctan2(auv_fwd[1], auv_fwd[0]) + self.rng.uniform(-0.7, 0.7)
                        dist = self.rng.uniform(16.0, 22.0)
                        new_a = auv_pos + np.array([dist * np.cos(ang), dist * np.sin(ang), self.rng.uniform(-1.0, 0.8)])
                        new_a[2] = np.clip(new_a[2], self.min_z + 0.4, self.max_z - 0.5)
                        delta = new_a - self.school_anchors[k]
                        self.school_anchors[k] = new_a
                        m_k = (self.fish_school == k)
                        self.pos[m_k] += delta
                        self.pos[m_k, 2] = np.clip(self.pos[m_k, 2], self.min_z + 0.2, self.max_z)

            ang_s = self.school_phase + self.school_orbit_w * self.t_sim
            targets = self.school_anchors.copy()
            targets[:, 0] += self.school_orbit_r * np.cos(ang_s)
            targets[:, 1] += self.school_orbit_r * np.sin(ang_s)
            targets[:, 2] += 0.45 * np.sin(0.6 * ang_s)
            targets[:, 2] = np.clip(targets[:, 2], self.min_z + 0.3, self.max_z - 0.3)

            self.wander = 0.94 * self.wander + self.rng.normal(0.0, 0.35, size=(self.n_fish, 3)) * np.sqrt(dt)
            accel = np.zeros_like(self.vel)
            for k in range(self.n_schools):
                m = (self.fish_school == k)
                if not np.any(m):
                    continue
                pts, vels = self.pos[m], self.vel[m]
                accel[m] += 0.65 * (targets[k] - pts) + 0.35 * (pts.mean(0) - pts) + 0.45 * (vels.mean(0) - vels)
                if len(pts) > 1:
                    diff = pts[:, None, :] - pts[None, :, :]
                    dist2 = np.sum(diff ** 2, axis=-1) + 1e-6
                    close = (dist2 < 0.72 ** 2) & (dist2 > 1e-5)
                    accel[m] += 0.55 * np.sum(diff * (close[..., None] / dist2[..., None]), axis=1)

            if auv_pos is not None:
                d_auv = self.pos - auv_pos[None, :]
                dist_auv = np.linalg.norm(d_auv, axis=1)
                near = dist_auv < 2.3
                if np.any(near):
                    push = d_auv[near] / np.maximum(dist_auv[near, None], 0.15)
                    accel[near] += push * (2.6 * (2.3 - dist_auv[near, None]))

            low = self.pos[:, 2] < (self.min_z + 0.4)
            high = self.pos[:, 2] > (self.max_z - 0.4)
            accel[low, 2] += 1.8 * ((self.min_z + 0.4) - self.pos[low, 2])
            accel[high, 2] -= 1.8 * (self.pos[high, 2] - (self.max_z - 0.4))
            accel += self.wander
            self.vel += accel * dt

            horiz = np.hypot(self.vel[:, 0], self.vel[:, 1])
            self.vel[:, 2] = np.clip(self.vel[:, 2], -0.35 * horiz, 0.35 * horiz)
            spd = np.linalg.norm(self.vel, axis=1, keepdims=True)
            desired = self.base_speed[:, None]
            self.vel = self.vel / np.maximum(spd, 1e-6) * np.clip(spd, 0.75 * desired, 1.35 * desired)
            self.pos += self.vel * dt
            self.pos[:, 2] = np.clip(self.pos[:, 2], self.min_z + 0.2, self.max_z)
            self.tail_phase = (self.tail_phase + self.tail_freq * dt) % (2.0 * np.pi)

        # ---- 2) Step Marine Wildlife ----
        for w in self.wildlife:
            if self.manual_recycle and auv_pos is not None and np.linalg.norm(w["anchor"] - auv_pos) > 36.0:
                ang = np.arctan2(auv_fwd[1], auv_fwd[0]) + self.rng.uniform(-0.7, 0.7)
                dist = self.rng.uniform(14.0, 24.0)
                w["anchor"] = auv_pos + np.array([dist * np.cos(ang), dist * np.sin(ang), self.rng.uniform(-0.8, 0.8)])
                w["anchor"][2] = np.clip(w["anchor"][2], self.min_z + 0.4, self.max_z - 0.4)
                w["pos"] = w["anchor"].copy()

            w["orbit_phase"] += w["orbit_w"] * dt
            w["anim_phase"] = (w["anim_phase"] + w["anim_freq"] * dt) % (2.0 * np.pi)

            if w["kind"] == "jellyfish":
                # Vertical bobbing + gentle horizontal drift
                target = w["anchor"] + np.array([
                    0.8 * np.cos(0.4 * w["orbit_phase"]),
                    0.8 * np.sin(0.4 * w["orbit_phase"]),
                    0.45 * np.sin(w["anim_phase"] * 0.5),
                ])
                des_vel = np.clip(target - w["pos"], -w["speed"], w["speed"])
                w["vel"] = 0.90 * w["vel"] + 0.10 * des_vel
                w["pos"] += w["vel"] * dt
            else:
                # Smooth figure-8 / elliptical patrol curve
                ph = w["orbit_phase"]
                target = w["anchor"] + np.array([
                    w["orbit_r"] * np.cos(ph),
                    w["orbit_r"] * np.sin(ph) * (0.75 + 0.25 * np.cos(0.5 * ph)),
                    0.35 * np.sin(2.0 * ph) if w["kind"] in ("dolphin", "whale", "turtle") else 0.12 * np.sin(ph),
                ])
                target[2] = np.clip(target[2], self.min_z + 0.25, self.max_z - 0.3)
                to_t = target - w["pos"]
                dist_t = np.linalg.norm(to_t)
                des_dir = to_t / max(dist_t, 1e-6)

                if auv_pos is not None:
                    d_auv = w["pos"] - auv_pos
                    da = float(np.linalg.norm(d_auv))
                    safe_r = max(2.6, 0.7 * w["L"])
                    if da < safe_r:
                        des_dir = des_dir + (d_auv / max(da, 0.2)) * (1.8 * (safe_r - da))

                des_vel = (des_dir / max(np.linalg.norm(des_dir), 1e-6)) * w["speed"]
                turn_rate = 1.6 if w["kind"] == "whale" else 2.8
                w["vel"] += (des_vel - w["vel"]) * min(1.0, turn_rate * dt)
                spd_now = np.linalg.norm(w["vel"])
                if spd_now > 1e-6:
                    w["vel"] = w["vel"] / spd_now * np.clip(spd_now, 0.65 * w["speed"], 1.3 * w["speed"])
                w["pos"] += w["vel"] * dt
                w["pos"][2] = np.clip(w["pos"][2], self.min_z + 0.2, self.max_z - 0.2)

    # ---------------------------------------------------------------- coordinate frames
    def _world_to_cam_basis(self, pose):
        T = np.asarray(pose, dtype=np.float64)
        R_frd_world = T[:3, :3]
        O_cam_w = T[:3, 3] + R_frd_world @ self.cam_loc_frd
        ct, st = np.cos(self.tilt_rad), np.sin(self.tilt_rad)
        R_cam_frd = np.array([[0.0, 1.0, 0.0], [-st, 0.0, ct], [ct, 0.0, st]], dtype=np.float64)
        return O_cam_w, R_cam_frd @ R_frd_world.T

    @staticmethod
    def _body_world_axes(vel_vec, upright=False):
        if upright:
            return np.eye(3, dtype=np.float64)
        fwd = vel_vec / max(np.linalg.norm(vel_vec), 1e-6)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, world_up)
        rn = np.linalg.norm(right)
        right = np.array([0.0, 1.0, 0.0], dtype=np.float64) if rn < 1e-5 else right / rn
        up = np.cross(right, fwd)
        up /= max(np.linalg.norm(up), 1e-6)
        return np.column_stack([fwd, right, up])

    # ---------------------------------------------------------------- lighting & water compositing
    def _apply_water_and_lighting(self, px_rgb, px_norm_cam, z_vals, xn_v, yn_v, pos_w,
                                  sun_dir_cam, light_gain, fog_depth_eff, water_col_rgb, lighting,
                                  alpha_base=1.0, spec_pow=18.0, spec_str=0.22):
        ndotl = np.clip(px_norm_cam @ sun_dir_cam, 0.0, 1.0)
        view_dir = -np.stack([xn_v, yn_v, np.ones_like(xn_v)], axis=-1)
        view_dir /= np.linalg.norm(view_dir, axis=1, keepdims=True) + 1e-6
        half_v = sun_dir_cam[None, :] + view_dir
        half_v /= np.linalg.norm(half_v, axis=1, keepdims=True) + 1e-6
        spec = (np.clip(np.sum(px_norm_cam * half_v, axis=1), 0.0, 1.0) ** spec_pow) * spec_str

        # Subtle underwater sun caustics shimmer on upward-facing surfaces in daylight
        caustic = 1.0
        if lighting in ("noon", "morning"):
            c_wave = np.sin(pos_w[:, 0] * 3.1 + self.t_sim * 2.4) * np.cos(pos_w[:, 1] * 2.7 - self.t_sim * 1.9)
            up_w = np.clip(px_norm_cam[:, 1] * (-1.0) * 0.5 + 0.5, 0.0, 1.0)
            caustic = 1.0 + 0.14 * np.maximum(0.0, c_wave) * up_w

        shade = (0.36 + 0.64 * ndotl) * caustic
        lit = px_rgb * shade[:, None] + (spec * 255.0)[:, None]

        gain = np.full(len(z_vals), light_gain, dtype=np.float32)
        if lighting == "night":
            r_ang = np.hypot(xn_v, yn_v)
            cone = np.exp(-(r_ang / 0.45) ** 2) * np.exp(-z_vals / 13.0)
            gain = np.clip(gain + 0.90 * cone, 0.06, 1.0)

        lit *= gain[:, None]
        fog_f = (1.0 - np.exp(-z_vals / fog_depth_eff))[:, None]
        final_rgb = lit * (1.0 - fog_f) + water_col_rgb[None, :] * fog_f
        return np.clip(final_rgb, 0.0, 255.0), np.full(len(z_vals), alpha_base, dtype=np.float32)

    # ---------------------------------------------------------------- multi-part wildlife shader
    def _render_wildlife_item(self, w, pc, rgb_out, depth_out, depth_bg, O_cam_w, R_cam_world,
                              sun_dir_cam, light_gain, fog_depth_eff, water_col_rgb, lighting):
        zc = pc[2]
        L = w["L"]
        if not (0.55 < zc < 34.0):
            return
        max_rad = 0.85 * max(L, w["W"])
        u_c = self.W * 0.5 + self.f * (pc[0] / zc)
        v_c = self.H * 0.5 + self.f * (pc[1] / zc)
        rad_px = int(np.ceil(self.f * max_rad / max(zc - max_rad, 0.30))) + 3
        u0, u1 = max(0, int(np.floor(u_c)) - rad_px), min(self.W, int(np.ceil(u_c)) + rad_px + 1)
        v0, v1 = max(0, int(np.floor(v_c)) - rad_px), min(self.H, int(np.ceil(v_c)) + rad_px + 1)
        if (u1 - u0) < 2 or (v1 - v0) < 2:
            return

        upright = (w["kind"] == "jellyfish")
        R_body_w = self._body_world_axes(w["vel"], upright=upright)
        R_body_cam = R_cam_world @ R_body_w
        R_cb = R_body_cam.T
        o_loc = (R_cb @ (-pc)).astype(np.float32)

        vv, uu = np.mgrid[v0:v1, u0:u1]
        xn = ((uu - self.W * 0.5) / self.f).astype(np.float32)
        yn = ((vv - self.H * 0.5) / self.f).astype(np.float32)
        d_cam = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
        d_loc = d_cam @ R_cb.T.astype(np.float32)

        H_b, W_b = w["H"], w["W"]
        ph = w["anim_phase"]
        kind = w["kind"]
        parts = []  # (center, radii, rot_local, tag, spec_tuple) or ("cap", p0, p1, r, tag)

        if kind in ("whale", "dolphin", "shark"):
            # Tapered 2-part fusiform torso + narrow tail peduncle
            parts.append(("ell", [0.10 * L, 0.0, 0.0], [0.36 * L, 0.48 * W_b, 0.48 * H_b], None, "body"))
            tail_sway = 0.06 * L * np.sin(ph)
            if kind in ("dolphin", "whale"):
                parts.append(("cap", [-0.12 * L, 0.0, 0.0], [-0.45 * L, 0.0, tail_sway], 0.16 * H_b, "body"))
            else:
                parts.append(("cap", [-0.12 * L, 0.0, 0.0], [-0.45 * L, tail_sway, 0.0], 0.16 * H_b, "body"))

            if kind == "dolphin":
                # Tapered rostrum/snout + swept pectoral flippers
                parts.append(("ell", [0.45 * L, 0.0, -0.10 * H_b], [0.14 * L, 0.14 * W_b, 0.14 * H_b], _rot_y(8), "snout"))
                for side in (-1.0, 1.0):
                    parts.append(("ell", [0.16 * L, side * 0.62 * W_b, -0.22 * H_b],
                                  [0.08 * L, 0.16 * L, 0.025 * H_b], _rot_z(side * -34) @ _rot_x(side * -24), "fin"))
            elif kind == "whale":
                is_orca = (w["species"] == "orca")
                wing = 0.30 * L if not is_orca else 0.15 * L
                for side in (-1.0, 1.0):
                    flap = 10.0 * np.sin(ph) * side
                    parts.append(("ell", [0.16 * L, side * (0.45 * W_b + 0.48 * wing), -0.20 * H_b],
                                  [0.07 * L, 0.52 * wing, 0.022 * H_b], _rot_z(side * -26) @ _rot_x(flap), "fin"))
            else:
                for side in (-1.0, 1.0):
                    parts.append(("ell", [0.16 * L, side * 0.68 * W_b, -0.24 * H_b],
                                  [0.09 * L, 0.19 * L, 0.024 * H_b], _rot_z(side * -35) @ _rot_x(side * -20), "fin"))

        elif kind == "ray":
            # Diamond pectoral disc + undulating wingtips + long whip tail
            parts.append(("ell", [0.08 * L, 0.0, 0.0], [0.36 * L, 0.26 * W_b, 0.55 * H_b], None, "body"))
            for side in (-1.0, 1.0):
                wing_z = 0.09 * L * np.sin(ph)
                parts.append(("ell", [0.02 * L, side * 0.30 * W_b, 0.5 * wing_z],
                              [0.24 * L, 0.28 * W_b, 0.24 * H_b], _rot_x(side * 16.0 * np.sin(ph)), "wing"))
            # Whip tail capsule
            parts.append(("cap", [-0.22 * L, 0.0, 0.0], [-0.72 * L, 0.04 * L * np.sin(ph), -0.02 * L], 0.015 * L, "tail"))

        elif kind == "turtle":
            # Domed carapace + head + 4 sweeping flippers
            parts.append(("ell", [0.0, 0.0, 0.02 * H_b], [0.38 * L, 0.50 * W_b, 0.52 * H_b], None, "shell"))
            parts.append(("ell", [0.43 * L, 0.0, 0.05 * H_b], [0.13 * L, 0.17 * W_b, 0.30 * H_b], None, "head"))
            flap = 26.0 * np.sin(ph)
            for side in (-1.0, 1.0):
                parts.append(("ell", [0.18 * L, side * (0.48 * W_b + 0.16 * L), -0.05 * H_b],
                              [0.09 * L, 0.23 * L, 0.06 * H_b], _rot_z(side * -28) @ _rot_x(side * flap), "fin"))
                parts.append(("ell", [-0.30 * L, side * (0.36 * W_b + 0.08 * L), -0.06 * H_b],
                              [0.07 * L, 0.12 * L, 0.05 * H_b], _rot_z(side * -42), "fin"))

        elif kind == "octopus":
            # Bulbous mantle + collar + 8 undulating tapered tentacles
            parts.append(("ell", [-0.14 * L, 0.0, 0.16 * H_b], [0.24 * L, 0.36 * W_b, 0.44 * H_b], _rot_y(-18), "body"))
            parts.append(("ell", [0.06 * L, 0.0, 0.04 * H_b], [0.14 * L, 0.28 * W_b, 0.30 * H_b], None, "head"))
            for arm_i in range(8):
                ang = (arm_i - 3.5) * 0.44
                ca, sa = np.cos(ang), np.sin(ang)
                arm_wave = np.sin(ph + arm_i * 0.85)
                p0 = np.array([0.08 * L, 0.14 * W_b * sa, -0.06 * H_b], dtype=np.float32)
                p1 = np.array([0.08 * L + 0.26 * L * ca, 0.34 * L * sa + 0.05 * L * arm_wave, -0.10 * H_b + 0.05 * L * arm_wave], dtype=np.float32)
                p2 = np.array([0.08 * L + 0.48 * L * ca, 0.50 * L * sa - 0.06 * L * arm_wave, -0.16 * H_b + 0.08 * L * np.cos(ph + arm_i)], dtype=np.float32)
                parts.append(("cap", p0, p1, 0.045 * L, "tentacle"))
                parts.append(("cap", p1, p2, 0.026 * L, "tentacle"))

        elif kind == "jellyfish":
            # Upright pulsing bell (Z is world up) + 6 trailing tentacles
            pulse = 1.0 + 0.16 * np.sin(ph)
            parts.append(("ell", [0.0, 0.0, 0.15 * L], [0.28 * L * pulse, 0.28 * L * pulse, 0.20 * L / pulse], None, "bell"))
            for t_i in range(6):
                a_t = t_i * (2.0 * np.pi / 6.0)
                sway = 0.06 * L * np.sin(ph + t_i)
                p0 = np.array([0.14 * L * np.cos(a_t), 0.14 * L * np.sin(a_t), 0.06 * L], dtype=np.float32)
                p1 = np.array([0.16 * L * np.cos(a_t) + sway, 0.16 * L * np.sin(a_t) - sway, -0.45 * L], dtype=np.float32)
                parts.append(("cap", p0, p1, 0.014 * L, "tentacle"))

        best_t = np.full(vv.shape, np.inf, dtype=np.float32)
        best_n = np.zeros((*vv.shape, 3), dtype=np.float32)
        best_tag = np.full(vv.shape, "", dtype=object)

        for part in parts:
            if part[0] == "ell":
                _, cen, rad, rmat, tag = part
                t_p, hit_info = _ray_ellipsoid(o_loc, d_loc, cen, rad, rmat)
            else:
                _, p0, p1, rad, tag = part
                t_p, hit_info = _ray_capsule(o_loc, d_loc, p0, p1, rad)
            if hit_info is None:
                continue
            idx_h, n_loc = hit_info
            # Keep closest surface hit per pixel
            better = t_p.ravel()[idx_h] < best_t.ravel()[idx_h]
            if np.any(better):
                upd = idx_h[better]
                best_t.ravel()[upd] = t_p.ravel()[upd]
                best_n.reshape(-1, 3)[upd] = n_loc[better]
                best_tag.ravel()[upd] = tag

        # Swept triangular dorsal fins & crescent flukes/tails for whales, dolphins, and sharks
        if kind in ("whale", "dolphin", "shark"):
            dy_l = d_loc[..., 1]
            dz_l = d_loc[..., 2]
            plane_y = np.abs(dy_l) > 0.04
            if np.any(plane_y):
                tp_y = np.where(plane_y, -o_loc[1] / np.where(plane_y, dy_l, 1.0), np.inf)
                lx_y = o_loc[0] + np.where(plane_y, tp_y, 0.0) * d_loc[..., 0]
                lz_y = o_loc[2] + np.where(plane_y, tp_y, 0.0) * dz_l

                # Swept triangular/falcate dorsal fin (tallest on orca & shark, curved trailing edge)
                d_h = (1.15 * H_b if w["species"] == "orca" else (0.28 * H_b if kind == "whale" else 0.92 * H_b))
                d_x0, d_x1 = -0.14 * L, 0.14 * L
                u_d = np.clip((d_x1 - lx_y) / (d_x1 - d_x0), 0.0, 1.0)
                # Leading edge rises to peak at u_d=0.65, then sweeps smoothly down with curved notch
                d_top = 0.42 * H_b + d_h * np.where(u_d < 0.65, (u_d / 0.65) ** 0.85, np.maximum(0.0, (1.0 - u_d) / 0.35) ** 0.55)
                is_dorsal = plane_y & (tp_y > 0.35) & (lx_y >= d_x0) & (lx_y <= d_x1) & (lz_y >= 0.36 * H_b) & (lz_y <= d_top)
                upd_d = is_dorsal & (tp_y < best_t)
                if np.any(upd_d):
                    best_t[upd_d] = tp_y[upd_d]
                    best_n[upd_d] = np.array([0.1, 0.7, 0.7], dtype=np.float32)
                    best_tag[upd_d] = "fin"

                if kind == "shark":
                    # Asymmetric heterocercal swept crescent shark tail
                    tp_t = np.where(plane_y, (-o_loc[1] + 0.8 * tail_sway) / np.where(plane_y, dy_l, 1.0), np.inf)
                    lx_t = o_loc[0] + np.where(plane_y, tp_t, 0.0) * d_loc[..., 0]
                    lz_t = o_loc[2] + np.where(plane_y, tp_t, 0.0) * dz_l
                    f_t = np.clip((-0.38 * L - lx_t) / (0.24 * L), 0.0, 1.0)
                    up_span = (0.14 + 0.95 * f_t) * H_b
                    lo_span = -(0.14 + 0.55 * f_t) * H_b
                    notch = (0.55 * H_b) * np.maximum(0.0, (f_t - 0.32) / 0.68)
                    is_stail = plane_y & (tp_t > 0.35) & (lx_t >= -0.62 * L) & (lx_t <= -0.38 * L) & (lz_t <= up_span) & (lz_t >= lo_span) & ((lz_t > notch) | (lz_t < -0.5 * notch))
                    upd_t = is_stail & (tp_t < best_t)
                    if np.any(upd_t):
                        best_t[upd_t] = tp_t[upd_t]
                        best_n[upd_t] = np.array([-0.2, 0.7, 0.7], dtype=np.float32)
                        best_tag[upd_t] = "fin"

            if kind in ("dolphin", "whale"):
                # Swept horizontal crescent tail fluke oscillating vertically
                plane_z = np.abs(dz_l) > 0.04
                if np.any(plane_z):
                    tp_z = np.where(plane_z, (-o_loc[2] + tail_sway) / np.where(plane_z, dz_l, 1.0), np.inf)
                    lx_z = o_loc[0] + np.where(plane_z, tp_z, 0.0) * d_loc[..., 0]
                    ly_z = o_loc[1] + np.where(plane_z, tp_z, 0.0) * d_loc[..., 1]
                    fluke_w = 0.20 * L if kind == "dolphin" else 0.19 * L
                    f_w = np.clip(np.abs(ly_z) / fluke_w, 0.0, 1.0)
                    lead_x = -0.38 * L - 0.14 * L * (f_w ** 1.2)
                    trail_x = -0.51 * L - 0.08 * L * f_w
                    is_fluke = plane_z & (tp_z > 0.35) & (np.abs(ly_z) <= fluke_w) & (lx_z <= lead_x) & (lx_z >= trail_x)
                    upd_f = is_fluke & (tp_z < best_t)
                    if np.any(upd_f):
                        best_t[upd_f] = tp_z[upd_f]
                        best_n[upd_f] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                        best_tag[upd_f] = "fin"

        vis = np.isfinite(best_t) & (best_t < depth_out[v0:v1, u0:u1]) & (best_t < depth_bg[v0:v1, u0:u1])
        if not np.any(vis):
            return

        z_v = best_t[vis]
        d_v = d_loc[vis]
        p_loc_v = o_loc[None, :] + z_v[:, None] * d_v
        n_cam_v = best_n[vis] @ R_body_cam.T.astype(np.float32)
        tags_v = best_tag[vis]

        # Procedural species coloration & anatomical markings
        vert_t = np.clip((p_loc_v[:, 2] / max(H_b, 0.05)) + 0.45, 0.0, 1.0)[:, None]
        px_col = w["belly"][None, :] * (1.0 - vert_t) + w["back"][None, :] * vert_t

        if w["species"] == "orca":
            # Crisp orca eye-patch + saddle patch
            eye_patch = ((p_loc_v[:, 0] - 0.25 * L) / (0.09 * L)) ** 2 + ((np.abs(p_loc_v[:, 1]) - 0.30 * W_b) / (0.16 * W_b)) ** 2 + ((p_loc_v[:, 2] - 0.05 * H_b) / (0.22 * H_b)) ** 2
            saddle = ((p_loc_v[:, 0] + 0.14 * L) / (0.11 * L)) ** 2 + ((p_loc_v[:, 2] - 0.22 * H_b) / (0.28 * H_b)) ** 2
            px_col[(eye_patch < 1.0) | (saddle < 1.0)] = w["accent"]
        elif kind == "turtle":
            is_shell = (tags_v == "shell")
            if np.any(is_shell):
                scute = np.sin(p_loc_v[is_shell, 0] * 18.0 / L) * np.cos(p_loc_v[is_shell, 1] * 22.0 / max(W_b, 0.1))
                px_col[is_shell] = np.where(scute[:, None] > 0.15, w["accent"], w["back"])
        elif kind == "octopus":
            spots = np.sin(p_loc_v[:, 0] * 28.0 / L) * np.sin(p_loc_v[:, 1] * 28.0 / L) > 0.35
            px_col[spots] = w["accent"]
        elif kind == "jellyfish":
            is_bell = (tags_v == "bell")
            px_col = np.where(is_bell[:, None], w["back"], w["belly"])

        if kind in ("shark", "dolphin", "whale", "turtle"):
            eye_x = 0.33 * L if kind != "turtle" else 0.46 * L
            eye_z = 0.06 * H_b if kind != "turtle" else 0.12 * H_b
            eye_d2 = ((p_loc_v[:, 0] - eye_x) / (0.032 * L)) ** 2 + ((p_loc_v[:, 2] - eye_z) / (0.12 * H_b)) ** 2
            px_col[eye_d2 < 1.0] = np.array([15.0, 18.0, 24.0], dtype=np.float32)

        pos_w = O_cam_w[None, :] + (z_v[:, None] * d_cam[vis]) @ R_cam_world
        alpha_v = 0.72 if kind == "jellyfish" else 1.0
        spec_pow = 28.0 if kind in ("dolphin", "whale", "jellyfish") else 14.0
        final_rgb, alpha_arr = self._apply_water_and_lighting(
            px_col, n_cam_v, z_v, xn[vis], yn[vis], pos_w,
            sun_dir_cam, light_gain, fog_depth_eff, water_col_rgb, lighting,
            alpha_base=alpha_v, spec_pow=spec_pow, spec_str=0.25 if kind in ("dolphin", "whale") else 0.16,
        )

        patch = rgb_out[v0:v1, u0:u1].astype(np.float32)
        bg_vis = patch[vis]
        patch[vis] = final_rgb * alpha_arr[:, None] + bg_vis * (1.0 - alpha_arr[:, None])
        rgb_out[v0:v1, u0:u1] = np.clip(patch, 0, 255).astype(np.uint8)
        depth_out[v0:v1, u0:u1][vis] = z_v

    # ---------------------------------------------------------------- sonar acoustic splatting
    def _splat_sonar_targets(self, sonar_out, depth_bg, pc, vel_vec, L, acoustic_gain,
                             R_cam_world, offsets_s=None, weights_s=None):
        """Render a continuous speckled acoustic ridge along the creature's body in ImagingSonar."""
        ps = self.R_sonar_cam @ (pc - self.sonar_t_cam)
        r_center = float(np.linalg.norm(ps))
        if not (self.r_min <= r_center <= self.r_max):
            return
        az_c = float(np.degrees(np.arctan2(ps[0], ps[2])))
        el_c = float(np.degrees(np.arctan2(ps[1], np.hypot(ps[0], ps[2]))))
        if abs(az_c) > self.az_deg * 0.5 or abs(el_c) > self.el_deg * 0.5:
            return

        if pc[2] > 0.35:
            uc = int(round(self.W * 0.5 + self.f * (pc[0] / pc[2])))
            vc = int(round(self.H * 0.5 + self.f * (pc[1] / pc[2])))
            if 0 <= uc < self.W and 0 <= vc < self.H and depth_bg[vc, uc] + 0.25 < pc[2]:
                return

        R_w = self._body_world_axes(vel_vec)
        fwd_s = self.R_sonar_cam @ (R_cam_world @ R_w[:, 0])
        view_dir = ps / max(r_center, 1e-6)
        broadside = float(np.sqrt(max(0.0, 1.0 - np.dot(fwd_s, view_dir) ** 2)))
        base_strength = (0.11 + 0.14 * broadside) * acoustic_gain * (0.75 + 0.45 * min(L / 0.35, 3.0)) * np.exp(-0.02 * r_center)
        base_strength = min(base_strength, 0.36)

        p_tail = ps - (0.55 * L) * fwd_s
        p_head = ps + (0.45 * L) * fwd_s
        endpoints = []
        for p_pt in (p_tail, p_head):
            r_p = float(np.linalg.norm(p_pt))
            az_p = float(np.degrees(np.arctan2(p_pt[0], max(p_pt[2], 1e-4))))
            row_f = (r_p - self.r_min) / (self.r_max - self.r_min) * (self.n_r - 1)
            az_m = -az_p if self.flip_az else az_p
            col_f = (az_m + self.az_deg * 0.5) / self.az_deg * (self.n_az - 1)
            endpoints.append((row_f, col_f))

        (rA, cA), (rB, cB) = endpoints
        sig_r = max(1.6, min(4.2, 1.3 + 0.35 * L))
        sig_az = max(1.5, min(6.5, (9.0 + 4.0 * L) / max(r_center, 1.5)))
        r0 = max(0, int(np.floor(min(rA, rB) - 3 * sig_r)))
        r1 = min(self.n_r, int(np.ceil(max(rA, rB) + 3 * sig_r)) + 1)
        c0 = max(0, int(np.floor(min(cA, cB) - 3 * sig_az)))
        c1 = min(self.n_az, int(np.ceil(max(cA, cB) + 3 * sig_az)) + 1)
        if r1 <= r0 or c1 <= c0:
            return

        rr, cc = np.mgrid[r0:r1, c0:c1]
        dr, dc = rB - rA, cB - cA
        seg_len2 = dr * dr + dc * dc
        if seg_len2 < 1e-4:
            t_seg = np.zeros_like(rr, dtype=np.float32)
        else:
            t_seg = np.clip(((rr - rA) * dr + (cc - cA) * dc) / seg_len2, 0.0, 1.0).astype(np.float32)
        pr = rA + t_seg * dr
        pc_bin = cA + t_seg * dc
        dist2 = ((rr - pr) / sig_r) ** 2 + ((cc - pc_bin) / sig_az) ** 2
        # Taper slightly at nose & tail so core torso/swim bladder is strongest
        taper = 0.55 + 0.45 * np.sin(np.pi * t_seg)
        psf = np.exp(-0.5 * dist2).astype(np.float32) * taper.astype(np.float32)
        speckle = self.rng.uniform(0.84, 1.16, size=psf.shape).astype(np.float32)
        echo = np.clip(base_strength * psf * speckle, 0.0, 0.38)
        sonar_out[r0:r1, c0:c1] = np.maximum(sonar_out[r0:r1, c0:c1], echo)

    # ---------------------------------------------------------------- full render pass
    def render(self, rgb_raw, depth_raw, sonar_raw, pose, turbidity="clean", lighting="noon", water_color="coastal"):
        """Render all schooling fish and wildlife onto RGB, depth map, and imaging sonar."""
        if not self.configured:
            return rgb_raw, depth_raw, sonar_raw

        rgb_out = rgb_raw.copy()
        depth_out = depth_raw.astype(np.float32).copy()
        depth_bg = depth_raw.astype(np.float32)
        sonar_out = sonar_raw.astype(np.float32).copy()

        O_cam_w, R_cam_world = self._world_to_cam_basis(pose)
        fog_depth_eff = {"clean": 19.0, "moderate": 10.5, "turbid": 6.0, "murky": 3.6}[turbidity]
        light_gain = {"noon": 1.00, "morning": 0.82, "dusk": 0.45, "night": 0.10}[lighting]
        water_col_rgb = (
            0.55 * np.array(TURBIDITY_PRESETS[turbidity]["color"], dtype=np.float32)
            + 0.45 * np.array(WATER_COLOR_PRESETS[water_color], dtype=np.float32)
        ) * 255.0 * max(light_gain, 0.20)
        sun_dir_cam = (R_cam_world @ np.array([0.20, 0.15, 0.97], dtype=np.float64)).astype(np.float32)

        # ---- Build back-to-front draw queue across both wildlife and schooling fish ----
        items = []
        for w in self.wildlife:
            pc = (w["pos"] - O_cam_w) @ R_cam_world.T
            items.append((pc[2], "wild", w, pc))
        if self.n_fish > 0:
            P_cam_fish = (self.pos - O_cam_w[None, :]) @ R_cam_world.T
            for idx in range(self.n_fish):
                items.append((P_cam_fish[idx, 2], "fish", idx, P_cam_fish[idx]))
        items.sort(key=lambda x: -x[0])

        fish_off = np.array([-0.40, -0.20, 0.00, 0.15, 0.35], dtype=np.float64)
        fish_wts = np.array([0.35, 0.65, 0.95, 1.00, 0.55], dtype=np.float32)
        wild_off = np.linspace(-0.42, 0.42, 9, dtype=np.float64)
        wild_wts = np.array([0.40, 0.65, 0.85, 0.95, 1.00, 0.95, 0.80, 0.60, 0.40], dtype=np.float32)

        for _, kind_tag, obj, pc in items:
            if kind_tag == "wild":
                self._render_wildlife_item(
                    obj, pc, rgb_out, depth_out, depth_bg, O_cam_w, R_cam_world,
                    sun_dir_cam, light_gain, fog_depth_eff, water_col_rgb, lighting,
                )
                self._splat_sonar_targets(
                    sonar_out, depth_bg, pc, obj["vel"], obj["L"], obj["acoustic_gain"],
                    R_cam_world, wild_off, wild_wts,
                )
                continue

            # Schooling fish item
            idx = obj
            zc = pc[2]
            L = self.length[idx]
            H_f = L * self.h_ratio[idx]
            W_f = L * self.w_ratio[idx]

            if 0.40 < zc < 26.0:
                u_c = self.W * 0.5 + self.f * (pc[0] / zc)
                v_c = self.H * 0.5 + self.f * (pc[1] / zc)
                rad_px = int(np.ceil(self.f * (0.78 * L) / max(zc - 0.5 * L, 0.25))) + 2
                u0, u1 = max(0, int(np.floor(u_c)) - rad_px), min(self.W, int(np.ceil(u_c)) + rad_px + 1)
                v0, v1 = max(0, int(np.floor(v_c)) - rad_px), min(self.H, int(np.ceil(v_c)) + rad_px + 1)

                if (u1 - u0) >= 2 and (v1 - v0) >= 2:
                    R_fish_cam = R_cam_world @ self._body_world_axes(self.vel[idx])
                    R_cf = R_fish_cam.T
                    vv, uu = np.mgrid[v0:v1, u0:u1]
                    xn = ((uu - self.W * 0.5) / self.f).astype(np.float32)
                    yn = ((vv - self.H * 0.5) / self.f).astype(np.float32)
                    d_cam = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
                    d_fish = d_cam @ R_cf.T.astype(np.float32)
                    o_fish = (R_cf @ (-pc)).astype(np.float32)

                    a, b, c = 0.42 * L, 0.50 * W_f, 0.50 * H_f
                    t_body, hit_b = _ray_ellipsoid(o_fish, d_fish, [0.05 * L, 0.0, 0.0], [a, b, c])

                    t_fin = np.full(vv.shape, np.inf, dtype=np.float32)
                    tail_sway = 0.075 * L * np.sin(self.tail_phase[idx])
                    dy_f = d_fish[..., 1]
                    plane_ok = np.abs(dy_f) > 0.04
                    if np.any(plane_ok):
                        tp = np.where(plane_ok, (-o_fish[1] + 0.5 * tail_sway) / np.where(plane_ok, dy_f, 1.0), np.inf)
                        tp_safe = np.where(plane_ok, tp, 0.0)
                        lx_p = o_fish[0] + tp_safe * d_fish[..., 0]
                        lz_p = o_fish[2] + tp_safe * d_fish[..., 2]
                        in_tail = (tp > 0.35) & (lx_p >= -0.58 * L) & (lx_p <= -0.32 * L)
                        frac = np.clip((-0.32 * L - lx_p) / (0.26 * L), 0.0, 1.0)
                        is_tail = plane_ok & in_tail & (np.abs(lz_p) <= (0.14 + 0.64 * frac) * H_f) & (np.abs(lz_p) >= (0.34 * H_f) * np.maximum(0.0, (frac - 0.38) / 0.62))
                        in_dors = (tp > 0.35) & (lx_p >= -0.18 * L) & (lx_p <= 0.14 * L)
                        is_dors = plane_ok & in_dors & (lz_p >= 0.35 * H_f) & (lz_p <= (0.50 + 0.38 * (1.0 - np.abs(lx_p + 0.02 * L) / (0.18 * L))) * H_f)
                        t_fin = np.where(is_tail | is_dors, tp.astype(np.float32), np.inf)

                    z_fish = np.minimum(t_body, t_fin)
                    vis = np.isfinite(z_fish) & (z_fish < depth_out[v0:v1, u0:u1]) & (z_fish < depth_bg[v0:v1, u0:u1])
                    if np.any(vis):
                        use_body = vis & (t_body <= t_fin)
                        use_fin = vis & ~use_body
                        px_col = np.zeros((*vv.shape, 3), dtype=np.float32)
                        n_cam_patch = np.zeros((*vv.shape, 3), dtype=np.float32)

                        if np.any(use_body) and hit_b is not None:
                            tb_v = t_body[use_body]
                            df_v = d_fish[use_body]
                            lx_b = o_fish[0] + tb_v * df_v[:, 0]
                            ly_b = o_fish[1] + tb_v * df_v[:, 1]
                            lz_b = o_fish[2] + tb_v * df_v[:, 2]

                            nx_f = (lx_b - 0.05 * L) / (a * a)
                            ny_f = ly_b / (b * b)
                            nz_f = lz_b / (c * c)
                            n_len = np.sqrt(nx_f ** 2 + ny_f ** 2 + nz_f ** 2) + 1e-6
                            n_cam_patch[use_body] = np.stack([nx_f / n_len, ny_f / n_len, nz_f / n_len], axis=-1) @ R_fish_cam.T.astype(np.float32)

                            vert_t = np.clip((lz_b / H_f) + 0.5, 0.0, 1.0)[:, None]
                            body_rgb = self.belly_col[idx] * (1.0 - vert_t) + self.back_col[idx] * vert_t
                            pat = self.fish_pattern[idx]
                            if pat == "stripe":
                                sw = np.exp(-((lz_b - 0.02 * H_f) / (0.14 * H_f)) ** 2)[:, None]
                                body_rgb = body_rgb * (1.0 - 0.45 * sw) + self.stripe_col[idx] * (0.45 * sw)
                            elif pat == "bars":
                                bw = (np.sin(lx_b * 26.0 / L) > 0.35)[:, None]
                                body_rgb = np.where(bw, body_rgb * 0.65 + self.stripe_col[idx] * 0.35, body_rgb)
                            elif pat == "clown":
                                bands = ((np.abs(lx_b - 0.22 * L) < 0.04 * L) | (np.abs(lx_b + 0.04 * L) < 0.045 * L) | (np.abs(lx_b + 0.26 * L) < 0.03 * L))[:, None]
                                body_rgb = np.where(bands, self.stripe_col[idx], body_rgb)
                            elif pat == "tang":
                                tail_m = (lx_b < -0.22 * L)[:, None]
                                body_rgb = np.where(tail_m, self.fin_col[idx], body_rgb)
                                body_rgb = np.where(((lx_b > -0.15 * L) & (lx_b < 0.25 * L) & (lz_b > 0.10 * H_f))[:, None], self.stripe_col[idx], body_rgb)

                            eye_d2 = ((lx_b - 0.30 * L) / (0.045 * L)) ** 2 + ((lz_b - 0.14 * H_f) / (0.14 * H_f)) ** 2
                            body_rgb[eye_d2 < 1.3] = np.array([215.0, 210.0, 185.0], dtype=np.float32)
                            body_rgb[eye_d2 < 0.45] = np.array([15.0, 18.0, 22.0], dtype=np.float32)
                            px_col[use_body] = body_rgb

                        if np.any(use_fin):
                            px_col[use_fin] = self.fin_col[idx]
                            n_cam_patch[use_fin] = sun_dir_cam

                        pos_w = O_cam_w[None, :] + (z_fish[vis][:, None] * d_cam[vis]) @ R_cam_world
                        final_rgb, _ = self._apply_water_and_lighting(
                            px_col[vis], n_cam_patch[vis], z_fish[vis], xn[vis], yn[vis], pos_w,
                            sun_dir_cam, light_gain, fog_depth_eff, water_col_rgb, lighting,
                            alpha_base=1.0, spec_pow=16.0, spec_str=0.14,
                        )
                        alpha = np.where(use_body, 1.0, 0.85).astype(np.float32)[vis][:, None]
                        patch = rgb_out[v0:v1, u0:u1].astype(np.float32)
                        patch[vis] = final_rgb * alpha + patch[vis] * (1.0 - alpha)
                        rgb_out[v0:v1, u0:u1] = np.clip(patch, 0, 255).astype(np.uint8)
                        depth_out[v0:v1, u0:u1][vis] = z_fish[vis]

            self._splat_sonar_targets(
                sonar_out, depth_bg, pc, self.vel[idx], L, 1.0, R_cam_world, fish_off, fish_wts,
            )

        return rgb_out, depth_out, sonar_out
