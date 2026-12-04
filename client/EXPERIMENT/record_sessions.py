"""Record multi-modal sensor fusion data for specialized underwater survey sessions
with environmental variations (turbidity, scattering, absorption, illumination, particles).

Sessions
--------
  1. pier     : Pier close-up - Keeps the pier centered in view at 3-4 m altitude, sweeps both sides.
  2. seabed   : Seabed only   - Away from the pier, 2-5 m altitude, multi-directional grid.
  3. kelp     : Kelp canopy   - Navigates through the kelp/seaweed vegetation along the seabed.
  4. mixed    : Mixed         - Transitions between pier columns, kelp bed, and open seabed.
  5. manual   : Manual WASD   - Free flight exploration.

Environmental Variations
------------------------
  --turbidity     : 'clean', 'moderate', 'turbid', 'murky' (controls underwater fog density/scattering)
  --lighting      : 'noon', 'morning', 'dusk', 'night' (controls sun angle, caustics, and AUV flashlights)
  --water-color   : 'coastal' (greenish), 'harbor' (sediment/brown), 'deep_blue', 'clear' (absorption)
  --weather       : 'sunny', 'cloudy', 'rainy' (ambient lighting & surface disturbance)
  --particles     : Adds physical optical attenuation and suspended marine snow flocs to camera frames
  --fish          : Simulates dynamic 3D schooling fish across RGB camera, depth map, and imaging sonar

Usage Examples
--------------
  python record_sessions.py --session pier
  python record_sessions.py --session seabed --altitude 3.0 --turbidity moderate
  python record_sessions.py --session kelp --lighting morning --particles
  python record_sessions.py --session mixed --turbidity turbid --weather cloudy --fish
  python record_sessions.py --session manual --lighting night --fish --fish-count 60
  python record_sessions.py --session pier --no-display   # fast headless recording
"""

import os, sys, json, time, argparse
import numpy as np
import matplotlib.pyplot as plt
import holoocean
import rig


# ==============================================================================
# CLI Arguments
# ==============================================================================
ap = argparse.ArgumentParser(description="Record specialized underwater survey sessions with environmental variations")
ap.add_argument("note", nargs="?", default="", help="Optional free-text note stored in meta.json")

# Session selection
ap.add_argument("--session", choices=["pier", "seabed", "kelp", "mixed", "manual"], default="pier",
                help="Survey session to execute (default: pier)")
ap.add_argument("--altitude", type=float, default=3.5,
                help="Target altitude above seabed in metres (default: 3.5m; typical 2.5-4.5m)")
ap.add_argument("--laps", type=int, default=1,
                help="Number of times to repeat the session route (default: 1)")

# Environmental Variations
ap.add_argument("--turbidity", choices=["clean", "moderate", "turbid", "murky"], default="clean",
                help="Water turbidity / scattering intensity (default: clean)")
ap.add_argument("--lighting", choices=["noon", "morning", "dusk", "night"], default="noon",
                help="Time of day / illumination condition (default: noon)")
ap.add_argument("--water-color", choices=["coastal", "harbor", "deep_blue", "clear"], default="coastal",
                help="Water body spectral color / light absorption (default: coastal)")
ap.add_argument("--weather", choices=["sunny", "cloudy", "rainy"], default="sunny",
                help="Weather condition (default: sunny)")
ap.add_argument("--particles", action="store_true",
                help="Simulate suspended marine snow particles and optical light attenuation on camera")
ap.add_argument("--fish", action="store_true",
                help="Simulate dynamic 3D fish schools across RGB camera, depth map, and imaging sonar")
ap.add_argument("--fish-count", type=int, default=48,
                help="Total number of fish across patrolling schools when --fish is enabled (default: 48)")
ap.add_argument("--fish-schools", type=int, default=4,
                help="Number of distinct fish schools when --fish is enabled (default: 4)")
ap.add_argument("--fish-seed", type=int, default=None,
                help="Optional random seed for reproducible fish schools")

# Sensor & Recording Settings
ap.add_argument("--sonar-range", type=float, default=30.0,
                help="Sonar RangeMax in metres (default: 30.0m to guarantee returns at 3-4m altitude)")
ap.add_argument("--speed", type=float, default=2.0,
                help="Manual target speed in m/s (default: 2.0; previous default was 1.0)")
ap.add_argument("--turn-speed", type=float, default=60.0,
                help="Manual/target yaw rate in deg/s (default: 60.0; previous default was 45.0)")
ap.add_argument("--leash", type=float, default=3.0,
                help="Controller lookahead leash distance in metres (default: 3.0; previous default was 1.8)")
ap.add_argument("--save-interval", type=float, default=0.5,
                help="Minimum vehicle travel distance (m) between saved frames (default: 0.5)")
ap.add_argument("--save-interval-deg", type=float, default=10.0,
                help="Minimum yaw change (deg) between saved frames (default: 10.0)")
ap.add_argument("--auto-save-hz", type=float, default=2.0,
                help="Max frame save rate in Hz for automated sessions (default: 2.0)")
ap.add_argument("--warmup-ticks", type=int, default=180,
                help="Ticks to settle / build octree before recording (default: 180)")
ap.add_argument("--no-display", action="store_true",
                help="Run headless without Matplotlib live display")
# Start a manual session somewhere else (the training sessions are outside the scripted area)
ap.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "YAW"), default=None)
args = ap.parse_args()


# ==============================================================================
# Environmental Presets
# ==============================================================================
TURBIDITY_PRESETS = {
    "clean":    {"density": 0.2, "depth": 6.0, "color": (0.35, 0.55, 0.85)},
    "moderate": {"density": 1.0, "depth": 3.0, "color": (0.25, 0.55, 0.50)},
    "turbid":   {"density": 2.2, "depth": 1.5, "color": (0.20, 0.45, 0.35)},
    "murky":    {"density": 3.5, "depth": 0.8, "color": (0.30, 0.40, 0.25)},
}

LIGHTING_PRESETS = {
    "noon":    {"hour": 12.0, "flashlight": False},
    "morning": {"hour": 8.5,  "flashlight": False},
    "dusk":    {"hour": 18.0, "flashlight": False},
    "night":   {"hour": 22.0, "flashlight": True},
}

WATER_COLOR_PRESETS = {
    "coastal":   (0.08, 0.35, 0.30),
    "harbor":    (0.25, 0.35, 0.20),
    "deep_blue": (0.02, 0.15, 0.45),
    "clear":     (0.05, 0.25, 0.50),
}

WEATHER_PRESETS = {
    "sunny":  0,
    "cloudy": 1,
    "rainy":  2,
}


def apply_environmental_conditions(env):
    """Apply visual and physical environmental conditions to the HoloOcean world."""
    turb = TURBIDITY_PRESETS[args.turbidity]
    light = LIGHTING_PRESETS[args.lighting]
    wcolor = WATER_COLOR_PRESETS[args.water_color]
    weather_code = WEATHER_PRESETS[args.weather]

    # Weather
    env.change_weather(weather_code)
    if args.weather == "rainy":
        env.set_rain_parameters(0, 300, -1000, 3000)

    # Time of Day / Illumination
    env.change_time_of_day(light["hour"])

    # Water Fog (Turbidity & Scattering)
    env.water_fog(
        turb["density"],
        fogDepth=turb["depth"],
        color_R=turb["color"][0],
        color_G=turb["color"][1],
        color_B=turb["color"][2],
    )

    # Water Body Spectral Color (Absorption)
    env.water_color(wcolor[0], wcolor[1], wcolor[2])

    # AUV Flashlights (Active illumination in dark / night conditions)
    if light["flashlight"]:
        env.turn_on_flashlight("flashlight1", intensity=6000, beam_width=55)
        env.turn_on_flashlight("flashlight2", intensity=6000, beam_width=55)
    else:
        try:
            env.turn_off_flashlight("flashlight1")
            env.turn_off_flashlight("flashlight2")
        except Exception:
            pass


# ==============================================================================
# Suspended Particle & Optical Attenuation Model (Optional Post-Processing)
# ==============================================================================
def apply_marine_optical_effects(rgb, depth_img, turbidity_level="clean"):
    """Simulate physical light absorption and suspended marine snow particles."""
    if not args.particles:
        return rgb

    h, w, _ = rgb.shape
    d = np.clip(depth_img, 0.1, 35.0)

    # Wavelength-dependent attenuation coefficients (Red absorbs faster than Blue/Green)
    beta = {
        "clean":    np.array([0.08, 0.03, 0.02]),
        "moderate": np.array([0.15, 0.06, 0.04]),
        "turbid":   np.array([0.25, 0.10, 0.08]),
        "murky":    np.array([0.35, 0.16, 0.12]),
    }[turbidity_level]

    # Direct transmission: J * exp(-beta * d)
    transmission = np.exp(-d[..., None] * beta[None, None, :])
    water_ambient = np.array(TURBIDITY_PRESETS[turbidity_level]["color"]) * 255.0
    degraded = rgb.astype(np.float32) * transmission + water_ambient * (1.0 - transmission)

    # Suspended marine snow particles
    n_particles = {"clean": 120, "moderate": 400, "turbid": 900, "murky": 1500}[turbidity_level]
    py = np.random.randint(0, h, size=n_particles)
    px = np.random.randint(0, w, size=n_particles)
    p_sizes = np.random.randint(1, 4, size=n_particles)
    p_intensities = np.random.uniform(80, 220, size=n_particles)

    for y, x, s, val in zip(py, px, p_sizes, p_intensities):
        y0, y1 = max(0, y - s), min(h, y + s + 1)
        x0, x1 = max(0, x - s), min(w, x + s + 1)
        degraded[y0:y1, x0:x1] += val * 0.45

    return np.clip(degraded, 0, 255).astype(np.uint8)


# ==============================================================================
# Dynamic 3D Multi-Modal Fish School Simulator
# ==============================================================================
FISH_SPECIES = {
    "sardine": {
        "back": np.array([48.0, 82.0, 128.0], dtype=np.float32),
        "belly": np.array([185.0, 205.0, 215.0], dtype=np.float32),
        "fin": np.array([95.0, 118.0, 140.0], dtype=np.float32),
        "stripe": np.array([130.0, 175.0, 200.0], dtype=np.float32),
        "len_range": (0.20, 0.30),
        "h_ratio": 0.23,
        "w_ratio": 0.11,
    },
    "snapper": {
        "back": np.array([150.0, 92.0, 58.0], dtype=np.float32),
        "belly": np.array([212.0, 195.0, 180.0], dtype=np.float32),
        "fin": np.array([190.0, 120.0, 72.0], dtype=np.float32),
        "stripe": np.array([218.0, 165.0, 95.0], dtype=np.float32),
        "len_range": (0.28, 0.44),
        "h_ratio": 0.31,
        "w_ratio": 0.14,
    },
    "kelp_bass": {
        "back": np.array([76.0, 96.0, 58.0], dtype=np.float32),
        "belly": np.array([175.0, 182.0, 152.0], dtype=np.float32),
        "fin": np.array([92.0, 108.0, 68.0], dtype=np.float32),
        "stripe": np.array([52.0, 68.0, 42.0], dtype=np.float32),
        "len_range": (0.30, 0.48),
        "h_ratio": 0.29,
        "w_ratio": 0.15,
    },
    "reef_gold": {
        "back": np.array([205.0, 158.0, 38.0], dtype=np.float32),
        "belly": np.array([232.0, 208.0, 96.0], dtype=np.float32),
        "fin": np.array([220.0, 178.0, 55.0], dtype=np.float32),
        "stripe": np.array([45.0, 48.0, 52.0], dtype=np.float32),
        "len_range": (0.22, 0.36),
        "h_ratio": 0.34,
        "w_ratio": 0.13,
    },
}


class FishSchoolSimulator:
    """Simulates 3D schooling fish in world space and renders them consistently
    into FrontCamera (RGB), DepthCam (planar depth), and ImagingSonar (acoustic echoes)."""

    def __init__(self, n_fish=48, n_schools=4, seabed_z=-19.1, seed=None):
        self.rng = np.random.default_rng(seed)
        self.n_fish = max(1, int(n_fish))
        self.n_schools = max(1, min(int(n_schools), self.n_fish))
        self.seabed_z = float(seabed_z)
        self.min_z = self.seabed_z + 0.55
        self.max_z = -1.2

        # Sensor extrinsics matching rig.py / sonar_masks.py
        self.H = int(rig.H)
        self.W = int(rig.W)
        self.fov_deg = float(rig.FOV_DEG)
        self.f = (self.W / 2.0) / np.tan(np.radians(self.fov_deg / 2.0))
        self.tilt_rad = np.radians(rig.TILT_DEG)
        self.cam_loc_frd = np.array([rig.CAM_LOC[0], -rig.CAM_LOC[1], -rig.CAM_LOC[2]], dtype=np.float64)

        # Sonar extrinsics relative to camera frame (x=right, y=down, z=fwd)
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

        # State arrays initialized in configure_area()
        self.configured = False
        self.manual_recycle = False
        self.school_anchors = np.zeros((self.n_schools, 3), dtype=np.float64)
        self.school_orbit_r = np.zeros(self.n_schools, dtype=np.float64)
        self.school_orbit_w = np.zeros(self.n_schools, dtype=np.float64)
        self.school_phase = np.zeros(self.n_schools, dtype=np.float64)
        self.school_species = []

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
        self.has_stripe = np.zeros(self.n_fish, dtype=bool)
        self.t_sim = 0.0

    def configure_area(self, start_xyz, start_yaw_deg, waypoints=None, session="pier"):
        """Place patrolling schools along the session's active region."""
        start_xyz = np.asarray(start_xyz, dtype=np.float64)
        yaw_rad = np.radians(start_yaw_deg)
        fwd = np.array([np.cos(yaw_rad), np.sin(yaw_rad), 0.0])

        if session == "kelp":
            species_pool = ["kelp_bass", "snapper", "sardine", "reef_gold"]
        elif session == "seabed":
            species_pool = ["sardine", "snapper", "kelp_bass", "reef_gold"]
        else:
            species_pool = ["snapper", "sardine", "reef_gold", "kelp_bass"]

        self.manual_recycle = not bool(waypoints)
        anchors = []
        # Always place the first school 6.5m ahead of the AUV's initial view
        p0 = start_xyz + fwd * 6.5 + np.array([0.0, 0.0, self.rng.uniform(-1.0, 0.6)])
        p0[2] = np.clip(p0[2], self.min_z + 0.5, self.max_z - 0.5)
        anchors.append(p0)

        if waypoints:
            wp_arr = np.asarray([w[:3] for w in waypoints], dtype=np.float64)
            idxs = np.linspace(0, len(wp_arr) - 1, max(1, self.n_schools - 1), dtype=int)
            for idx in idxs[: self.n_schools - 1]:
                jitter = self.rng.uniform([-2.5, -2.5, -1.0], [2.5, 2.5, 0.8])
                p = wp_arr[idx] + jitter
                p[2] = np.clip(p[2], self.min_z + 0.4, self.max_z - 0.5)
                anchors.append(p)
        else:
            for k in range(1, self.n_schools):
                ang = yaw_rad + self.rng.uniform(-0.9, 0.9) + (k - 1) * 0.65
                dist = self.rng.uniform(9.0, 18.0)
                p = start_xyz + np.array([dist * np.cos(ang), dist * np.sin(ang), self.rng.uniform(-1.5, 1.0)])
                p[2] = np.clip(p[2], self.min_z + 0.4, self.max_z - 0.5)
                anchors.append(p)

        self.school_anchors = np.asarray(anchors[: self.n_schools], dtype=np.float64)
        self.school_orbit_r = self.rng.uniform(2.2, 4.5, size=self.n_schools)
        self.school_orbit_w = self.rng.uniform(0.14, 0.28, size=self.n_schools) * self.rng.choice([-1.0, 1.0], size=self.n_schools)
        self.school_phase = self.rng.uniform(0.0, 2 * np.pi, size=self.n_schools)
        self.school_species = [species_pool[k % len(species_pool)] for k in range(self.n_schools)]

        for i in range(self.n_fish):
            k = i % self.n_schools
            self.fish_school[i] = k
            sp = FISH_SPECIES[self.school_species[k]]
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
            self.has_stripe[i] = (self.school_species[k] in ("sardine", "reef_gold", "snapper"))

            offset = self.rng.normal([0.0, 0.0, 0.0], [1.4, 1.4, 0.45])
            self.pos[i] = self.school_anchors[k] + offset
            self.pos[i, 2] = np.clip(self.pos[i, 2], self.min_z, self.max_z)
            h0 = self.rng.uniform(0.0, 2 * np.pi)
            self.vel[i] = self.base_speed[i] * np.array([np.cos(h0), np.sin(h0), self.rng.uniform(-0.08, 0.08)])

        self.configured = True

    def step(self, dt, auv_pose=None):
        """Advance 3D boids schooling dynamics by dt seconds."""
        if not self.configured or dt <= 0:
            return
        self.t_sim += dt

        auv_pos = None
        auv_fwd = None
        if auv_pose is not None:
            auv_pos = np.asarray(auv_pose[:3, 3], dtype=np.float64)
            auv_fwd = np.asarray(auv_pose[:3, 0], dtype=np.float64)

        # In manual mode, softly recycle schools that fall far behind the AUV
        if self.manual_recycle and auv_pos is not None:
            for k in range(self.n_schools):
                if np.linalg.norm(self.school_anchors[k] - auv_pos) > 32.0:
                    ang = np.arctan2(auv_fwd[1], auv_fwd[0]) + self.rng.uniform(-0.7, 0.7)
                    dist = self.rng.uniform(16.0, 22.0)
                    new_a = auv_pos + np.array([dist * np.cos(ang), dist * np.sin(ang), self.rng.uniform(-1.0, 0.8)])
                    new_a[2] = np.clip(new_a[2], self.min_z + 0.4, self.max_z - 0.5)
                    delta = new_a - self.school_anchors[k]
                    self.school_anchors[k] = new_a
                    mask_k = (self.fish_school == k)
                    self.pos[mask_k] += delta
                    self.pos[mask_k, 2] = np.clip(self.pos[mask_k, 2], self.min_z, self.max_z)

        # Moving patrol attractors per school
        ang_s = self.school_phase + self.school_orbit_w * self.t_sim
        targets = self.school_anchors.copy()
        targets[:, 0] += self.school_orbit_r * np.cos(ang_s)
        targets[:, 1] += self.school_orbit_r * np.sin(ang_s)
        targets[:, 2] += 0.45 * np.sin(0.6 * ang_s)
        targets[:, 2] = np.clip(targets[:, 2], self.min_z + 0.3, self.max_z - 0.3)

        # Smooth random wander
        self.wander = 0.94 * self.wander + self.rng.normal(0.0, 0.35, size=(self.n_fish, 3)) * np.sqrt(dt)

        # Compute per-school centroids & mean velocities
        accel = np.zeros_like(self.vel)
        for k in range(self.n_schools):
            m = (self.fish_school == k)
            if not np.any(m):
                continue
            pts = self.pos[m]
            vels = self.vel[m]
            centroid = np.mean(pts, axis=0)
            mean_vel = np.mean(vels, axis=0)

            # Attraction to patrol target + school cohesion + alignment
            accel[m] += 0.65 * (targets[k] - pts) + 0.35 * (centroid - pts) + 0.45 * (mean_vel - vels)

            # Pairwise separation within school
            if len(pts) > 1:
                diff = pts[:, None, :] - pts[None, :, :]
                dist2 = np.sum(diff ** 2, axis=-1) + 1e-6
                close = (dist2 < 0.72 ** 2) & (dist2 > 1e-5)
                sep = np.sum(diff * (close[..., None] / dist2[..., None]), axis=1)
                accel[m] += 0.55 * sep

        # Mild AUV avoidance so fish veer around the vehicle instead of clipping the lens
        if auv_pos is not None:
            d_auv = self.pos - auv_pos[None, :]
            dist_auv = np.linalg.norm(d_auv, axis=1)
            near = dist_auv < 2.3
            if np.any(near):
                push = d_auv[near] / np.maximum(dist_auv[near, None], 0.15)
                accel[near] += push * (2.6 * (2.3 - dist_auv[near, None]))

        # Vertical water-column bounds
        low = self.pos[:, 2] < (self.min_z + 0.4)
        high = self.pos[:, 2] > (self.max_z - 0.4)
        accel[low, 2] += 1.8 * ((self.min_z + 0.4) - self.pos[low, 2])
        accel[high, 2] -= 1.8 * (self.pos[high, 2] - (self.max_z - 0.4))

        accel += self.wander
        self.vel += accel * dt

        # Clamp vertical pitch & cruising speed
        horiz = np.hypot(self.vel[:, 0], self.vel[:, 1])
        self.vel[:, 2] = np.clip(self.vel[:, 2], -0.35 * horiz, 0.35 * horiz)
        spd = np.linalg.norm(self.vel, axis=1, keepdims=True)
        desired = self.base_speed[:, None]
        self.vel = self.vel / np.maximum(spd, 1e-6) * np.clip(spd, 0.75 * desired, 1.35 * desired)

        self.pos += self.vel * dt
        self.pos[:, 2] = np.clip(self.pos[:, 2], self.min_z, self.max_z)
        self.tail_phase = (self.tail_phase + self.tail_freq * dt) % (2.0 * np.pi)

    def _world_to_cam_basis(self, pose):
        """Return camera origin in world space and R_cam_world (rows = cam x/right, y/down, z/fwd)."""
        T = np.asarray(pose, dtype=np.float64)
        R_frd_world = T[:3, :3]  # cols: forward, right, down in world
        O_agent_w = T[:3, 3]
        O_cam_w = O_agent_w + R_frd_world @ self.cam_loc_frd

        ct, st = np.cos(self.tilt_rad), np.sin(self.tilt_rad)
        # Rows express camera axes [right, down, optical] in agent FRD coords
        R_cam_frd = np.array([
            [0.0, 1.0, 0.0],
            [-st, 0.0, ct],
            [ct,  0.0, st],
        ], dtype=np.float64)
        R_cam_world = R_cam_frd @ R_frd_world.T
        return O_cam_w, R_cam_world

    @staticmethod
    def _fish_world_axes(vel_vec):
        """Orthonormal local fish basis columns in world space: [forward, right, dorsal_up]."""
        fwd = vel_vec / max(np.linalg.norm(vel_vec), 1e-6)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, world_up)
        rn = np.linalg.norm(right)
        if rn < 1e-5:
            right = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            right /= rn
        up = np.cross(right, fwd)
        up /= max(np.linalg.norm(up), 1e-6)
        return np.column_stack([fwd, right, up])

    def render(self, rgb_raw, depth_raw, sonar_raw, pose, turbidity="clean", lighting="noon", water_color="coastal"):
        """Overlay the 3D fish school onto RGB, depth map, and imaging sonar."""
        if not self.configured:
            return rgb_raw, depth_raw, sonar_raw

        rgb_out = rgb_raw.copy()
        depth_out = depth_raw.astype(np.float32).copy()
        sonar_out = sonar_raw.astype(np.float32).copy()
        depth_bg = depth_raw.astype(np.float32)

        O_cam_w, R_cam_world = self._world_to_cam_basis(pose)

        # Underwater fog & lighting parameters aligned with TURBIDITY_PRESETS / LIGHTING_PRESETS
        fog_depth_eff = {"clean": 19.0, "moderate": 10.5, "turbid": 6.0, "murky": 3.6}[turbidity]
        light_gain = {"noon": 1.00, "morning": 0.82, "dusk": 0.45, "night": 0.10}[lighting]
        water_col_rgb = (
            0.55 * np.array(TURBIDITY_PRESETS[turbidity]["color"], dtype=np.float32)
            + 0.45 * np.array(WATER_COLOR_PRESETS[water_color], dtype=np.float32)
        ) * 255.0 * max(light_gain, 0.20)
        sun_dir_cam = R_cam_world @ np.array([0.20, 0.15, 0.97], dtype=np.float64)

        # Transform all fish centers into camera space and sort back-to-front (painter's order)
        P_cam_all = (self.pos - O_cam_w[None, :]) @ R_cam_world.T
        order = np.argsort(-P_cam_all[:, 2])

        for idx in order:
            pc = P_cam_all[idx]
            zc = pc[2]
            L = self.length[idx]
            H_f = L * self.h_ratio[idx]
            W_f = L * self.w_ratio[idx]

            # ------------------------------------------------------------------
            # 1) Camera RGB + Ground-Truth Depth Projection
            # ------------------------------------------------------------------
            if 0.40 < zc < 26.0:
                u_c = self.W * 0.5 + self.f * (pc[0] / zc)
                v_c = self.H * 0.5 + self.f * (pc[1] / zc)
                rad_px = int(np.ceil(self.f * (0.78 * L) / max(zc - 0.5 * L, 0.25))) + 2

                u0 = max(0, int(np.floor(u_c)) - rad_px)
                u1 = min(self.W, int(np.ceil(u_c)) + rad_px + 1)
                v0 = max(0, int(np.floor(v_c)) - rad_px)
                v1 = min(self.H, int(np.ceil(v_c)) + rad_px + 1)

                if (u1 - u0) >= 2 and (v1 - v0) >= 2:
                    R_fish_w = self._fish_world_axes(self.vel[idx])
                    R_fish_cam = R_cam_world @ R_fish_w  # cols: fish fwd, right, up in cam frame
                    R_cf = R_fish_cam.T                  # cam -> fish local

                    vv, uu = np.mgrid[v0:v1, u0:u1]
                    xn = (uu - self.W * 0.5) / self.f
                    yn = (vv - self.H * 0.5) / self.f
                    # Camera rays d_cam = [xn, yn, 1] -> P_cam = t * d_cam (t = planar z_cam)
                    d_cam = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
                    d_fish = d_cam @ R_cf.T
                    o_fish = R_cf @ (-pc)

                    # Fusiform body ellipsoid centered at lx = +0.05*L
                    a, b, c = 0.42 * L, 0.50 * W_f, 0.50 * H_f
                    ox_s = (o_fish[0] - 0.05 * L) / a
                    oy_s = o_fish[1] / b
                    oz_s = o_fish[2] / c
                    dx_s = d_fish[..., 0] / a
                    dy_s = d_fish[..., 1] / b
                    dz_s = d_fish[..., 2] / c

                    qa = dx_s ** 2 + dy_s ** 2 + dz_s ** 2
                    qb = 2.0 * (ox_s * dx_s + oy_s * dy_s + oz_s * dz_s)
                    qc = ox_s ** 2 + oy_s ** 2 + oz_s ** 2 - 1.0
                    disc = qb ** 2 - 4.0 * qa * qc

                    body_hit = disc > 0.0
                    t_body = np.full(vv.shape, np.inf, dtype=np.float32)
                    if np.any(body_hit):
                        sqrt_d = np.sqrt(np.maximum(disc, 0.0))
                        t0 = (-qb - sqrt_d) / (2.0 * qa)
                        valid_b = body_hit & (t0 > 0.35)
                        t_body = np.where(valid_b, t0.astype(np.float32), np.inf)

                    # Caudal (forked tail) + dorsal fins on the undulating sagittal plane
                    t_fin = np.full(vv.shape, np.inf, dtype=np.float32)
                    tail_sway = 0.075 * L * np.sin(self.tail_phase[idx])
                    dy_f = d_fish[..., 1]
                    plane_ok = np.abs(dy_f) > 0.04
                    is_tail = np.zeros(vv.shape, dtype=bool)
                    is_dorsal = np.zeros(vv.shape, dtype=bool)

                    if np.any(plane_ok):
                        tp = np.where(plane_ok, (-o_fish[1] + 0.5 * tail_sway) / np.where(plane_ok, dy_f, 1.0), np.inf)
                        tp_safe = np.where(plane_ok, tp, 0.0)
                        lx_p = o_fish[0] + tp_safe * d_fish[..., 0]
                        lz_p = o_fish[2] + tp_safe * d_fish[..., 2]
                        # Tail fin: peduncle (-0.33*L) flaring to forked trailing edge (-0.58*L)
                        in_tail_x = (tp > 0.35) & (lx_p >= -0.58 * L) & (lx_p <= -0.32 * L)
                        frac = np.clip((-0.32 * L - lx_p) / (0.26 * L), 0.0, 1.0)
                        half_span = (0.14 * H_f) + (0.64 * H_f) * frac
                        fork_cut = (0.34 * H_f) * np.maximum(0.0, (frac - 0.38) / 0.62)
                        is_tail = plane_ok & in_tail_x & (np.abs(lz_p) <= half_span) & (np.abs(lz_p) >= fork_cut)

                        # Dorsal fin along the upper back
                        in_dors_x = (tp > 0.35) & (lx_p >= -0.18 * L) & (lx_p <= 0.14 * L)
                        dors_top = 0.50 * H_f + 0.38 * H_f * (1.0 - np.abs(lx_p + 0.02 * L) / (0.18 * L))
                        is_dorsal = plane_ok & in_dors_x & (lz_p >= 0.35 * H_f) & (lz_p <= dors_top)

                        fin_mask = is_tail | is_dorsal
                        t_fin = np.where(fin_mask, tp.astype(np.float32), np.inf)

                    z_fish = np.minimum(t_body, t_fin)
                    vis = np.isfinite(z_fish) & (z_fish < depth_out[v0:v1, u0:u1]) & (z_fish < depth_bg[v0:v1, u0:u1])

                    if np.any(vis):
                        use_body = vis & (t_body <= t_fin)
                        use_fin = vis & ~use_body

                        # Compute local surface coords & shading only on visible pixels (no inf/nan ops)
                        px_col = np.zeros((*vv.shape, 3), dtype=np.float32)

                        if np.any(use_body):
                            tb_v = t_body[use_body]
                            df_v = d_fish[use_body]
                            lx_b = o_fish[0] + tb_v * df_v[:, 0]
                            ly_b = o_fish[1] + tb_v * df_v[:, 1]
                            lz_b = o_fish[2] + tb_v * df_v[:, 2]

                            nx_f = (lx_b - 0.05 * L) / (a * a)
                            ny_f = ly_b / (b * b)
                            nz_f = lz_b / (c * c)
                            n_len = np.sqrt(nx_f ** 2 + ny_f ** 2 + nz_f ** 2) + 1e-6
                            n_fish = np.stack([nx_f / n_len, ny_f / n_len, nz_f / n_len], axis=-1)
                            n_cam = n_fish @ R_fish_cam.T
                            ndotl = np.clip(n_cam @ sun_dir_cam, 0.0, 1.0)
                            shade = (0.35 + 0.65 * ndotl)[:, None]

                            # Counter-shading (dorsal dark -> belly silver)
                            vert_t = np.clip((lz_b / H_f) + 0.5, 0.0, 1.0)[:, None]
                            body_rgb = self.belly_col[idx] * (1.0 - vert_t) + self.back_col[idx] * vert_t

                            if self.has_stripe[idx]:
                                stripe_w = np.exp(-((lz_b - 0.02 * H_f) / (0.14 * H_f)) ** 2)[:, None]
                                body_rgb = body_rgb * (1.0 - 0.45 * stripe_w) + self.stripe_col[idx] * (0.45 * stripe_w)

                            # Eye spot near head
                            eye_d2 = ((lx_b - 0.30 * L) / (0.045 * L)) ** 2 + ((lz_b - 0.14 * H_f) / (0.14 * H_f)) ** 2
                            is_iris = eye_d2 < 1.3
                            is_pupil = eye_d2 < 0.45
                            body_rgb[is_iris] = np.array([215.0, 210.0, 185.0], dtype=np.float32)
                            body_rgb[is_pupil] = np.array([15.0, 18.0, 22.0], dtype=np.float32)

                            px_col[use_body] = body_rgb * shade

                        if np.any(use_fin):
                            fin_shade = 0.78 if lighting != "night" else 0.30
                            px_col[use_fin] = self.fin_col[idx] * fin_shade

                        # Apply lighting + night flashlight cone + underwater turbidity fog
                        local_gain = np.full(vv.shape, light_gain, dtype=np.float32)
                        if lighting == "night":
                            r_ang = np.hypot(xn, yn)
                            cone = np.exp(-(r_ang / 0.45) ** 2) * np.exp(-z_fish / 12.0)
                            local_gain = np.clip(local_gain + 0.90 * cone, 0.05, 1.0)

                        lit_rgb = px_col * local_gain[..., None]
                        fog_f = (1.0 - np.exp(-np.where(vis, z_fish, 0.0) / fog_depth_eff))[..., None]
                        final_rgb = lit_rgb * (1.0 - fog_f) + water_col_rgb * fog_f

                        # Smooth 1px silhouette coverage for RGB, exact depth update
                        alpha = np.where(use_body, 1.0, np.where(use_fin, 0.85, 0.0)).astype(np.float32)[..., None]
                        bg_patch = rgb_out[v0:v1, u0:u1].astype(np.float32)
                        rgb_out[v0:v1, u0:u1] = np.clip(final_rgb * alpha + bg_patch * (1.0 - alpha), 0, 255).astype(np.uint8)
                        depth_out[v0:v1, u0:u1] = np.where(vis, z_fish, depth_out[v0:v1, u0:u1])

            # ------------------------------------------------------------------
            # 2) Imaging Sonar Acoustic Return Projection
            # ------------------------------------------------------------------
            ps = self.R_sonar_cam @ (pc - self.sonar_t_cam)
            r_center = float(np.linalg.norm(ps))
            if self.r_min <= r_center <= self.r_max:
                az_c = float(np.degrees(np.arctan2(ps[0], ps[2])))
                el_c = float(np.degrees(np.arctan2(ps[1], np.hypot(ps[0], ps[2]))))
                if abs(az_c) <= self.az_deg * 0.5 and abs(el_c) <= self.el_deg * 0.5:
                    # Occlusion check against camera depth when inside camera FOV
                    occluded = False
                    if pc[2] > 0.3:
                        uc = int(round(self.W * 0.5 + self.f * (pc[0] / pc[2])))
                        vc = int(round(self.H * 0.5 + self.f * (pc[1] / pc[2])))
                        if 0 <= uc < self.W and 0 <= vc < self.H:
                            if depth_bg[vc, uc] + 0.25 < pc[2]:
                                occluded = True
                    if occluded:
                        continue

                    R_fish_w = self._fish_world_axes(self.vel[idx])
                    fwd_sonar = self.R_sonar_cam @ (R_cam_world @ R_fish_w[:, 0])
                    view_dir = ps / max(r_center, 1e-6)
                    # Broadside aspect yields stronger swim-bladder backscatter than head/tail-on
                    broadside = float(np.sqrt(max(0.0, 1.0 - np.dot(fwd_sonar, view_dir) ** 2)))
                    base_strength = (0.11 + 0.14 * broadside) * (0.75 + 0.55 * (L / 0.35)) * np.exp(-0.02 * r_center)

                    # Scatter points along body length (swim bladder centered slightly forward at +0.08*L)
                    offsets_s = np.array([-0.40, -0.20, 0.00, 0.15, 0.35], dtype=np.float64)
                    weights_s = np.array([0.35, 0.65, 0.95, 1.00, 0.55], dtype=np.float32)

                    for s_off, w_s in zip(offsets_s, weights_s):
                        p_pt = ps + (s_off * L) * fwd_sonar
                        r_p = float(np.linalg.norm(p_pt))
                        if not (self.r_min <= r_p <= self.r_max):
                            continue
                        az_p = float(np.degrees(np.arctan2(p_pt[0], p_pt[2])))
                        el_p = float(np.degrees(np.arctan2(p_pt[1], np.hypot(p_pt[0], p_pt[2]))))
                        if abs(az_p) > self.az_deg * 0.5 or abs(el_p) > self.el_deg * 0.5:
                            continue

                        row_f = (r_p - self.r_min) / (self.r_max - self.r_min) * (self.n_r - 1)
                        az_mapped = -az_p if self.flip_az else az_p
                        col_f = (az_mapped + self.az_deg * 0.5) / self.az_deg * (self.n_az - 1)

                        # Acoustic PSF width in range & azimuth bins
                        sig_r = 1.35
                        sig_az = max(1.25, min(3.5, 10.0 / max(r_p, 1.5)))
                        r0 = max(0, int(np.floor(row_f - 3 * sig_r)))
                        r1 = min(self.n_r, int(np.ceil(row_f + 3 * sig_r)) + 1)
                        c0 = max(0, int(np.floor(col_f - 3 * sig_az)))
                        c1 = min(self.n_az, int(np.ceil(col_f + 3 * sig_az)) + 1)
                        if r1 <= r0 or c1 <= c0:
                            continue

                        rr, cc = np.mgrid[r0:r1, c0:c1]
                        psf = np.exp(-0.5 * (((rr - row_f) / sig_r) ** 2 + ((cc - col_f) / sig_az) ** 2)).astype(np.float32)
                        speckle = self.rng.uniform(0.85, 1.15, size=psf.shape).astype(np.float32)
                        echo = np.clip(base_strength * w_s * psf * speckle, 0.0, 0.38)
                        sonar_out[r0:r1, c0:c1] = np.maximum(sonar_out[r0:r1, c0:c1], echo)

        return rgb_out, depth_out, sonar_out


fish_sim = FishSchoolSimulator(
    n_fish=args.fish_count,
    n_schools=args.fish_schools,
    seabed_z=-19.1,
    seed=args.fish_seed,
) if args.fish else None


# ==============================================================================
# Scenario & Rig Setup
# ==============================================================================
rig.SONAR["RangeMax"] = float(args.sonar_range)
scenario = holoocean.packagemanager.get_scenario(rig.SCENARIO)
scenario["package_name"] = "Ocean"
agent = rig.apply(scenario)

# In PierHarbor, seabed near the pier dock sits at z ≈ -19.1m.
# Desired altitude h means z = -19.1 + h.
# For altitude = 3.5m, initial z ≈ -15.6m.
SEABED_DATUM_Z = -19.1
desired_start_z = SEABED_DATUM_Z + args.altitude

# Starting positions for each session
SESSION_START_POSES = {
    "pier":   ([486.0, -632.0, desired_start_z], 135.0),
    "seabed": ([486.0, -665.0, desired_start_z], 90.0),
    "kelp":   ([495.0, -642.0, desired_start_z], 150.0),
    "mixed":  ([486.0, -632.0, desired_start_z], 135.0),
    "manual": ([486.0, -632.0, desired_start_z], 135.0),
}

start_pos, start_yaw = SESSION_START_POSES[args.session]
if args.start:
    start_pos, start_yaw = [args.start[0], args.start[1], desired_start_z], args.start[2]
agent["location"] = list(start_pos)
agent["rotation"] = [0.0, 0.0, start_yaw]

# Constants & Motion Settings
DT = 1.0 / rig.TICKS_PER_SEC
SPEED = float(args.speed)
TURN = float(args.turn_speed)
LEASH = float(args.leash)
YAW_LEASH = float(args.turn_speed)
R_MIN = rig.SONAR["RangeMin"]
R_MAX = rig.SONAR["RangeMax"]
AZ_DEG = rig.SONAR["Azimuth"]
N_R, N_AZ = rig.SONAR["RangeBins"], rig.SONAR["AzimuthBins"]
FLIP_AZIMUTH = True
REQUIRED_SENSORS = ["FrontCamera", "DepthCam", "ImagingSonar", "PoseSensor"]


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


# ==============================================================================
# Session Trajectory Generators
# ==============================================================================
def make_pier_closeup_waypoints(start_xyz, alt_z, laps=1):
    """Session 1: Pier close-up.

    Keeps the pier in the middle of the camera and sonar view at 3-4m altitude.
    Traverses Side A (East face), rounds the pier end, and sweeps Side B (West face).
    """
    waypoints = []
    x0, y0, _ = start_xyz
    z = alt_z

    for _ in range(laps):
        # --- Side A: East face of pier, looking West-Southwest at the columns ---
        waypoints.append(np.array([484.0, -630.0, z, 0.0, 0.0, 135.0]))
        waypoints.append(np.array([480.0, -626.0, z, 0.0, 0.0, 135.0]))
        waypoints.append(np.array([476.0, -622.0, z, 0.0, 0.0, 135.0]))

        # --- Round the pier end ---
        waypoints.append(np.array([473.0, -621.0, z, 0.0, 0.0, 45.0]))
        waypoints.append(np.array([475.0, -618.0, z, 0.0, 0.0, 0.0]))
        waypoints.append(np.array([479.0, -617.0, z, 0.0, 0.0, -45.0]))

        # --- Side B: West face of pier, looking East-Northeast back along columns ---
        waypoints.append(np.array([482.0, -620.0, z, 0.0, 0.0, -45.0]))
        waypoints.append(np.array([486.0, -624.0, z, 0.0, 0.0, -45.0]))
        waypoints.append(np.array([490.0, -628.0, z, 0.0, 0.0, -45.0]))

        # --- Round back to starting face ---
        waypoints.append(np.array([489.0, -632.0, z, 0.0, 0.0, 135.0]))

    return waypoints


def make_seabed_only_waypoints(start_xyz, alt_z, laps=1):
    """Session 2: Seabed only.

    Away from the pier (y <= -660m), 2-5m altitude, multi-directional grid.
    Observes varying bathymetry, sediment textures, and slopes without dock obstacles.
    """
    waypoints = []
    z = alt_z

    for lap in range(laps):
        # Multi-directional grid over open seabed
        # Direction 1: South-East track
        waypoints.append(np.array([486.0, -665.0, z, 0.0, 0.0, 90.0]))
        waypoints.append(np.array([486.0, -678.0, z, 0.0, 0.0, 90.0]))

        # Direction 2: Cross-track East
        waypoints.append(np.array([494.0, -678.0, z + 0.5, 0.0, 0.0, 0.0]))

        # Direction 3: North-West reverse track
        waypoints.append(np.array([494.0, -665.0, z + 0.5, 0.0, 0.0, -90.0]))

        # Direction 4: Diagonal survey line
        waypoints.append(np.array([502.0, -675.0, z - 0.5, 0.0, 0.0, 45.0]))
        waypoints.append(np.array([490.0, -665.0, z, 0.0, 0.0, -135.0]))

    return waypoints


def make_kelp_waypoints(start_xyz, alt_z, laps=1):
    """Session 3: Kelp.

    Moves through the dense seaweed/kelp beds along the underwater slopes.
    Operates at 2.5-3.5m altitude through organic canopy and anchorage zones.
    """
    waypoints = []
    z = alt_z

    for _ in range(laps):
        # Navigates the kelp canopy corridor
        waypoints.append(np.array([495.0, -642.0, z, 0.0, 0.0, 150.0]))
        waypoints.append(np.array([498.0, -636.0, z - 0.4, 0.0, 0.0, 120.0]))
        waypoints.append(np.array([503.0, -631.0, z - 0.4, 0.0, 0.0, 90.0]))
        waypoints.append(np.array([507.0, -635.0, z, 0.0, 0.0, -30.0]))
        waypoints.append(np.array([503.0, -642.0, z + 0.3, 0.0, 0.0, -90.0]))
        waypoints.append(np.array([496.0, -645.0, z, 0.0, 0.0, -150.0]))

    return waypoints


def make_mixed_waypoints(start_xyz, alt_z, laps=1):
    """Session 4: Mixed.

    Smoothly transitions between all three conditions:
    Pier columns -> Kelp vegetation -> Open seabed -> Transition back.
    """
    waypoints = []
    z = alt_z

    for _ in range(laps):
        # Stage 1: Pier column sweep
        waypoints.append(np.array([486.0, -632.0, z, 0.0, 0.0, 135.0]))
        waypoints.append(np.array([480.0, -626.0, z, 0.0, 0.0, 135.0]))

        # Stage 2: Turn and transition into the Kelp bed
        waypoints.append(np.array([490.0, -630.0, z, 0.0, 0.0, 45.0]))
        waypoints.append(np.array([498.0, -635.0, z - 0.4, 0.0, 0.0, 90.0]))
        waypoints.append(np.array([504.0, -642.0, z - 0.4, 0.0, 0.0, 120.0]))

        # Stage 3: Transition out into Open Seabed
        waypoints.append(np.array([500.0, -655.0, z, 0.0, 0.0, 90.0]))
        waypoints.append(np.array([490.0, -670.0, z + 0.5, 0.0, 0.0, 90.0]))

        # Stage 4: Return circuit back to pier boundary
        waypoints.append(np.array([482.0, -655.0, z, 0.0, 0.0, -90.0]))
        waypoints.append(np.array([486.0, -635.0, z, 0.0, 0.0, -45.0]))

    return waypoints


# ==============================================================================
# Sonar Fan Map (Matplotlib Visualization)
# ==============================================================================
def fan_map(size=400):
    half = np.deg2rad(AZ_DEG) / 2
    X, Y = np.meshgrid(
        np.linspace(-R_MAX * np.sin(half), R_MAX * np.sin(half), size),
        np.linspace(R_MAX, 0, size),
    )
    R, TH = np.hypot(X, Y), np.arctan2(X, Y)
    ri = (R - R_MIN) / (R_MAX - R_MIN) * (N_R - 1)
    ai = (TH + half) / (2 * half) * (N_AZ - 1)
    valid = (ri >= 0) & (ri <= N_R - 1) & (ai >= 0) & (ai <= N_AZ - 1)
    ri = ri.round().astype(int).clip(0, N_R - 1)
    ai = ai.round().astype(int).clip(0, N_AZ - 1)
    if FLIP_AZIMUTH:
        ai = N_AZ - 1 - ai
    return ri, ai, valid, half

fan_ri, fan_ai, fan_valid, fan_half = fan_map()


# ==============================================================================
# Output Directories & Containers
# ==============================================================================
RUN = time.strftime(f"session_{args.session}_%Y%m%d_%H%M%S")
os.makedirs(RUN, exist_ok=True)
os.makedirs(f"{RUN}/rgb", exist_ok=True)
os.makedirs(f"{RUN}/sonar", exist_ok=True)

frames = []
trajectory = {"t": [], "pose": [], "vel": [], "target": []}
latest = {}
arrived = {}
n_saved = 0
tick = 0


def extract_depth_and_altitude(pose_matrix, dvl_reading, depth_img):
    """Calculate depth below surface and altitude above seabed."""
    vehicle_depth = float(-pose_matrix[2, 3])

    altitude = float("nan")
    # Priority 1: DVL range beams
    if dvl_reading is not None and len(dvl_reading) >= 7:
        beams = dvl_reading[3:7]
        valid_b = beams[~np.isnan(beams)]
        if len(valid_b):
            altitude = float(np.mean(valid_b) * np.cos(np.radians(22.5)))

    # Priority 2: Inferred from seabed datum
    if np.isnan(altitude):
        altitude = float(pose_matrix[2, 3] - SEABED_DATUM_Z)

    return vehicle_depth, altitude


# Per-tick cache so live display and save_frame share the same fish-rendered sensors
_rendered_cache = {"tick": -1, "rgb": None, "depth": None, "sonar": None}


def get_augmented_sensors(tick_id, sensor_dict):
    """Return (rgb_raw, depth_img, sonar) with optional fish simulation cached per tick."""
    if _rendered_cache["tick"] == tick_id and _rendered_cache["rgb"] is not None:
        return _rendered_cache["rgb"], _rendered_cache["depth"], _rendered_cache["sonar"]

    rgb_raw = sensor_dict["FrontCamera"][..., 2::-1].copy()
    depth_img = sensor_dict["DepthCam"]["depth"].astype(np.float32).copy()
    sonar = np.asarray(sensor_dict["ImagingSonar"], dtype=np.float32).copy()

    if fish_sim is not None and "PoseSensor" in sensor_dict:
        rgb_raw, depth_img, sonar = fish_sim.render(
            rgb_raw, depth_img, sonar, sensor_dict["PoseSensor"],
            turbidity=args.turbidity, lighting=args.lighting, water_color=args.water_color,
        )

    _rendered_cache["tick"] = tick_id
    _rendered_cache["rgb"] = rgb_raw
    _rendered_cache["depth"] = depth_img
    _rendered_cache["sonar"] = sonar
    return rgb_raw, depth_img, sonar


def save_frame():
    """Save a synchronised multi-modal data frame."""
    global n_saved
    missing = [k for k in REQUIRED_SENSORS if k not in latest]
    if missing:
        return False

    idx = n_saved
    pose = np.asarray(latest["PoseSensor"], dtype=np.float64).copy()
    rgb_raw, depth_img, sonar = get_augmented_sensors(tick, latest)
    vel = np.asarray(latest.get("VelocitySensor", np.full(3, np.nan)), dtype=np.float64).copy()
    dvl = latest.get("DVLSensor")

    vehicle_depth, altitude = extract_depth_and_altitude(pose, dvl, depth_img)

    # Apply optional physical particle/attenuation effects after fish compositing
    rgb = apply_marine_optical_effects(rgb_raw, depth_img, args.turbidity)

    # Save per-modality arrays
    np.save(f"{RUN}/rgb/frame_{idx:06d}.npy", rgb)
    np.save(f"{RUN}/sonar/frame_{idx:06d}.npy", sonar)

    valid_d = depth_img[depth_img < 50]
    frames.append({
        "index": idx,
        "t": tick * DT,
        "session": args.session,
        "depth_m": vehicle_depth,
        "altitude_m": altitude,
        "pose": pose.tolist(),
        "velocity": vel.tolist(),
        "depth_image_mean": float(np.nanmean(valid_d)) if len(valid_d) else float("nan"),
        "env_turbidity": args.turbidity,
        "env_lighting": args.lighting,
        "env_weather": args.weather,
        "fish": args.fish,
    })

    # Combined bundle (.npz)
    np.savez_compressed(
        f"{RUN}/frame_{idx:06d}.npz",
        rgb=rgb,
        depth_image=depth_img,
        sonar=sonar,
        pose=pose,
        vehicle_depth=np.float32(vehicle_depth),
        altitude=np.float32(altitude),
        velocity=vel,
        t=np.float64(tick * DT),
        env_state={
            "session": args.session,
            "turbidity": args.turbidity,
            "lighting": args.lighting,
            "water_color": args.water_color,
            "weather": args.weather,
            "particles": args.particles,
            "fish": args.fish,
            "fish_count": args.fish_count if args.fish else 0,
        },
    )
    n_saved += 1
    return True


def save_all():
    """Save trajectory and index files."""
    if trajectory["t"]:
        np.savez_compressed(
            f"{RUN}/trajectory.npz",
            t=np.asarray(trajectory["t"], dtype=np.float64),
            pose=np.asarray(trajectory["pose"], dtype=np.float64),
            vel=np.asarray(trajectory["vel"], dtype=np.float64),
            target=np.asarray(trajectory["target"], dtype=np.float64),
        )
        print(f"Saved trajectory ({len(trajectory['t'])} ticks) -> {RUN}/trajectory.npz")

    if frames:
        with open(f"{RUN}/frames.json", "w") as f:
            json.dump(frames, f, indent=2)
        with open(f"{RUN}/frames.csv", "w") as f:
            f.write("index,t,session,depth_m,altitude_m,x,y,z,turbidity,lighting\n")
            for fr in frames:
                p = fr["pose"]
                f.write(f"{fr['index']},{fr['t']:.4f},{fr['session']},"
                        f"{fr['depth_m']:.4f},{fr['altitude_m']:.4f},"
                        f"{p[0][3]:.4f},{p[1][3]:.4f},{p[2][3]:.4f},"
                        f"{fr['env_turbidity']},{fr['env_lighting']}\n")
        print(f"Saved {len(frames)} frames index -> {RUN}/frames.csv")


# Save meta.json
meta_out = rig.meta()
meta_out["note"] = args.note
meta_out["session"] = args.session
meta_out["target_altitude_m"] = args.altitude
meta_out["motion"] = {
    "speed_m_s": SPEED,
    "turn_speed_deg_s": TURN,
    "leash_m": LEASH,
}
meta_out["environment"] = {
    "turbidity": args.turbidity,
    "lighting": args.lighting,
    "water_color": args.water_color,
    "weather": args.weather,
    "particles": args.particles,
    "fish": args.fish,
    "fish_count": args.fish_count if args.fish else 0,
    "fish_schools": args.fish_schools if args.fish else 0,
}
json.dump(meta_out, open(f"{RUN}/meta.json", "w"), indent=2)


# ==============================================================================
# Live Display Setup
# ==============================================================================
show = not args.no_display

if show:
    for k in list(plt.rcParams):
        if k.startswith("keymap."):
            plt.rcParams[k] = []
    held = set()
    rec = {"on": True, "snap": False}

    def on_press(e):
        if not e.key:
            return
        k = e.key.lower()
        if k not in held:
            if k == "l": rec["on"] = not rec["on"]
            if k == "p": rec["snap"] = True
        held.add(k)

    def on_release(e):
        if e.key: held.discard(e.key.lower())

    plt.ion()
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.5))
    fig.canvas.mpl_connect("key_press_event", on_press)
    fig.canvas.mpl_connect("key_release_event", on_release)
    cam_im = ax[0].imshow(np.zeros((rig.H, rig.W, 3), np.uint8))
    ax[0].axis("off")
    dep_im = ax[1].imshow(np.zeros((rig.H, rig.W)), cmap="viridis", vmin=0, vmax=30)
    ax[1].axis("off"); ax[1].set_title("Depth Map (m)")
    son_im = ax[2].imshow(
        np.zeros(fan_ri.shape), cmap="gray", vmin=0, vmax=0.7,
        extent=[-R_MAX * np.sin(fan_half), R_MAX * np.sin(fan_half), 0, R_MAX],
    )
    ax[2].set_title(f"Imaging Sonar (fan, 0-{R_MAX:.0f} m)")
else:
    held = set()
    rec = {"on": True, "snap": False}
    fig = None


last_save_pos = None
last_save_yaw = None

def moved_enough(pos, yaw):
    if last_save_pos is None:
        return True
    return (np.linalg.norm(pos - last_save_pos) >= args.save_interval
            or abs(wrap(yaw - last_save_yaw)) >= args.save_interval_deg)


# ==============================================================================
# MAIN EXECUTION LOOP
# ==============================================================================
print("=" * 75)
print(f"SESSION       : {args.session.upper()}")
print(f"Altitude      : {args.altitude:.1f} m (start z = {desired_start_z:.1f} m)")
print(f"Motion        : Speed={SPEED:.1f} m/s | Turn={TURN:.1f}°/s | Leash={LEASH:.1f} m")
print(f"Environment   : Turbidity={args.turbidity} | Lighting={args.lighting} | Weather={args.weather}")
print(f"Sonar Range   : {R_MAX:.1f} m | Particles={args.particles} | Fish={args.fish}" +
      (f" ({args.fish_count} in {args.fish_schools} schools)" if args.fish else ""))
print(f"Output Folder : {RUN}/")
print("=" * 75)

with holoocean.make(scenario_cfg=scenario, show_viewport=show) as env:
    env.set_control_scheme("auv0", 1)  # PD Controller
    apply_environmental_conditions(env)

    s = env.tick()
    T = s["PoseSensor"]
    start_xyz = T[:3, 3].copy()
    start_yaw_deg = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))
    target = np.array([*start_xyz, 0.0, 0.0, start_yaw_deg])

    # Warm-up ticks
    print(f"Warming up ({args.warmup_ticks} ticks, settling environment and building sonar octree)...")
    sonar_max = 0.0
    for _ in range(args.warmup_ticks):
        env.act("auv0", target)
        s = env.tick()
        latest.update(s)
        if "ImagingSonar" in s:
            sonar_max = max(sonar_max, float(np.max(s["ImagingSonar"])))
    print(f"Warm-up complete. Sonar max return: {sonar_max:.4f}" +
          (" (OK, acoustic returns active)" if sonar_max > 0.02 else " (WARNING: low acoustic returns)"))

    # Waypoint generation based on selected session
    settled_xyz = s["PoseSensor"][:3, 3].copy()
    settled_alt_z = settled_xyz[2]

    if args.session == "pier":
        waypoints = make_pier_closeup_waypoints(settled_xyz, settled_alt_z, laps=args.laps)
        print(f"Pier close-up session: Generated {len(waypoints)} waypoints covering both sides of pier.")
    elif args.session == "seabed":
        waypoints = make_seabed_only_waypoints(settled_xyz, settled_alt_z, laps=args.laps)
        print(f"Seabed session: Generated {len(waypoints)} waypoints across open bathymetry.")
    elif args.session == "kelp":
        waypoints = make_kelp_waypoints(settled_xyz, settled_alt_z, laps=args.laps)
        print(f"Kelp session: Generated {len(waypoints)} waypoints traversing seaweed canopy.")
    elif args.session == "mixed":
        waypoints = make_mixed_waypoints(settled_xyz, settled_alt_z, laps=args.laps)
        print(f"Mixed session: Generated {len(waypoints)} waypoints transitioning pier -> kelp -> seabed.")
    else:
        waypoints = []
        print("Manual mode: Use WASD/QE/RF keys. L = toggle record, P = snap, X = quit.")

    if fish_sim is not None:
        settled_yaw = float(np.degrees(np.arctan2(s["PoseSensor"][1, 0], s["PoseSensor"][0, 0])))
        fish_sim.configure_area(settled_xyz, settled_yaw, waypoints=waypoints, session=args.session)
        print(f"Fish simulator active: {args.fish_count} fish across {args.fish_schools} dynamic schools.")

    wp_idx = 0
    auto_save_min_dt = 1.0 / max(args.auto_save_hz, 0.1)
    last_auto_save_t = -auto_save_min_dt
    running = True

    while running:
        if show and (not plt.fignum_exists(fig.number) or "x" in held):
            break

        T = s["PoseSensor"]
        cur = T[:3, 3].copy()
        cur_yaw = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))
        cur_depth, cur_alt = extract_depth_and_altitude(T, s.get("DVLSensor"), latest.get("DepthCam", {}).get("depth"))

        # Target Navigation
        if args.session == "manual":
            fwd  = (("w" in held) - ("s" in held)) * SPEED * DT
            side = (("q" in held) - ("e" in held)) * SPEED * DT
            up   = (("r" in held) - ("f" in held)) * SPEED * DT
            dyaw = (("a" in held) - ("d" in held)) * TURN * DT
            h = np.radians(target[5])
            target[0] += fwd * np.cos(h) - side * np.sin(h)
            target[1] += fwd * np.sin(h) + side * np.cos(h)
            target[2] += up
            target[5] += dyaw

            if " " in held:
                target[:3], target[5] = cur, cur_yaw
            off = target[:3] - cur
            n = np.linalg.norm(off)
            if n > LEASH:
                target[:3] = cur + off * (LEASH / n)
            target[5] = wrap(cur_yaw + np.clip(wrap(target[5] - cur_yaw), -YAW_LEASH, YAW_LEASH))

        else:
            # Automated Waypoint Controller
            if wp_idx < len(waypoints):
                wp = waypoints[wp_idx]
                delta = wp[:3] - cur
                dist = np.linalg.norm(delta)

                if dist < 0.85:
                    print(f"Reached waypoint {wp_idx + 1}/{len(waypoints)} "
                          f"(dist={dist:.2f}m, alt={cur_alt:.2f}m, depth={cur_depth:.2f}m)")
                    wp_idx += 1
                    if wp_idx >= len(waypoints):
                        print("Session trajectory complete!")
                        save_frame()
                        running = False
                        continue
                    wp = waypoints[wp_idx]
                    delta = wp[:3] - cur
                    dist = np.linalg.norm(delta)

                lead = min(LEASH, dist)
                direction = delta / max(dist, 1e-6)
                target[:3] = cur + direction * lead
                target[5] = wp[5]
            else:
                running = False
                continue

        env.act("auv0", target)
        s = env.tick()
        tick += 1
        if fish_sim is not None:
            fish_sim.step(DT, s.get("PoseSensor"))

        latest.update(s)
        latest["t"] = tick * DT
        pose = np.asarray(s["PoseSensor"], dtype=np.float64).copy()
        vel = np.asarray(s.get("VelocitySensor", np.full(3, np.nan)), dtype=np.float64).copy()

        trajectory["t"].append(tick * DT)
        trajectory["pose"].append(pose)
        trajectory["vel"].append(vel)
        trajectory["target"].append(np.asarray(target, dtype=np.float64).copy())

        # Decide Frame Recording
        should_save = False
        t_now = tick * DT

        if args.session == "manual":
            if rec["snap"]:
                should_save = True
                rec["snap"] = False
            elif rec["on"] and "ImagingSonar" in s and all(k in latest for k in REQUIRED_SENSORS):
                if moved_enough(cur, cur_yaw):
                    should_save = True
        else:
            if "ImagingSonar" in s and all(k in latest for k in REQUIRED_SENSORS):
                if moved_enough(cur, cur_yaw) or (t_now - last_auto_save_t >= auto_save_min_dt):
                    should_save = True

        if should_save:
            if save_frame():
                last_save_pos = cur.copy()
                last_save_yaw = cur_yaw
                last_auto_save_t = t_now
                if n_saved % 10 == 0 or n_saved == 1:
                    print(f"  [{args.session.upper()} Frame {n_saved:4d}] t={t_now:6.1f}s | "
                          f"depth={cur_depth:.2f}m | alt={cur_alt:.2f}m | yaw={cur_yaw:5.1f}° | "
                          f"vel={np.linalg.norm(vel):.2f}m/s")

        # Live Display
        if show:
            dirty = False
            if "FrontCamera" in s or "DepthCam" in s or "ImagingSonar" in s:
                if all(k in latest for k in REQUIRED_SENSORS):
                    aug_rgb, aug_depth, aug_sonar = get_augmented_sensors(tick, latest)
                else:
                    aug_rgb = latest["FrontCamera"][..., 2::-1] if "FrontCamera" in latest else None
                    aug_depth = latest["DepthCam"]["depth"] if "DepthCam" in latest else None
                    aug_sonar = latest.get("ImagingSonar")

                if "FrontCamera" in s and aug_rgb is not None:
                    disp_rgb = apply_marine_optical_effects(aug_rgb, aug_depth, args.turbidity) if (args.particles and aug_depth is not None) else aug_rgb
                    cam_im.set_data(disp_rgb)
                    dirty = True
                if "DepthCam" in s and aug_depth is not None:
                    dep_im.set_data(np.ma.masked_greater(aug_depth, 50))
                    dirty = True
                if "ImagingSonar" in s and aug_sonar is not None:
                    son_im.set_data(np.where(fan_valid, np.sqrt(aug_sonar[fan_ri, fan_ai]), 0))
                    dirty = True
            if dirty:
                v_mag = np.linalg.norm(vel)
                wp_txt = f"WP {wp_idx+1}/{len(waypoints)} " if waypoints and wp_idx < len(waypoints) else ""
                ax[0].set_title(
                    f"[{args.session.upper()}] frames={n_saved}  depth={cur_depth:.1f}m  alt={cur_alt:.1f}m\n"
                    f"{wp_txt}vel={v_mag:.2f}m/s  yaw={cur_yaw:.0f}°"
                )
                plt.pause(0.001)
            else:
                fig.canvas.flush_events()

# ==============================================================================
# Finalize & Summary
# ==============================================================================
save_all()
print("=" * 75)
print(f"DONE! {n_saved} multi-modal frames recorded in {RUN}/")
print(f"Session       : {args.session.upper()}")
print(f"Environment   : Turbidity={args.turbidity}, Lighting={args.lighting}, Weather={args.weather}")
print(f"Output files  :")
print(f"  - Frame bundles: {RUN}/frame_*.npz")
print(f"  - RGB images:    {RUN}/rgb/frame_*.npy")
print(f"  - Sonar arrays:  {RUN}/sonar/frame_*.npy")
print(f"  - Tabular index: {RUN}/frames.csv")
print(f"  - Trajectory:    {RUN}/trajectory.npz")
print("=" * 75)

