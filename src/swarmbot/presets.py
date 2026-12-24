"""Declarative mission preset table for swarmbot."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .swarm import (
    Cylinder,
    assign_slots,
    fibonacci_dome,
    fibonacci_sphere,
    launch_grid,
    sample_polyline,
    smoothstep,
    star_polygon,
)

CYAN = (60, 226, 255)
AMBER = (255, 184, 72)
MAGENTA = (255, 84, 214)


@dataclass
class Mission:
    """Runtime mission: start state and time-dependent slot targets."""

    start: np.ndarray
    targets: Callable[[float, np.ndarray], np.ndarray]
    groups: np.ndarray
    obstacles: tuple = ()
    gains: tuple[float, float] = (1.6, 2.6)
    consensus: float = 0.0
    drain: float = 1.0
    asset: Callable[[float], np.ndarray] | None = None
    coverage: Callable[[np.ndarray], float] | None = None
    error_ref: Callable[[float, np.ndarray], np.ndarray] | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.error_ref is None:
            self.error_ref = lambda t, tgt: tgt


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    tagline: str
    n: int
    duration: float
    sep: float
    comm: float
    build: Callable
    palette: tuple = (CYAN, AMBER, MAGENTA)
    camera: tuple[float, float] = (-55.0, 24.0)  # yaw, pitch (deg)
    moment: float = 0.85  # proof-sheet snapshot (fraction of mission)
    view: tuple = (0.0, 0.0, 9.0)  # camera look-at centre
    span: float = 34.0  # world width fitted into the frame
    trail: int = 28
    ribbons: bool = False
    follow: bool = False  # camera tracks swarm centroid in x


# --------------------------------------------------------------------------- 1 sphere morph
def _sphere(n: int, rng) -> Mission:
    start = launch_grid(n, spacing=2.3, z=1.2)
    lifted = start.copy()
    lifted[:, 2] = 5.0
    radius = 8.5
    sphere = fibonacci_sphere(n) * radius + np.array([0.0, 0.0, 13.0])
    perm = assign_slots(start, sphere)
    slots = sphere[perm]

    def targets(t, pos):
        lift = smoothstep((t - 0.4) / 3.0)
        base = start + (lifted - start) * lift
        m = smoothstep((t - 3.6) / 9.5)
        goal = slots
        return base + (goal - base) * m

    groups = (sphere[perm][:, 2] > 13.0).astype(int)
    m = Mission(start, targets, groups, error_ref=lambda t, tgt: slots)
    return m


# --------------------------------------------------------------------------- 2 search and rescue
AREA = 24.0  # half-size of the square search area (m)
SENSOR = 4.0


def _sar(n: int, rng) -> Mission:
    n_ring = n // 3
    n_lawn = n - n_ring
    start = launch_grid(n, spacing=2.3, z=1.2, center=(-AREA + 3.0, 0.0))
    ring_idx = np.arange(n_ring)
    cells = 48
    grid = np.zeros((cells, cells), dtype=bool)
    edges = np.linspace(-AREA, AREA, cells + 1)
    cx = 0.5 * (edges[:-1] + edges[1:])
    gx, gy = np.meshgrid(cx, cx, indexing="ij")

    lanes = 4
    passes = 2
    lane_w = 2 * AREA / lanes

    def lawn_targets(t):
        # abreast sweep: lanes advance together and reverse at each pass end (serpentine)
        prog = float(smoothstep((t - 2.0) / 20.5)) * passes
        k = min(int(prog), passes - 1)
        f = prog - k
        out = np.zeros((n_lawn, 3))
        for j in range(n_lawn):
            li = (j * lanes) // n_lawn
            fwd = (k + li) % 2 == 0
            x = (-AREA + 1.5 + (2 * AREA - 3.0) * f) if fwd else (AREA - 1.5 - (2 * AREA - 3.0) * f)
            y = -AREA + (li + 0.5) * lane_w + ((j % max(1, n_lawn // lanes)) - 0.5) * 0.0
            per = int(np.ceil(n_lawn / lanes))
            x += ((j % per) - (per - 1) / 2.0) * 2.8
            out[j] = (x, y, 7.0)
        return out

    def ring_targets(t):
        u = float(smoothstep((t - 2.0) / 20.0))
        out = np.zeros((n_ring, 3))
        rad = 2.5 + 21.0 * u
        for j in ring_idx:
            a = 2 * math.pi * j / n_ring + 2.4 * math.pi * u
            out[j] = (rad * math.cos(a), rad * math.sin(a), 11.5)
        return out

    def targets(t, pos):
        lift = float(smoothstep(t / 2.0))
        goal = np.vstack([lawn_targets(t), ring_targets(t)])
        return start + (goal - start) * lift

    def coverage(pos):
        pts = pos[pos[:, 2] > 3.0]
        if len(pts) == 0:
            return 100.0 * grid.mean()
        d2 = (gx[..., None] - pts[:, 0]) ** 2 + (gy[..., None] - pts[:, 1]) ** 2
        grid[...] |= (d2 < SENSOR**2).any(axis=2)
        return 100.0 * float(grid.mean())

    groups = np.concatenate([np.zeros(n_lawn, dtype=int), np.ones(n_ring, dtype=int)])
    return Mission(start, targets, groups, gains=(2.2, 3.0), coverage=coverage, extra={"grid": grid})


# --------------------------------------------------------------------------- 3 canyon corridor
PILLARS = (Cylinder(0.0, 9.2, 5.0, 20.0), Cylinder(0.0, -9.2, 5.0, 20.0))


def _canyon(n: int, rng) -> Mission:
    # cruise formation: slim column, 2 wide x 2 tall layers, stretched along x
    per_layer = int(math.ceil(n / 2))
    cols = 2
    rows = int(math.ceil(per_layer / cols))
    idx = np.arange(n)
    layer, k = idx // per_layer, idx % per_layer
    r, c = k // cols, k % cols
    form = np.stack([
        -(r - (rows - 1) / 2.0) * 2.2,
        (c - 0.5) * 2.0 + (layer - 0.5) * 0.6,
        9.0 + layer * 2.6,
    ], axis=1)
    start = form + np.array([-40.0, 0.0, 0.0])
    start[:, 2] = 1.2

    def centre(t):
        x = -40.0 + 5.2 * max(0.0, t - 1.5)
        return np.array([min(x, 40.0), 0.0, 0.0])

    def targets(t, pos):
        lift = float(smoothstep((t - 0.2) / 2.2))
        hover = form + np.array([-40.0, 0.0, 0.0])
        base = start + (hover - start) * lift
        return base + centre(t) - np.array([-40.0, 0.0, 0.0])

    groups = layer.astype(int)
    return Mission(start, targets, groups, obstacles=PILLARS, gains=(2.4, 3.1), consensus=0.05)


# --------------------------------------------------------------------------- 4 helix tower
def _helix(n: int, rng) -> Mission:
    start = launch_grid(n, spacing=2.3, z=1.2)
    strand = np.arange(n) % 2
    rank = np.arange(n) // 2
    per = np.bincount(strand, minlength=2)
    radius = 7.0
    turns = 2.0

    def helix_slots(t):
        out = np.zeros((n, 3))
        rise = 7.0 * float(smoothstep((t - 3.0) / 17.0))
        spin = 0.55 * max(0.0, t - 3.0)
        for i in range(n):
            s = strand[i]
            u = rank[i] / max(per[s] - 1, 1)
            a = u * turns * 2 * math.pi + s * math.pi + spin
            out[i] = (radius * math.cos(a), radius * math.sin(a), 4.0 + u * 16.0 + rise)
        return out

    first = helix_slots(3.0)
    perm = assign_slots(start, first)
    # reorder strands so drone i maps to slot perm[i]; store mapping
    inv = np.empty(n, dtype=int)
    inv[perm] = np.arange(n)

    def targets(t, pos):
        lift = float(smoothstep((t - 0.3) / 2.7))
        hover = start.copy()
        hover[:, 2] = 4.0
        base = start + (hover - start) * lift
        m = float(smoothstep((t - 3.0) / 6.0))
        slots = helix_slots(t)[perm]
        return base + (slots - base) * m

    return Mission(start, targets, strand[perm].astype(int), gains=(2.0, 2.9))


# --------------------------------------------------------------------------- 5 perimeter shield
def _asset_path(t: float) -> np.ndarray:
    u = max(0.0, t - 2.0)
    return np.array([-14.0 + 1.3 * u, 6.0 * math.sin(0.28 * u), 2.0])


def _shield(n: int, rng) -> Mission:
    asset0 = _asset_path(0.0)
    start = launch_grid(n, spacing=2.3, z=1.2, center=(asset0[0], asset0[1]))
    dome = fibonacci_dome(n)
    radius = 10.0
    slots0 = dome * radius + asset0
    perm = assign_slots(start, slots0)

    def targets(t, pos):
        a = _asset_path(t)
        spin = 0.25 * t
        c, s = math.cos(spin), math.sin(spin)
        d = dome[perm].copy()
        x = c * d[:, 0] - s * d[:, 1]
        y = s * d[:, 0] + c * d[:, 1]
        d[:, 0], d[:, 1] = x, y
        goal = d * radius + a
        goal[:, 2] = np.maximum(goal[:, 2], 1.5)
        m = float(smoothstep((t - 0.5) / 6.0))
        hover = start.copy()
        hover[:, 2] = 3.0
        lift = float(smoothstep(t / 2.0))
        base = start + (hover - start) * lift
        return base + (goal - base) * m

    groups = (dome[perm][:, 2] > 0.55).astype(int)
    return Mission(start, targets, groups, gains=(2.2, 3.0), asset=_asset_path)


# --------------------------------------------------------------------------- 6 lightshow star
def _star(n: int, rng) -> Mission:
    start = launch_grid(n, spacing=2.2, z=1.2)
    n_star = int(round(n * 0.7))
    n_ring = n - n_star
    star2 = sample_polyline(star_polygon(11.0, 4.6), n_star)
    star = np.stack([star2[:, 0], np.zeros(n_star), star2[:, 1] + 13.0], axis=1)
    ang = np.arange(n_ring) / n_ring * 2 * math.pi
    ring = np.stack([13.2 * np.cos(ang), 1.8 * np.sin(2 * ang), 13.0 + 13.2 * np.sin(ang)], axis=1)
    shape = np.vstack([star, ring])
    lifted = start.copy()
    lifted[:, 2] = 6.0
    perm = assign_slots(lifted, shape)
    slots = shape[perm]

    def targets(t, pos):
        lift = smoothstep((t - 0.3) / 3.0) 
        base = start + (lifted - start) * lift
        m = smoothstep((t - 3.2) / 8.0) 
        pulse = 1.0 + 0.05 * math.sin(1.4 * max(0.0, t - 11.2))
        tilt = 0.35 * math.sin(0.5 * max(0.0, t - 11.2))
        rel = slots - np.array([0.0, 0.0, 13.0])
        c, s = math.cos(tilt), math.sin(tilt)
        rot = rel.copy()
        rot[:, 0] = c * rel[:, 0] + s * rel[:, 1]
        rot[:, 1] = -s * rel[:, 0] + c * rel[:, 1]
        goal = rot * pulse + np.array([0.0, 0.0, 13.0])
        return base + (goal - base) * m

    is_ring = perm >= n_star
    return Mission(start, targets, is_ring.astype(int) * 2, gains=(1.8, 2.7), error_ref=lambda t, tgt: slots)


PRESETS: dict[str, Preset] = {
    p.key: p
    for p in (
        Preset("sphere-morph", "Sphere Morph", "Launch grid morphs into a geodesic sphere",
               48, 20.0, 1.8, 8.0, _sphere, camera=(-50.0, 18.0), moment=0.92, view=(0, 0, 9.5), span=34.0),
        Preset("search-and-rescue", "Search & Rescue", "Lawnmower lanes + expanding ring, coverage telemetry",
               36, 24.0, 2.0, 12.0, _sar, camera=(-40.0, 46.0), moment=0.62, view=(0, 0, 4.0), span=62.0, trail=40, ribbons=True),
        Preset("canyon-corridor", "Canyon Corridor", "High-speed transit through a dual-pillar canyon",
               32, 18.0, 1.6, 9.0, _canyon, camera=(-62.0, 26.0), moment=0.55, view=(0, 0, 9.0), span=46.0,
               trail=34, follow=True),
        Preset("helix-tower", "Helix Tower", "Rising double helix, phase-locked orbit",
               48, 22.0, 1.7, 8.5, _helix, camera=(-58.0, 14.0), moment=0.86, view=(0, 0, 15.0), span=40.0,
               trail=14, ribbons=True),
        Preset("perimeter-shield", "Perimeter Shield", "Dome shield re-balancing around a moving asset",
               42, 22.0, 1.9, 10.0, _shield, camera=(-48.0, 22.0), moment=0.75, view=(0, 0, 6.5), span=38.0,
               follow=True),
        Preset("lightshow-star", "Lightshow Star", "Night-sky star choreography with motion ribbons",
               56, 20.0, 1.5, 7.0, _star, camera=(-88.0, 8.0), moment=0.9, view=(0, 0, 12.0), span=36.0,
               trail=34, ribbons=True),
    )
}
PRESET_KEYS = tuple(PRESETS)


def list_presets() -> list[Preset]:
    return [PRESETS[k] for k in PRESET_KEYS]


def get_preset(key: str) -> Preset:
    try:
        return PRESETS[key]
    except KeyError:
        raise ValueError(f"unknown preset '{key}'; choose from {', '.join(PRESET_KEYS)}") from None
