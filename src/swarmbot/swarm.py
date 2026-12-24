"""Vectorised 3D multi-quadrotor swarm dynamics, APF avoidance and mesh graph."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MAX_ACC = 7.0  # m/s^2
MAX_SPEED = 6.5  # m/s


@dataclass(frozen=True)
class Cylinder:
    """Vertical cylindrical obstacle (e.g. a canyon pillar)."""

    x: float
    y: float
    radius: float
    height: float


@dataclass
class SwarmResult:
    """Recorded trajectory and telemetry of one swarm mission."""

    preset: str
    n: int
    dt_frame: float
    times: np.ndarray  # (F,)
    positions: np.ndarray  # (F, N, 3)
    velocities: np.ndarray  # (F, N, 3)
    targets: np.ndarray  # (F, N, 3)
    battery: np.ndarray  # (F, N)
    groups: np.ndarray  # (N,) LED colour group
    links: list = field(default_factory=list)  # per frame (E, 2) edge index pairs
    metrics: dict = field(default_factory=dict)
    obstacles: tuple = ()
    asset: np.ndarray | None = None  # (F, 3) protected asset path
    trail: int = 30

    @property
    def frames(self) -> int:
        return len(self.times)

    def frame_metrics(self, k: int) -> dict[str, float]:
        return {name: float(arr[k]) for name, arr in self.metrics.items()}


# --------------------------------------------------------------------------- geometry helpers
def fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = math.pi * (1.0 + 5.0**0.5) * i
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def fibonacci_dome(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1.0 - i / n * 0.94
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = math.pi * (1.0 + 5.0**0.5) * i
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def launch_grid(n: int, spacing: float = 2.4, z: float = 1.2, center=(0.0, 0.0)) -> np.ndarray:
    cols = int(math.ceil(math.sqrt(n * 1.35)))
    rows = int(math.ceil(n / cols))
    idx = np.arange(n)
    r, c = idx // cols, idx % cols
    x = (c - (cols - 1) / 2.0) * spacing + center[0]
    y = (r - (rows - 1) / 2.0) * spacing + center[1]
    return np.stack([x, y, np.full(n, z)], axis=1)


def star_polygon(outer: float, inner: float, points: int = 5) -> np.ndarray:
    ang = -math.pi / 2 + np.arange(points * 2) * math.pi / points
    rad = np.where(np.arange(points * 2) % 2 == 0, outer, inner)
    return np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1)


def sample_polyline(verts: np.ndarray, n: int, closed: bool = True) -> np.ndarray:
    v = np.vstack([verts, verts[:1]]) if closed else np.asarray(verts)
    seg = np.linalg.norm(np.diff(v, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = (np.arange(n) + 0.5) / n * cum[-1]
    out = np.empty((n, v.shape[1]))
    for k in range(v.shape[1]):
        out[:, k] = np.interp(s, cum, v[:, k])
    return out


def smoothstep(u):
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def assign_slots(points: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """Greedy nearest assignment: returns slot index per drone (a permutation)."""
    n = len(points)
    d = np.linalg.norm(points[:, None, :] - slots[None, :, :], axis=2)
    order = np.argsort(d, axis=None)
    out = np.full(n, -1, dtype=int)
    used = np.zeros(n, dtype=bool)
    done = 0
    for flat in order:
        i, j = divmod(int(flat), n)
        if out[i] < 0 and not used[j]:
            out[i] = j
            used[j] = True
            done += 1
            if done == n:
                break
    return out


# --------------------------------------------------------------------------- forces
def pairwise_repulsion(pos: np.ndarray, sep: float, influence: float = 2.2) -> np.ndarray:
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(dist, np.inf)
    rng = sep * influence
    d = np.maximum(dist, 0.05)
    mag = np.where(dist < rng, 3.2 * sep * (1.0 / d - 1.0 / rng) * (sep / d) ** 2, 0.0)
    mag = np.minimum(mag, 40.0)
    unit = diff / d[..., None]
    return (mag[..., None] * unit).sum(axis=1)


def obstacle_repulsion(pos: np.ndarray, obstacles, drone_radius: float, margin: float = 3.5) -> np.ndarray:
    force = np.zeros_like(pos)
    for ob in obstacles:
        dx = pos[:, 0] - ob.x
        dy = pos[:, 1] - ob.y
        horiz = np.hypot(dx, dy)
        clear = horiz - ob.radius - drone_radius
        below = pos[:, 2] < ob.height + drone_radius
        active = below & (clear < margin)
        c = np.maximum(clear, 0.05)
        mag = np.where(active, 2.4 * (1.0 / c - 1.0 / margin) / c**2, 0.0)
        mag = np.minimum(mag, 40.0)
        h = np.maximum(horiz, 1e-6)
        force[:, 0] += mag * dx / h
        force[:, 1] += mag * dy / h
        near_top = active & (pos[:, 2] > ob.height - 1.5)
        force[:, 2] += np.where(near_top, mag * 0.6, 0.0)
    return force


def project_separation(pos: np.ndarray, min_dist: float, obstacles, drone_radius: float, floor: float = 0.6,
                       iters: int = 60) -> np.ndarray:
    """Position projection enforcing inter-drone and obstacle clearance."""
    p = pos.copy()
    for _ in range(iters):
        moved = False
        diff = p[:, None, :] - p[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dist, np.inf)
        ii, jj = np.where(np.triu(dist < min_dist, 1))
        for a, b in zip(ii, jj, strict=True):
            d = dist[a, b]
            if d < 1e-9:
                axis = np.array([1.0, 0.0, 0.0])
                d = 1e-9
            else:
                axis = (p[a] - p[b]) / d
            push = 0.5 * (min_dist - d + 1e-4)
            p[a] += axis * push
            p[b] -= axis * push
            moved = True
        for ob in obstacles:
            dx = p[:, 0] - ob.x
            dy = p[:, 1] - ob.y
            horiz = np.hypot(dx, dy)
            need = ob.radius + drone_radius
            bad = (horiz < need) & (p[:, 2] < ob.height + drone_radius)
            for k in np.where(bad)[0]:
                h = horiz[k]
                ux, uy = (1.0, 0.0) if h < 1e-9 else (dx[k] / h, dy[k] / h)
                p[k, 0] += ux * (need - h + 1e-4)
                p[k, 1] += uy * (need - h + 1e-4)
                moved = True
        low = p[:, 2] < floor
        if low.any():
            p[low, 2] = floor
            moved = True
        if not moved:
            break
    return p


def min_separation(pos: np.ndarray) -> float:
    if len(pos) < 2:
        return float("inf")
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def mesh_graph(pos: np.ndarray, comm_range: float) -> tuple[np.ndarray, float, int]:
    """Return edges, algebraic connectivity (lambda_2 of the Laplacian) and component count."""
    n = len(pos)
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    adj = (d < comm_range).astype(float)
    np.fill_diagonal(adj, 0.0)
    lap = np.diag(adj.sum(axis=1)) - adj
    eig = np.linalg.eigvalsh(lap)
    lam2 = float(eig[1]) if n > 1 else 0.0
    comps = int(np.sum(eig < 1e-8))
    ii, jj = np.where(np.triu(adj > 0, 1))
    return np.stack([ii, jj], axis=1), max(lam2, 0.0), comps


# --------------------------------------------------------------------------- simulation
def simulate_swarm(spec, n: int | None = None, sep: float | None = None, comm: float | None = None,
                   seed: int = 7, fps: float = 10.0) -> SwarmResult:
    """Integrate the swarm for one mission preset and record frames at ``fps``."""
    rng = np.random.default_rng(seed)
    n = int(n if n is not None else spec.n)
    sep = float(sep if sep is not None else spec.sep)
    comm = float(comm if comm is not None else spec.comm)
    mission = spec.build(n, rng)
    pos = project_separation(mission.start + rng.normal(0.0, 0.03, mission.start.shape), 1.2, mission.obstacles, 0.35)
    vel = np.zeros_like(pos)
    battery = np.full(n, 100.0) - rng.uniform(0.0, 2.0, n)
    dt = 0.02
    sub = max(1, int(round(1.0 / (fps * dt))))
    frames = int(round(spec.duration * fps)) + 1
    drone_r = 0.35
    hard_min = max(0.9, sep * 0.6)

    rec_p, rec_v, rec_t, rec_b, rec_links, asset_rec = [], [], [], [], [], []
    series: dict[str, list[float]] = {k: [] for k in (
        "min_separation_m", "formation_error_m", "mesh_links", "algebraic_connectivity",
        "mesh_components", "avg_battery_pct", "coverage_pct")}
    t = 0.0
    prev_tgt = mission.targets(0.0, pos)
    for _f in range(frames):
        tgt = mission.targets(t, pos)
        edges, lam2, comps = mesh_graph(pos, comm)
        rec_p.append(pos.copy())
        rec_v.append(vel.copy())
        rec_t.append(tgt.copy())
        rec_b.append(battery.copy())
        rec_links.append(edges)
        series["min_separation_m"].append(min_separation(pos))
        series["formation_error_m"].append(float(np.mean(np.linalg.norm(pos - mission.error_ref(t, tgt), axis=1))))
        series["mesh_links"].append(float(len(edges)))
        series["algebraic_connectivity"].append(lam2)
        series["mesh_components"].append(float(comps))
        series["avg_battery_pct"].append(float(battery.mean()))
        series["coverage_pct"].append(mission.coverage(pos) if mission.coverage else 0.0)
        if mission.asset is not None:
            asset_rec.append(mission.asset(t))
        for _s in range(sub):
            tgt = mission.targets(t, pos)
            ff = np.clip((tgt - prev_tgt) / dt, -MAX_SPEED, MAX_SPEED)
            prev_tgt = tgt
            kp, kd = mission.gains
            acc = kp * (tgt - pos) + kd * (ff - vel)
            if mission.consensus > 0 and len(edges):
                dv = np.zeros_like(vel)
                np.add.at(dv, edges[:, 0], vel[edges[:, 1]] - vel[edges[:, 0]])
                np.add.at(dv, edges[:, 1], vel[edges[:, 0]] - vel[edges[:, 1]])
                acc += mission.consensus * dv
            acc += pairwise_repulsion(pos, sep)
            if mission.obstacles:
                acc += obstacle_repulsion(pos, mission.obstacles, drone_r)
            acc[:, 2] += np.where(pos[:, 2] < 1.0, 6.0 * (1.0 - pos[:, 2]), 0.0)
            amag = np.linalg.norm(acc, axis=1, keepdims=True)
            acc = np.where(amag > MAX_ACC, acc * MAX_ACC / np.maximum(amag, 1e-9), acc)
            vel = vel + acc * dt
            sp = np.linalg.norm(vel, axis=1, keepdims=True)
            vel = np.where(sp > MAX_SPEED, vel * MAX_SPEED / np.maximum(sp, 1e-9), vel)
            new_pos = pos + vel * dt
            proj = project_separation(new_pos, hard_min, mission.obstacles, drone_r)
            touched = np.linalg.norm(proj - new_pos, axis=1) > 1e-9
            if touched.any():
                vel[touched] *= 0.5
            pos = proj
            power = 0.16 + 0.012 * np.linalg.norm(vel, axis=1) + 0.01 * np.linalg.norm(acc, axis=1)
            battery = np.maximum(0.0, battery - power * dt * mission.drain)
            t += dt
    return SwarmResult(
        preset=spec.key,
        n=n,
        dt_frame=1.0 / fps,
        times=np.arange(frames) / fps,
        positions=np.array(rec_p),
        velocities=np.array(rec_v),
        targets=np.array(rec_t),
        battery=np.array(rec_b),
        groups=mission.groups,
        links=rec_links,
        metrics={k: np.array(v) for k, v in series.items()},
        obstacles=tuple(mission.obstacles),
        asset=np.array(asset_rec) if asset_rec else None,
        trail=spec.trail,
    )
