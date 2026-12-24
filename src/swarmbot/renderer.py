"""Dark night-sky 3D perspective renderer for swarmbot (Pillow + NumPy)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .presets import AMBER, PRESET_KEYS, get_preset
from .swarm import SwarmResult, simulate_swarm

SS = 2


def _font(size: int, bold: bool = False):
    names = ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"] if bold else ["DejaVuSansMono.ttf", "DejaVuSans.ttf"]
    for n in names:
        for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
            p = Path(root + n)
            if p.exists():
                return ImageFont.truetype(str(p), max(6, size))
    return ImageFont.load_default()


class Camera:
    """Pinhole perspective camera orbiting a look-at point."""

    def __init__(self, yaw: float, pitch: float, target, dist: float, focal: float, cx: float, cy: float):
        a, e = math.radians(yaw), math.radians(pitch)
        self.target = np.asarray(target, dtype=float)
        self.eye = self.target + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        fwd = self.target - self.eye
        self.fwd = fwd / np.linalg.norm(fwd)
        right = np.cross(self.fwd, [0.0, 0.0, 1.0])
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.fwd)
        self.focal, self.cx, self.cy = focal, cx, cy

    def project(self, pts) -> tuple[np.ndarray, np.ndarray]:
        p = np.atleast_2d(np.asarray(pts, dtype=float)) - self.eye
        z = np.maximum(p @ self.fwd, 0.5)
        x = self.cx + self.focal * (p @ self.right) / z
        y = self.cy - self.focal * (p @ self.up) / z
        return np.stack([x, y], axis=1), z


def _background(w: int, h: int, seed: int = 3) -> Image.Image:
    g = np.linspace(0.0, 1.0, h)[:, None]
    top = np.array([3, 5, 12])
    mid = np.array([9, 13, 28])
    hor = np.array([20, 26, 48])
    t = np.clip(g / 0.62, 0, 1)
    col = top * (1 - t) + mid * t
    t2 = np.clip((g - 0.62) / 0.38, 0, 1)
    col = col * (1 - t2) + hor * t2
    arr = np.repeat(col[:, None, :], w, axis=1).astype(np.float32)
    img = Image.fromarray(arr.astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(seed)
    for _ in range(int(w * h / 2600)):
        x, y = rng.uniform(0, w), rng.uniform(0, h * 0.62)
        b = int(rng.uniform(70, 200) * (1 - y / (h * 0.8)))
        r = 1 if rng.random() < 0.85 else 2
        d.ellipse([x - r / 2, y - r / 2, x + r / 2, y + r / 2], fill=(b, b, min(255, b + 30)))
    return img


def _line3(draw, cam: Camera, a, b, fill, width=1):
    p, _ = cam.project([a, b])
    draw.line([tuple(p[0]), tuple(p[1])], fill=fill, width=width)


def _ground(img: Image.Image, cam: Camera, cx: float, cy: float, extent: float, step: float) -> None:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    vals = np.arange(-extent, extent + 1e-6, step)
    for v in vals:
        fade = 1.0 - 0.75 * abs(v) / extent
        a = int(70 * fade)
        col = (70, 110, 170, a)
        _line3(d, cam, (cx - extent, cy + v, 0), (cx + extent, cy + v, 0), col, SS)
        _line3(d, cam, (cx + v, cy - extent, 0), (cx + v, cy + extent, 0), col, SS)
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"))


def _cylinder_wire(img: Image.Image, cam: Camera, ob, segs: int = 28) -> None:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ang = np.linspace(0, 2 * math.pi, segs + 1)
    for z, alpha in ((0.0, 200), (ob.height, 230)):
        pts = np.stack([ob.x + ob.radius * np.cos(ang), ob.y + ob.radius * np.sin(ang), np.full_like(ang, z)], 1)
        p, _ = cam.project(pts)
        d.line([tuple(q) for q in p], fill=(255, 120, 90, alpha), width=SS)
    for a in ang[::4][:-1]:
        x, y = ob.x + ob.radius * math.cos(a), ob.y + ob.radius * math.sin(a)
        _line3(d, cam, (x, y, 0), (x, y, ob.height), (255, 110, 90, 110), SS)
    for z in np.linspace(ob.height / 4, ob.height * 3 / 4, 3):
        pts = np.stack([ob.x + ob.radius * np.cos(ang), ob.y + ob.radius * np.sin(ang), np.full_like(ang, z)], 1)
        p, _ = cam.project(pts)
        d.line([tuple(q) for q in p], fill=(255, 110, 90, 70), width=SS)
    # warning beacon on top
    top, _ = cam.project([(ob.x, ob.y, ob.height)])
    r = 3 * SS
    d.ellipse([top[0, 0] - r, top[0, 1] - r, top[0, 0] + r, top[0, 1] + r], fill=(255, 70, 60, 255))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"))


def _coverage_overlay(img: Image.Image, cam: Camera, res: SwarmResult, k: int) -> None:
    from .presets import AREA, SENSOR

    cells = 40
    edges = np.linspace(-AREA, AREA, cells + 1)
    c = 0.5 * (edges[:-1] + edges[1:])
    gx, gy = np.meshgrid(c, c, indexing="ij")
    pts = res.positions[: k + 1]
    pts = pts.reshape(-1, 3)
    pts = pts[pts[:, 2] > 3.0]
    if len(pts) == 0:
        return
    d2 = (gx[..., None] - pts[:, 0]) ** 2 + (gy[..., None] - pts[:, 1]) ** 2
    seen = (d2 < SENSOR**2).any(axis=2)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    w = edges[1] - edges[0]
    for i, j in zip(*np.where(seen), strict=True):
        x, y = gx[i, j], gy[i, j]
        quad = [(x - w / 2, y - w / 2, 0.02), (x + w / 2, y - w / 2, 0.02), (x + w / 2, y + w / 2, 0.02),
                (x - w / 2, y + w / 2, 0.02)]
        p, _ = cam.project(quad)
        d.polygon([tuple(q) for q in p], fill=(40, 220, 170, 46))
    # search area boundary
    b = [(-AREA, -AREA, 0.03), (AREA, -AREA, 0.03), (AREA, AREA, 0.03), (-AREA, AREA, 0.03), (-AREA, -AREA, 0.03)]
    p, _ = cam.project(b)
    d.line([tuple(q) for q in p], fill=(255, 184, 72, 170), width=SS)
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"))


def _palette(preset) -> tuple:
    return preset.palette


def render_frame(res: SwarmResult, k: int, width: int = 960, height: int = 540, yaw: float | None = None,
                 pitch: float | None = None, hud: bool = True) -> Image.Image:
    preset = get_preset(res.preset)
    W, H = width * SS, height * SS
    s = SS * width / 960.0
    img = _background(W, H)
    yaw = preset.camera[0] if yaw is None else yaw
    pitch = preset.camera[1] if pitch is None else pitch
    k = int(min(max(k, 0), res.frames - 1))
    pos = res.positions[k]
    centre = np.array(preset.view, dtype=float)
    if preset.follow:
        centre[0] = float(np.clip(pos[:, 0].mean(), -60, 60))
        if res.asset is not None:
            centre = res.asset[k].copy()
            centre[2] += 4.0
    span = preset.span
    if res.n > preset.n:
        span *= (res.n / preset.n) ** 0.33
    dist = span * 1.55
    focal = W * 0.92
    cam = Camera(yaw, pitch + 0.0, centre, dist, focal, W / 2, H * 0.53)

    _ground(img, cam, centre[0], 0.0 if not preset.follow else float(centre[1]), max(40.0, span * 1.1), 5.0)
    if res.preset == "search-and-rescue":
        _coverage_overlay(img, cam, res, k)
    for ob in res.obstacles:
        _cylinder_wire(img, cam, ob)

    groups = res.groups
    pal = _palette(preset)
    colors = [pal[int(g) % len(pal)] for g in groups]

    # mesh links
    edges = res.links[k]
    if len(edges):
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        p, _ = cam.project(pos)
        for a, b in edges:
            d.line([tuple(p[a]), tuple(p[b])], fill=(90, 170, 255, 58), width=max(1, SS // 2 + 1))
        img.paste(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"))

    # motion trails
    k0 = max(0, k - res.trail)
    if k > k0:
        glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        core = Image.new("RGBA", img.size, (0, 0, 0, 0))
        cd = ImageDraw.Draw(core)
        for i in range(res.n):
            pts3 = res.positions[k0 : k + 1, i]
            p, _ = cam.project(pts3)
            col = colors[i]
            m = len(p) - 1
            for j in range(m):
                a = (j + 1) / m
                alpha = int((200 if preset.ribbons else 140) * a**1.6)
                wdt = max(1, int((3.2 if preset.ribbons else 1.8) * s * (0.4 + 0.6 * a)))
                cd.line([tuple(p[j]), tuple(p[j + 1])], fill=(*col, alpha), width=wdt)
                gd.line([tuple(p[j]), tuple(p[j + 1])], fill=(*col, int(alpha * 0.55)), width=wdt * 3)
        glow = glow.filter(ImageFilter.GaussianBlur(3.0 * s))
        img.paste(Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB"))
        img.paste(Image.alpha_composite(img.convert("RGBA"), core).convert("RGB"))

    # protected asset
    if res.asset is not None:
        a3 = res.asset[k]
        ground = a3.copy()
        ground[2] = 0.0
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        _line3(ld, cam, ground, a3, (255, 200, 90, 120), SS)
        img.paste(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"))
        p, z = cam.project([a3])
        r = float(max(4.0, focal * 1.6 / z[0]))
        glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        gd.ellipse([p[0, 0] - r * 2.2, p[0, 1] - r * 2.2, p[0, 0] + r * 2.2, p[0, 1] + r * 2.2], fill=(*AMBER, 120))
        glow = glow.filter(ImageFilter.GaussianBlur(r * 0.8))
        img.paste(Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB"))
        d = ImageDraw.Draw(img)
        d.rectangle([p[0, 0] - r, p[0, 1] - r * 0.6, p[0, 0] + r, p[0, 1] + r * 0.6], fill=(60, 50, 30), outline=AMBER,
                    width=SS)

    # helix strands: connect consecutive drones of each strand to reveal the spiral
    if res.preset == "helix-tower":
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        pp, _ = cam.project(pos)
        for g in np.unique(groups):
            idx = np.where(groups == g)[0]
            idx = idx[np.argsort(pos[idx, 2])]
            col = colors[idx[0]]
            ld.line([tuple(pp[i]) for i in idx], fill=(*col, 230), width=max(2, int(2.2 * s)), joint="curve")
        img.paste(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"))

    # drones: soft bloom + LED core + tiny rotor arms, painter order far-to-near
    p, z = cam.project(pos)
    order = np.argsort(-z)
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    for i in order:
        r = max(2.0, focal * 0.34 / z[i])
        x, y = p[i]
        gd.ellipse([x - r * 3.2, y - r * 3.2, x + r * 3.2, y + r * 3.2], fill=(*colors[i], 95))
    glow = glow.filter(ImageFilter.GaussianBlur(2.6 * s))
    img.paste(Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB"))
    d = ImageDraw.Draw(img)
    for i in order:
        r = max(2.0, focal * 0.34 / z[i])
        x, y = p[i]
        arm = r * 2.1
        body = (150, 165, 190)
        d.line([x - arm, y - arm * 0.45, x + arm, y + arm * 0.45], fill=body, width=max(1, int(0.8 * s)))
        d.line([x - arm, y + arm * 0.45, x + arm, y - arm * 0.45], fill=body, width=max(1, int(0.8 * s)))
        for sx, sy in ((-1, -1), (1, 1), (-1, 1), (1, -1)):
            rr = r * 0.75
            cx_, cy_ = x + sx * arm, y + sy * arm * 0.45
            d.ellipse([cx_ - rr * 1.3, cy_ - rr * 0.5, cx_ + rr * 1.3, cy_ + rr * 0.5], outline=(110, 125, 150),
                      width=max(1, int(0.6 * s)))
        d.ellipse([x - r, y - r, x + r, y + r], fill=colors[i])
        hr = r * 0.4
        d.ellipse([x - hr - r * 0.2, y - hr - r * 0.2, x + hr - r * 0.2, y + hr - r * 0.2], fill=(255, 255, 255))

    if hud:
        _hud(img, res, k, W, H, s)
    return img.resize((width, height), Image.Resampling.LANCZOS)


def _hud(img: Image.Image, res: SwarmResult, k: int, W: int, H: int, s: float) -> None:
    preset = get_preset(res.preset)
    d = ImageDraw.Draw(img, "RGBA")
    ft = _font(int(22 * s), bold=True)
    fs = _font(int(11 * s))
    d.text((20 * s, 14 * s), preset.title.upper(), fill=(236, 242, 252), font=ft)
    d.text((20 * s, 42 * s), preset.tagline, fill=preset.palette[0], font=fs)
    d.text((W - 20 * s, 16 * s), "swarmbot · 3D swarm", fill=(120, 140, 175), font=fs, anchor="ra")
    d.text((W - 20 * s, 32 * s), f"t = {res.times[k]:5.1f} s", fill=(150, 170, 200), font=fs, anchor="ra")
    m = res.frame_metrics(k)
    cells = [
        ("PRESET", preset.key),
        ("DRONES", f"{res.n}"),
        ("MIN SEPARATION", f"{m['min_separation_m']:.2f} m"),
        ("FORMATION ERROR", f"{m['formation_error_m']:.2f} m"),
        ("MESH LINKS", f"{int(m['mesh_links'])}  λ₂ {m['algebraic_connectivity']:.2f}"),
        ("AVG BATTERY", f"{m['avg_battery_pct']:.1f} %"),
    ]
    if res.preset == "search-and-rescue":
        cells[3] = ("COVERAGE", f"{m['coverage_pct']:.1f} %")
    y0 = H - 52 * s
    d.rectangle([0, y0 - 8 * s, W, H], fill=(5, 8, 16, 235))
    d.line([0, y0 - 8 * s, W, y0 - 8 * s], fill=(40, 60, 96), width=max(1, int(s)))
    cw = W / len(cells)
    fl = _font(int(9 * s))
    fv = _font(int(13 * s), bold=True)
    for i, (lab, val) in enumerate(cells):
        x = i * cw + 14 * s
        d.text((x, y0), lab, fill=(120, 145, 185), font=fl)
        d.text((x, y0 + 15 * s), val, fill=(232, 240, 250), font=fv)
        if i:
            d.line([i * cw, y0 - 2 * s, i * cw, H - 10 * s], fill=(36, 52, 82), width=max(1, int(s)))


# --------------------------------------------------------------------------- runs / outputs
_CACHE: dict = {}


def run(preset: str, n: int | None = None, sep: float | None = None, comm: float | None = None, seed: int = 7,
        fps: float = 10.0) -> SwarmResult:
    key = (preset, n, sep, comm, seed, fps)
    if key not in _CACHE:
        if len(_CACHE) > 12:
            _CACHE.clear()
        _CACHE[key] = simulate_swarm(get_preset(preset), n=n, sep=sep, comm=comm, seed=seed, fps=fps)
    return _CACHE[key]


def telemetry(res: SwarmResult) -> dict:
    last = res.frames - 1
    m = res.metrics
    out = {
        "preset": res.preset,
        "drones": res.n,
        "duration_s": float(res.times[-1]),
        "min_separation_m": round(float(m["min_separation_m"].min()), 3),
        "final_formation_error_m": round(float(m["formation_error_m"][last]), 3),
        "final_mesh_links": int(m["mesh_links"][last]),
        "final_algebraic_connectivity": round(float(m["algebraic_connectivity"][last]), 3),
        "min_algebraic_connectivity": round(float(m["algebraic_connectivity"].min()), 3),
        "final_avg_battery_pct": round(float(m["avg_battery_pct"][last]), 2),
    }
    if res.preset == "search-and-rescue":
        out["final_coverage_pct"] = round(float(m["coverage_pct"][last]), 2)
    return out


def trajectory_json(res: SwarmResult) -> dict:
    return {
        "telemetry": telemetry(res),
        "times_s": [round(float(t), 2) for t in res.times],
        "positions": np.round(res.positions, 3).tolist(),
        "battery_pct": np.round(res.battery, 2).tolist(),
        "series": {k: np.round(v, 4).tolist() for k, v in res.metrics.items()},
    }


def render_proof_sheet(output: str | Path = "docs/proof-sheet.png", seed: int = 7) -> Path:
    tw, th = 640, 380
    cols, rows = 3, 2
    pad, header = 16, 66
    W = cols * tw + (cols + 1) * pad
    H = header + rows * th + (rows + 1) * pad
    sheet = _background(W, H)
    d = ImageDraw.Draw(sheet)
    d.text((pad + 4, 12), "swarmbot v1.0.0 — Autonomous 3D Drone Swarm Formation · Consensus Morphing · APF Avoidance",
           fill=(236, 242, 250), font=_font(24, bold=True))
    d.text((pad + 4, 42), "PD formation tracking · artificial potential fields · mesh connectivity graph · battery telemetry · MIT",
           fill=(130, 155, 190), font=_font(14))
    for i, key in enumerate(PRESET_KEYS):
        res = run(key, seed=seed)
        k = int(round(get_preset(key).moment * (res.frames - 1)))
        tile = render_frame(res, k, tw, th)
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = header + pad + r * (th + pad)
        sheet.paste(tile, (x, y))
        ImageDraw.Draw(sheet).rectangle([x, y, x + tw - 1, y + th - 1], outline=(40, 56, 84), width=1)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG")
    return out


def render_demo_gif(output: str | Path = "docs/demo.gif", presets: tuple[str, ...] = ("sphere-morph", "canyon-corridor"),
                    stride: int = 3, seed: int = 7) -> Path:
    """Animated demo GIF, 480x270 at 10 fps, encoded with a shared palette through ffmpeg."""
    import shutil
    import subprocess
    import tempfile

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        idx = 0
        for key in presets:
            res = run(key, seed=seed, fps=10.0)
            ks = list(range(0, res.frames, stride)) + [res.frames - 1] * 6
            for k in ks:
                render_frame(res, k, 480, 270).save(Path(td) / f"f{idx:04d}.png")
                idx += 1
        pattern = str(Path(td) / "f%04d.png")
        if shutil.which("ffmpeg"):
            palette = str(Path(td) / "palette.png")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "10", "-i", pattern, "-vf",
                            "palettegen=max_colors=128:stats_mode=diff", palette], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "10", "-i", pattern, "-i", palette, "-lavfi",
                            "paletteuse=dither=none:diff_mode=rectangle", "-loop", "0", str(out)], check=True)
        else:
            imgs = [Image.open(Path(td) / f"f{i:04d}.png").convert("RGB") for i in range(idx)]
            pal = [im.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
            pal[0].save(out, save_all=True, append_images=pal[1:], duration=100, loop=0, optimize=True)
    return out
