"""Dark-mode local interactive web studio for swarmbot (standard library only)."""

from __future__ import annotations

import io
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .presets import PRESET_KEYS, get_preset, list_presets
from .renderer import render_frame, run, telemetry, trajectory_json

_lock = threading.Lock()

SLIDERS = (
    # id, label, min, max, step
    ("n", "Drone Count N", 24, 64, 1),
    ("sep", "Separation Radius (m)", 1.0, 3.5, 0.1),
    ("comm", "Comm Range (m)", 3.0, 25.0, 0.5),
    ("t", "Time Scrubber", 0.0, 1.0, 0.005),
    ("yaw", "Camera Yaw (deg)", -180.0, 180.0, 1.0),
    ("pitch", "Camera Pitch (deg)", 2.0, 80.0, 1.0),
)


def build_studio_html() -> str:
    meta = {
        p.key: {"title": p.title, "n": p.n, "sep": p.sep, "comm": p.comm, "yaw": p.camera[0],
                "pitch": p.camera[1], "moment": p.moment}
        for p in list_presets()
    }
    options = "\n".join(f'<option value="{p.key}">{p.title} ({p.key})</option>' for p in list_presets())
    sliders = "\n".join(
        f'<label>{lab} <strong id="v_{k}">-</strong></label>\n'
        f'<input id="{k}" type="range" min="{lo}" max="{hi}" step="{st}" />'
        for k, lab, lo, hi, st in SLIDERS
    )
    return (
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>swarmbot studio</title>
<style>
  :root { --bg:#04060d; --panel:#0a0f1c; --border:#26314d; --text:#e8eef8; --muted:#8c9ab6; --accent:#3ce2ff; --amber:#ffb848; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background:var(--bg); color:var(--text); }
  header { padding:14px 22px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
  header h1 { margin:0; font-size:16px; letter-spacing:.08em; }
  header span { color:var(--accent); font-size:12px; }
  main { display:grid; grid-template-columns:310px 1fr; gap:16px; padding:16px 22px; max-width:1420px; margin:0 auto; }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; }
  label { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-top:12px; }
  label strong { color:var(--accent); }
  select, input[type=range] { width:100%; margin-top:6px; }
  select { background:#070b15; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:7px; }
  input[type=range] { accent-color: var(--amber); }
  button, a.btn { display:block; text-align:center; text-decoration:none; margin-top:12px; width:100%; padding:9px; background:#101a2e; color:var(--accent); border:1px solid var(--accent); border-radius:6px; cursor:pointer; font-family:inherit; font-weight:bold; font-size:13px; }
  a.btn.alt { color:var(--amber); border-color:var(--amber); }
  .preview img { width:100%; border-radius:8px; border:1px solid var(--border); display:block; background:#04060d; min-height:200px; }
  .metrics { display:grid; grid-template-columns:repeat(4, 1fr); gap:10px; margin-top:12px; }
  .card { background:#060a14; border:1px solid var(--border); border-radius:6px; padding:10px; }
  .card .k { font-size:10px; color:var(--muted); }
  .card .v { font-size:14px; font-weight:bold; margin-top:4px; }
</style>
</head>
<body>
<header>
  <h1>SWARMBOT STUDIO</h1>
  <span>3D Formation &middot; Consensus Morphing &middot; APF Avoidance &middot; Mesh Graph</span>
</header>
<main>
  <section class="panel">
    <label for="preset">Preset</label>
    <select id="preset">"""
        + options
        + """</select>
    """
        + sliders
        + """
    <button id="playBtn" type="button">Play / Pause</button>
    <button id="resetBtn" type="button">Reset Preset Defaults</button>
    <a class="btn alt" id="pngBtn" download="swarmbot-frame.png">Export PNG</a>
    <a class="btn alt" id="jsonBtn" download="swarmbot-trajectory.json">Export JSON Trajectory</a>
  </section>
  <section class="panel preview">
    <img id="frame" alt="swarmbot 3D swarm frame" />
    <div class="metrics" id="metrics"></div>
  </section>
</main>
<script>
const PRESETS = """
        + json.dumps(meta)
        + """;
const ids = ["n", "sep", "comm", "t", "yaw", "pitch"];
const dec = {n: 0, sep: 1, comm: 1, t: 3, yaw: 0, pitch: 0};
let timer = null;
let playing = null;
function applyPresetDefaults() {
  const p = PRESETS[document.getElementById("preset").value];
  document.getElementById("n").value = p.n;
  document.getElementById("sep").value = p.sep;
  document.getElementById("comm").value = p.comm;
  document.getElementById("yaw").value = p.yaw;
  document.getElementById("pitch").value = p.pitch;
  document.getElementById("t").value = p.moment;
  refresh();
}
function queryString() {
  const q = ["preset=" + encodeURIComponent(document.getElementById("preset").value)];
  for (const k of ids) {
    const v = document.getElementById(k).value;
    document.getElementById("v_" + k).textContent = Number(v).toFixed(dec[k]);
    q.push(k + "=" + v);
  }
  return q.join("&");
}
async function refresh() {
  const qs = queryString();
  document.getElementById("frame").src = "/api/render?" + qs;
  document.getElementById("pngBtn").href = "/api/render?" + qs + "&download=1";
  document.getElementById("jsonBtn").href = "/api/trajectory?" + qs + "&download=1";
  const data = await (await fetch("/api/telemetry?" + qs)).json();
  const m = data.frame;
  const cards = [
    ["Time", data.time_s.toFixed(1) + " s"],
    ["Drones", String(data.drones)],
    ["Min Separation", m.min_separation_m.toFixed(2) + " m"],
    ["Formation Error", m.formation_error_m.toFixed(2) + " m"],
    ["Mesh Links", String(Math.round(m.mesh_links))],
    ["Algebraic Conn. λ₂", m.algebraic_connectivity.toFixed(2)],
    ["Avg Battery", m.avg_battery_pct.toFixed(1) + " %"],
    ["Coverage", m.coverage_pct.toFixed(1) + " %"],
  ];
  document.getElementById("metrics").innerHTML = cards.map(function(c) {
    return '<div class="card"><div class="k">' + c[0] + '</div><div class="v">' + c[1] + '</div></div>';
  }).join("");
}
document.getElementById("preset").addEventListener("change", applyPresetDefaults);
document.getElementById("resetBtn").addEventListener("click", applyPresetDefaults);
document.getElementById("playBtn").addEventListener("click", function() {
  if (playing) { clearInterval(playing); playing = null; return; }
  playing = setInterval(function() {
    const t = document.getElementById("t");
    t.value = (Number(t.value) + 0.02) % 1.0;
    refresh();
  }, 400);
});
for (const id of ids) {
  document.getElementById(id).addEventListener("input", function() { clearTimeout(timer); timer = setTimeout(refresh, 150); });
}
applyPresetDefaults();
</script>
</body>
</html>
"""
    )


def _num(qs: dict, key: str, default: float, lo: float, hi: float) -> float:
    try:
        v = float(qs.get(key, [default])[0])
    except (ValueError, TypeError):
        v = default
    return min(max(v, lo), hi)


def parse_query(qs: dict[str, list[str]]) -> dict:
    preset = qs.get("preset", ["sphere-morph"])[0]
    if preset not in PRESET_KEYS:
        preset = "sphere-morph"
    p = get_preset(preset)
    return {
        "preset": preset,
        "n": int(_num(qs, "n", p.n, 24, 64)),
        "sep": _num(qs, "sep", p.sep, 1.0, 3.5),
        "comm": _num(qs, "comm", p.comm, 3.0, 25.0),
        "t": _num(qs, "t", p.moment, 0.0, 1.0),
        "yaw": _num(qs, "yaw", p.camera[0], -180.0, 180.0),
        "pitch": _num(qs, "pitch", p.camera[1], 2.0, 80.0),
    }


def studio_run(q: dict):
    with _lock:
        return run(q["preset"], n=q["n"], sep=q["sep"], comm=q["comm"])


def telemetry_payload(q: dict) -> dict:
    res = studio_run(q)
    k = int(round(q["t"] * (res.frames - 1)))
    return {
        "preset": q["preset"],
        "drones": res.n,
        "frame": res.frame_metrics(k),
        "time_s": float(res.times[k]),
        "summary": telemetry(res),
        "params": {key: q[key] for key in ("n", "sep", "comm", "t", "yaw", "pitch")},
    }


def render_png(q: dict, width: int = 960, height: int = 540) -> bytes:
    res = studio_run(q)
    k = int(round(q["t"] * (res.frames - 1)))
    buf = io.BytesIO()
    render_frame(res, k, width, height, yaw=q["yaw"], pitch=q["pitch"]).save(buf, format="PNG")
    return buf.getvalue()


def make_handler() -> type[BaseHTTPRequestHandler]:
    html_bytes = build_studio_html().encode("utf-8")

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send(self, body: bytes, ctype: str, download: str | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                self._send(html_bytes, "text/html; charset=utf-8")
            elif parsed.path == "/api/telemetry":
                body = json.dumps(telemetry_payload(parse_query(qs)), indent=2).encode("utf-8")
                self._send(body, "application/json")
            elif parsed.path == "/api/trajectory":
                q = parse_query(qs)
                body = json.dumps(trajectory_json(studio_run(q))).encode("utf-8")
                self._send(body, "application/json", "swarmbot-trajectory.json" if "download" in qs else None)
            elif parsed.path == "/api/render":
                q = parse_query(qs)
                self._send(render_png(q), "image/png", "swarmbot-frame.png" if "download" in qs else None)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return StudioHandler


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the local dark-mode swarmbot studio HTTP server."""
    server = ThreadingHTTPServer((host, port), make_handler())
    print(f"swarmbot studio listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
