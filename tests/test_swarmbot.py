"""Test suite for swarmbot."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from swarmbot import PRESET_KEYS, get_preset, mesh_graph, min_separation, simulate_swarm
from swarmbot.cli import main
from swarmbot.renderer import render_demo_gif, render_frame, render_proof_sheet, run, telemetry
from swarmbot.studio import build_studio_html, make_handler, parse_query
from swarmbot.swarm import Cylinder, project_separation

HARD_MIN = 0.9


def test_six_presets():
    assert len(PRESET_KEYS) == 6
    assert set(PRESET_KEYS) == {
        "sphere-morph", "search-and-rescue", "canyon-corridor", "helix-tower", "perimeter-shield", "lightshow-star"}
    for k in PRESET_KEYS:
        assert 24 <= get_preset(k).n <= 64


def test_unknown_preset():
    with pytest.raises(ValueError):
        get_preset("nope")


@pytest.mark.parametrize("key", PRESET_KEYS)
def test_no_inter_drone_collisions(key):
    res = run(key)
    assert res.metrics["min_separation_m"].min() >= HARD_MIN - 1e-3
    for k in range(res.frames):
        assert min_separation(res.positions[k]) >= HARD_MIN - 1e-3


def test_obstacle_clearance_canyon():
    res = run("canyon-corridor")
    assert len(res.obstacles) == 2
    for ob in res.obstacles:
        for k in range(res.frames):
            p = res.positions[k]
            horiz = np.hypot(p[:, 0] - ob.x, p[:, 1] - ob.y)
            below = p[:, 2] < ob.height + 0.35
            assert np.all(horiz[below] >= ob.radius + 0.35 - 1e-3)
    # the swarm actually transits the canyon: starts before and ends after the pillars
    assert res.positions[0, :, 0].mean() < -30
    assert res.positions[-1, :, 0].mean() > 30


@pytest.mark.parametrize("key", ["sphere-morph"])
def test_formation_convergence(key):
    err = run(key).metrics["formation_error_m"]
    assert err[0] > 5.0
    assert err[-1] < 0.5
    assert err[-1] < err[0] / 10
    # error decreases overall (monotone trend across quarters)
    q = len(err) // 4
    means = [err[i * q : (i + 1) * q].mean() for i in range(4)]
    assert means[0] > means[1] > means[2] > means[3]


def test_tracking_error_small_at_end():
    for key in ("canyon-corridor", "helix-tower", "perimeter-shield", "search-and-rescue"):
        res = run(key)
        track = np.mean(np.linalg.norm(res.positions[-1] - res.targets[-1], axis=1))
        assert track < 2.5, key


def test_sphere_shape():
    res = run("sphere-morph")
    p = res.positions[-1]
    r = np.linalg.norm(p - p.mean(axis=0), axis=1)
    assert r.std() / r.mean() < 0.08
    assert np.ptp(res.positions[0, :, 2]) < 0.3


def test_search_coverage_increases():
    cov = run("search-and-rescue").metrics["coverage_pct"]
    assert cov[0] == 0.0
    assert cov[-1] > 85.0
    assert np.all(np.diff(cov) >= -1e-9)


@pytest.mark.parametrize("key", PRESET_KEYS)
def test_mesh_connectivity_bounds(key):
    res = run(key)
    n = res.n
    links = res.metrics["mesh_links"]
    assert np.all(links >= 0) and np.all(links <= n * (n - 1) / 2)
    lam = res.metrics["algebraic_connectivity"]
    assert np.all(lam >= -1e-9) and np.all(lam <= n + 1e-6)
    for e in res.links[::20]:
        assert e.shape[1] == 2


def test_mesh_graph_extremes():
    pts = np.random.default_rng(1).normal(size=(10, 3))
    edges, lam, comps = mesh_graph(pts, 0.0)
    assert len(edges) == 0 and lam == 0.0 and comps == 10
    edges, lam, comps = mesh_graph(pts, 1e6)
    assert len(edges) == 45 and comps == 1
    assert lam == pytest.approx(10.0, abs=1e-6)


def test_battery_monotone_and_bounded():
    res = run("helix-tower")
    assert np.all(np.diff(res.battery, axis=0) <= 1e-9)
    assert res.battery.min() >= 0.0 and res.battery.max() <= 100.0
    assert 80.0 < res.metrics["avg_battery_pct"][-1] < 100.0


def test_deterministic_seeds():
    a = simulate_swarm(get_preset("sphere-morph"), seed=11)
    b = simulate_swarm(get_preset("sphere-morph"), seed=11)
    c = simulate_swarm(get_preset("sphere-morph"), seed=12)
    assert np.array_equal(a.positions, b.positions)
    assert not np.array_equal(a.positions, c.positions)


def test_drone_count_override():
    for n in (24, 64):
        res = simulate_swarm(get_preset("perimeter-shield"), n=n)
        assert res.n == n and res.positions.shape[1] == n
        assert res.metrics["min_separation_m"].min() >= HARD_MIN - 1e-3


def test_projection_separates_and_avoids():
    p = np.zeros((6, 3))
    p[:, 2] = 5.0
    out = project_separation(p, 1.0, (Cylinder(0.0, 0.0, 2.0, 10.0),), 0.35)
    assert min_separation(out) >= 1.0 - 1e-3
    assert np.all(np.hypot(out[:, 0], out[:, 1]) >= 2.35 - 1e-3)


def test_render_frame(tmp_path):
    res = run("canyon-corridor")
    img = render_frame(res, 80, 480, 270)
    assert img.size == (480, 270) and img.mode == "RGB"
    img2 = render_frame(res, 80, 320, 180, yaw=30.0, pitch=50.0)
    assert img2.size == (320, 180)
    assert np.asarray(img).std() > 10


def test_proof_sheet(tmp_path):
    out = render_proof_sheet(tmp_path / "sheet.png")
    img = Image.open(out)
    assert img.width > img.height and img.width >= 1900


def test_demo_gif(tmp_path):
    out = render_demo_gif(tmp_path / "demo.gif", presets=("sphere-morph",), stride=20)
    img = Image.open(out)
    assert img.size == (480, 270)
    assert getattr(img, "n_frames", 1) > 3
    assert out.stat().st_size < 8 * 1024 * 1024


def test_telemetry_keys():
    t = telemetry(run("search-and-rescue"))
    for k in ("preset", "drones", "min_separation_m", "final_mesh_links", "final_avg_battery_pct", "final_coverage_pct"):
        assert k in t


def test_cli_list(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    for k in PRESET_KEYS:
        assert k in out


def test_cli_render_and_simulate(tmp_path, capsys):
    png = tmp_path / "f.png"
    assert main(["render", "--preset", "helix-tower", "--time", "0.8", "--width", "320", "--height", "180",
                 "-o", str(png)]) == 0
    assert Image.open(png).size == (320, 180)
    js = tmp_path / "t.json"
    assert main(["simulate", "--preset", "canyon-corridor", "--trajectory", "-o", str(js)]) == 0
    data = json.loads(js.read_text())
    assert len(data["positions"]) == len(data["times_s"])
    assert main(["simulate", "--preset", "lightshow-star", "--drones", "30"]) == 0
    out = capsys.readouterr().out
    assert json.loads(out[out.rindex("\n{") + 1:])["drones"] == 30


def test_cli_errors(tmp_path):
    assert main(["simulate", "--drones", "2"]) == 2
    with pytest.raises(SystemExit):
        main(["render", "--preset", "bogus", "-o", str(tmp_path / "x.png")])


def test_cli_sheet(tmp_path):
    assert main(["sheet", "-o", str(tmp_path / "s.png")]) == 0
    assert (tmp_path / "s.png").exists()


def test_studio_html_and_query():
    html = build_studio_html()
    for token in ("Drone Count N", "Separation Radius", "Comm Range", "Time Scrubber", "Camera Yaw", "Camera Pitch",
                  "Export PNG", "Export JSON"):
        assert token in html
    q = parse_query({"preset": ["bad"], "n": ["999"], "t": ["2"]})
    assert q["preset"] == "sphere-morph" and q["n"] == 64 and q["t"] == 1.0


def test_studio_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"SWARMBOT STUDIO" in urllib.request.urlopen(base + "/").read()
        png = urllib.request.urlopen(base + "/api/render?preset=perimeter-shield&n=30&t=0.7&yaw=10&pitch=30").read()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        tele = json.loads(urllib.request.urlopen(base + "/api/telemetry?preset=perimeter-shield&n=30").read())
        assert tele["drones"] == 30 and "min_separation_m" in tele["frame"]
        traj = json.loads(urllib.request.urlopen(base + "/api/trajectory?preset=helix-tower").read())
        assert "positions" in traj
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/missing")
    finally:
        server.shutdown()
        server.server_close()
