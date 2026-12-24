# swarmbot

CPU-only **autonomous 3D quadrotor drone swarm** simulator: formation flight, consensus morphing, artificial-potential-field (APF) collision avoidance and a dynamic wireless mesh communication graph. Pure Python + NumPy, dark night-sky 3D perspective renderer, MIT license.

![swarmbot demo](docs/demo.gif)

![swarmbot proof sheet](docs/proof-sheet.png)

## Features

- **Swarm dynamics**: vectorised 3D multi-agent quadrotor model (N = 24–64 drones) with PD slot tracking, velocity feed-forward for moving formations, velocity-consensus coupling over the mesh graph, speed/acceleration limits and battery telemetry.
- **APF avoidance**: pairwise inter-drone repulsion and cylindrical obstacle repulsion, followed by a position projection step that enforces a hard minimum inter-drone separation and obstacle clearance on every integration step.
- **Mesh graph**: links between drones within communication range, link count, algebraic connectivity λ₂ (Fiedler value of the graph Laplacian) and connected-component count.
- **Slot assignment**: greedy nearest-neighbour assignment from launch positions to formation slots keeps morphing paths short and crossing-free.
- **Renderer**: midnight sky with stars, perspective ground grid, glowing cyan / amber / magenta drone LEDs with bloom, fading motion trails and ribbons, translucent mesh links, obstacle wireframes, coverage overlay, and a HUD (preset, drones, min separation, formation error, mesh links + λ₂, average battery).
- **Local web studio** (`swarmbot studio`) with sliders for preset, drone count, separation radius, comm range, time scrubber and camera yaw/pitch, plus one-click PNG and JSON trajectory export.

## Presets

| Preset | Drones | Mission |
| --- | --- | --- |
| `sphere-morph` | 48 | Flat launch grid lifts off and morphs into a geodesic 3D sphere |
| `search-and-rescue` | 36 | Cooperative lawnmower sweep + expanding-ring search with coverage % telemetry |
| `canyon-corridor` | 32 | High-speed transit through a narrow dual-pillar canyon without collisions |
| `helix-tower` | 48 | Rising double-helix spiral with phase-locked orbital motion and cyan/amber strands |
| `perimeter-shield` | 42 | Dome shield that re-balances around a moving protected asset |
| `lightshow-star` | 56 | Night-sky star with surrounding ring, synchronised choreography and motion ribbons |

## Quick start

```bash
pip install -e .

swarmbot list
swarmbot render --preset sphere-morph --time 0.9 -o sphere.png
swarmbot simulate --preset canyon-corridor
swarmbot simulate --preset helix-tower --trajectory -o helix.json
swarmbot sheet -o docs/proof-sheet.png
swarmbot demo -o docs/demo.gif
swarmbot studio --port 8765
```

`render` and `simulate` accept `--drones N`, `--sep` (separation radius, m), `--comm` (communication range, m) and `--seed`. `render` also accepts `--time` (0..1), `--yaw`, `--pitch`, `--width` and `--height`.

## Python API

```python
from swarmbot import simulate_swarm, get_preset
from swarmbot.renderer import render_frame, telemetry

res = simulate_swarm(get_preset("helix-tower"), n=48, seed=7)
print(telemetry(res))
print(res.metrics["min_separation_m"].min(), res.metrics["algebraic_connectivity"][-1])
render_frame(res, res.frames - 1, 960, 540).save("helix.png")
```

## Model notes

Drones are point-mass quadrotors with bounded acceleration; attitude dynamics are abstracted. The hard separation floor is `max(0.9 m, 0.6 × separation radius)`. Search coverage counts grid cells of the 48 m × 48 m search area that came within the 4 m sensor radius of any airborne drone.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## License

MIT © 2026 proofgauge
