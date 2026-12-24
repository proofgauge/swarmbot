"""Command-line interface for swarmbot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .presets import PRESET_KEYS, get_preset, list_presets
from .renderer import render_demo_gif, render_frame, render_proof_sheet, run, telemetry, trajectory_json
from .studio import run_studio


def _sim_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="sphere-morph", choices=PRESET_KEYS, help="Mission preset")
    p.add_argument("--drones", type=int, default=None, help="Drone count N (24..64)")
    p.add_argument("--sep", type=float, default=None, help="APF separation radius (m)")
    p.add_argument("--comm", type=float, default=None, help="Wireless mesh communication range (m)")
    p.add_argument("--seed", type=int, default=7, help="Random seed")


def _check(args: argparse.Namespace) -> dict:
    if args.drones is not None and not 4 <= args.drones <= 128:
        raise ValueError("--drones must be between 4 and 128")
    if args.sep is not None and not 0.5 <= args.sep <= 6.0:
        raise ValueError("--sep must be between 0.5 and 6.0")
    if args.comm is not None and not 1.0 <= args.comm <= 60.0:
        raise ValueError("--comm must be between 1.0 and 60.0")
    return {"n": args.drones, "sep": args.sep, "comm": args.comm, "seed": args.seed}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swarmbot",
        description="Autonomous 3D drone swarm formation, consensus morphing and mesh simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List the six mission presets")

    p_ren = sub.add_parser("render", help="Render one frame of a mission to PNG")
    _sim_args(p_ren)
    p_ren.add_argument("--time", type=float, default=None, help="Normalised mission time 0..1 (default: preset moment)")
    p_ren.add_argument("--yaw", type=float, default=None, help="Camera yaw (deg)")
    p_ren.add_argument("--pitch", type=float, default=None, help="Camera pitch (deg)")
    p_ren.add_argument("--width", type=int, default=960)
    p_ren.add_argument("--height", type=int, default=540)
    p_ren.add_argument("-o", "--output", required=True, help="Output PNG path")

    p_sim = sub.add_parser("simulate", help="Simulate a mission and print or export trajectory telemetry JSON")
    _sim_args(p_sim)
    p_sim.add_argument("--trajectory", action="store_true", help="Include full positions, battery and series")
    p_sim.add_argument("-o", "--output", default=None, help="Output JSON path (default: stdout)")

    p_sheet = sub.add_parser("sheet", help="Render the 3x2 proof sheet of all presets")
    p_sheet.add_argument("-o", "--output", default="docs/proof-sheet.png")

    p_demo = sub.add_parser("demo", help="Render the animated demo GIF (480x270, 10 fps)")
    p_demo.add_argument("-o", "--output", default="docs/demo.gif")

    p_studio = sub.add_parser("studio", help="Launch the dark-mode local web studio")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "list":
            for p in list_presets():
                print(f"{p.key:18s} | N={p.n:2d} | {p.duration:4.0f}s | {p.title} — {p.tagline}")
            return 0
        if args.command == "render":
            kw = _check(args)
            res = run(args.preset, **kw)
            frac = get_preset(args.preset).moment if args.time is None else min(max(args.time, 0.0), 1.0)
            k = int(round(frac * (res.frames - 1)))
            img = render_frame(res, k, args.width, args.height, yaw=args.yaw, pitch=args.pitch)
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            img.save(out, format="PNG")
            print(f"Rendered PNG: {out} ({args.width}x{args.height}) {json.dumps(res.frame_metrics(k))}")
            return 0
        if args.command == "simulate":
            res = run(args.preset, **_check(args))
            data = trajectory_json(res) if args.trajectory else telemetry(res)
            text = json.dumps(data, indent=1)
            if args.output:
                out = Path(args.output)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(text, encoding="utf-8")
                print(f"Exported simulation JSON: {out}")
            else:
                print(text)
            return 0
        if args.command == "sheet":
            print(f"Rendered proof sheet: {render_proof_sheet(args.output)}")
            return 0
        if args.command == "demo":
            out = render_demo_gif(args.output)
            print(f"Rendered demo GIF: {out} ({out.stat().st_size:,} bytes)")
            return 0
        if args.command == "studio":
            run_studio(host=args.host, port=args.port)
            return 0
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
