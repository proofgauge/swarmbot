"""swarmbot: autonomous 3D drone swarm formation simulator."""

from .presets import PRESET_KEYS, PRESETS, Preset, get_preset, list_presets
from .swarm import Cylinder, SwarmResult, mesh_graph, min_separation, simulate_swarm

__version__ = "1.0.0"
__all__ = [
    "PRESETS",
    "PRESET_KEYS",
    "Cylinder",
    "Preset",
    "SwarmResult",
    "get_preset",
    "list_presets",
    "mesh_graph",
    "min_separation",
    "simulate_swarm",
]
