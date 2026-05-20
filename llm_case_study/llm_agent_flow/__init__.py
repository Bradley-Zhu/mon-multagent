"""LLM multi-agent case study for the GLTR phase-profile monitor.

A fixed 5-loop workflow with 5 modules per loop:
    Planner -> Tool -> Executor -> Parser -> MemoryUpdate -> (next loop's Planner)

Each loop is one *phase* s in the monitor's notation. Each module is one
*agent* i. Every episode therefore yields an r[s, i] degradation profile
plus a scalar final reward y.
"""

from .config import FlowConfig, PerturbationConfig
from .workflow import run_episode
from .runner import collect_episodes

__all__ = [
    "FlowConfig",
    "PerturbationConfig",
    "run_episode",
    "collect_episodes",
]
