"""Configs for the LLM agent flow and perturbations.

Kept dataclass-light (no pydantic) so configs can be round-tripped through
YAML without surprises.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


MODULE_NAMES: Tuple[str, ...] = (
    "Planner",
    "Tool",
    "Executor",
    "Parser",
    "MemoryUpdate",
)
DEFAULT_N_LOOPS: int = 5


@dataclass
class ModelSpec:
    """A single LLM endpoint."""
    provider: str = "openai"            # openai | anthropic | together
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 1024
    api_key_env: Optional[str] = None    # which env var holds the key
    base_url: Optional[str] = None       # for Together / OpenAI-compatible


@dataclass
class ModuleConfig:
    """Per-module knobs."""
    model: ModelSpec = field(default_factory=ModelSpec)
    system_prompt_path: str = ""         # file in prompts/
    score_weight: float = 1.0            # for diagnostics only


@dataclass
class FlowConfig:
    """Top-level config for the fixed 5-loop workflow."""
    n_loops: int = DEFAULT_N_LOOPS
    modules: Dict[str, ModuleConfig] = field(default_factory=dict)
    judge: ModelSpec = field(default_factory=lambda: ModelSpec(model="gpt-4o-mini"))
    tools_enabled: List[str] = field(default_factory=lambda: [
        "calculator", "python_exec", "web_search"
    ])
    early_exit: bool = False             # forced False; do not allow early exit
    max_tool_calls_per_loop: int = 2
    seed: int = 0

    def module_order(self) -> Tuple[str, ...]:
        return MODULE_NAMES


# ---------------------------------------------------------------------------
# Perturbations
# ---------------------------------------------------------------------------


@dataclass
class ModelSwap:
    """Replace one module's backend model."""
    module: str                          # e.g. "Planner"
    new_model: ModelSpec = field(default_factory=lambda: ModelSpec(model="gpt-3.5-turbo"))


@dataclass
class ToolFail:
    """Force the tool layer to fail."""
    failure_mode: str = "empty"          # empty | error | wrong | partial
    affected_tools: List[str] = field(default_factory=lambda: ["python_exec"])
    affected_loops: Optional[List[int]] = None  # None = every loop


@dataclass
class PromptChange:
    """Swap a module's system prompt to a degraded variant."""
    module: str
    new_prompt_path: str


@dataclass
class PerturbationConfig:
    """All perturbations are gated by the episode change-point ``tau``.

    The three perturbation lists compose freely within a single config —
    e.g. listing two ``prompt_changes`` reproduces what would otherwise
    require a separate "system update" type, and a ``model_swap`` plus a
    ``tool_fail`` can be active simultaneously.
    """
    tau: int = 0                         # 0 -> in-control across the run
    shift_magnitude: float = 1.0
    model_swaps: List[ModelSwap] = field(default_factory=list)
    tool_fails: List[ToolFail] = field(default_factory=list)
    prompt_changes: List[PromptChange] = field(default_factory=list)

    def active(self, episode_index: int) -> bool:
        return self.tau > 0 and episode_index >= self.tau


# ---------------------------------------------------------------------------
# Graph used by the monitor over the K=5 modules.
# Within a loop: P -> T -> E -> Pa -> M.
# Across loops: M -> P (feedback edge).
# The monitor sees this as a directed graph on the K=5 agents.
# ---------------------------------------------------------------------------

DEFAULT_AGENT_GRAPH: List[Tuple[str, str]] = [
    ("Planner", "Tool"),
    ("Tool", "Executor"),
    ("Executor", "Parser"),
    ("Parser", "MemoryUpdate"),
    ("MemoryUpdate", "Planner"),
]
