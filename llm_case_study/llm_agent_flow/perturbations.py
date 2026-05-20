"""Apply controlled perturbations to a flow.

A perturbation engine is built once per run from a ``PerturbationConfig``.
For each episode, ``apply()`` mutates a ``FlowConfig`` snapshot and a
``ToolBox`` instance so that downstream modules see the degraded setup.
"""

import copy
from typing import Optional, Tuple

from .config import FlowConfig, PerturbationConfig, ModelSpec
from .tools import ToolBox


def apply(perturb: PerturbationConfig,
          base_cfg: FlowConfig,
          base_toolbox: ToolBox,
          episode_index: int,
          loop_index: int) -> Tuple[FlowConfig, ToolBox, dict]:
    """Return a (maybe-modified) config + toolbox for the given episode/loop.

    The returned objects are deep copies; callers should *not* mutate the
    originals.
    """
    cfg = copy.deepcopy(base_cfg)
    tb = ToolBox(
        enabled=list(base_toolbox.enabled),
        failure_mode=base_toolbox.failure_mode,
        affected=list(base_toolbox.affected),
    )
    log = {"applied": []}

    if not perturb.active(episode_index):
        return cfg, tb, log

    for swap in perturb.model_swaps:
        if swap.module in cfg.modules:
            cfg.modules[swap.module].model = swap.new_model
            log["applied"].append({"type": "model_swap",
                                   "module": swap.module,
                                   "new_model": swap.new_model.model})

    for tf in perturb.tool_fails:
        loops = tf.affected_loops
        if loops is None or (loop_index + 1) in loops:
            tb.failure_mode = tf.failure_mode
            tb.affected = list(tf.affected_tools)
            log["applied"].append({"type": "tool_fail",
                                   "mode": tf.failure_mode,
                                   "tools": tf.affected_tools,
                                   "loop": loop_index + 1})

    for pc in perturb.prompt_changes:
        if pc.module in cfg.modules:
            cfg.modules[pc.module].system_prompt_path = pc.new_prompt_path
            log["applied"].append({"type": "prompt_change",
                                   "module": pc.module,
                                   "path": pc.new_prompt_path})

    return cfg, tb, log
