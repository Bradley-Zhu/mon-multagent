"""Collect N episodes for one (dataset, perturbation) setting.

Writes outputs in the schema the mon-multagent monitor expects:
    r.npy           shape (N, S, K)
    y.npy           shape (N,)
    meta.json       includes module_names, agent edges, tau, scenario tag
    trace.jsonl     one JSON object per (episode, loop, module)
"""

import json
import os
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional

import numpy as np

from . import datasets as ds_module
from .config import (
    DEFAULT_AGENT_GRAPH,
    FlowConfig,
    MODULE_NAMES,
    ModelSpec,
    ModuleConfig,
    PerturbationConfig,
)
from .llm_backends import get_client
from .workflow import EpisodeResult, run_episode


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _default_flow_config(default_model: ModelSpec,
                         prompt_dir: str,
                         n_loops: int = 5) -> FlowConfig:
    def mk(name: str) -> ModuleConfig:
        prompt_path = os.path.join(prompt_dir, f"{name.lower()}.txt")
        prompt_path = prompt_path if os.path.exists(prompt_path) else ""
        return ModuleConfig(model=default_model, system_prompt_path=prompt_path)
    cfg = FlowConfig(n_loops=n_loops,
                     modules={name: mk(name) for name in MODULE_NAMES})
    return cfg


def collect_episodes(items: List[Dict[str, Any]],
                     base_cfg: FlowConfig,
                     perturb: Optional[PerturbationConfig],
                     output_dir: str,
                     scenario: str = "in_control",
                     judge_spec: Optional[ModelSpec] = None,
                     judge_weight: float = 1.0) -> Dict[str, Any]:
    _ensure_dir(output_dir)
    judge = get_client(judge_spec) if judge_spec is not None else None

    n = len(items)
    S = base_cfg.n_loops
    K = len(MODULE_NAMES)
    r_all = np.zeros((n, S, K), dtype=float)
    y_all = np.zeros(n, dtype=float)
    qids: List[str] = []
    trace_path = os.path.join(output_dir, "trace.jsonl")
    perturb_path = os.path.join(output_dir, "perturb.jsonl")

    with open(trace_path, "w") as t_h, open(perturb_path, "w") as p_h:
        for i, item in enumerate(items):
            t0 = time.time()
            try:
                ep: EpisodeResult = run_episode(
                    qid=item["qid"],
                    question=item["question"],
                    cfg=base_cfg,
                    perturb=perturb,
                    episode_index=i,
                    judge=judge,
                    judge_weight=judge_weight,
                )
            except Exception as exc:
                # Failure -> max-degradation row; do not throw away the run.
                ep = EpisodeResult(
                    qid=item["qid"],
                    question=item["question"],
                    final_answer="",
                    final_confidence=0.0,
                    r=np.full((S, K), 3.0, dtype=float),
                    trace=[{"error": str(exc)}],
                    perturbation_log=[],
                )
            y_all[i] = ds_module.grade(ep.final_answer, item)
            r_all[i] = ep.r
            qids.append(ep.qid)
            for tr in ep.trace:
                t_h.write(json.dumps({"episode": i, **tr}) + "\n")
            for pl in ep.perturbation_log:
                p_h.write(json.dumps({"episode": i, **pl}) + "\n")
            t_h.flush()
            elapsed = time.time() - t0
            print(f"[{i+1:>4}/{n}] qid={ep.qid} y={y_all[i]:.2f} "
                  f"r_max={ep.r.max():.2f} t={elapsed:.1f}s "
                  f"perturb={'yes' if perturb and perturb.active(i) else 'no'}")

    np.save(os.path.join(output_dir, "r.npy"), r_all)
    np.save(os.path.join(output_dir, "y.npy"), y_all)

    meta = {
        "n_episodes": n,
        "n_loops": S,
        "module_names": list(MODULE_NAMES),
        "agent_edges": DEFAULT_AGENT_GRAPH,
        "phases": [f"loop_{j+1}" for j in range(S)],
        "scenario": scenario,
        "tau": (perturb.tau if perturb else 0),
        "shift_magnitude": (perturb.shift_magnitude if perturb else 0.0),
        "qids": qids,
        # Mark which agent-phase pairs the operator perturbed; used for
        # localization evaluation downstream.
        "affected_modules": _collect_affected_modules(perturb),
        "affected_loops": _collect_affected_loops(perturb, base_cfg.n_loops),
    }
    with open(os.path.join(output_dir, "meta.json"), "w") as h:
        json.dump(meta, h, indent=2, default=str)

    return {"r": r_all, "y": y_all, "meta": meta}


def _collect_affected_modules(perturb: Optional[PerturbationConfig]) -> List[str]:
    if perturb is None:
        return []
    out: List[str] = []
    for s in perturb.model_swaps:
        out.append(s.module)
    for pc in perturb.prompt_changes:
        out.append(pc.module)
    for tf in perturb.tool_fails:
        out.append("Tool")
    seen = []
    for x in out:
        if x not in seen:
            seen.append(x)
    return seen


def _collect_affected_loops(perturb: Optional[PerturbationConfig],
                             n_loops: int) -> List[int]:
    """Loops (1-indexed) the operator deliberately perturbed.

    For model_swap and prompt_change the perturbation is loop-agnostic,
    so all loops are affected. For tool_fail the loops are
    config-specified (``affected_loops``); if ``None``, every loop.
    """
    if perturb is None:
        return []
    loops: set = set()
    if perturb.model_swaps or perturb.prompt_changes:
        loops.update(range(1, n_loops + 1))
    for tf in perturb.tool_fails:
        if tf.affected_loops is None:
            loops.update(range(1, n_loops + 1))
        else:
            loops.update(int(x) for x in tf.affected_loops)
    return sorted(loops)
