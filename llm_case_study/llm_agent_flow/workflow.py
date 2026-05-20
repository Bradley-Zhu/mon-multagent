"""Fixed 5-loop workflow runner.

Each loop fires the modules in order:
    Planner -> Tool -> Executor -> Parser -> MemoryUpdate
No early exit. After the last loop, the Parser's latest candidate_answer
is taken as the final answer; the final reward y is computed by the
caller (evaluation depends on the dataset).
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .agents import (
    Executor,
    LoopState,
    MemoryUpdate,
    ModuleOutput,
    Parser,
    Planner,
    ToolModule,
)
from .config import FlowConfig, MODULE_NAMES, PerturbationConfig
from .llm_backends import LLMClient, get_client
from .perturbations import apply as apply_perturbation
from .scoring import score_module
from .tools import ToolBox


@dataclass
class EpisodeResult:
    qid: str
    question: str
    final_answer: str
    final_confidence: float
    r: np.ndarray                # shape (S, K)
    trace: List[Dict[str, Any]]  # one entry per (loop, module)
    perturbation_log: List[Dict[str, Any]]


def _build_modules(cfg: FlowConfig, toolbox: ToolBox) -> Dict[str, Any]:
    return {
        "Planner":      Planner(cfg.modules["Planner"]),
        "Tool":         ToolModule(cfg.modules["Tool"], toolbox,
                                   max_calls=cfg.max_tool_calls_per_loop),
        "Executor":     Executor(cfg.modules["Executor"]),
        "Parser":       Parser(cfg.modules["Parser"]),
        "MemoryUpdate": MemoryUpdate(cfg.modules["MemoryUpdate"]),
    }


def run_episode(qid: str,
                question: str,
                cfg: FlowConfig,
                perturb: Optional[PerturbationConfig],
                episode_index: int,
                judge: Optional[LLMClient] = None,
                judge_weight: float = 1.0) -> EpisodeResult:
    S = cfg.n_loops
    K = len(MODULE_NAMES)
    r = np.zeros((S, K), dtype=float)
    trace: List[Dict[str, Any]] = []
    perturb_log: List[Dict[str, Any]] = []

    state = LoopState(question=question,
                      loop_index=0,
                      n_loops=S,
                      memory={})

    last_parsed: Dict[str, Any] = {}

    for s_idx in range(S):
        state.loop_index = s_idx
        base_toolbox = ToolBox(enabled=list(cfg.tools_enabled))
        loop_cfg, loop_tb, loop_pert_log = (
            (cfg, base_toolbox, {"applied": []})
            if perturb is None
            else apply_perturbation(perturb, cfg, base_toolbox,
                                    episode_index, s_idx)
        )
        if loop_pert_log.get("applied"):
            perturb_log.append({"loop": s_idx + 1, **loop_pert_log})

        modules = _build_modules(loop_cfg, loop_tb)

        # 1. Planner
        plan_out = modules["Planner"].step(state)
        # 2. Tool
        tool_out = modules["Tool"].step(state, plan_out)
        state.tool_results = []
        # 3. Executor
        exec_out = modules["Executor"].step(state, plan_out, tool_out)
        state.execution = exec_out.text
        # 4. Parser
        parse_out = modules["Parser"].step(state, exec_out)
        state.parsed = parse_out.artifact.get("parsed", {}) or {}
        if state.parsed.get("candidate_answer"):
            last_parsed = state.parsed
        # 5. Memory update
        mem_out = modules["MemoryUpdate"].step(state, parse_out)
        new_mem = mem_out.artifact.get("memory", state.memory)
        if isinstance(new_mem, dict):
            state.memory = new_mem

        loop_outputs = {
            "Planner":      plan_out,
            "Tool":         tool_out,
            "Executor":     exec_out,
            "Parser":       parse_out,
            "MemoryUpdate": mem_out,
        }

        for k_idx, name in enumerate(MODULE_NAMES):
            sc = score_module(name, loop_outputs[name], state,
                              judge=judge, judge_weight=judge_weight)
            r[s_idx, k_idx] = sc["score"]
            trace.append({
                "loop": s_idx + 1,
                "module": name,
                "score": sc,
                "diagnostics": loop_outputs[name].diagnostics,
                "text_snippet": loop_outputs[name].text[:400],
            })

        state.history.append({"loop": s_idx + 1,
                              "parsed": state.parsed,
                              "snapshot": exec_out.text[:600]})

    final_answer = str(last_parsed.get("candidate_answer", ""))
    confidence = float(last_parsed.get("confidence", 0.0)) if isinstance(
        last_parsed.get("confidence", 0.0), (int, float)) else 0.0

    return EpisodeResult(
        qid=qid,
        question=question,
        final_answer=final_answer,
        final_confidence=confidence,
        r=r,
        trace=trace,
        perturbation_log=perturb_log,
    )
