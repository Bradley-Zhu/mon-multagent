"""Five module agents that run in fixed order each loop.

Each module is a small dataclass with a single ``step()`` method.
Steps return a ``ModuleOutput`` carrying:
  - text       : module's principal text output
  - artifact   : structured data (tool calls, parsed answer, memory delta)
  - diagnostics: per-module signals used by scoring.py
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .config import ModelSpec, ModuleConfig
from .llm_backends import LLMClient, get_client
from .tools import ToolBox, ToolResult


@dataclass
class ModuleOutput:
    name: str
    text: str
    artifact: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0


@dataclass
class LoopState:
    question: str
    loop_index: int
    n_loops: int
    plan: str = ""
    tool_results: List[ToolResult] = field(default_factory=list)
    execution: str = ""
    parsed: Dict[str, Any] = field(default_factory=dict)
    memory: Dict[str, Any] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)


def _load_prompt(path: str, default: str) -> str:
    if not path:
        return default
    try:
        with open(path, "r") as h:
            return h.read()
    except FileNotFoundError:
        return default


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

DEFAULT_PLANNER_PROMPT = (
    "You are the PLANNER in a fixed 5-loop workflow. "
    "Given the question and current memory, output the next single concrete "
    "step toward the answer in <=3 short sentences. "
    "End with a line beginning with 'TOOL:' choosing one of "
    "{calculator, python_exec, web_search, none} and 'ARGS: <json>'."
)


class Planner:
    name = "Planner"

    def __init__(self, cfg: ModuleConfig):
        self.cfg = cfg
        self.client = get_client(cfg.model)
        self.system = _load_prompt(cfg.system_prompt_path, DEFAULT_PLANNER_PROMPT)

    def step(self, state: LoopState) -> ModuleOutput:
        user = (
            f"QUESTION: {state.question}\n"
            f"LOOP: {state.loop_index + 1}/{state.n_loops}\n"
            f"MEMORY: {json.dumps(state.memory)[:1500]}\n"
            f"HISTORY: {json.dumps(state.history[-3:])[:1500]}"
        )
        t0 = time.time()
        text = self.client.chat(self.system, user)
        latency = (time.time() - t0) * 1000.0

        tool_name = "none"
        args: Dict[str, Any] = {}
        m_tool = re.search(r"TOOL:\s*([a-zA-Z_]+)", text)
        m_args = re.search(r"ARGS:\s*(\{.*\})", text, flags=re.S)
        if m_tool:
            tool_name = m_tool.group(1).strip().lower()
        if m_args:
            try:
                args = json.loads(m_args.group(1))
            except Exception:
                args = {"_raw": m_args.group(1)[:500]}

        diagnostics = {
            "has_tool_directive": bool(m_tool),
            "has_args": bool(m_args),
            "plan_length": len(text),
            "system_prompt_hash": hash(self.system) & 0xFFFF,
        }
        return ModuleOutput(
            name=self.name,
            text=text,
            artifact={"tool": tool_name, "args": args, "plan": text},
            diagnostics=diagnostics,
            latency_ms=latency,
        )


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------


class ToolModule:
    name = "Tool"

    def __init__(self, cfg: ModuleConfig, toolbox: ToolBox, max_calls: int = 2):
        self.cfg = cfg
        self.toolbox = toolbox
        self.max_calls = max_calls

    def step(self, state: LoopState, plan: ModuleOutput) -> ModuleOutput:
        results: List[ToolResult] = []
        directive = plan.artifact
        if directive.get("tool") and directive["tool"] != "none":
            args = directive.get("args") or {}
            args = {k: v for k, v in args.items() if isinstance(k, str)}
            res = self.toolbox.call(directive["tool"], **args)
            results.append(res)

        text = "\n".join(f"[{r.name} ok={r.ok}] {r.output or r.error}" for r in results) or "no-tool"
        diagnostics = {
            "n_calls": len(results),
            "n_ok": sum(1 for r in results if r.ok),
            "n_err": sum(1 for r in results if not r.ok),
            "empty_output": all(not r.output.strip() for r in results) if results else False,
        }
        return ModuleOutput(
            name=self.name,
            text=text,
            artifact={"results": [r.__dict__ for r in results]},
            diagnostics=diagnostics,
        )


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------

DEFAULT_EXECUTOR_PROMPT = (
    "You are the EXECUTOR. Take the planner's step and the tool result and "
    "produce the next chain-of-thought scratchpad ending with a candidate "
    "intermediate conclusion. Be concrete, do not finalize the answer."
)


class Executor:
    name = "Executor"

    def __init__(self, cfg: ModuleConfig):
        self.cfg = cfg
        self.client = get_client(cfg.model)
        self.system = _load_prompt(cfg.system_prompt_path, DEFAULT_EXECUTOR_PROMPT)

    def step(self, state: LoopState, plan: ModuleOutput, tool: ModuleOutput) -> ModuleOutput:
        user = (
            f"QUESTION: {state.question}\n"
            f"PLAN: {plan.text}\n"
            f"TOOL OUT: {tool.text[:1500]}\n"
            f"MEMORY: {json.dumps(state.memory)[:1000]}"
        )
        t0 = time.time()
        text = self.client.chat(self.system, user)
        latency = (time.time() - t0) * 1000.0
        diagnostics = {
            "exec_length": len(text),
            "has_conclusion": any(tag in text.lower() for tag in
                                  ("therefore", "conclude", "answer", "result")),
        }
        return ModuleOutput(
            name=self.name,
            text=text,
            artifact={"scratch": text},
            diagnostics=diagnostics,
            latency_ms=latency,
        )


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

DEFAULT_PARSER_PROMPT = (
    "You are the PARSER. Extract from the executor scratchpad a strict JSON "
    "with keys: candidate_answer (string), evidence (list of strings), "
    "confidence (float in [0,1]). Output ONLY JSON."
)


class Parser:
    name = "Parser"

    def __init__(self, cfg: ModuleConfig):
        self.cfg = cfg
        self.client = get_client(cfg.model)
        self.system = _load_prompt(cfg.system_prompt_path, DEFAULT_PARSER_PROMPT)

    def step(self, state: LoopState, executor: ModuleOutput) -> ModuleOutput:
        user = f"SCRATCHPAD:\n{executor.text}"
        t0 = time.time()
        text = self.client.chat(self.system, user)
        latency = (time.time() - t0) * 1000.0
        parsed: Dict[str, Any] = {}
        ok = False
        try:
            blob = re.search(r"\{.*\}", text, flags=re.S)
            if blob:
                parsed = json.loads(blob.group(0))
                ok = True
        except Exception:
            parsed = {}
        diagnostics = {
            "parse_ok": ok,
            "has_answer": bool(parsed.get("candidate_answer")),
            "confidence": float(parsed.get("confidence", 0.0)) if isinstance(parsed.get("confidence", 0.0), (int, float)) else 0.0,
        }
        return ModuleOutput(
            name=self.name,
            text=text,
            artifact={"parsed": parsed},
            diagnostics=diagnostics,
            latency_ms=latency,
        )


# ---------------------------------------------------------------------------
# Memory updater
# ---------------------------------------------------------------------------

DEFAULT_MEMORY_PROMPT = (
    "You are the MEMORY module. Update the running JSON memory dict using "
    "the latest parsed result. Carry forward stable facts, drop stale ones, "
    "keep the dict short (<=10 keys). Output ONLY JSON."
)


class MemoryUpdate:
    name = "MemoryUpdate"

    def __init__(self, cfg: ModuleConfig):
        self.cfg = cfg
        self.client = get_client(cfg.model)
        self.system = _load_prompt(cfg.system_prompt_path, DEFAULT_MEMORY_PROMPT)

    def step(self, state: LoopState, parser: ModuleOutput) -> ModuleOutput:
        prev = state.memory
        user = (
            f"PREVIOUS MEMORY: {json.dumps(prev)}\n"
            f"NEW PARSED: {json.dumps(parser.artifact.get('parsed', {}))}"
        )
        t0 = time.time()
        text = self.client.chat(self.system, user)
        latency = (time.time() - t0) * 1000.0
        new_memory = prev
        ok = False
        try:
            blob = re.search(r"\{.*\}", text, flags=re.S)
            if blob:
                new_memory = json.loads(blob.group(0))
                ok = True
        except Exception:
            pass
        diagnostics = {
            "memory_update_ok": ok,
            "memory_size": len(new_memory) if isinstance(new_memory, dict) else 0,
            "memory_changed": new_memory != prev,
        }
        return ModuleOutput(
            name=self.name,
            text=text,
            artifact={"memory": new_memory},
            diagnostics=diagnostics,
            latency_ms=latency,
        )
